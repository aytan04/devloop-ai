"""Read-only tools that let the agent look around the repository."""

import fnmatch
import os
import re
import shutil
import subprocess
from functools import partial
from pathlib import Path

import pathspec
from pydantic import Field

from devloop.agent import Tool, ToolError
from devloop.fileutil import (
    MAX_FILE_BYTES,
    MAX_LINE_LENGTH,
    ToolInput,
    clip,
    count,
    display,
    is_binary,
    megabytes,
    numbered_line,
    printable,
    reason,
    resolve_path,
    split_lines,
)
from devloop.workspace import PathError, Workspace

MAX_LINES = 400
MAX_READ_CHARS = 40_000
MAX_MATCH_LENGTH = 200
GIT_TIMEOUT_SECONDS = 10

# Folders the os.walk fallback never enters. git needs no such list, because
# it follows the repo's .gitignore files.
_SKIPPED_DIRS = frozenset(
    {
        ".git",
        ".agent",
        ".venv",
        "venv",
        "node_modules",
        "__pycache__",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
    }
)


class ReadFileInput(ToolInput):
    path: str = Field(
        description="Path of the file, relative to the repo root, like 'src/app.py'."
    )
    start_line: int = Field(
        default=1, ge=1, description="First line to show. The file starts at line 1."
    )
    end_line: int | None = Field(
        default=None,
        description="Last line to show, inclusive. Leave it out to read to the end.",
    )


class ListFilesInput(ToolInput):
    path: str = Field(
        default=".",
        description="Directory to list, relative to the repo root. '.' is the whole repo.",
    )
    pattern: str | None = Field(
        default=None,
        description=(
            "Glob that the whole path, relative to the repo root, must match, "
            "like '*.py' or 'tests/*'. '*' also matches '/'."
        ),
    )
    max_results: int = Field(
        default=500, ge=1, le=2000, description="Most paths to show."
    )


class SearchInput(ToolInput):
    pattern: str = Field(
        min_length=1,
        description=(
            r"Python regular expression, like 'def total' or 'class \w+Error'. "
            "It is matched against one line at a time."
        ),
    )
    path: str = Field(
        default=".",
        description=(
            "Directory or file to search, relative to the repo root. "
            "'.' is the whole repo."
        ),
    )
    glob: str | None = Field(
        default=None,
        description=(
            "Only search files whose whole path, relative to the repo root, "
            "matches this glob, like '*.py' or 'tests/*'. '*' also matches '/'."
        ),
    )
    ignore_case: bool = Field(
        default=False, description="Match upper and lower case letters alike."
    )
    max_results: int = Field(
        default=100, ge=1, le=500, description="Most matching lines to show."
    )


def make_read_tools(workspace: Workspace) -> list[Tool]:
    """Return the read_file, list_files and search tools for workspace."""
    return [
        Tool(
            name="read_file",
            description=(
                "Read a text file in the repository. Each line is shown as its "
                "number, a bar and a space, then the text, like '   12| return "
                "x'; the number, bar and space are not part of the file. Shows "
                f"at most {MAX_LINES} lines per call, and cuts lines longer "
                f"than {MAX_LINE_LENGTH} characters short with '…'. Always ends "
                "with a footer in square brackets that says whether the file "
                "ended or how to read more. Binary files and files over "
                f"{megabytes(MAX_FILE_BYTES)} cannot be read."
            ),
            input_model=ReadFileInput,
            run=partial(_read_file, workspace),
        ),
        Tool(
            name="list_files",
            description=(
                "List the files under a directory of the repository, including "
                "its subdirectories, one path per line. Paths are relative to "
                "the repo root, so they can be passed straight to read_file. "
                "Files ignored by .gitignore are left out."
            ),
            input_model=ListFilesInput,
            run=partial(_list_files, workspace),
        ),
        Tool(
            name="search",
            description=(
                "Search text files for lines that match a Python regular "
                "expression, like grep. Each match is shown as 'path:line: "
                "text', with the text trimmed; to see the lines around a "
                "match, use read_file with start_line. Searches every file "
                "under a directory, or a single file. Binary files, files over "
                f"{megabytes(MAX_FILE_BYTES)} and files ignored by .gitignore "
                "are skipped."
            ),
            input_model=SearchInput,
            run=partial(_search, workspace),
        ),
    ]


# --- Tools --------------------------------------------------------------------


def _read_file(workspace: Workspace, args: ReadFileInput) -> str:
    path = resolve_path(workspace, args.path)
    shown = display(workspace, path)
    if not path.exists():
        raise _not_found(workspace, path, args.path)
    if path.is_dir():
        raise ToolError(
            f"'{shown}' is a directory. Use list_files to see the files in it."
        )
    if not path.is_file():
        raise ToolError(
            f"'{shown}' is not a regular file, so it cannot be read. "
            "Use list_files to find files to read."
        )
    if args.end_line is not None and args.end_line < args.start_line:
        raise ToolError(
            f"end_line {args.end_line} is before start_line {args.start_line}. "
            "Use an end_line at or after start_line, or leave it out."
        )

    lines = split_lines(_read_text(path, shown))
    if not lines:
        return "[empty file]"
    total = len(lines)
    if args.start_line > total:
        raise ToolError(
            f"start_line {args.start_line} is past the end of '{shown}', which "
            f"has {count(total, 'line', 'lines')}. "
            f"Use a start_line from 1 to {total}."
        )
    end = total if args.end_line is None else min(args.end_line, total)
    numbered: list[str] = []
    size = 0
    for number in range(args.start_line, end + 1):
        entry = numbered_line(number, lines[number - 1])
        size += len(entry) + 1
        if len(numbered) == MAX_LINES or (numbered and size > MAX_READ_CHARS):
            break
        numbered.append(entry)
    last = args.start_line + len(numbered) - 1
    if last == total:
        footer = f"[end of file, {count(total, 'line', 'lines')}]"
    else:
        footer = (
            f"[lines {args.start_line}-{last} of {total}. "
            f"Call again with start_line={last + 1} to continue]"
        )
    return "\n".join([*numbered, footer])


def _list_files(workspace: Workspace, args: ListFilesInput) -> str:
    directory = resolve_path(workspace, args.path)
    shown = display(workspace, directory)
    if not directory.exists():
        raise _not_found(workspace, directory, args.path)
    if not directory.is_dir():
        raise ToolError(
            f"'{shown}' is a file, not a directory. Use read_file to read it."
        )

    files = iter_files(workspace, directory)
    if args.pattern is not None:
        files = [name for name in files if _glob_match(name, args.pattern)]
        if not files:
            return f"No files under '{shown}' match '{printable(args.pattern)}'."
    if not files:
        return f"There are no files under '{shown}'."
    lines = [printable(name) for name in files[: args.max_results]]
    hidden = len(files) - len(lines)
    if hidden:
        lines.append(
            f"... {count(hidden, 'more file', 'more files')} not shown. "
            "Narrow it with path or pattern."
        )
    return "\n".join(lines)


def _search(workspace: Workspace, args: SearchInput) -> str:
    try:
        regex = re.compile(args.pattern, re.IGNORECASE if args.ignore_case else 0)
    except (re.error, OverflowError, RecursionError) as exc:
        raise ToolError(
            f"Invalid regular expression: {exc}. Fix the pattern, or put a "
            "backslash before special characters such as ( [ . * to match "
            "them as text."
        ) from exc
    target = resolve_path(workspace, args.path)
    shown = display(workspace, target)
    if not target.exists():
        raise _not_found(workspace, target, args.path)
    single_file = target.is_file()
    if single_file:
        names = [workspace.relative(target)]
    elif target.is_dir():
        names = iter_files(workspace, target)
    else:
        raise ToolError(
            f"'{shown}' is not a regular file, so it cannot be searched. "
            "Search a directory or a text file instead."
        )
    if args.glob is not None:
        names = [name for name in names if _glob_match(name, args.glob)]

    matches: list[str] = []
    total = 0
    for name in names:
        label = printable(name)
        try:
            text = _read_text(resolve_path(workspace, name), label)
        except ToolError:
            if single_file:
                raise
            continue  # Binary, too large or unreadable.
        for number, line in enumerate(split_lines(text), start=1):
            if regex.search(line):
                total += 1
                if len(matches) < args.max_results:
                    snippet = clip(line.strip(), MAX_MATCH_LENGTH)
                    matches.append(f"{label}:{number}: {snippet}")
    if not matches:
        return f"No matches for '{printable(args.pattern)}' in '{shown}'."
    hidden = total - len(matches)
    if hidden:
        matches.append(
            f"... {count(hidden, 'more match', 'more matches')} not shown. "
            "Narrow it with a more specific pattern, path or glob."
        )
    return "\n".join(matches)


# --- File listing -------------------------------------------------------------


def iter_files(workspace: Workspace, start_dir: Path) -> list[str]:
    """Return the files under start_dir as sorted repo-relative POSIX paths.

    Asks git when the root is a git repo, so every .gitignore is followed, and
    otherwise walks the folders, following only the root .gitignore. Paths that
    workspace.resolve rejects or cannot check are left out. These are the files
    that list_files and search see, and that the repository map shows.
    """
    names = _git_files(workspace.root)
    if names is None:
        names = _walk_files(workspace, start_dir)
    prefix = "" if start_dir == workspace.root else workspace.relative(start_dir) + "/"
    files = set()
    for name in names:
        if not name.startswith(prefix):
            continue
        try:
            # git still lists files that were deleted after being added.
            if workspace.resolve(name).is_file():
                files.add(name)
        except (PathError, OSError):
            continue  # For example, a symlink that points out of the repo.
    return sorted(files)


# The name iter_files had before the repository map needed it.
_iter_files = iter_files


def _git_files(root: Path) -> list[str] | None:
    """Return the paths git lists for the repo at root, or None if git cannot."""
    if not (root / ".git").exists() or shutil.which("git") is None:
        return None
    try:
        result = subprocess.run(
            [
                "git",
                # Name the repo explicitly, so git cannot fall back to a parent
                # repo or to GIT_DIR from the environment.
                f"--git-dir={root / '.git'}",
                f"--work-tree={root}",
                "ls-files",
                "--cached",
                "--others",
                "--exclude-standard",
                "-z",
            ],
            cwd=root,
            capture_output=True,
            timeout=GIT_TIMEOUT_SECONDS,
            check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return [os.fsdecode(name) for name in result.stdout.split(b"\0") if name]


def _walk_files(workspace: Workspace, start_dir: Path) -> list[str]:
    """List the files under start_dir with os.walk, applying the root .gitignore."""
    ignored = _root_gitignore(workspace)
    names = []
    for top, dirnames, filenames in os.walk(start_dir):
        directory = Path(top)
        kept = []
        for name in dirnames:
            path = directory / name
            relative = workspace.relative(path)
            if name in _SKIPPED_DIRS or ignored.match_file(relative + "/"):
                continue
            try:
                # A link or junction resolves somewhere else. Entering it could
                # loop forever or list the same folder twice.
                if workspace.resolve(relative) != path:
                    continue
            except (PathError, OSError):
                continue
            kept.append(name)
        dirnames[:] = kept
        for name in filenames:
            relative = workspace.relative(directory / name)
            if not ignored.match_file(relative):
                names.append(relative)
    return names


def _root_gitignore(workspace: Workspace) -> pathspec.GitIgnoreSpec:
    try:
        path = workspace.resolve(".gitignore")
        text = path.read_text(encoding="utf-8", errors="replace")
    except (PathError, OSError):
        text = ""
    return pathspec.GitIgnoreSpec.from_lines(text.splitlines())


def _glob_match(name: str, pattern: str) -> bool:
    # fnmatchcase, because fnmatch ignores case on Windows only.
    return fnmatch.fnmatchcase(name, pattern)


# --- Helpers ------------------------------------------------------------------


def _read_text(path: Path, shown: str) -> str:
    """Return the text of a file, or raise ToolError if it is too large or binary."""
    try:
        size = path.stat().st_size
        if size > MAX_FILE_BYTES:
            raise ToolError(
                f"'{shown}' is too large to show ({size / 2**20:.1f} MB, "
                f"the limit is {megabytes(MAX_FILE_BYTES)}). "
                "Read a smaller file instead."
            )
        data = path.read_bytes()
    except OSError as exc:
        raise ToolError(
            f"Could not read '{shown}': {reason(exc)}. Try another file."
        ) from exc
    if is_binary(data):
        raise ToolError(
            f"'{shown}' is a binary file, cannot show. Pick a text file instead."
        )
    return data.decode("utf-8", errors="replace")


def _not_found(workspace: Workspace, path: Path, requested: str) -> ToolError:
    """The error for a missing path, naming the nearest directory to list."""
    shown = display(workspace, path)
    if "*" in requested or "?" in requested:
        return ToolError(
            f"'{shown}' does not exist. Wildcards do not work in path; to find "
            "files by name, use list_files with pattern."
        )
    parent = next(
        (p for p in path.parents if p.is_relative_to(workspace.root) and p.is_dir()),
        workspace.root,
    )
    return ToolError(
        f"'{shown}' does not exist. Use list_files on "
        f"'{display(workspace, parent)}' to see what is there."
    )
