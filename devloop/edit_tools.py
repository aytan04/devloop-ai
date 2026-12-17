"""Tools that let the agent change files in the repository."""

import codecs
import difflib
import os
import re
import shutil
import tempfile
from bisect import bisect_left
from collections.abc import Callable
from contextlib import suppress
from functools import partial
from pathlib import Path

from pydantic import Field

from devloop.agent import Tool, ToolError
from devloop.fileutil import (
    MAX_FILE_BYTES,
    ToolInput,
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
from devloop.workspace import Workspace

# Called before every write with a summary and a unified diff, and before every
# command with a summary and "$ " and the command. It returns whether to go on,
# or raises Rejected to say what to do instead.
Approve = Callable[[str, str], bool]


class Rejected(Exception):
    """Raised by an approver to reject a change, with optional feedback."""

    def __init__(self, feedback: str | None = None):
        super().__init__(feedback or "rejected")
        self.feedback = feedback


CONTEXT_LINES = 3
MAX_SHOWN_LINES = 60
MAX_LISTED_MATCHES = 10

# Longer lines are not compared for similarity, because that could be very slow.
_MAX_HINT_LINE_LENGTH = 500

_BOM = "﻿"
_LINE_PREFIX = re.compile(r"\s*\d+\|( |$)")


class EditFileInput(ToolInput):
    path: str = Field(
        description="Path of the file, relative to the repo root, like 'src/app.py'."
    )
    old_string: str = Field(
        description=(
            "Text to replace, copied exactly from the file, including "
            "indentation, without the line-number prefixes that read_file shows."
        )
    )
    new_string: str = Field(
        description="Text to put in its place. Leave it empty to delete old_string."
    )
    replace_all: bool = Field(
        default=False,
        description="Replace every match instead of requiring exactly one.",
    )


class CreateFileInput(ToolInput):
    path: str = Field(
        description=(
            "Path of the new file, relative to the repo root, like 'src/app.py'."
        )
    )
    content: str = Field(description="The whole text of the new file.")


def make_edit_tools(
    workspace: Workspace, approve: Approve | None = None
) -> list[Tool]:
    """Return the edit_file and create_file tools for workspace.

    approve decides whether each change is written. None approves everything.
    """
    return [
        Tool(
            name="edit_file",
            description=(
                "Replace exact text in an existing file. old_string must be "
                "copied exactly from the file, including indentation, and "
                "WITHOUT the line-number prefixes that read_file shows, like "
                "'   12| '. It must match exactly once, unless replace_all is "
                "true; include a few surrounding lines to make it unique. Shows "
                "the changed lines. Use create_file for new files."
            ),
            input_model=EditFileInput,
            run=partial(_edit_file, workspace, approve),
        ),
        Tool(
            name="create_file",
            description=(
                "Create a NEW text file with the given content. Fails if the "
                "file already exists; use edit_file to change existing files. "
                "Parent folders are created automatically."
            ),
            input_model=CreateFileInput,
            run=partial(_create_file, workspace, approve),
        ),
    ]


# --- Tools --------------------------------------------------------------------


def _edit_file(
    workspace: Workspace, approve: Approve | None, args: EditFileInput
) -> str:
    path = resolve_path(workspace, args.path)
    shown = display(workspace, path)
    if not path.exists():
        raise ToolError(
            f"'{shown}' does not exist. Use create_file to make a new file, or "
            "list_files to find the right path."
        )
    if not path.is_file():
        kind = "a directory" if path.is_dir() else "not a regular file"
        raise ToolError(
            f"'{shown}' is {kind}, so it cannot be edited. "
            "Use list_files to find files."
        )

    # read_file shows a BOM as part of line 1, so it may have been copied.
    old = _normalize(args.old_string).removeprefix(_BOM)
    new = _normalize(args.new_string).removeprefix(_BOM)
    if not old:
        raise ToolError(
            "old_string is empty. To create a file use create_file; to insert "
            "text, include the neighbouring line in old_string."
        )
    if old == new:
        raise ToolError("old_string and new_string are the same: no change.")
    if _has_line_prefixes(old):
        raise ToolError(
            "old_string contains line-number prefixes like '   12| '. They come "
            "from read_file and are not part of the file. Remove them and try "
            "again."
        )

    data = _read_bytes(path, shown)
    original, bom = _decode(data, shown)
    text = _normalize(original)
    starts = _find_matches(text, old, shown, replace_all=args.replace_all)
    updated = _replace(original, starts, len(old), new)
    _check_text(new, "new_string")
    new_data = _encode(updated, bom)
    if new_data == data:
        raise ToolError(
            "This edit would not change the file: no change. The file's final "
            "newline is always kept as it was."
        )

    new_text = _normalize(updated)
    if approve is not None:
        ask_approval(approve, f"Edit {shown}", _diff(text, new_text, shown))
        # The file may have been changed while the user was deciding.
        if resolve_path(workspace, args.path) != path or _changed(path, data):
            raise ToolError(
                f"'{shown}' was changed by something else before this edit was "
                "written, so nothing was written. Use read_file to see it again."
            )
    _write_atomically(path, new_data, shown)

    number = len(starts)
    summary = f"Edited {shown}: replaced {count(number, 'occurrence', 'occurrences')}."
    region = _changed_region(new_text, starts[0], new)
    if number > 1:
        others = count(number - 1, "more occurrence was", "more occurrences were")
        region += f"\n({others} replaced further down.)"
    return f"{summary}\n{region}"


def _create_file(
    workspace: Workspace, approve: Approve | None, args: CreateFileInput
) -> str:
    path = resolve_path(workspace, args.path)
    shown = display(workspace, path)
    if args.path.endswith(("/", "\\")):
        raise ToolError(
            f"'{printable(args.path)}' names a folder. Give the path of a file; "
            "its parent folders are created automatically."
        )
    _check_can_create(workspace, path, args.path)

    content = _normalize(args.content)
    if content and not content.endswith("\n"):
        content += "\n"
    _check_text(content, "content")
    data = _encode(content)

    if approve is not None:
        diff = _diff("", content, shown, new_file=True)
        ask_approval(approve, f"Create {shown}", diff)
        # Something else may have created the file while the user was deciding.
        if resolve_path(workspace, args.path) != path:
            raise ToolError(f"'{shown}' moved while waiting for approval. Try again.")
        _check_can_create(workspace, path, args.path)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise ToolError(
            f"Could not create the folder for '{shown}': {reason(exc)}."
        ) from exc
    _write_atomically(path, data, shown)
    return f"Created {shown} ({count(len(split_lines(content)), 'line', 'lines')})."


def _check_can_create(workspace: Workspace, path: Path, requested: str) -> None:
    shown = display(workspace, path)
    # resolve follows symlinks, so look at the path as it was written as well.
    # That finds a symlink whose target does not exist.
    written = workspace.root / requested.replace("\\", "/")
    if path.is_dir():
        raise ToolError(
            f"'{shown}' already exists and is a directory. Give the path of a "
            "new file, or use edit_file to change a file in it."
        )
    if path.exists() or written.is_symlink():
        raise ToolError(
            f"'{shown}' already exists. Use edit_file to change it, or choose "
            "another path."
        )
    for parent in path.parents:
        if parent.is_dir():
            return
        if parent.exists():
            raise ToolError(
                f"'{display(workspace, parent)}' is a file, so '{shown}' cannot "
                "be created inside it. Choose another path."
            )


def ask_approval(approve: Approve, summary: str, detail: str) -> None:
    """Return if the user approves the change or command, else raise ToolError."""
    feedback = None
    try:
        if approve(summary, detail):
            return
    except Rejected as exc:
        feedback = printable(exc.feedback or "").strip()
    if feedback:
        kind = "command" if detail.startswith("$ ") else "change"
        raise ToolError(
            f'The user rejected this {kind} and said: "{feedback}". Follow their '
            f"instruction; do not retry the same {kind}."
        )
    raise ToolError(
        "The user rejected this change. Ask them what they want instead, or "
        "try a different approach."
    )


_ask = ask_approval  # The old name.


# --- Matching -----------------------------------------------------------------


def _normalize(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n")


def _has_line_prefixes(text: str) -> bool:
    lines = text.split("\n")
    prefixed = [bool(_LINE_PREFIX.match(line)) for line in lines]
    return prefixed[0] or sum(prefixed) > len(lines) / 2


def _find_matches(text: str, old: str, shown: str, *, replace_all: bool) -> list[int]:
    """Return the offsets in text to replace, or raise a ToolError that helps."""
    starts = []
    start = text.find(old)
    while start != -1:
        starts.append(start)
        if replace_all:
            start = text.find(old, start + len(old))
        elif len(starts) > MAX_LISTED_MATCHES:
            break
        else:
            # Overlapping matches count too: each is a place this could mean.
            start = text.find(old, start + 1)
    if not starts:
        raise ToolError(_not_found_message(text, old, shown))
    if len(starts) > 1 and not replace_all:
        listed = starts[:MAX_LISTED_MATCHES]
        more = len(starts) > len(listed)
        lines = ", ".join(str(_line_number(text, s)) for s in listed)
        raise ToolError(
            f"old_string matches {'more than ' if more else ''}{len(listed)} places "
            f"in '{shown}', at lines {lines}{' and more' if more else ''}. Include "
            "more surrounding lines to make it unique, or set replace_all=true to "
            "replace them all."
        )
    return starts


def _not_found_message(text: str, old: str, shown: str) -> str:
    near = _whitespace_match(text, old)
    if near is not None:
        message = (
            f"old_string was not found in '{shown}', but it nearly matches at line "
            f"{near}: only whitespace differs. Check the indentation, tabs versus "
            "spaces, and trailing spaces, and copy the text exactly."
        )
    else:
        message = (
            f"old_string was not found in '{shown}'. Use read_file to read it "
            "again, because the file may have changed."
        )
    similar = _similar_line(text, old)
    if similar is not None:
        number, line = similar
        message += f" The most similar line is:\n{numbered_line(number, line)}"
    return message


def _whitespace_match(text: str, old: str) -> int | None:
    """Return the line where old matches if all runs of whitespace are equal."""
    # Plain string searching, because a regular expression can be very slow here.
    wanted = " ".join(old.split())
    collapsed = " ".join(text.split())
    offset = collapsed.find(wanted) if wanted else -1
    if offset == -1:
        return None
    words_before = collapsed.count(" ", 0, offset)
    for number, line in enumerate(text.split("\n"), start=1):
        words_before -= len(line.split())
        if words_before < 0:
            return number
    return None


def _similar_line(text: str, old: str) -> tuple[int, str] | None:
    """Return the number and text of the line most like old's first line."""
    wanted = old.strip().partition("\n")[0].rstrip()
    if not wanted or len(wanted) > _MAX_HINT_LINE_LENGTH:
        return None
    lines = text.split("\n")
    candidates: dict[str, int] = {}
    for index, line in enumerate(lines):
        if len(line) <= 2 * _MAX_HINT_LINE_LENGTH:
            candidates.setdefault(line.strip(), index)
    found = difflib.get_close_matches(wanted, candidates, n=1, cutoff=0.6)
    if not found:
        return None
    index = candidates[found[0]]
    return index + 1, lines[index]


def _line_number(text: str, offset: int) -> int:
    return text.count("\n", 0, offset) + 1


# --- Changing text ------------------------------------------------------------


def _replace(original: str, starts: list[int], length: int, new: str) -> str:
    """Replace the matches, leaving every other character as it was.

    starts and length refer to the normalized text. Working on the original
    means that a file with mixed newlines keeps them outside the replaced text.
    """
    has_lone_lf = re.search(r"(?<!\r)\n", original) is not None
    newline = "\r\n" if "\r\n" in original and not has_lone_lf else "\n"
    new = new.replace("\n", newline)

    # Each CRLF is one character shorter in the normalized text.
    crlfs = [m.start() - n for n, m in enumerate(re.finditer("\r\n", original))]
    pieces = []
    position = 0
    for start in starts:
        end = start + length
        pieces += [original[position : start + bisect_left(crlfs, start)], new]
        position = end + bisect_left(crlfs, end)
    pieces.append(original[position:])
    previous = ""
    joined = []
    for piece in filter(None, pieces):
        if previous.endswith("\r") and piece.startswith("\n"):
            # Joining these would merge two newlines into a single CRLF.
            piece = "\r" + piece
        joined.append(piece)
        previous = piece
    updated = "".join(joined)

    if not original.endswith(("\n", "\r")):
        return updated.rstrip("\r\n")
    if updated and not updated.endswith(("\n", "\r")):
        return updated + newline
    return updated


def _diff(old: str, new: str, shown: str, *, new_file: bool = False) -> str:
    lines = difflib.unified_diff(
        _diff_lines(old),
        _diff_lines(new),
        fromfile="/dev/null" if new_file else f"a/{shown}",
        tofile=f"b/{shown}",
        n=CONTEXT_LINES,
    )
    return "".join(
        line if line.endswith("\n") else f"{line}\n\\ No newline at end of file\n"
        for line in lines
    )


def _diff_lines(text: str) -> list[str]:
    # str.splitlines would also split at form feeds and other characters.
    lines = [line + "\n" for line in text.split("\n")]
    lines[-1] = lines[-1][:-1]
    return lines if lines[-1] else lines[:-1]


def _changed_region(text: str, start: int, new: str) -> str:
    """Show the new text that begins at start, with the lines around it."""
    lines = split_lines(text)
    if not lines:
        return "[empty file]"
    first_changed = _line_number(text, start)
    last_changed = first_changed + new.removesuffix("\n").count("\n")
    first = max(1, min(first_changed, len(lines)) - CONTEXT_LINES)
    last = min(len(lines), last_changed + CONTEXT_LINES)
    shown = [
        numbered_line(number, lines[number - 1])
        for number in range(first, min(last, first + MAX_SHOWN_LINES - 1) + 1)
    ]
    hidden = last - first + 1 - len(shown)
    if hidden:
        shown.append(f"... {count(hidden, 'more line', 'more lines')} not shown.")
    return "\n".join(shown)


# --- Reading and writing ------------------------------------------------------


def _read_bytes(path: Path, shown: str) -> bytes:
    try:
        size = path.stat().st_size
        data = path.read_bytes() if size <= MAX_FILE_BYTES else b""
    except OSError as exc:
        raise ToolError(f"Could not read '{shown}': {reason(exc)}.") from exc
    if size > MAX_FILE_BYTES:
        raise ToolError(
            f"'{shown}' is too large to edit: the limit is "
            f"{megabytes(MAX_FILE_BYTES)}."
        )
    if is_binary(data):
        raise ToolError(f"'{shown}' is a binary file, so it cannot be edited.")
    # Replacing a file only needs access to its folder, so check this here.
    if not os.access(path, os.W_OK):
        raise ToolError(f"'{shown}' is read-only, so it cannot be edited.")
    return data


def _decode(data: bytes, shown: str) -> tuple[str, bytes]:
    """Return the text without its BOM, and the BOM or b""."""
    bom = codecs.BOM_UTF8 if data.startswith(codecs.BOM_UTF8) else b""
    try:
        return data[len(bom) :].decode("utf-8"), bom
    except UnicodeDecodeError as exc:
        raise ToolError(
            f"'{shown}' is not valid UTF-8, so it cannot be edited safely without "
            "damaging it."
        ) from exc


def _check_text(text: str, source: str) -> None:
    """Refuse text from the model that cannot be written to a text file.

    Only the model's text is checked: a NUL byte that a file already has, after
    the part that is_binary looks at, must not stop it from being edited.
    """
    if "\0" in text:
        raise ToolError(f"{source} contains a NUL byte. Only text can be written.")
    try:
        text.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise ToolError(
            f"{source} contains characters that cannot be encoded as UTF-8 (lone "
            "surrogates). Remove them and try again."
        ) from exc


def _encode(text: str, bom: bytes = b"") -> bytes:
    """Return the bytes of a file, or raise ToolError if it would be too large.

    Pass the model's part of text to _check_text first, so encoding cannot fail.
    """
    data = bom + text.encode("utf-8")
    if len(data) > MAX_FILE_BYTES:
        raise ToolError(
            f"The file would be too large: the limit is {megabytes(MAX_FILE_BYTES)}. "
            "Write less text, or split it into several files."
        )
    return data


def _changed(path: Path, data: bytes) -> bool:
    try:
        return path.read_bytes() != data
    except OSError:
        return True


def _write_atomically(path: Path, data: bytes, shown: str) -> None:
    """Write through a temporary file, so path never holds a partial file."""
    temp = None
    try:
        with tempfile.NamedTemporaryFile(
            delete=False, dir=path.parent, prefix=".devloop-"
        ) as file:
            temp = Path(file.name)
            file.write(data)
            file.flush()
            os.fsync(file.fileno())
        if path.exists():
            shutil.copymode(path, temp)
        else:
            # Temporary files are private. Use the normal mode of a new file.
            temp.chmod(0o666 & ~_umask())
        os.replace(temp, path)
    except BaseException as exc:  # Also clean up after Ctrl+C.
        if temp is not None:
            with suppress(OSError):
                temp.unlink(missing_ok=True)
        if isinstance(exc, OSError):
            raise ToolError(f"Could not write '{shown}': {reason(exc)}.") from exc
        raise


def _umask() -> int:
    # The umask can only be read by setting it.
    mask = os.umask(0o077)
    os.umask(mask)
    return mask
