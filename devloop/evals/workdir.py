"""Working copies of a fixture: each is a new git repository, committed at the start."""

import shutil
from pathlib import Path

from devloop.gitstate import git_status
from devloop.process import ProcessError, run_command

# Points at the first commit of a copy, so that commits made in it later are
# still counted as changes.
START_REF = "refs/devloop-eval/start"

_GIT_TIMEOUT_SECONDS = 60
# Folders that runs leave behind in a fixture, which a copy leaves out.
_NOT_COPIED = ("__pycache__", ".pytest_cache", ".agent")
# What running Python or pytest writes, which git ignores in a copy so that it
# never counts as a change. .git/info/exclude changes no file of the copy.
_IGNORED = "__pycache__/\n*.py[cod]\n.pytest_cache/\n"


class SetupError(Exception):
    """The evals cannot run here, for example because git is missing.

    The message says why. Unlike a mistake of the agent, it fails every run.
    """


def make_copy(fixture_dir: Path, dest: Path) -> Path:
    """Copy the fixture to dest, a new folder, and commit everything in it.

    The copy is a git repository of its own, so that its changes can be
    listed. Raises SetupError if git is missing or fails.
    """
    try:
        shutil.copytree(fixture_dir, dest, ignore=shutil.ignore_patterns(*_NOT_COPIED))
    except OSError as exc:  # shutil.Error is an OSError too.
        raise SetupError(f"Could not copy {fixture_dir} to {dest}: {exc}") from exc
    git(dest, "init", "-q")
    for name, value in (
        ("user.name", "devloop eval"),
        ("user.email", "eval@devloop.invalid"),
        ("commit.gpgsign", "false"),
    ):
        git(dest, "config", name, value)
    try:
        info = dest / ".git" / "info"
        info.mkdir(exist_ok=True)
        with (info / "exclude").open("a", encoding="utf-8", newline="\n") as file:
            file.write(_IGNORED)
    except OSError as exc:
        raise SetupError(f"Could not write {info / 'exclude'}: {exc}") from exc
    git(dest, "add", "-A")
    git(dest, "commit", "-qm", "start")
    git(dest, "update-ref", START_REF, "HEAD")
    return dest


def apply_patch(repo: Path, patch: Path) -> None:
    """Apply a patch, a diff against the fixture, to a copy of it.

    Whitespace is ignored in the lines around each change, so that a patch with
    LF line endings applies to files that git checked out with CRLF. Raises
    SetupError if the patch does not apply.
    """
    git(
        repo,
        "apply",
        "--ignore-whitespace",
        "--whitespace=nowarn",
        str(patch.resolve()),
    )


def changed_files(repo: Path) -> list[str] | None:
    """Return the files changed, added or deleted in a copy, sorted.

    Changes committed since make_copy count too, and files in .agent, devloop's
    own folder, do not. None if git cannot tell.
    """
    status = git_status(repo)
    if status is None:
        return None
    paths = {*status.changed, *status.untracked}
    start = _start_commit(repo)
    if start is not None and start != status.head:
        diff = ["diff", "--name-only", "--no-renames", "-z", start, "HEAD"]
        try:
            paths.update(filter(None, git(repo, *diff, raw=True).split("\0")))
        except SetupError:
            return None
    return sorted(path for path in paths if path.split("/", 1)[0] != ".agent")


def _start_commit(repo: Path) -> str | None:
    """The commit that make_copy made, or None if it did not make repo."""
    try:
        start = git(repo, "rev-parse", "--verify", "--quiet", START_REF, raw=True)
    except SetupError:
        return None
    return start.strip() or None


def git(repo: Path, *args: str, raw: bool = False) -> str:
    """Run git in repo and return its output. Raises SetupError if it fails."""
    try:
        result = run_command(
            ["git", *args],
            cwd=repo,
            timeout=_GIT_TIMEOUT_SECONDS,
            shell=False,
            raw=raw,
        )
    except ProcessError as exc:
        raise SetupError(f"Could not run git, which the evals need: {exc}") from exc
    if result.timed_out:
        raise SetupError(
            f"git {args[0]} took more than {_GIT_TIMEOUT_SECONDS} seconds in {repo}."
        )
    if result.exit_code != 0:
        output = result.output.strip()
        detail = f":\n{output}" if output else f" with code {result.exit_code}."
        raise SetupError(f"git {' '.join(args)} failed in {repo}{detail}")
    return result.output
