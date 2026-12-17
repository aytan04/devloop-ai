"""Find out which files in the workspace have uncommitted changes."""

from dataclasses import dataclass
from pathlib import Path

from devloop.process import ProcessError, run_command

_TIMEOUT_SECONDS = 10
# Enough for hundreds of thousands of files. The rest would be cut.
_MAX_OUTPUT_BYTES = 64 * 1024 * 1024


@dataclass(frozen=True)
class GitStatus:
    """The uncommitted changes under a folder. Paths are relative to it.

    changed holds modified, added, deleted and renamed files; a rename gives
    both its old and its new path. staged holds those of them that differ from
    the last commit in the index. head is that commit, or None if there is none.
    """

    changed: tuple[str, ...] = ()
    untracked: tuple[str, ...] = ()
    staged: tuple[str, ...] = ()
    head: str | None = None

    @property
    def dirty(self) -> bool:
        return bool(self.changed or self.untracked)


def git_status(root: Path) -> GitStatus | None:
    """Return the changes under root, or None if git cannot tell.

    That is when git is not installed, root is not in a git work tree, or git
    takes too long.
    """
    # git gives paths relative to the top of the repository, which can be
    # above root. The prefix is the path from there to root, like "a/b/".
    prefix = _git(root, "rev-parse", "--show-prefix")
    if prefix is None:
        return None
    status = _git(
        root,
        *("status", "--porcelain=v1", "-z", "--untracked-files=all", "--", "."),
    )
    if status is None:
        return None
    head = _git(root, "rev-parse", "--verify", "--quiet", "HEAD")
    changed, untracked, staged = _parse(status, prefix.removesuffix("\n"))
    return GitStatus(changed, untracked, staged, head.strip() if head else None)


def _git(root: Path, *args: str) -> str | None:
    try:
        result = run_command(
            ["git", *args],
            cwd=root,
            timeout=_TIMEOUT_SECONDS,
            shell=False,
            max_output_bytes=_MAX_OUTPUT_BYTES,
            # Only look: do not lock the index while the user runs git as well.
            env={"GIT_OPTIONAL_LOCKS": "0"},
            raw=True,
        )
    except ProcessError:
        return None
    return result.output if result.exit_code == 0 else None


def _parse(output: str, prefix: str) -> tuple[tuple[str, ...], ...]:
    """Return the changed, untracked and staged paths below prefix."""
    changed: list[str] = []
    untracked: list[str] = []
    staged: list[str] = []
    records = iter(output.split("\0"))
    for record in records:
        # Two status letters, a space and the path.
        code, path = record[:2], record[3:]
        if not path:
            continue
        paths = [path]
        if "R" in code or "C" in code:
            original = next(records, "")  # The old path is a record of its own.
            if "R" in code:  # A copy leaves the original as it was.
                paths.append(original)
        inside = [p.removeprefix(prefix) for p in paths if p.startswith(prefix)]
        if code == "??":
            untracked += inside
            continue
        changed += inside
        if code[0] != " ":
            staged += inside
    return tuple(changed), tuple(untracked), tuple(staged)
