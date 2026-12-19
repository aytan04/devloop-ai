"""Safe paths for the agent's file tools."""

import re
from pathlib import Path

from devloop.agent import ToolError

_ADVICE = "Use a path relative to the repo root, like 'src/app.py'."


class PathError(ToolError):
    """A path from the model was rejected. The message tells it what to do."""


class Workspace:
    """The repository the agent may work in.

    Every file tool must pass model-supplied paths through resolve and use the
    path it returns. The check describes the file system at the time of the
    call, so resolve again for each operation instead of keeping the result.
    """

    def __init__(self, root: Path):
        try:
            self.root = root.resolve(strict=True)
        except (OSError, RuntimeError) as exc:
            raise ValueError(f"workspace root is not usable: {root}") from exc
        if not self.root.is_dir():
            raise ValueError(f"workspace root is not a directory: {root}")

    def resolve(self, path: str) -> Path:
        """Return the real absolute path, or raise PathError if it is not allowed.

        The path does not have to exist. "." is the root itself.
        """
        if not path.strip():
            raise PathError(f"The path is empty. {_ADVICE}")
        if "\0" in path:
            raise PathError(f"The path contains a NUL byte. {_ADVICE}")

        # Lone surrogates cannot be encoded, so keep them out of the message.
        shown = path.encode("utf-8", "replace").decode("utf-8")
        if len(shown) > 200:
            shown = shown[:200] + "..."
        # Windows would accept lone surrogates in a path. Reject them here, so
        # every OS behaves the same.
        try:
            path.encode("utf-8")
        except UnicodeEncodeError as exc:
            raise PathError(f"Path '{shown}' is not valid. {_ADVICE}") from exc
        normalized = path.replace("\\", "/")
        if normalized.startswith(("/", "~")) or re.match(r"[A-Za-z]:", normalized):
            raise PathError(f"Path '{shown}' is not relative. {_ADVICE}")
        parts = normalized.split("/")
        if ".." in parts:
            # Covers paths that would stay inside too, to keep the rule simple.
            if _climbs_out(parts):
                raise PathError(f"Path '{shown}' leaves the repository. {_ADVICE}")
            raise PathError(f"Path '{shown}' contains '..'. {_ADVICE}")

        try:
            resolved = (self.root / normalized).resolve()
        except (OSError, RuntimeError, ValueError) as exc:
            raise PathError(f"Path '{shown}' is not valid. {_ADVICE}") from exc
        if not resolved.is_relative_to(self.root):
            raise PathError(
                f"Path '{shown}' leaves the repository through a symlink. {_ADVICE}"
            )
        inside = resolved.relative_to(self.root)
        # Check the path as written too, in case .git is itself a symlink.
        if any(part.casefold() == ".git" for part in (*parts, *inside.parts)):
            raise PathError(
                f"Path '{shown}' is inside .git, which is off limits. {_ADVICE}"
            )
        # devloop keeps its transcripts in .agent, at the top of the repo. As
        # for .git, the path as written counts too.
        written = [part for part in parts if part not in ("", ".")]
        tops = {path[0].casefold() for path in (written, inside.parts) if path}
        if ".agent" in tops:
            raise PathError(
                f"Path '{shown}' is inside .agent, devloop's own folder, which is "
                f"off limits. {_ADVICE}"
            )
        # A resolved path only still contains a symlink if the links form a loop.
        if any(p.is_symlink() for p in (resolved, *resolved.parents)):
            raise PathError(f"Path '{shown}' is a symlink loop. Use another path.")
        return resolved

    def relative(self, path: Path) -> str:
        """Return a path from resolve as a repo-relative POSIX string.

        Raises ValueError if the path is not inside the root.
        """
        return path.relative_to(self.root).as_posix()


def _climbs_out(parts: list[str]) -> bool:
    depth = 0
    for part in parts:
        if part == "..":
            depth -= 1
        elif part not in ("", "."):
            depth += 1
        if depth < 0:
            return True
    return False
