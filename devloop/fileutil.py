"""Helpers shared by the tools that read and change files."""

from pathlib import Path

from pydantic import BaseModel, ConfigDict

from devloop.agent import ToolError
from devloop.workspace import Workspace

MAX_FILE_BYTES = 2 * 1024 * 1024
MAX_LINE_LENGTH = 2_000

# A NUL byte this early means the file is binary.
_BINARY_CHECK_BYTES = 8 * 1024


class ToolInput(BaseModel):
    # Unknown arguments are rejected, so the model learns they did nothing.
    # Input models have no docstrings because pydantic would put them in the
    # schema that the model sees.
    model_config = ConfigDict(extra="forbid")


def resolve_path(workspace: Workspace, path: str) -> Path:
    """Pass a path through workspace.resolve.

    Checking the path can touch a folder the agent may not access. That is
    reported to the model instead of aborting the run.
    """
    try:
        return workspace.resolve(path)
    except OSError as exc:
        raise ToolError(
            f"Could not access '{clip(printable(path), 200)}': {reason(exc)}. "
            "Use another path."
        ) from exc


def is_binary(data: bytes) -> bool:
    return b"\0" in data[:_BINARY_CHECK_BYTES]


def split_lines(text: str) -> list[str]:
    """Split text into lines the way Python reads source code.

    Lines end at a newline, CRLF or a lone CR, so line numbers match tracebacks.
    """
    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    if lines[-1] == "":
        lines.pop()
    return lines


def numbered_line(number: int, text: str) -> str:
    """Format a line of a file the way every tool shows it to the model."""
    return f"{number:>5}| {clip(text, MAX_LINE_LENGTH)}"


def display(workspace: Workspace, path: Path) -> str:
    """Return a path inside the workspace in the repo-relative form the model uses."""
    return printable(workspace.relative(path))


def printable(text: str) -> str:
    # Undecodable file names hold lone surrogates, which cannot be encoded.
    return text.encode("utf-8", "replace").decode("utf-8")


def clip(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[:limit] + "…"


def count(number: int, singular: str, plural: str) -> str:
    return f"{number} {singular if number == 1 else plural}"


def megabytes(size: int) -> str:
    return f"{size / 2**20:g} MB"


def reason(exc: OSError) -> str:
    # strerror leaves out the absolute path that str(exc) would include.
    return exc.strerror or type(exc).__name__
