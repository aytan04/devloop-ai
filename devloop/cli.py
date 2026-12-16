"""The devloop command."""

import os
import sys
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.text import Text

from devloop import __version__
from devloop.agent import run_agent
from devloop.contracts import LLMClient
from devloop.gemini import GeminiClient
from devloop.prompts import DEFAULT_SYSTEM_PROMPT
from devloop.read_tools import make_read_tools
from devloop.render import EventRenderer
from devloop.workspace import Workspace

_EXIT_CODES = {
    "completed": 0,
    "step_limit": 1,
    "max_tokens": 1,
    "refusal": 1,
    "llm_error": 2,
}
_SETUP_ERROR = 2
_INTERRUPTED = 130

_MISSING_KEY = """\
GEMINI_API_KEY is not set.
  macOS/Linux:         export GEMINI_API_KEY=...
  Windows PowerShell:  $env:GEMINI_API_KEY="..."
"""

# Local variables stay out of tracebacks, because they can hold the API key.
app = typer.Typer(add_completion=False, pretty_exceptions_show_locals=False)


def make_client(model: str) -> LLMClient:
    """Create the model client. Tests replace this with a fake."""
    return GeminiClient(model=model)


def _print_version(value: bool) -> None:
    if value:
        typer.echo(__version__)
        raise typer.Exit()


@app.command()
def run(
    task: Annotated[str, typer.Argument(help="What the agent should do.")],
    repo: Annotated[
        Path,
        typer.Option(
            "--repo", "-C", exists=True, file_okay=False, help="Repository to work in."
        ),
    ] = Path("."),
    model: Annotated[
        str, typer.Option("--model", envvar="DEVLOOP_MODEL", help="Gemini model.")
    ] = "gemini-3.8-flash",
    max_steps: Annotated[
        int, typer.Option("--max-steps", min=1, max=100, help="Most model calls.")
    ] = 20,
    yes: Annotated[
        bool, typer.Option("--yes", "-y", help="Approve changes without asking.")
    ] = False,
    verbose: Annotated[
        bool,
        typer.Option("--verbose", "-v", help="Show full tool output and token usage."),
    ] = False,
    version: Annotated[
        bool,
        typer.Option(
            "--version",
            callback=_print_version,
            is_eager=True,
            help="Show the version and exit.",
        ),
    ] = False,
) -> None:
    """Run the devloop agent on a repository."""
    errors = Console(stderr=True)
    try:
        workspace = Workspace(repo)
        client = make_client(model)
    except ValueError as exc:
        has_key = bool(os.environ.get("GEMINI_API_KEY"))
        message = f"Could not start: {exc}" if has_key else _MISSING_KEY.rstrip()
        errors.print(Text(message, "red"))
        raise typer.Exit(_SETUP_ERROR) from None

    renderer = EventRenderer(
        Console(),
        verbose=verbose,
        repo=workspace.root,
        model=model,
        max_steps=max_steps,
        auto_approve=yes,
    )
    try:
        result = run_agent(
            client,
            task,
            tools=make_read_tools(workspace),
            system=DEFAULT_SYSTEM_PROMPT,
            max_steps=max_steps,
            on_event=renderer,
        )
    except KeyboardInterrupt:
        renderer.close()
        errors.print("Interrupted")
        raise typer.Exit(_INTERRUPTED) from None
    finally:
        renderer.close()
    raise typer.Exit(_EXIT_CODES[result.status])


def main() -> None:
    # Output piped on Windows may use an encoding without characters like ✓.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    app()
