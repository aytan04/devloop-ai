"""The devloop command."""

import os
import sys
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.prompt import Confirm
from rich.syntax import Syntax
from rich.text import Text

from devloop import __version__
from devloop.agent import run_agent
from devloop.config import ConfigError, load_config
from devloop.contracts import LLMClient
from devloop.edit_tools import Approve, make_edit_tools
from devloop.gemini import GeminiClient
from devloop.prompts import DEFAULT_SYSTEM_PROMPT
from devloop.read_tools import make_read_tools
from devloop.render import EventRenderer, clean_text
from devloop.runner import SubprocessRunner
from devloop.shell_tools import make_shell_tools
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


def _make_approver(console: Console, renderer: EventRenderer) -> Approve:
    """Return a function that shows a change or command and asks whether to go on.

    A detail that starts with "$ " is a command; anything else is a diff.
    """

    def approve(summary: str, detail: str) -> bool:
        renderer.close()  # A running spinner would draw over the question.
        is_command = detail.startswith("$ ")
        console.print(Text(clean_text(summary), "bold"))
        # Wrap long lines, so that no part of the change is hidden.
        console.print(
            Syntax(
                clean_text(detail) or "(empty file)",
                "bash" if is_command else "diff",
                theme="ansi_dark",
                background_color="default",
                word_wrap=True,
            )
        )
        question = "Run this command?" if is_command else "Apply this change?"
        try:
            return Confirm.ask(question, console=console, default=False)
        except EOFError:
            result = "not run" if is_command else "not applied"
            console.print(f"\nNo answer, so {result}. Use --yes to skip the question.")
            return False

    return approve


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
        bool,
        typer.Option("--yes", "-y", help="Approve changes and commands without asking."),
    ] = False,
    test_cmd: Annotated[
        str | None,
        typer.Option(
            "--test-cmd",
            help="Command that runs the tests. Default: pytest, or test_command "
            "from [tool.devloop] in pyproject.toml or .devloop.toml.",
        ),
    ] = None,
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
        config = load_config(workspace.root, test_cmd)
        client = make_client(model)
    except ConfigError as exc:
        # Soft wrap, so a long file path is not broken in two.
        errors.print(Text(f"Invalid configuration: {exc}", "red"), soft_wrap=True)
        raise typer.Exit(_SETUP_ERROR) from None
    except ValueError as exc:
        has_key = bool(os.environ.get("GEMINI_API_KEY"))
        message = f"Could not start: {exc}" if has_key else _MISSING_KEY.rstrip()
        errors.print(Text(message, "red"))
        raise typer.Exit(_SETUP_ERROR) from None

    console = Console()
    renderer = EventRenderer(
        console,
        verbose=verbose,
        repo=workspace.root,
        model=model,
        max_steps=max_steps,
        auto_approve=yes,
        tests=config.test_command or "pytest (default)",
    )
    approve = None if yes else _make_approver(console, renderer)
    runner = SubprocessRunner(config.test_command)
    tools = [
        *make_read_tools(workspace),
        *make_edit_tools(workspace, approve),
        *make_shell_tools(workspace, runner, config, approve),
    ]
    try:
        result = run_agent(
            client,
            task,
            tools=tools,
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
