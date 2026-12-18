"""The devloop command."""

import os
import re
import shlex
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.panel import Panel
from rich.text import Text

from devloop import __version__
from devloop.agent import PrepareMessages, run_agent
from devloop.approval import Approver
from devloop.config import ConfigError, load_config
from devloop.context import ContextTrimmer, keep_all
from devloop.contracts import (
    Event,
    LLMClient,
    Message,
    RunFinished,
    RunResult,
    RunStatus,
)
from devloop.edit_tools import make_edit_tools
from devloop.fileutil import clip, count
from devloop.gemini import GeminiClient
from devloop.gitstate import GitStatus, git_status
from devloop.plan import (
    PlanState,
    RecordingRunner,
    guard_tools,
    make_plan_tool,
    track_tools,
)
from devloop.prompts import PromptContext, build_system_prompt
from devloop.read_tools import make_read_tools
from devloop.render import EventRenderer, clean_text
from devloop.repomap import RepoMap, build_repo_map
from devloop.runner import SubprocessRunner
from devloop.shell_tools import make_shell_tools
from devloop.stop import StopPolicy, run_succeeded
from devloop.workspace import Workspace

# A run that finished exits with 1 instead of 0 if its last test run failed.
_EXIT_CODES = {
    "completed": 0,
    "tests_passed": 0,
    "step_limit": 1,
    "token_budget": 1,
    "stuck": 1,
    "max_tokens": 1,
    "refusal": 1,
    "llm_error": 2,
}
_SETUP_ERROR = 2
_INTERRUPTED = 130

_MAX_LISTED_FILES = 10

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


def stdin_is_interactive() -> bool:
    """Return whether someone can answer questions. Tests replace this."""
    try:
        return sys.stdin.isatty()
    except (AttributeError, ValueError):  # There is no stdin, or it is closed.
        return False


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
    max_tokens_total: Annotated[
        int,
        typer.Option(
            "--max-tokens-total",
            min=10_000,
            help="Most tokens for the whole run, input and output together.",
        ),
    ] = 300_000,
    yes: Annotated[
        bool,
        typer.Option("--yes", "-y", help="Approve changes and commands without asking."),
    ] = False,
    allow_dirty: Annotated[
        bool,
        typer.Option(
            "--allow-dirty",
            help="Start even if the repository has uncommitted changes.",
        ),
    ] = False,
    test_cmd: Annotated[
        str | None,
        typer.Option(
            "--test-cmd",
            help="Command that runs the tests. Default: pytest, or test_command "
            "from [tool.devloop] in pyproject.toml or .devloop.toml.",
        ),
    ] = None,
    no_plan: Annotated[
        bool,
        typer.Option(
            "--no-plan", help="Let the agent change files without making a plan."
        ),
    ] = False,
    no_wrap_up: Annotated[
        bool,
        typer.Option(
            "--no-wrap-up",
            help="Do not ask the model for a summary when the run is stopped early.",
        ),
    ] = False,
    repeat_limit: Annotated[
        int,
        typer.Option(
            "--repeat-limit",
            min=2,
            hidden=True,
            help="Stop when the same tests fail the same way this many times in a "
            "row after edits.",
        ),
    ] = 3,
    repo_map_tokens: Annotated[
        int,
        typer.Option(
            "--repo-map-tokens",
            min=0,
            help="Most tokens for the map of the repository's files and symbols "
            "in the system prompt. 0 turns the map off.",
        ),
    ] = 2000,
    no_repo_map: Annotated[
        bool,
        typer.Option(
            "--no-repo-map", help="Leave the map of the repository out of the prompt."
        ),
    ] = False,
    context_high: Annotated[
        int,
        typer.Option(
            "--context-high",
            min=5_000,
            help="Shorten old tool outputs when the history sent to the model "
            "grows past about this many tokens.",
        ),
    ] = 60_000,
    context_low: Annotated[
        int,
        typer.Option(
            "--context-low",
            min=1,
            help="When shortening, go on until the history is at most about this "
            "many tokens. Must be less than --context-high.",
        ),
    ] = 35_000,
    no_trim: Annotated[
        bool,
        typer.Option(
            "--no-trim", help="Always send the model the whole history, untrimmed."
        ),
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
    if context_low >= context_high:
        raise typer.BadParameter(
            f"{context_low} must be less than --context-high ({context_high}). "
            "Set --context-low too when you lower --context-high.",
            param_hint="'--context-low'",
        )
    errors = Console(stderr=True)
    try:
        workspace = Workspace(repo)
        config = load_config(workspace.root, test_cmd)
        if not yes and not stdin_is_interactive():
            message = (
                "No terminal to ask for approval. Run in a terminal or pass --yes."
            )
            errors.print(Text(message, "red"))
            raise typer.Exit(_SETUP_ERROR)
        before = git_status(workspace.root)
        _check_git_status(errors, before, allow_dirty)
        budget = 0 if no_repo_map else repo_map_tokens
        repo_map = _make_repo_map(errors, workspace, task, budget)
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
        repo_map=_describe_repo_map(repo_map, verbose),
    )
    approver = None if yes else Approver(console, before_prompt=renderer.close)
    state = PlanState()
    policy = StopPolicy(repeat_limit=repeat_limit)
    runner = RecordingRunner(SubprocessRunner(config.test_command), state, policy)
    tools = [
        *make_read_tools(workspace),
        *make_edit_tools(workspace, approver),
        *make_shell_tools(workspace, runner, config, approver),
    ]
    if no_plan:
        tools = track_tools(tools, state, policy)
    else:
        tools = guard_tools([*tools, make_plan_tool(state)], state, policy)

    trimmer = (
        None
        if no_trim
        else ContextTrimmer(high_tokens=context_high, low_tokens=context_low)
    )

    def on_event(event: Event) -> None:
        if isinstance(event, RunFinished):
            # The panel at the end shows the tests, which the event leaves out.
            renderer.set_test_result(policy.last_result)
            if trimmer is not None:
                renderer.set_context_stats(trimmer.trimmed_count, trimmer.saved_tokens)
        renderer(event)

    context = PromptContext.detect(
        workspace.root,
        test_command=config.test_command or "pytest (default)",
        asks_approval=not yes,
        max_steps=max_steps,
        plan=not no_plan,
        repo_map=repo_map.text if repo_map else "",
        trims_context=not no_trim,
    )
    try:
        result = run_agent(
            client,
            task,
            tools=tools,
            system=build_system_prompt(context),
            max_steps=max_steps,
            on_event=on_event,
            should_stop=policy.should_stop,
            wrap_up=not no_wrap_up,
            max_tokens_total=max_tokens_total,
            prepare_messages=keep_all
            if trimmer is None
            else _reporting(trimmer, renderer),
        )
        _print_outcome(console, workspace.root, before, approver, state)
    except KeyboardInterrupt:
        renderer.close()
        errors.print("Interrupted")
        raise typer.Exit(_INTERRUPTED) from None
    except Exception:
        # A crash can leave changes behind too.
        renderer.close()
        _print_outcome(console, workspace.root, before, approver, state)
        raise
    finally:
        renderer.close()
    raise typer.Exit(_exit_code(result.status, policy.last_result))


def _reporting(
    trimmer: ContextTrimmer, renderer: EventRenderer
) -> PrepareMessages:
    """Return the trimmer, wrapped to tell the renderer about each batch it trims."""

    def prepare_messages(
        messages: tuple[Message, ...], system: str
    ) -> tuple[Message, ...]:
        count, saved, events = (
            trimmer.trimmed_count,
            trimmer.saved_tokens,
            trimmer.trim_events,
        )
        view = trimmer(messages, system)
        if trimmer.trim_events > events:
            renderer.context_trimmed(
                trimmer.trimmed_count - count, trimmer.saved_tokens - saved
            )
        return view

    return prepare_messages


def _exit_code(status: RunStatus, tests: RunResult | None) -> int:
    code = _EXIT_CODES[status]
    if code == 0 and not run_succeeded(status, tests):
        return 1
    return code


def _make_repo_map(
    errors: Console, workspace: Workspace, task: str, budget: int
) -> RepoMap | None:
    """Return the map for the system prompt, or None if it is off or failed."""
    if budget == 0:
        return None
    try:
        return build_repo_map(workspace, task=task, budget_tokens=budget)
    # The map only helps the agent, so no error in it may stop a run.
    except Exception as exc:  # noqa: BLE001
        detail = " ".join(str(exc).split())
        reason = f"{type(exc).__name__}: {detail}" if detail else type(exc).__name__
        message = f"Repo map skipped: {clip(reason, 200)}"
        errors.print(Text(clean_text(message), "yellow"), soft_wrap=True)
        return None


def _describe_repo_map(repo_map: RepoMap | None, verbose: bool) -> str:
    """The header's Repo map row: how big the map is, or "off"."""
    if repo_map is None:
        return "off"
    files = count(repo_map.files_total, "file", "files")
    size = f"{files} · ~{repo_map.est_tokens:,} tokens"
    return f"{size} · level {repo_map.level}" if verbose else size


def _check_git_status(
    errors: Console, status: GitStatus | None, allow_dirty: bool
) -> None:
    """Warn if changes cannot be undone, and stop if the user's could get lost."""
    if status is None:
        message = "Not a git repository: changes cannot be undone with git."
        errors.print(Text(message, "yellow"))
    elif status.dirty and not allow_dirty:
        dirty = [*status.changed, *status.untracked]
        lines = ["The repository has uncommitted changes:", *_file_list(dirty)]
        errors.print(Text("\n".join(lines), "red"), soft_wrap=True)
        errors.print(
            Text(
                "Commit or stash them first (git stash -u), or pass --allow-dirty.",
                "red",
            )
        )
        raise typer.Exit(_SETUP_ERROR)


def _print_outcome(
    console: Console,
    root: Path,
    before: GitStatus | None,
    approver: Approver | None,
    state: PlanState,
) -> None:
    """Print what was approved and re-planned, and the changed files if in git."""
    parts = []
    if approver is not None:
        counts = (approver.approved, approver.rejected, approver.auto_approved)
        if any(counts):
            parts.append("Approved {} · rejected {} · auto {}".format(*counts))
    if state.replans:
        parts.append(f"re-planned {state.replans}×")
    if parts:
        console.print(" · ".join(parts))
    if before is None:
        return
    after = git_status(root)
    if after is None:
        message = "Could not read the git status, so the changes are not listed."
        console.print(Text(message, "yellow"))
        return
    _print_changes(console, root, before, after)


def _print_changes(
    console: Console, root: Path, before: GitStatus, after: GitStatus
) -> None:
    old = {*before.changed, *before.untracked}
    changed = [path for path in after.changed if path not in old]
    new = [path for path in after.untracked if path not in old]
    committed = after.head != before.head
    if committed:
        # Committed changes are no longer in the status.
        commits = f"log -p {before.head[:12]}..HEAD" if before.head else "log -p"
        message = (
            "Commits were made during this run, and their files are not listed here. "
            f"Review: {_git_command(root, commits)}"
        )
        console.print(Text(message, "yellow"), soft_wrap=True)
    if before.dirty:
        message = (
            "There were uncommitted changes before this run. Files that already had "
            "changes are not listed here, even if this run changed them too."
        )
        console.print(Text(message, "yellow"))
    if not changed and not new:
        other = "other " if before.dirty or committed else ""
        console.print(f"No {other}files were changed.")
        console.print(Text("Files that git ignores are not checked.", "dim"))
        return

    names = [f"changed  {path}" for path in changed]
    names += [f"new      {path}" for path in new]
    console.print(
        Panel(Text("\n".join(_file_list(names))), title="Changes", border_style="blue")
    )
    undo = []
    if changed:
        # Without --staged, git restore leaves changes that were added.
        staged = not set(after.staged).isdisjoint(changed)
        restore = "restore --staged --worktree" if staged else "restore"
        undo.append(_git_command(root, restore, changed))
    if new:
        undo.append(_git_command(root, "clean -f", new))
    # Outside the panel and never wrapped, so that they can be copied.
    review = _git_command(root, "diff HEAD" if after.staged else "diff")
    console.print(Text(f"Review: {review}"), soft_wrap=True)
    console.print(Text(f"Undo: {' && '.join(undo)}"), soft_wrap=True)


def _file_list(paths: Sequence[str]) -> list[str]:
    shown = [f"  {clean_text(path)}" for path in paths[:_MAX_LISTED_FILES]]
    hidden = len(paths) - len(shown)
    return [*shown, f"  … and {hidden} more"] if hidden else shown


def _git_command(root: Path, command: str, paths: Sequence[str] = ()) -> str:
    """Return a git command line that is safe to copy into a shell."""
    git = ["git"]
    if Path.cwd() != root:
        # The paths are relative to root. In another folder, the same names
        # could be the user's own files.
        git.append(f"-C {_quote(str(root))}")
    if any(re.search(r"[*?\[\\]|^:", path) for path in paths):
        # git would read a name like "[id].js" as a pattern for other files.
        git.append("--literal-pathspecs")
    git.append(command)
    if any(path.startswith("-") for path in paths):
        git.append("--")
    git += [_quote(path) for path in paths[:_MAX_LISTED_FILES]]
    if len(paths) > _MAX_LISTED_FILES:
        git.append("…")
    return clean_text(" ".join(git))


def _quote(argument: str) -> str:
    if sys.platform == "win32":
        return subprocess.list2cmdline([argument])
    return shlex.quote(argument)


def main() -> None:
    # Output piped on Windows may use an encoding without characters like ✓.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    app()
