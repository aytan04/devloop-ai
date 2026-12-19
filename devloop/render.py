"""Live terminal output for an agent run."""

import re
from pathlib import Path

from pydantic import JsonValue
from rich.console import Console, Group, RenderableType
from rich.markdown import Markdown
from rich.panel import Panel
from rich.rule import Rule
from rich.status import Status
from rich.table import Table
from rich.text import Text

from devloop.contracts import (
    Event,
    ModelReplied,
    RunFinished,
    RunResult,
    RunStarted,
    StepStarted,
    ToolCall,
    ToolFinished,
    ToolResult,
    ToolStarted,
    Usage,
)
from devloop.plan import PLAN_TOOL, UpdatePlanInput
from devloop.stop import run_succeeded

PREVIEW_LINES = 6
MAX_ARG_LENGTH = 60

# Tools whose result starts with a summary line, which is shown in bold.
_SUMMARY_TOOLS = frozenset({"run_tests", "run_shell"})

# Everything except tab and newline. Escape codes in a file could otherwise
# clear the screen or change the terminal's settings.
_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]")

_PLAN_MARKS = {
    "done": ("✓", "green"),
    "in_progress": ("▸", "bold"),
    "pending": ("○", "dim"),
}

# What the final panel says when a run ended without a reason of its own.
_OUTCOMES = {
    "completed": "Completed.",
    "step_limit": "Stopped at the step limit.",
    "max_tokens": "Stopped because the reply was too long.",
    "refusal": "The model declined to answer.",
    "llm_error": "The model call failed.",
    "token_budget": "Stopped at the token budget.",
    "stuck": "Stopped because the same tests kept failing.",
    "tests_passed": "All tests pass.",
}

_HINTS = {
    "step_limit": "Hint: raise --max-steps or narrow the task",
    "token_budget": "Hint: raise --max-tokens-total or narrow the task",
}


class EventRenderer:
    """Prints agent events as they happen. Pass it to run_agent as on_event.

    Call close when the run is over, however it ended, to stop the spinner.
    Text from the task, the model and tools is printed through Text, never as
    Rich markup, so that text like [red] is shown as it is.
    """

    def __init__(
        self,
        console: Console,
        *,
        verbose: bool = False,
        repo: Path | str | None = None,
        model: str | None = None,
        max_steps: int | None = None,
        auto_approve: bool = False,
        tests: str | None = None,
        repo_map: str | None = None,
        transcript: str | None = None,
    ):
        self._console = console
        self._verbose = verbose
        self._repo = repo
        self._model = model
        self._max_steps = max_steps
        self._auto_approve = auto_approve
        self._tests = tests
        self._repo_map = repo_map
        self._transcript = transcript
        self._test_result: RunResult | None = None
        self._trimmed_outputs = 0
        self._saved_tokens = 0
        self._spinner: Status | None = None
        # Results only carry the call id, so remember the calls.
        self._calls: dict[str, ToolCall] = {}
        # The last step started. A reply after it answers the wrap-up call.
        self._step: int | None = None
        self._shown_reply: str | None = None

    def set_test_result(self, result: RunResult | None) -> None:
        """Set the last test result, for the panel at the end. None if none ran."""
        self._test_result = result

    def set_context_stats(self, trimmed_outputs: int, saved_tokens: int) -> None:
        """Set how many old outputs the run trimmed, for the panel at the end."""
        self._trimmed_outputs = trimmed_outputs
        self._saved_tokens = saved_tokens

    def context_trimmed(self, outputs: int, saved_tokens: int) -> None:
        """Report a batch of trimmed outputs. Shown only in verbose mode."""
        if self._verbose:
            noun = "output" if outputs == 1 else "outputs"
            message = (
                f"Context trimmed: {outputs} old {noun}, ~{saved_tokens:,} tokens saved"
            )
            self._console.print(Text(message, "dim"))

    def __call__(self, event: Event) -> None:
        match event:
            case RunStarted():
                self._step = 0
                self._header(event.task)
            case StepStarted():
                self._step = event.step
                self._console.print(Rule(f"Step {event.step}"))
                self._spinner = self._console.status("Thinking…")
                self._spinner.start()
            case ModelReplied():
                self.close()
                # The summary from the wrap-up call is shown with the panel.
                if self._step is None or event.step <= self._step:
                    self._reply(event)
            case ToolStarted():
                self._calls[event.call.id] = event.call
                # The plan is shown in full once it has been stored.
                is_plan = event.call.name == PLAN_TOOL
                shown = PLAN_TOOL if is_plan else _format_call(event.call)
                self._console.print(Text(f"→ {shown}", "cyan"))
            case ToolFinished():
                call = self._calls.pop(event.result.call_id, None)
                if call and call.name == PLAN_TOOL and not event.result.is_error:
                    self._plan(call)
                else:
                    self._tool_result(event.result, call.name if call else None)
            case RunFinished():
                self.close()
                self._summary(event)

    def close(self) -> None:
        """Stop the spinner if it is running. Safe to call more than once."""
        if self._spinner is not None:
            self._spinner.stop()
            self._spinner = None

    def _header(self, task: str) -> None:
        rows = [("Task", task)]
        if self._repo is not None:
            rows.append(("Repo", str(self._repo)))
        if self._model is not None:
            rows.append(("Model", self._model))
        mode = "auto-approve" if self._auto_approve else "asks before changes"
        rows.append(("Mode", mode))
        if self._tests is not None:
            rows.append(("Tests", self._tests))
        if self._max_steps is not None:
            rows.append(("Max steps", str(self._max_steps)))
        if self._repo_map is not None:
            rows.append(("Repo map", self._repo_map))
        if self._transcript is not None:
            rows.append(("Transcript", self._transcript))
        self._console.print(Panel(_table(rows), title="devloop", border_style="blue"))

    def _reply(self, event: ModelReplied) -> None:
        self._shown_reply = event.response.message.content
        text = clean_text(event.response.message.content)
        if text.strip():
            # Show link targets as text, so a link cannot hide where it goes.
            self._console.print(Markdown(text, hyperlinks=False))
        if self._verbose:
            self._console.print(
                Text(f"Tokens: {_format_usage(event.response.usage)}", "dim")
            )

    def _plan(self, call: ToolCall) -> None:
        plan = UpdatePlanInput.model_validate(call.input)
        grid = Table.grid(padding=(0, 1))
        grid.add_column()
        grid.add_column(overflow="fold")
        for step in plan.steps:
            mark, style = _PLAN_MARKS[step.status]
            grid.add_row(Text(mark, style), Text(clean_text(step.text), style))
        body = Group(grid, Text(clean_text(plan.note), "italic")) if plan.note else grid
        self._console.print(
            Panel(body, title="Plan", border_style="blue", expand=False)
        )

    def _tool_result(self, result: ToolResult, name: str | None = None) -> None:
        lines = clean_text(result.content).rstrip("\n").split("\n")
        if lines == [""]:
            lines = ["(no output)"]
        output = Text()
        if name in _SUMMARY_TOOLS and not result.is_error:
            # The summary, like the exit code, is never hidden in the preview.
            output.append(lines.pop(0), "bold")
            while lines and not lines[0].strip():
                lines.pop(0)
            if lines:
                output.append("\n")
        hidden = 0 if self._verbose else max(0, len(lines) - PREVIEW_LINES)
        # Long lines are cut in a preview, but errors are always readable.
        cut = not self._verbose and not result.is_error
        output.append("\n".join(lines[: len(lines) - hidden]), "dim")
        if hidden:
            noun = "line" if hidden == 1 else "lines"
            output.append(f"\n… ({hidden} more {noun})", "dim")
        if cut:
            output.no_wrap = True
            output.overflow = "ellipsis"
        mark = Text("✗", "red") if result.is_error else Text("✓", "green")
        grid = Table.grid(padding=(0, 1))
        grid.add_column()
        grid.add_column(overflow="ellipsis" if cut else "fold", no_wrap=cut)
        grid.add_row(mark, output)
        self._console.print(grid)

    def _summary(self, event: RunFinished) -> None:
        # A completed run's summary is its last reply, which is already shown.
        summary = clean_text(event.summary)
        if summary.strip() and event.summary != self._shown_reply:
            self._console.print(Rule("Summary"))
            self._console.print(Markdown(summary, hyperlinks=False))

        succeeded = run_succeeded(event.status, self._test_result)
        if event.status == "llm_error":
            title, color = "Failed", "red"
        elif succeeded:
            title, color = "Done", "green"
        else:
            title, color = "Stopped", "yellow"
        if event.reason:
            reason = event.reason
        elif event.status == "completed" and not succeeded:
            reason = "The agent finished, but the last test run failed."
        else:
            reason = _OUTCOMES[event.status]
        rows = [
            ("Tests", _format_tests(self._test_result)),
            ("Steps", str(event.steps)),
            ("Tokens", _format_usage(event.usage)),
        ]
        if self._trimmed_outputs:
            noun = "output" if self._trimmed_outputs == 1 else "outputs"
            rows.append(
                (
                    "Context",
                    f"trimmed {self._trimmed_outputs} {noun} "
                    f"(~{_short_number(self._saved_tokens)} tokens saved)",
                )
            )
        if event.error:
            rows.insert(0, ("Error", event.error))
        parts: list[RenderableType] = [Text(clean_text(reason)), Text(), _table(rows)]
        if event.status in _HINTS:
            parts.append(Text(_HINTS[event.status], "yellow"))
        self._console.print(Panel(Group(*parts), title=title, border_style=color))


def _table(rows: list[tuple[str, str]]) -> Table:
    table = Table.grid(padding=(0, 2))
    table.add_column(style="bold", no_wrap=True)
    table.add_column(overflow="fold")
    for label, value in rows:
        table.add_row(label, Text(clean_text(value)))
    return table


def _format_call(call: ToolCall) -> str:
    args = ", ".join(
        f"{name}={_format_arg(value)}" for name, value in call.input.items()
    )
    # The model writes the names too, so keep them from breaking the line.
    return clean_text(f"{call.name}({args})").replace("\n", " ")


def _format_arg(value: JsonValue) -> str:
    text = repr(value)
    return text if len(text) <= MAX_ARG_LENGTH else text[: MAX_ARG_LENGTH - 1] + "…"


def _format_usage(usage: Usage) -> str:
    return f"{usage.input_tokens:,} in, {usage.output_tokens:,} out"


def _short_number(number: int) -> str:
    """Like 58k for 58,400."""
    return f"{number / 1000:.0f}k" if number >= 1000 else str(number)


def _format_tests(result: RunResult | None) -> str:
    if result is None:
        return "not run"
    if result.status == "broken":
        return "broken (could not run)"
    if result.status == "timed_out":
        return "timed out"
    if result.failures:
        return f"{len(result.failures)} failed"
    return f"{sum(case.outcome == 'passed' for case in result.cases)} passed"


def clean_text(text: str) -> str:
    """Replace control characters, so that untrusted text is safe to print."""
    return _CONTROL_CHARS.sub("�", text.replace("\r\n", "\n"))
