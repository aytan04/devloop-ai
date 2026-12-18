import io
from pathlib import Path

import pytest
from rich.console import Console

from devloop.contracts import (
    AssistantMessage,
    CaseResult,
    LLMResponse,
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
from devloop.render import EventRenderer


def render(*events, test_result=None, **kwargs):
    console = Console(record=True, width=100, color_system=None, file=io.StringIO())
    renderer = EventRenderer(console, **kwargs)
    renderer.set_test_result(test_result)
    for event in events:
        renderer(event)
    renderer.close()
    return console.export_text()


def finished(content, is_error=False):
    return ToolFinished(
        step=1, result=ToolResult(call_id="1", content=content, is_error=is_error)
    )


def started(**args):
    return ToolStarted(step=1, call=ToolCall(id="1", name="read_file", input=args))


def replied(text, usage=Usage()):
    message = AssistantMessage(content=text)
    return ModelReplied(
        step=1,
        response=LLMResponse(message=message, stop_reason="end_turn", usage=usage),
    )


def numbered(count):
    return "\n".join(f"line {n}" for n in range(1, count + 1))


@pytest.mark.parametrize(
    "auto_approve, mode", [(False, "asks before changes"), (True, "auto-approve")]
)
def test_header(auto_approve, mode):
    output = render(
        RunStarted(task="explain [bold]this[/bold]"),
        repo=Path("some-repo"),
        model="gemini-x",
        max_steps=7,
        auto_approve=auto_approve,
    )
    assert "devloop" in output
    assert "explain [bold]this[/bold]" in output
    assert "some-repo" in output
    assert "gemini-x" in output
    assert mode in output
    assert "Max steps  7" in output


def test_header_shows_the_test_command():
    assert "Tests  pytest (default)" in render(
        RunStarted(task="go"), tests="pytest (default)"
    )
    assert "Tests" not in render(RunStarted(task="go"))


def test_header_shows_the_repo_map():
    assert "Repo map  13 files · ~367 tokens" in render(
        RunStarted(task="go"), repo_map="13 files · ~367 tokens"
    )
    assert "Repo map" not in render(RunStarted(task="go"))


def test_step_rule():
    assert "─ Step 3 ─" in render(StepStarted(step=3))


@pytest.mark.parametrize(
    "last_event",
    [replied("hi"), RunFinished(status="llm_error", steps=1, usage=Usage()), None],
    ids=["reply", "run finished", "close"],
)
def test_spinner_is_stopped(last_event):
    console = Console(
        width=100, file=io.StringIO(), force_terminal=True, color_system=None
    )
    renderer = EventRenderer(console)
    renderer(StepStarted(step=1))
    # The cursor is hidden while the spinner runs and comes back afterwards.
    assert "\x1b[?25l" in console.file.getvalue()
    assert "\x1b[?25h" not in console.file.getvalue()
    if last_event:
        renderer(last_event)
    else:
        renderer.close()
    assert "\x1b[?25h" in console.file.getvalue()


def test_reply_is_rendered_as_markdown_with_visible_links():
    output = render(replied("# Title\n\nSee **this** [link](https://example.com)."))
    assert "Title" in output
    assert "See this link (https://example.com)." in output
    assert "**" not in output


def test_step_usage_is_shown_only_in_verbose_mode():
    event = replied("hi", Usage(input_tokens=1234, output_tokens=56))
    assert "1,234 in, 56 out" in render(event, verbose=True)
    assert "1,234" not in render(event)


def test_tool_call_shows_name_and_args():
    output = render(started(path="src/app.py", start_line=3))
    assert output == "→ read_file(path='src/app.py', start_line=3)\n"


def test_long_args_are_cut_to_60_characters():
    output = render(started(path="x" * 200, n=1))
    value = output.split("path=")[1].split(", n=1")[0]
    assert len(value) == 60
    assert value.endswith("x…")


def test_multiline_args_stay_on_one_line():
    assert render(started(text="a\nb")).count("\n") == 1


def test_short_result_is_shown_whole():
    assert render(finished(numbered(6))).split() == ["✓", *numbered(6).split()]
    assert "✓ (no output)" in render(finished(""))


def test_error_result():
    message = "no such file " + "word " * 40 + "end"
    output = render(finished(message, is_error=True))
    assert output.startswith("✗ no such file")
    assert "✓" not in output
    assert "end" in output


@pytest.mark.parametrize(
    "count, note", [(7, "… (1 more line)"), (20, "… (14 more lines)")]
)
def test_long_result_is_previewed(count, note):
    output = render(finished(numbered(count)))
    assert "line 6" in output
    assert "line 7" not in output
    assert note in output


def test_preview_cuts_very_long_lines():
    output = render(finished("x" * 2000))
    assert output.count("\n") == 1
    assert "…" in output


def render_styles(*events, test_result=None):
    """Render with the styles as escape codes, to see what is bold."""
    console = Console(record=True, width=100, color_system=None, file=io.StringIO())
    renderer = EventRenderer(console)
    renderer.set_test_result(test_result)
    for event in events:
        renderer(event)
    return console.export_text(styles=True)


def started_tool(name):
    return ToolStarted(step=1, call=ToolCall(id="1", name=name, input={}))


@pytest.mark.parametrize("name", ["run_tests", "run_shell"])
def test_summary_of_tests_and_commands_is_bold_and_always_shown(name):
    events = [started_tool(name), finished("Exit code: 1 (0.2 s)\n\n" + numbered(20))]
    output = render(*events)
    assert "✓ Exit code: 1 (0.2 s)\n" in output
    assert "line 6" in output
    assert "line 7" not in output
    assert "… (14 more lines)" in output
    assert "\x1b[1mExit code: 1 (0.2 s)" in render_styles(*events)


@pytest.mark.parametrize(
    "events",
    [
        [started_tool("read_file"), finished("first\nsecond")],
        [started_tool("run_shell"), finished("first\nsecond", is_error=True)],
        [finished("first\nsecond")],
    ],
    ids=["other tool", "error", "unknown call"],
)
def test_other_results_have_no_bold_summary(events):
    assert "\x1b[1m" not in render_styles(*events)
    mark = "✗" if events[-1].result.is_error else "✓"
    assert render(*events).split()[-3:] == [mark, "first", "second"]


def test_verbose_shows_the_full_result():
    output = render(finished(numbered(20) + "\n" + "x" * 500), verbose=True)
    assert "line 20" in output
    assert "more line" not in output
    assert output.count("x") == 500


@pytest.mark.parametrize(
    "text", ["[red]hi[/red]", "[/]", "a[0] = b[1]", ":smile:", "C:\\dir\\", "\\[x]"]
)
def test_tool_output_is_shown_literally(text):
    assert render(finished(text)).strip() == f"✓ {text}"
    assert render(finished(text, is_error=True)).strip() == f"✗ {text}"


def test_terminal_escape_codes_are_neutralised():
    evil = "\x1b]0;title\x07\x1b[2Jx"
    output = render(
        RunStarted(task=evil),
        replied(evil),
        started(**{evil: evil}),
        finished(evil),
        RunFinished(
            status="llm_error",
            steps=1,
            usage=Usage(),
            error=evil,
            reason=evil,
            summary=evil + "!",
        ),
    )
    assert "\x1b" not in output
    assert "\x07" not in output


def run_result(*outcomes, status="completed"):
    cases = tuple(
        CaseResult(id=f"t.py::t{n}", outcome=o) for n, o in enumerate(outcomes)
    )
    return RunResult(status=status, cases=cases)


PASSED = run_result(*["passed"] * 7)
FAILED = run_result("passed", "failed", "error")
HINTS = {
    "step_limit": "Hint: raise --max-steps or narrow the task",
    "token_budget": "Hint: raise --max-tokens-total or narrow the task",
}


@pytest.mark.parametrize(
    "status, title, words",
    [
        ("completed", "Done", "Completed."),
        ("tests_passed", "Done", "All tests pass."),
        ("step_limit", "Stopped", "Stopped at the step limit."),
        ("token_budget", "Stopped", "Stopped at the token budget."),
        ("stuck", "Stopped", "Stopped because the same tests kept failing."),
        ("max_tokens", "Stopped", "the reply was too long"),
        ("refusal", "Stopped", "declined"),
        ("llm_error", "Failed", "The model call failed."),
    ],
)
def test_done_panel(status, title, words):
    output = render(
        RunFinished(
            status=status,
            steps=4,
            usage=Usage(input_tokens=4812, output_tokens=1234567),
            error="503 [overloaded]" if status == "llm_error" else "",
        )
    )
    lines = output.splitlines()
    assert f" {title} " in lines[0]
    assert words in lines[1]
    assert "Tests   not run" in output
    assert "Steps   4" in output
    assert "4,812 in, 1,234,567 out" in output
    assert ("Hint:" in output) == (status in HINTS)
    assert HINTS.get(status, "") in output
    assert ("503 [overloaded]" in output) == (status == "llm_error")


@pytest.mark.parametrize(
    "status, test_result, colour",
    [
        ("completed", None, "32"),
        ("completed", PASSED, "32"),
        ("tests_passed", PASSED, "32"),
        ("completed", FAILED, "33"),
        ("stuck", FAILED, "33"),
        ("step_limit", PASSED, "33"),
        ("llm_error", PASSED, "31"),
    ],
)
def test_panel_colour(status, test_result, colour):
    event = RunFinished(status=status, steps=1, usage=Usage())
    top = render_styles(event, test_result=test_result).splitlines()[0]
    assert top.startswith(f"\x1b[{colour}m")


@pytest.mark.parametrize(
    "test_result, title, reason",
    [
        (None, "Done", "Completed."),
        (PASSED, "Done", "Completed."),
        (FAILED, "Stopped", "The agent finished, but the last test run failed."),
        (RunResult(status="broken"), "Stopped", "but the last test run failed."),
    ],
)
def test_completed_run_is_done_only_if_its_tests_pass(test_result, title, reason):
    event = RunFinished(status="completed", steps=1, usage=Usage())
    lines = render(event, test_result=test_result).splitlines()
    assert f" {title} " in lines[0]
    assert reason in lines[1]


def test_reason_is_shown_under_the_title():
    reason = "The same tests failed the same way 3 times in a row after edits: t.py::a."
    event = RunFinished(status="stuck", steps=9, usage=Usage(), reason=reason)
    lines = render(event, test_result=FAILED).splitlines()
    assert " Stopped " in lines[0]
    assert reason in lines[1]
    assert "kept failing" not in "\n".join(lines)


@pytest.mark.parametrize(
    "test_result, line",
    [
        (None, "Tests   not run"),
        (PASSED, "Tests   7 passed"),
        (FAILED, "Tests   2 failed"),
        (run_result("skipped"), "Tests   0 passed"),
        (
            RunResult(status="broken", output="E   boom"),
            "Tests   broken (could not run)",
        ),
        (RunResult(status="timed_out"), "Tests   timed out"),
    ],
)
def test_tests_line(test_result, line):
    event = RunFinished(status="completed", steps=1, usage=Usage())
    assert line in render(event, test_result=test_result)


SUMMARY = "**Problem** page_count rounds down\n\n**What's left** Nothing"


def test_summary_of_a_stopped_run_is_shown_once_before_the_panel():
    wrap_up_reply = ModelReplied(
        step=3,
        response=LLMResponse(
            message=AssistantMessage(content=SUMMARY), stop_reason="end_turn"
        ),
    )
    output = render(
        RunStarted(task="go"),
        StepStarted(step=1),
        StepStarted(step=2),
        wrap_up_reply,
        RunFinished(
            status="stuck", steps=2, usage=Usage(), reason="Stuck.", summary=SUMMARY
        ),
    )
    assert output.count("page_count rounds down") == 1
    assert "**" not in output
    order = ["─ Step 2 ─", "─ Summary ─", "page_count rounds down", " Stopped "]
    positions = [output.index(text) for text in order]
    assert positions == sorted(positions)


def test_summary_is_shown_without_the_wrap_up_reply():
    event = RunFinished(status="step_limit", steps=20, usage=Usage(), summary=SUMMARY)
    output = render(event)
    assert "─ Summary ─" in output
    assert "What's left Nothing" in output


def test_summary_of_a_completed_run_is_its_last_reply_and_not_shown_twice():
    output = render(
        RunStarted(task="go"),
        StepStarted(step=1),
        replied(SUMMARY),
        RunFinished(status="completed", steps=1, usage=Usage(), summary=SUMMARY),
    )
    assert output.count("page_count rounds down") == 1
    assert "─ Summary ─" not in output


def test_no_summary_without_one():
    output = render(RunFinished(status="step_limit", steps=20, usage=Usage()))
    assert "Summary" not in output


def plan_events(note, is_error=False):
    steps = [
        {"text": "Read [red]it[/red]", "status": "done"},
        {"text": "Fix it", "status": "in_progress"},
        {"text": "Test \x1b[2Jit", "status": "pending"},
    ]
    call = ToolCall(id="1", name="update_plan", input={"steps": steps, "note": note})
    return ToolStarted(step=1, call=call), finished("stored", is_error)


def test_plan_panel():
    output = render(*plan_events("Rounds [b]down"))
    assert "→ update_plan\n" in output
    assert "─ Plan ─" in output
    assert "✓ Read [red]it[/red] " in output
    assert "▸ Fix it " in output
    assert "○ Test �[2Jit " in output
    assert "Rounds [b]down" in output
    for raw in ("steps=", "in_progress", "stored"):
        assert raw not in output


def test_plan_panel_without_a_note():
    assert len(render(*plan_events("")).splitlines()) == 6


def test_refused_plan_shows_the_error():
    output = render(*plan_events("", is_error=True))
    assert "✗ stored" in output
    assert "─ Plan ─" not in output
    assert "steps=" not in output


# --- Context trimming ---------------------------------------------------------


def render_trims(*batches, verbose=False, total=None):
    console = Console(record=True, width=100, color_system=None, file=io.StringIO())
    renderer = EventRenderer(console, verbose=verbose)
    for outputs, saved in batches:
        renderer.context_trimmed(outputs, saved)
    if total is not None:
        renderer.set_context_stats(*total)
    renderer(RunFinished(status="completed", steps=3, usage=Usage()))
    return console.export_text()


def test_trims_are_reported_in_verbose_mode_only():
    batches = [(7, 41_000), (1, 900)]
    output = render_trims(*batches, verbose=True)
    assert "Context trimmed: 7 old outputs, ~41,000 tokens saved\n" in output
    assert "Context trimmed: 1 old output, ~900 tokens saved\n" in output
    assert "Context trimmed" not in render_trims(*batches)


@pytest.mark.parametrize(
    "total, row",
    [
        ((12, 58_400), "Context  trimmed 12 outputs (~58k tokens saved)"),
        ((1, 1_499), "Context  trimmed 1 output (~1k tokens saved)"),
        ((2, 640), "Context  trimmed 2 outputs (~640 tokens saved)"),
    ],
)
def test_panel_shows_the_trimmed_outputs(total, row):
    assert row in render_trims(total=total)


def test_panel_says_nothing_about_trims_without_any():
    assert "Context" not in render_trims(total=(0, 0))
    assert "Context" not in render_trims()
