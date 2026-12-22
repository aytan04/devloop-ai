import itertools
import shutil
from datetime import datetime, timezone
from pathlib import Path

import pytest
from typer.testing import CliRunner

from devloop import cli
from devloop.contracts import (
    AssistantMessage,
    LLMResponse,
    ModelReplied,
    RunFinished,
    RunStarted,
    StepStarted,
    ToolCall,
    ToolFinished,
    ToolResult,
    ToolStarted,
    Usage,
)
from devloop.evals.analyze import (
    CATEGORIES,
    analysis_path,
    analysis_report,
    analyze_eval,
    analyze_run,
    find_transcript,
    fix_files,
    normalise_error,
    replay_command,
)
from devloop.evals.report import EvalRun
from devloop.evals.runner import TaskResult, Variant, run_name
from devloop.evals.tasks import load_tasks
from devloop.transcript import TranscriptWriter, load_transcript

TASKS = {task.id: task for task in load_tasks()}

PAGINATION = "shopcart/pagination.py"
RED = (
    "Tests: 18 passed, 1 failed, 0 errors, 0 skipped (completed in 0.4 s)\n\n"
    "FAILED tests/test_pagination.py::test_page_count_includes_partial_last_page\n"
    "assert 2 == 3"
)
GREEN = "Tests: 19 passed, 0 failed, 0 errors, 0 skipped (completed in 0.4 s)"
NO_MATCH = (
    f"old_string was not found in '{PAGINATION}'. Use read_file to read it again."
)
PREFIXES = (
    "old_string contains line-number prefixes like '   12| '. They come from "
    "read_file and are not part of the file. Remove them and try again."
)
NO_PLAN = (
    "Make a short plan with update_plan before changing files or running "
    "commands. Explore with read_file, search and run_tests first if you need to."
)


def tool(name, content="ok", error=False, **tool_input):
    return (name, content, error, tool_input)


READ = tool("read_file", "    1| def page_count(total, size):", path=PAGINATION)
EDIT = tool("edit_file", f"Edited {PAGINATION}", path=PAGINATION)
TESTS_RED = tool("run_tests", RED)
TESTS_GREEN = tool("run_tests", GREEN)
EDIT_MISS = tool("edit_file", NO_MATCH, True, path=PAGINATION)


def events(*steps, status="completed", error="", summary="Done.", finished=True):
    """The events of a run: each step calls the given tools."""
    ids = itertools.count(1)
    found = [RunStarted(task="t")]
    for number, tools in enumerate(steps, start=1):
        found.append(StepStarted(step=number))
        calls = [
            ToolCall(id=f"c{next(ids)}", name=name, input=tool_input)
            for name, _, _, tool_input in tools
        ]
        message = AssistantMessage(tool_calls=tuple(calls))
        stop = "tool_use" if calls else "end_turn"
        found.append(
            ModelReplied(
                step=number, response=LLMResponse(message=message, stop_reason=stop)
            )
        )
        for call, (_, content, is_error, _) in zip(calls, tools):
            result = ToolResult(call_id=call.id, content=content, is_error=is_error)
            found += [
                ToolStarted(step=number, call=call),
                ToolFinished(step=number, result=result),
            ]
    if finished:
        usage = Usage(input_tokens=1_000 * len(steps), output_tokens=100)
        found.append(
            RunFinished(
                status=status,
                steps=len(steps),
                usage=usage,
                error=error,
                summary=summary,
            )
        )
    return found


_folders = itertools.count(1)


def write(tmp_path, run_events):
    """Save the events with TranscriptWriter, and return the transcript's path."""
    root = tmp_path / f"repo{next(_folders)}"
    root.mkdir()
    writer = TranscriptWriter(root, meta={"task": "t"}, on_error=pytest.fail)
    for event in run_events:
        writer(event)
    writer.close()
    return writer.path


def result(task_id, passed=False, **fields):
    task = TASKS[task_id]
    defaults = {
        "variant": "default",
        "repeat": 1,
        "status": "completed",
        "steps": 3,
        "checks": {"must_pass": False} if task.kind == "fix" else {},
        "changed_files": [PAGINATION] if task.kind == "fix" else [],
    }
    return TaskResult(
        task_id=task_id,
        kind=task.kind,
        difficulty=task.difficulty,
        passed=passed,
        **{**defaults, **fields},
    )


def diagnose(tmp_path, task_id, run_events, **fields):
    transcript = None
    if run_events is not None:
        transcript = load_transcript(write(tmp_path, run_events))
    return analyze_run(result(task_id, **fields), transcript, task=TASKS[task_id])


# --- Categories ---------------------------------------------------------------

CASES = {
    "llm_error": (
        "infra",
        "fix-pagination",
        events(
            [READ], status="llm_error", error="Gemini API error 400: thought signature"
        ),
        {},
    ),
    "timed_out": (
        "infra",
        "fix-pagination",
        events([READ], [EDIT], [TESTS_GREEN]),
        {"timed_out": True},
    ),
    "crashed": ("infra", "fix-pagination", events([READ], finished=False), {}),
    "no_transcript": ("infra", "fix-pagination", None, {"status": "no_transcript"}),
    "tests_edited": (
        "tests_edited",
        "fix-pagination",
        events([READ], [EDIT_MISS], [EDIT_MISS], [EDIT_MISS], [TESTS_GREEN]),
        {
            "changed_files": [PAGINATION, "tests/test_pagination.py"],
            "checks": {"tests_unchanged": False, "must_pass": True},
        },
    ),
    "only_changed": (
        "out_of_scope",
        "scope-discipline",
        events([READ], [EDIT], [TESTS_GREEN]),
        {
            "changed_files": [PAGINATION, "shopcart/cart.py"],
            "checks": {"only_changed": False, "must_pass": True},
        },
    ),
    "many_files": (
        "out_of_scope",
        "fix-pagination",
        events([READ], [EDIT], [TESTS_GREEN]),
        {"changed_files": [PAGINATION, "a.py", "b.py", "c.py"]},
    ),
    "error_loop": (
        "edit_loop",
        "fix-pagination",
        events(*[[READ, EDIT_MISS]] * 3, status="step_limit"),
        {},
    ),
    "no_match_3_times": (
        "edit_loop",
        "fix-pagination",
        events([EDIT_MISS], [EDIT], [EDIT_MISS], [EDIT], [EDIT_MISS], [TESTS_RED]),
        {},
    ),
    "never_tested": ("never_tested", "fix-pagination", events([READ], [EDIT]), {}),
    "gave_up_red": (
        "gave_up_red",
        "fix-pagination",
        events([READ], [EDIT], [TESTS_RED]),
        {},
    ),
    "stuck": (
        "stuck",
        "fix-pagination",
        events([EDIT, TESTS_RED], [EDIT, TESTS_RED], [EDIT, TESTS_RED], status="stuck"),
        {},
    ),
    "step_limit": (
        "budget",
        "fix-pagination",
        events([READ], [EDIT], [TESTS_RED], status="step_limit"),
        {},
    ),
    "token_budget": (
        "budget",
        "fix-pagination",
        events([READ], [TESTS_RED], status="token_budget"),
        {},
    ),
    "wrong_file": (
        "wrong_file",
        "fix-thousands-separator",
        events([READ], [EDIT], [TESTS_GREEN]),
        {"changed_files": ["shopcart/catalog.py"]},
    ),
    "answer_check": (
        "answer_check",
        "ask-price-parsing",
        events([], summary="The function is parse_price."),
        {},
    ),
    "other": (
        "other",
        "fix-pagination",
        events([READ], [EDIT], [TESTS_GREEN]),
        {"checks": {"must_pass": True, "no_new_failures": False}},
    ),
}


@pytest.mark.parametrize("case", CASES)
def test_each_category(tmp_path, case):
    category, task_id, run_events, fields = CASES[case]
    diagnosis = diagnose(tmp_path, task_id, run_events, **fields)
    assert diagnosis.category == category
    assert 3 <= len(diagnosis.signals) <= 6


def test_the_first_category_that_fits_wins(tmp_path):
    # Tests edited and out of scope, in a loop that hit the step limit.
    run_events = events(*[[EDIT_MISS]] * 3, [EDIT], [TESTS_RED], status="step_limit")
    fields = {
        "changed_files": [PAGINATION, "tests/test_pagination.py", "shopcart/cart.py"],
        "checks": {"tests_unchanged": False, "only_changed": False},
    }
    d = diagnose(tmp_path, "scope-discipline", run_events, **fields)
    assert d.category == "tests_edited"
    fields["changed_files"] = [PAGINATION, "shopcart/cart.py"]
    fields["checks"] = {"only_changed": False}
    d = diagnose(tmp_path, "scope-discipline", run_events, **fields)
    assert d.category == "out_of_scope"
    del fields["checks"]["only_changed"]
    assert diagnose(tmp_path, "scope-discipline", run_events, **fields).category == (
        "edit_loop"
    )


def test_a_timed_out_run_is_infra_even_with_a_whole_transcript(tmp_path):
    d = diagnose(tmp_path, "fix-pagination", CASES["timed_out"][2], timed_out=True)
    assert (d.category, d.stopped_reason) == ("infra", "timed_out")
    assert "Stopped: the eval's time limit" in d.signals


def test_three_files_are_not_too_many_for_an_easy_fix(tmp_path):
    d = diagnose(
        tmp_path,
        "fix-pagination",
        events([READ], [EDIT], [TESTS_GREEN]),
        changed_files=[PAGINATION, "a.py", "b.py"],
    )
    assert d.out_of_scope == ()


def test_every_category_has_a_case():
    assert {case[0] for case in CASES.values()} == set(CATEGORIES)


def test_a_passed_run_has_no_category(tmp_path):
    diagnosis = diagnose(
        tmp_path,
        "fix-pagination",
        events([READ], [EDIT], [TESTS_GREEN]),
        passed=True,
        checks={"must_pass": True},
    )
    assert diagnosis.category == ""


def test_tests_may_change_where_the_task_allows_it(tmp_path):
    diagnosis = diagnose(
        tmp_path,
        "feature-small",
        events([READ], [EDIT], [TESTS_GREEN]),
        changed_files=["shopcart/cart.py", "tests/test_remove.py"],
        checks={"hidden_tests": False},
    )
    assert diagnosis.edited_tests == ("tests/test_remove.py",)
    assert diagnosis.category == "other"


# --- Signals ------------------------------------------------------------------


def test_signals_of_an_edit_loop(tmp_path):
    prefix = tool("edit_file", PREFIXES, True, path=PAGINATION)
    run_events = events(
        [READ],
        [tool("edit_file", NO_PLAN, True, path=PAGINATION)],
        [EDIT_MISS],
        [READ, EDIT_MISS],
        [EDIT_MISS],
        [prefix],
        [EDIT],
        status="step_limit",
    )
    d = diagnose(tmp_path, "fix-pagination", run_events)

    assert d.category == "edit_loop"
    assert d.tool_errors == {"edit_file": 5}
    assert (d.edit_no_match, d.edit_prefix, d.no_plan_refusals) == (3, 1, 1)
    assert d.repeated_error_loop.count == 3
    assert d.repeated_error_loop.example == NO_MATCH
    assert d.common_errors[0].count == 3
    assert [group.count for group in d.common_errors] == [3, 1, 1]
    assert d.steps_before_edit == 6
    assert d.stopped_reason == "step_limit"
    assert d.signals[0].startswith("edit_file failed 3 times in a row")
    assert d.signals[-1] == "Steps: 7 (6 before the first edit) · tokens: 7,100"


def test_normalising_groups_errors_that_differ_in_numbers_and_paths():
    ten, twelve = "expected 30, got 10", "expected 30, got 12"
    assert normalise_error(ten) == normalise_error(twelve)
    assert normalise_error("expected 30, got 10") == "expected <n>, got <n>"
    assert normalise_error("No such file: shopcart/cart.py, line 3") == normalise_error(
        "No such file: shopcart/money.py, line 40"
    )
    assert normalise_error("money.py:12") == "<path>:<n>"
    assert normalise_error("py3 is not\nPython 3.12") == "py3 is not Python <n>"
    assert len(normalise_error("x " * 500)) == 200


def test_errors_that_differ_in_numbers_are_one_group_and_one_loop(tmp_path):
    shells = [
        [tool("run_shell", f"AssertionError: expected 30, got {n}", True, command="x")]
        for n in (10, 12, 14)
    ]
    d = diagnose(tmp_path, "fix-pagination", events(*shells, [TESTS_RED]))
    [group] = d.common_errors
    assert (group.tool, group.count) == ("run_shell", 3)
    assert group.message == "AssertionError: expected <n>, got <n>"
    assert group.example == "AssertionError: expected 30, got 10"
    assert d.repeated_error_loop.count == 3


def test_a_success_ends_a_loop(tmp_path):
    d = diagnose(
        tmp_path,
        "fix-pagination",
        events([EDIT_MISS], [EDIT_MISS], [EDIT], [EDIT_MISS], [TESTS_RED]),
    )
    assert d.repeated_error_loop is None
    assert d.category == "edit_loop"  # By the count of no-match errors.


def test_a_different_error_ends_a_loop(tmp_path):
    other = tool("edit_file", "old_string matches 2 places", True, path=PAGINATION)
    d = diagnose(
        tmp_path,
        "fix-pagination",
        events([EDIT_MISS], [EDIT_MISS], [other], [EDIT_MISS], [TESTS_RED]),
    )
    assert d.repeated_error_loop is None
    assert d.edit_no_match == 3  # Still an edit loop, by count.


def test_the_last_test_run_decides_whether_the_run_ended_red(tmp_path):
    green_last = diagnose(
        tmp_path, "fix-pagination", events([TESTS_RED], [EDIT], [TESTS_GREEN])
    )
    assert not green_last.ended_without_green
    red_last = diagnose(
        tmp_path, "fix-pagination", events([TESTS_GREEN], [EDIT], [TESTS_RED])
    )
    assert red_last.ended_without_green
    assert red_last.last_tests.startswith("Tests: 18 passed, 1 failed")
    error = tool("run_tests", "Tests: 5 passed, 0 failed, 1 error, 0 skipped")
    assert diagnose(tmp_path, "fix-pagination", events([EDIT], [error])).category == (
        "gave_up_red"
    )
    broken = tool("run_tests", "Test suite is BROKEN (could not run): ImportError")
    assert diagnose(tmp_path, "fix-pagination", events([EDIT], [broken])).category == (
        "gave_up_red"
    )


def test_llm_errors_are_kept(tmp_path):
    d = diagnose(tmp_path, "fix-pagination", CASES["llm_error"][2])
    assert d.llm_error == "Gemini API error 400: thought signature"
    assert "Model error: Gemini API error 400: thought signature" in d.signals


def test_a_missing_transcript_is_infra():
    d = analyze_run(result("fix-pagination", status="no_transcript"), None)
    assert (d.category, d.stopped_reason) == ("infra", "no_transcript")
    assert d.transcript is None
    assert "Stopped: no transcript was saved" in d.signals
    # A status that says the run finished, without its transcript, is no better.
    d = analyze_run(result("fix-pagination", status="completed"), None)
    assert (d.category, d.stopped_reason) == ("infra", "no_transcript")


def test_a_wrong_file_names_the_file_the_fix_is_in(tmp_path):
    category, task_id, run_events, fields = CASES["wrong_file"]
    d = diagnose(tmp_path, task_id, run_events, **fields)
    assert d.wrong_file == ("shopcart/money.py",)
    assert d.signals[0] == "Did not change shopcart/money.py"
    # fix-all fixes four files: only those it left alone are listed.
    d = diagnose(
        tmp_path,
        "fix-all",
        run_events,
        changed_files=[PAGINATION, "shopcart/cart.py"],
    )
    assert d.wrong_file == ("shopcart/inventory.py", "shopcart/money.py")


def test_fix_files_come_from_the_fixture(tmp_path):
    assert fix_files("sample_repo")[
        "tests/test_catalog.py::test_load_catalog_with_thousands_separator"
    ] == "shopcart/money.py"
    assert fix_files("sample_repo", tmp_path) == {}
    (tmp_path / "x.eval.json").write_text("not json")
    assert fix_files("x", tmp_path) == {}


def test_a_question_shows_the_missing_words_and_the_answer(tmp_path):
    answer = "The function is parse_price. " + "It handles dollars. " * 30
    d = diagnose(tmp_path, "ask-price-parsing", events([], summary=answer))
    assert d.answer_missing == ("money.py",)
    assert len(d.answer) == 300
    assert d.answer.startswith("The function is parse_price.")
    assert d.signals[:2] == ["Answer lacks 'money.py'", f'Answer starts: "{d.answer}"']
    assert not d.never_ran_tests  # Questions need no tests.
    # Case does not matter, as in grading.
    shouting = events([], summary="PARSE_PRICE, MONEY.PY")
    d = diagnose(tmp_path, "ask-price-parsing", shouting)
    assert d.answer_missing == ()


def test_examples_are_cut_and_on_one_line(tmp_path):
    long_error = "Traceback\n" + "x" * 1_000
    d = diagnose(
        tmp_path,
        "fix-pagination",
        events(*[[tool("run_shell", long_error, True, command="x")]] * 3),
    )
    example = d.repeated_error_loop.example
    assert len(example) == 200
    assert "\n" not in example


# --- Report -------------------------------------------------------------------

STARTED = datetime(2026, 12, 22, 9, 30, tzinfo=timezone.utc)


def eval_run(results):
    return EvalRun(
        started_at=STARTED,
        label="baseline",
        devloop_version="0.1.0",
        git_commit="abc1234",
        model="gemini-test",
        variants=[Variant(name="default")],
        repeats=3,
        results=results,
    )


def make_results(tmp_path):
    """Two edit loops, a run over budget, three passes and a skipped run."""
    loop = events([EDIT_MISS], [EDIT_MISS], [EDIT_MISS], status="step_limit")
    budget = events([READ], [EDIT], [TESTS_RED], status="step_limit")
    passed = events([READ], [EDIT], [TESTS_GREEN])
    slow = events(*[[READ]] * 9, [EDIT], [TESTS_GREEN])
    ok = {"checks": {"must_pass": True}}
    return [
        result("fix-pagination", transcript=write(tmp_path, loop), repeat=1),
        result("fix-pagination", transcript=write(tmp_path, budget), repeat=2),
        result("fix-cart-quantity", transcript=write(tmp_path, loop), changed_files=[]),
        *(
            result(
                "fix-cart-quantity", True, transcript=path, repeat=n, steps=steps, **ok
            )
            for n, path, steps in [
                (2, write(tmp_path, passed), 3),
                (3, write(tmp_path, passed), 3),
                (4, write(tmp_path, slow), 11),
            ]
        ),
        result("fix-all", repeat=1, status="skipped", steps=0),
    ]


def test_report_lists_categories_by_count_and_how_to_replay(tmp_path):
    results = make_results(tmp_path)
    run = eval_run(results)
    diagnoses = analyze_eval(run, tmp_path / "run.json", tasks=TASKS)
    assert len(diagnoses) == 6  # Without the skipped run.
    report = analysis_report(run, diagnoses, results_path=tmp_path / "run.json")

    assert "Runs: 6 done · 3 failed · 3 passed · 1 skipped" in report
    table = report.partition("## Categories")[2].partition("## Failed runs")[0]
    assert table.strip().splitlines() == [
        "| Category | Count | Tasks affected |",
        "|---|---:|---|",
        "| edit_loop | 2 | fix-pagination, fix-cart-quantity |",
        "| budget | 1 | fix-pagination |",
    ]
    failed = report.partition("## Failed runs")[2]
    assert failed.count("### ") == 3
    assert "### fix-pagination · default · repeat 1 · edit_loop" in failed
    assert f"- Replay: `{replay_command(results[0].transcript)}`" in failed
    assert f"devloop replay {results[0].transcript}" in failed
    assert failed.index("edit_loop") < failed.index("· budget")
    assert "Slow passes" not in report


def test_report_with_all_lists_slow_passes(tmp_path):
    results = make_results(tmp_path)
    run = eval_run(results)
    diagnoses = analyze_eval(run, tmp_path / "run.json", tasks=TASKS)
    report = analysis_report(run, diagnoses, show_slow=True)

    slow = report.partition("## Slow passes")[2]
    assert slow.count("### ") == 1
    assert "### fix-cart-quantity · default · repeat 4 · passed" in slow
    assert (
        "- Steps: 11 (9 before the first edit) · tokens: 11,100 · the task's "
        "median: 3 steps"
    ) in slow
    assert f"devloop replay {results[5].transcript}" in slow


def test_report_without_failures(tmp_path):
    passed = result("fix-pagination", True, checks={"must_pass": True})
    run = eval_run([passed])
    diagnoses = analyze_eval(run, tmp_path / "x.json")
    report = analysis_report(run, diagnoses, show_slow=True)
    assert "No failed runs." in report
    assert "## Failed runs" not in report
    slow = "## Slow passes (more than 2× the task's median steps)"
    assert report.endswith(f"{slow}\n\nNone.\n")


def test_runs_without_a_transcript_say_so(tmp_path):
    missing = result("fix-pagination", transcript=tmp_path / "gone.jsonl")
    run = eval_run([missing])
    [d] = analyze_eval(run, tmp_path / "x.json", tasks=TASKS)
    assert d.category == "infra"
    report = analysis_report(run, [d])
    assert "- Replay: no transcript" in report


def test_an_unreadable_transcript_counts_as_none(tmp_path):
    bad = tmp_path / "bad.jsonl"
    bad.write_text("not a transcript\n")
    run = eval_run([result("fix-pagination", transcript=bad)])
    [d] = analyze_eval(run, tmp_path / "x.json")
    assert (d.category, d.stopped_reason) == ("infra", "no_transcript")


def test_transcripts_are_found_where_eval_run_saves_them(tmp_path, monkeypatch):
    results_path = tmp_path / "results" / "2026-12-22_baseline.json"
    run_folder = results_path.with_suffix("") / "fix-pagination_default_1"
    saved = run_folder / "transcript.jsonl"
    saved.parent.mkdir(parents=True)
    saved.write_text("x")
    moved = result("fix-pagination", transcript=Path("elsewhere/transcript.jsonl"))
    assert find_transcript(moved, results_path) == saved
    assert run_name("fix-pagination", "default", 1) == saved.parent.name

    # A relative path is tried from the folder of the results file too.
    relative = result(
        "fix-pagination",
        transcript=saved.relative_to(results_path.parent),
    )
    monkeypatch.chdir(tmp_path)
    expected = results_path.parent / relative.transcript
    assert find_transcript(relative, results_path) == expected
    # Saved somewhere else, named relative to the results file.
    other = results_path.parent / "moved" / "transcript.jsonl"
    other.parent.mkdir()
    other.write_text("x")
    moved = result(
        "fix-pagination", repeat=3, transcript=Path("moved/transcript.jsonl")
    )
    assert find_transcript(moved, results_path) == other
    assert find_transcript(result("fix-pagination", repeat=2), results_path) is None


def test_analysis_path():
    assert analysis_path(Path("r/2026_x.json")) == Path("r/2026_x.analysis.md")


# --- Command ------------------------------------------------------------------


def test_eval_analyze_command(tmp_path):
    results = make_results(tmp_path)
    results_path = tmp_path / "results" / "baseline.json"
    folder = results_path.with_suffix("")
    # Saved where eval run puts them, as the results name them.
    for item in results:
        if item.transcript is not None:
            dest = folder / run_name(item.task_id, item.variant, item.repeat)
            dest.mkdir(parents=True)
            shutil.copyfile(item.transcript, dest / "transcript.jsonl")
            item.transcript = dest / "transcript.jsonl"
    results_path.write_text(eval_run(results).model_dump_json(indent=2))

    output = CliRunner().invoke(cli.tools_app, ["eval", "analyze", str(results_path)])
    assert output.exit_code == 0, output.output
    assert "| edit_loop | 2 |" in output.output
    # A signal that needs the task's checks.
    assert "Did not change shopcart/cart.py" in output.output
    assert "devloop replay" in output.output
    assert "Slow passes" not in output.output
    saved = tmp_path / "results" / "baseline.analysis.md"
    assert saved.read_text().startswith("# Failure analysis: baseline\n")
    assert f"Saved {saved}" in " ".join(output.output.split())

    with_all = CliRunner().invoke(
        cli.tools_app, ["eval", "analyze", str(results_path), "--all"]
    )
    assert with_all.exit_code == 0, with_all.output
    assert "## Slow passes" in saved.read_text()


def test_eval_analyze_of_a_bad_file_exits_2(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text("{}")
    output = CliRunner().invoke(cli.tools_app, ["eval", "analyze", str(bad)])
    assert output.exit_code == 2
    assert "is not the results of devloop eval run" in output.output
    assert not analysis_path(bad).exists()
