from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from devloop.evals.report import (
    EvalRun,
    ReportError,
    compare,
    compare_rows,
    devloop_commit,
    format_duration,
    load_run,
    result_files,
    save_run,
    stats,
    summarize,
    summary_rows,
)
from devloop.evals.runner import TaskResult, Variant

STARTED = datetime(2026, 12, 22, 14, 3, 11, tzinfo=timezone(timedelta(hours=4)))


def result(task_id, passed, steps=5, tokens=(1000, 200), seconds=10.0, **fields):
    defaults = {
        "kind": "fix",
        "difficulty": "easy",
        "variant": "default",
        "repeat": 1,
        "status": "completed",
    }
    return TaskResult(
        task_id=task_id,
        passed=passed,
        steps=steps,
        input_tokens=tokens[0],
        output_tokens=tokens[1],
        duration_s=seconds,
        **{**defaults, **fields},
    )


def eval_run(results, **fields):
    defaults = {
        "started_at": STARTED,
        "label": "baseline",
        "devloop_version": "0.1.0",
        "git_commit": "f853869",
        "model": "gemini-test",
        "variants": [Variant(name="default")],
        "repeats": 3,
    }
    return EvalRun(results=results, **{**defaults, **fields})


# Task a: 2 of 3 passed, task b: 0 of 1, and a run of b that was skipped.
RESULTS = [
    result("a", True, steps=4, tokens=(900, 100), seconds=10, repeat=1),
    result("a", True, steps=6, tokens=(1800, 200), seconds=20, repeat=2),
    result(
        "a",
        False,
        steps=11,
        tokens=(2700, 300),
        seconds=33,
        repeat=3,
        status="step_limit",
        details=["must_pass: tests/test_a.py::test_x failed: assert 2 == 3"],
        transcript=Path("/results/run/a_default_3/transcript.jsonl"),
    ),
    result(
        "b",
        False,
        steps=20,
        tokens=(9000, 1000),
        seconds=95,
        details=["no_new_failures: x"],
    ),
    result("b", False, steps=0, tokens=(0, 0), seconds=0, repeat=2, status="skipped"),
]


def test_stats_leave_out_skipped_runs():
    total = stats(RESULTS)
    assert (total.runs, total.passes, total.skipped) == (4, 2, 1)
    assert total.pass_rate == 0.5
    assert total.steps == [4, 6, 11, 20]
    assert stats([]).pass_rate is None


def test_summary_rows_have_medians_and_pass_rates():
    rows, totals = summary_rows(RESULTS)
    assert rows == [
        ["a", "2/3", "6", "2,000", "20.0 s"],
        ["b", "0/1, 1 skipped", "20", "10,000", "1m 35s"],
    ]
    assert totals == [
        "All tasks",
        "2/4 (50%), 1 skipped",
        # Steps 4, 6, 11, 20; tokens 1,000, 2,000, 3,000, 10,000.
        "mean 10.2 · median 8.5",
        "mean 4,000 · median 2,500 · total 16,000",
        "total 2m 38s",
    ]


def test_an_even_number_of_runs_has_a_median_between_two():
    rows, _ = summary_rows([result("a", True, steps=5), result("a", False, steps=6)])
    assert rows[0][:3] == ["a", "1/2", "5.5"]


def test_summary_markdown():
    text = summarize(
        eval_run(RESULTS, stopped="interrupted"), relative_to=Path("/results")
    )
    assert text.startswith(
        "# devloop eval: baseline\n\n- Started: 2026-12-22 14:03:11 +0400\n"
    )
    assert (
        "- devloop 0.1.0, commit f853869\n- Model: gemini-test\n- Repeats: 3\n" in text
    )
    assert "- Runs: 5 · 4 done · 1 skipped (interrupted)\n" in text
    assert "## Variant default\n\nFlags: none\n" in text
    assert (
        "| Task | Passed | Steps | Tokens | Time |\n"
        "|---|---:|---:|---:|---:|\n"
        "| a | 2/3 | 6 | 2,000 | 20.0 s |\n"
        "| b | 0/1, 1 skipped | 20 | 10,000 | 1m 35s |\n"
        "| **All tasks** | **2/4 (50%), 1 skipped** | **mean 10.2 · median 8.5** "
        "| **mean 4,000 · median 2,500 · total 16,000** | **total 2m 38s** |\n"
    ) in text
    failures = text.split("## Failures\n\n")[1]
    assert failures == (
        "- **a** · default · repeat 3 · step_limit · 11 steps\n"
        "  - must_pass: tests/test_a.py::test_x failed: assert 2 == 3\n"
        "  - Transcript: `run/a_default_3/transcript.jsonl`\n"
        "- **b** · default · repeat 1 · completed · 20 steps\n"
        "  - no_new_failures: x\n"
    )


def test_summary_has_a_table_per_variant():
    variants = [Variant(name="default"), Variant(name="no-plan", flags=["--no-plan"])]
    results = [result("a", True), result("a", False, variant="no-plan")]
    text = summarize(eval_run(results, variants=variants, agent_cmd=["fake", "{repo}"]))
    assert "- Agent: `fake {repo}`\n" in text
    default, no_plan = text.split("## Variant ")[1:]
    assert "| a | 1/1 |" in default
    assert no_plan.startswith("no-plan\n\nFlags: `--no-plan`\n")
    assert "| a | 0/1 |" in no_plan


def test_no_failures():
    assert summarize(eval_run([result("a", True)])).endswith("## Failures\n\nNone.\n")


def test_compare_shows_the_deltas():
    a = eval_run(
        [
            result("x", True, steps=4, tokens=(1000, 0)),
            result("x", False, steps=8, tokens=(3000, 0)),
            result("y", True),
        ]
    )
    b = eval_run(
        [
            result("x", True, steps=5, tokens=(1500, 0)),
            result("x", True, steps=5, tokens=(2500, 0)),
            result("z", True),
        ],
        label="after",
        git_commit="abc1234",
    )
    rows, totals = compare_rows(a, b)
    assert rows == [
        [
            "x",
            "1/2 (50%)",
            "2/2 (100%)",
            "+50 pp",
            "6",
            "5",
            "-1",
            "2,000",
            "2,000",
            "0",
        ],
        ["y", "1/1 (100%)", "0/0", "–", "5", "–", "–", "1,200", "–", "–"],
        ["z", "0/0", "1/1 (100%)", "–", "–", "5", "–", "–", "1,200", "–"],
    ]
    assert totals == [
        "All tasks",
        "2/3 (67%)",
        "3/3 (100%)",
        "+33 pp",
        "5",
        "5",
        "0",
        "1,200",
        "1,500",
        "+300",
    ]
    text = compare(a, b)
    assert text.startswith(
        "- A: baseline, started 2026-12-22 14:03, commit f853869\n"
        "- B: after, started 2026-12-22 14:03, commit abc1234\n\n"
        "| Task | Passed A | Passed B | Δ | Steps A | Steps B | Δ | Tokens A | Tokens B | Δ |\n"
    )
    assert (
        "| x | 1/2 (50%) | 2/2 (100%) | +50 pp | 6 | 5 | -1 | 2,000 | 2,000 | 0 |\n"
        in text
    )
    assert "| **All tasks** | **2/3 (67%)** | **3/3 (100%)** | **+33 pp** |" in text


def test_result_files_are_named_after_the_start_and_label(tmp_path):
    files = result_files(tmp_path, STARTED, "No plan, v2!")
    assert files.json == tmp_path / "2026-12-22T14-03-11_no-plan-v2.json"
    assert files.markdown == tmp_path / "2026-12-22T14-03-11_no-plan-v2.md"
    assert files.folder == tmp_path / "2026-12-22T14-03-11_no-plan-v2"
    for path in (files.json, files.markdown, files.folder):
        assert ":" not in path.name
    files.json.write_text("{}")
    again = result_files(tmp_path, STARTED, "No plan, v2!")
    assert again.json.name == "2026-12-22T14-03-11_no-plan-v2-2.json"
    assert again.folder.name == "2026-12-22T14-03-11_no-plan-v2-2"


def test_json_round_trips(tmp_path):
    run = eval_run(RESULTS, stopped="interrupted", agent_cmd=["x", "{prompt}"])
    files = result_files(tmp_path / "results", STARTED, run.label)
    save_run(run, files)
    assert load_run(files.json) == run
    assert files.markdown.read_text("utf-8") == summarize(
        run, relative_to=tmp_path / "results"
    )


@pytest.mark.parametrize(
    "text, error",
    [
        ("not json", "is not the results of devloop eval run"),
        ('{"label": "x"}', r"\(started_at: Field required\)"),
    ],
)
def test_load_run_errors(tmp_path, text, error):
    path = tmp_path / "run.json"
    path.write_text(text)
    with pytest.raises(ReportError, match=error):
        load_run(path)
    with pytest.raises(ReportError, match="Could not read"):
        load_run(tmp_path / "missing.json")


@pytest.mark.parametrize(
    "seconds, text",
    [(None, "–"), (0, "0.0 s"), (59.94, "59.9 s"), (60, "1m 00s"), (3725, "1h 02m")],
)
def test_format_duration(seconds, text):
    assert format_duration(seconds) == text


def test_devloop_commit_is_the_checkout_s_or_unknown(monkeypatch):
    commit = devloop_commit()
    assert commit == "unknown" or len(commit) >= 7
    monkeypatch.setenv("PATH", "")
    assert devloop_commit() == "unknown"
