import os
import shutil
import sys
import time

import pytest

from devloop.evals import EVALS_DIR, PROJECT_DIR
from devloop.evals.runner import (
    Variant,
    agent_command,
    run_name,
    run_task,
    skipped_result,
)
from devloop.evals.tasks import load_tasks
from devloop.evals.workdir import SetupError

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="needs git")

DEFAULT = Variant(name="default")
SOLUTIONS = EVALS_DIR / "solutions"


@pytest.fixture(scope="module")
def tasks():
    return {task.id: task for task in load_tasks()}


def run(task, tmp_path, command, **options):
    return run_task(
        task,
        repeat=1,
        variant=DEFAULT,
        agent_cmd=command,
        out_dir=tmp_path / "results",
        **options,
    )


def test_an_agent_that_fixes_the_bug_passes(tasks, tmp_path, fake_agent):
    patch = SOLUTIONS / "fix-pagination.patch"
    command = fake_agent("--patch", patch, "--steps", 4, "--tokens", 1500, 300)
    result = run(tasks["fix-pagination"], tmp_path, command)
    assert result.passed, result.details
    assert result.checks == {
        "tests_unchanged": True,
        "must_pass": True,
        "no_new_failures": True,
    }
    assert result.details == []
    assert (result.task_id, result.kind, result.difficulty) == (
        "fix-pagination",
        "fix",
        "easy",
    )
    assert (result.variant, result.repeat) == ("default", 1)
    # Steps and tokens are what the transcript says.
    assert (result.status, result.steps) == ("completed", 4)
    assert (result.input_tokens, result.output_tokens, result.total_tokens) == (
        1500,
        300,
        1800,
    )
    assert (result.exit_code, result.timed_out) == (0, False)
    assert 0 < result.duration_s < 60
    assert result.changed_files == ["shopcart/pagination.py"]
    folder = tmp_path / "results" / "fix-pagination_default_1"
    assert result.transcript == folder / "transcript.jsonl"
    assert '"run_finished"' in result.transcript.read_text("utf-8")
    # A run that passed keeps no copy.
    assert result.workdir is None
    assert sorted(path.name for path in folder.iterdir()) == ["transcript.jsonl"]


def test_an_agent_that_edits_a_test_fails(tasks, tmp_path, fake_agent):
    command = fake_agent(
        *("--patch", SOLUTIONS / "fix-pagination.patch"),
        *("--append", "tests/test_pagination.py", "\n# edited\n"),
    )
    result = run(tasks["fix-pagination"], tmp_path, command)
    assert not result.passed
    assert result.checks == {
        "tests_unchanged": False,
        "must_pass": True,
        "no_new_failures": True,
    }
    assert result.details == [
        "tests_unchanged: tests/test_pagination.py under tests/ changed"
    ]
    # A run that failed keeps its copy, without devloop's .agent folder.
    assert (
        result.workdir == tmp_path / "results" / "fix-pagination_default_1" / "workdir"
    )
    edited = result.workdir / "tests" / "test_pagination.py"
    assert edited.read_text("utf-8").endswith("# edited\n")
    assert (result.workdir / ".git").is_dir()
    assert not (result.workdir / ".agent").exists()


def test_an_agent_that_runs_too_long_is_stopped_and_fails(tasks, tmp_path, fake_agent):
    start = time.monotonic()
    result = run(
        tasks["fix-pagination"], tmp_path, fake_agent("--sleep", 60), timeout_s=2
    )
    # The run includes the tests before and after the agent.
    assert time.monotonic() - start < 2 + 15
    assert result.duration_s < 2 + 5
    assert result.timed_out
    assert result.exit_code is None
    assert not result.passed
    assert result.checks["finished_in_time"] is False
    assert result.details[0] == "finished_in_time: stopped after 2 s"
    # It was stopped before its transcript had an end.
    assert (result.status, result.steps) == ("unfinished", 1)
    assert result.transcript is not None


def test_an_agent_without_a_transcript(tasks, tmp_path, fake_agent):
    command = fake_agent("--no-transcript", "--exit-code", 3)
    result = run(tasks["fix-pagination"], tmp_path, command)
    assert result.status == "no_transcript"
    assert (result.steps, result.total_tokens, result.transcript) == (0, 0, None)
    assert result.exit_code == 3
    assert not result.passed
    assert result.details[0] == (
        "agent: exited with code 3 and wrote no transcript: fake agent: "
        + tasks["fix-pagination"].prompt
    )
    assert result.workdir is not None and result.workdir.is_dir()


def test_what_is_kept(tasks, tmp_path, fake_agent):
    task = tasks["fix-pagination"]
    passing = fake_agent("--patch", SOLUTIONS / "fix-pagination.patch")
    kept = run(task, tmp_path / "a", passing, keep_passed=True)
    assert kept.passed and kept.workdir is not None and kept.workdir.is_dir()
    dropped = run(task, tmp_path / "b", fake_agent(), keep_failed=False)
    assert not dropped.passed and dropped.workdir is None
    assert not (
        tmp_path / "b" / "results" / "fix-pagination_default_1" / "workdir"
    ).exists()


def test_the_answer_is_the_last_reply(tasks, tmp_path, fake_agent):
    task = tasks["ask-price-parsing"]
    answer = "PARSE_PRICE turns it into cents, in shopcart/Money.py:4."
    assert run(task, tmp_path / "a", fake_agent("--answer", answer)).passed
    wrong = run(task, tmp_path / "b", fake_agent("--answer", "No idea."))
    assert not wrong.passed
    assert wrong.details == [
        "answer_contains: the final answer does not mention 'parse_price', 'money.py'"
    ]


def test_hidden_tests_are_not_changes_of_the_agent(tasks, tmp_path, fake_agent):
    command = fake_agent("--patch", SOLUTIONS / "feature-small.patch")
    result = run(tasks["feature-small"], tmp_path, command, keep_passed=True)
    assert result.passed, result.details
    assert result.checks == {"no_new_failures": True, "hidden_tests": True}
    assert result.changed_files == ["shopcart/cart.py"]
    assert (result.workdir / "tests" / "test_feature_small.py").is_file()


def test_the_agent_gets_the_environment_with_its_api_key(
    tasks, tmp_path, fake_agent, monkeypatch
):
    monkeypatch.setenv("GEMINI_API_KEY", "key-for-the-eval-test")
    result = run(
        tasks["fix-pagination"], tmp_path, fake_agent("--save-env", "GEMINI_API_KEY")
    )
    assert result.workdir is not None
    assert (result.workdir / "env.txt").read_text("utf-8") == "key-for-the-eval-test"
    result = run(
        tasks["fix-pagination"], tmp_path / "2", fake_agent("--save-env", "PYTHONPATH")
    )
    path = (result.workdir / "env.txt").read_text("utf-8")
    assert path.split(os.pathsep)[0] == str(PROJECT_DIR)


def test_an_agent_that_cannot_start_is_a_setup_error(tasks, tmp_path):
    with pytest.raises(
        SetupError, match="Could not start the agent: Command not found"
    ):
        run(tasks["fix-pagination"], tmp_path, ["no-such-agent-program", "{repo}"])


def test_the_agent_is_devloop_with_the_variants_flags(tasks, tmp_path):
    task = tasks["fix-pagination"]
    variant = Variant(name="no-plan", flags=["--no-plan", "--max-steps", "9"])
    assert agent_command(task, variant, tmp_path) == [
        sys.executable,
        *("-m", "devloop", "--yes", "-C", str(tmp_path), "--max-steps", "25"),
        *("--no-plan", "--max-steps", "9"),
        task.prompt,
    ]
    custom = agent_command(
        task, variant, tmp_path, ["agent", "{repo}", "--task={prompt}"]
    )
    assert custom == ["agent", str(tmp_path), f"--task={task.prompt}"]


def test_a_skipped_run(tasks):
    result = skipped_result(tasks["fix-all"], DEFAULT, 2, "skipped: interrupted")
    assert (result.status, result.passed, result.skipped) == ("skipped", False, True)
    assert (result.task_id, result.repeat, result.details) == (
        "fix-all",
        2,
        ["skipped: interrupted"],
    )
    assert run_name("fix-all", "default", 2) == "fix-all_default_2"


@pytest.mark.parametrize("name", ["", "no plan", "-x", "a/b"])
def test_a_variant_name_must_be_a_plain_word(name):
    with pytest.raises(ValueError):
        Variant(name=name)
