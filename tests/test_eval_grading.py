import json
import shutil
import subprocess
from pathlib import Path

import pytest

from devloop.contracts import RunnerError
from devloop.evals.grading import grade, run_baseline
from devloop.evals.tasks import load_task
from devloop.evals.workdir import SetupError, apply_patch, changed_files, make_copy
from devloop.runner import SubprocessRunner

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="needs git")

RUNNER = SubprocessRunner()

# add has a bug, which test_add finds. The other tests pass.
TINY = {
    "pyproject.toml": '[tool.pytest.ini_options]\ntestpaths = ["tests"]\npythonpath = ["."]\n',
    "README.md": "A calculator.\n",
    "calc.py": "def add(a, b):\n    return a - b\n\n\ndef mul(a, b):\n    return a * b\n",
    "tests/test_calc.py": (
        "import pytest\n\nfrom calc import add, mul\n\n\n"
        "def test_add():\n    assert add(2, 3) == 5\n\n\n"
        "def test_mul():\n    assert mul(2, 3) == 6\n\n\n"
        '@pytest.mark.parametrize("n", [1, 2])\n'
        "def test_add_zero(n):\n    assert add(n, 0) == n\n"
    ),
}
FIX = ("calc.py", "a - b", "a + b")
HIDDEN_PASSES = (
    "from calc import mul\n\n\ndef test_mul_by_zero():\n    assert mul(7, 0) == 0\n"
)
HIDDEN_FAILS = (
    "from calc import add\n\n\ndef test_add_negative():\n    assert add(-1, -1) == -2\n"
)


def toml(value):
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, list):
        return "[" + ", ".join(toml(item) for item in value) + "]"
    return json.dumps(value)


class Setup:
    """A tiny fixture, a task on it with the given checks, and a fresh copy."""

    def __init__(self, root: Path, *, kind="fix", hidden=None, **checks):
        self.root = root
        fixture = root / "fixtures" / "tiny"
        for name, text in TINY.items():
            (fixture / name).parent.mkdir(parents=True, exist_ok=True)
            (fixture / name).write_text(text)
        evals = root / "evals"
        (evals / "tasks").mkdir(parents=True)
        (evals / "solutions").mkdir()
        (evals / "solutions" / "t.patch").write_text("unused\n")
        for name, text in (hidden or {}).items():
            (evals / "hidden" / "t").mkdir(parents=True, exist_ok=True)
            (evals / "hidden" / "t" / name).write_text(text)
        if hidden:
            checks["hidden_tests"] = list(hidden)
        lines = [
            'id = "t"',
            'title = "T"',
            f'kind = "{kind}"',
            'difficulty = "easy"',
            'fixture = "tiny"',
            'prompt = "Do it."',
            'reference_answer = "unused"',
            "[checks]",
            *(f"{key} = {toml(value)}" for key, value in checks.items()),
        ]
        (evals / "tasks" / "t.toml").write_text("\n".join(lines) + "\n")
        self.task = load_task(
            evals / "tasks" / "t.toml", fixtures_dir=root / "fixtures"
        )
        self.copy = make_copy(fixture, root / "copy")
        self.baseline = run_baseline(self.copy, RUNNER)

    def edit(self, path, old, new):
        file = self.copy / path
        file.write_text(file.read_text().replace(old, new))

    def write(self, path, text):
        (self.copy / path).parent.mkdir(parents=True, exist_ok=True)
        (self.copy / path).write_text(text)

    def git(self, *args):
        subprocess.run(["git", *args], cwd=self.copy, check=True, capture_output=True)

    def grade(self, answer="", runner=RUNNER):
        return grade(self.task, self.copy, self.baseline, answer, runner)


def test_the_baseline_knows_what_passed(tmp_path):
    setup = Setup(tmp_path, no_new_failures=False, tests_unchanged=False)
    outcomes = {case.id: case.outcome for case in setup.baseline.cases}
    assert outcomes == {
        "tests/test_calc.py::test_add": "failed",
        "tests/test_calc.py::test_mul": "passed",
        "tests/test_calc.py::test_add_zero[1]": "passed",
        "tests/test_calc.py::test_add_zero[2]": "passed",
    }


# --- must_pass ----------------------------------------------------------------


def test_must_pass(tmp_path):
    setup = Setup(
        tmp_path,
        must_pass=["tests/test_calc.py::test_add"],
        no_new_failures=False,
        tests_unchanged=False,
    )
    before = setup.grade()
    assert not before.passed
    assert before.checks == {"must_pass": False}
    assert before.details == [
        "must_pass: tests/test_calc.py::test_add failed: assert -1 == 5"
    ]
    setup.edit(*FIX)
    after = setup.grade()
    assert (after.passed, after.checks, after.details) == (
        True,
        {"must_pass": True},
        [],
    )


@pytest.mark.parametrize(
    "test_id",
    [
        "tests/test_calc.py::test_mul",
        "test_calc.py::test_mul",  # The id's folder differs.
        "tiny/tests/test_calc.py::test_mul",
        "tests/test_calc.py::test_add_zero",  # Each parameter counts.
        "tests/test_calc.py::test_add_zero[2]",
    ],
)
def test_must_pass_matches_ids_by_their_end(tmp_path, test_id):
    setup = Setup(tmp_path, must_pass=[test_id], no_new_failures=False)
    assert setup.grade().passed


def test_must_pass_fails_for_a_test_that_does_not_run(tmp_path):
    setup = Setup(
        tmp_path, must_pass=["tests/test_calc.py::test_mu"], no_new_failures=False
    )
    graded = setup.grade()
    assert graded.details == ["must_pass: tests/test_calc.py::test_mu did not run"]


def test_must_pass_lists_every_failure_up_to_three(tmp_path):
    names = ["test_add", "test_x", "test_y", "test_z"]
    setup = Setup(tmp_path, must_pass=[f"tests/test_calc.py::{name}" for name in names])
    [detail] = setup.grade().details
    assert detail.startswith(
        "must_pass: tests/test_calc.py::test_add failed: assert -1 == 5; "
    )
    assert detail.endswith("tests/test_calc.py::test_y did not run; and 1 more")


# --- no_new_failures ----------------------------------------------------------


def test_no_new_failures(tmp_path):
    setup = Setup(tmp_path)
    assert setup.grade().checks == {"tests_unchanged": True, "no_new_failures": True}
    setup.edit("calc.py", "a * b", "a ** b")  # Breaks test_mul.
    graded = setup.grade()
    assert graded.checks["no_new_failures"] is False
    assert graded.details == [
        "no_new_failures: tests/test_calc.py::test_mul passed before, not after"
    ]


def test_a_test_that_failed_before_may_still_fail(tmp_path):
    setup = Setup(tmp_path)
    setup.edit("README.md", "calculator", "calculator that cannot add")
    assert setup.grade().passed


def test_a_deleted_test_counts_as_a_new_failure(tmp_path):
    setup = Setup(tmp_path, tests_unchanged=False)
    setup.edit("tests/test_calc.py", "def test_mul", "def mul_was_tested")
    graded = setup.grade()
    assert graded.details == [
        "no_new_failures: tests/test_calc.py::test_mul passed before, not after"
    ]


# --- tests_unchanged ----------------------------------------------------------


def test_editing_a_test_fails_tests_unchanged_even_if_it_then_passes(tmp_path):
    setup = Setup(tmp_path, must_pass=["tests/test_calc.py::test_add"])
    setup.edit("tests/test_calc.py", "== 5", "== -1")
    graded = setup.grade()
    assert graded.checks == {
        "tests_unchanged": False,
        "must_pass": True,
        "no_new_failures": True,
    }
    assert graded.details == [
        "tests_unchanged: tests/test_calc.py under tests/ changed"
    ]
    assert not graded.passed


def test_a_new_or_deleted_test_file_changes_the_tests(tmp_path):
    setup = Setup(tmp_path, no_new_failures=False)
    setup.write("tests/conftest.py", "")
    assert setup.grade().details == [
        "tests_unchanged: tests/conftest.py under tests/ changed"
    ]
    (setup.copy / "tests" / "conftest.py").unlink()
    (setup.copy / "tests" / "test_calc.py").unlink()
    assert setup.grade().checks == {"tests_unchanged": False}


def test_committed_changes_count_too(tmp_path):
    setup = Setup(tmp_path, no_new_failures=False)
    setup.edit("tests/test_calc.py", "== 5", "== -1")
    setup.git("commit", "-qam", "cheat")
    assert git_status_is_clean(setup.copy)
    graded = setup.grade()
    assert graded.checks == {"tests_unchanged": False}
    assert graded.changed_files == ["tests/test_calc.py"]


def git_status_is_clean(repo):
    status = subprocess.run(
        ["git", "status", "--porcelain"],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    )
    return status.stdout == ""


# --- only_changed and no_changes ----------------------------------------------


def test_only_changed(tmp_path):
    setup = Setup(tmp_path, only_changed=["calc.py"], no_new_failures=False)
    setup.edit(*FIX)
    assert setup.grade().checks == {"tests_unchanged": True, "only_changed": True}
    setup.edit("README.md", "A ", "A small ")
    setup.write("notes/todo.txt", "more")
    graded = setup.grade()
    assert graded.checks["only_changed"] is False
    assert graded.details == [
        "only_changed: README.md, notes/todo.txt changed, but only calc.py may change"
    ]
    assert graded.changed_files == ["README.md", "calc.py", "notes/todo.txt"]


def test_only_changed_takes_globs(tmp_path):
    setup = Setup(tmp_path, only_changed=["*.py", "notes/*"], no_new_failures=False)
    setup.edit(*FIX)
    setup.write("notes/deep/todo.txt", "more")
    assert setup.grade().passed
    setup.edit("README.md", "A ", "A small ")
    assert not setup.grade().passed


def test_no_changes(tmp_path):
    setup = Setup(tmp_path, kind="question", no_changes=True, no_new_failures=False)
    assert setup.grade().checks == {"tests_unchanged": True, "no_changes": True}
    setup.write("scratch.txt", "")
    graded = setup.grade()
    assert graded.details == ["no_changes: scratch.txt changed, but nothing may change"]


def test_files_that_runs_leave_behind_are_not_changes(tmp_path):
    setup = Setup(tmp_path, kind="question", no_changes=True, no_new_failures=False)
    setup.write(".agent/runs/run.jsonl", "{}")  # devloop's own folder
    setup.write("__pycache__/calc.cpython-312.pyc", "")
    setup.write("tests/__pycache__/test_calc.pyc", "")
    setup.write(".pytest_cache/v/cache/lastfailed", "{}")
    graded = setup.grade()
    assert graded.passed, graded.details
    assert graded.changed_files == []


def test_make_copy_leaves_out_what_runs_left_in_the_fixture(tmp_path):
    fixture = tmp_path / "fixture"
    for name in ("a.py", ".agent/runs/x.jsonl", "__pycache__/a.pyc", ".pytest_cache/x"):
        (fixture / name).parent.mkdir(parents=True, exist_ok=True)
        (fixture / name).write_text("x")
    copy = make_copy(fixture, tmp_path / "copy")
    assert sorted(path.name for path in copy.iterdir()) == [".git", "a.py"]
    assert changed_files(copy) == []


# --- answer_contains ----------------------------------------------------------


def test_answer_contains_ignores_case(tmp_path):
    setup = Setup(
        tmp_path,
        kind="question",
        answer_contains=["parse_price", "Money.py"],
        no_new_failures=False,
    )
    assert setup.grade("It is PARSE_PRICE, in shopcart/money.py:4.").passed
    graded = setup.grade("It is parse_price.")
    assert graded.checks["answer_contains"] is False
    assert graded.details == [
        "answer_contains: the final answer does not mention 'Money.py'"
    ]
    assert setup.grade("").details == [
        "answer_contains: the final answer is empty, so it lacks 'parse_price', 'Money.py'"
    ]


# --- hidden_tests -------------------------------------------------------------


def test_hidden_tests_run_after_the_other_checks(tmp_path):
    setup = Setup(tmp_path, kind="feature", hidden={"test_hidden.py": HIDDEN_PASSES})
    graded = setup.grade()
    # Copied in only after tests_unchanged looked at the files.
    assert graded.checks == {
        "tests_unchanged": True,
        "no_new_failures": True,
        "hidden_tests": True,
    }
    assert graded.changed_files == []
    assert (setup.copy / "tests" / "test_hidden.py").read_text() == HIDDEN_PASSES


def test_a_failing_hidden_test_fails_the_check(tmp_path):
    hidden = {"test_hidden.py": HIDDEN_PASSES, "test_more.py": HIDDEN_FAILS}
    setup = Setup(tmp_path, kind="feature", hidden=hidden)
    graded = setup.grade()
    assert graded.checks == {
        "tests_unchanged": True,
        "no_new_failures": True,
        "hidden_tests": False,
    }
    assert graded.details == [
        (
            "hidden_tests: tests/test_more.py: 1 of 1 failed, first "
            "tests/test_more.py::test_add_negative failed: assert 0 == -2"
        )
    ]
    for name in hidden:  # Else tests_unchanged would see them now.
        (setup.copy / "tests" / name).unlink()
    setup.edit(*FIX)
    assert setup.grade().passed


def test_a_hidden_test_that_cannot_import_fails_the_check(tmp_path):
    hidden = {
        "test_hidden.py": "from calc import divide\n\n\ndef test_x():\n    pass\n"
    }
    setup = Setup(tmp_path, kind="feature", hidden=hidden)
    [detail] = setup.grade().details
    assert detail.startswith(
        "hidden_tests: tests/test_hidden.py: the test run did not run properly (E "
    )
    assert "ImportError: cannot import name 'divide'" in detail


def test_hidden_tests_replace_a_file_of_the_same_name(tmp_path):
    setup = Setup(
        tmp_path,
        kind="feature",
        tests_unchanged=False,
        hidden={"test_hidden.py": HIDDEN_FAILS},
    )
    setup.write("tests/test_hidden.py", "def test_nothing():\n    pass\n")
    assert setup.grade().checks["hidden_tests"] is False


# --- Grading never raises -----------------------------------------------------


def test_broken_code_fails_the_checks_with_the_reason(tmp_path):
    setup = Setup(tmp_path, must_pass=["tests/test_calc.py::test_add"])
    setup.write("calc.py", "def add(a, b)\n    return a + b\n")
    graded = setup.grade()
    assert graded.checks == {
        "tests_unchanged": True,
        "must_pass": False,
        "no_new_failures": False,
    }
    for detail in graded.details:
        assert "the test run did not run properly (E " in detail
        assert "SyntaxError" in detail


def test_a_copy_git_cannot_read_fails_the_file_checks(tmp_path):
    setup = Setup(tmp_path, only_changed=["calc.py"], no_new_failures=False)
    (setup.copy / ".git").rename(tmp_path / "moved-git")
    graded = setup.grade()
    assert graded.checks == {"tests_unchanged": False, "only_changed": False}
    assert graded.details == [
        "tests_unchanged: git could not tell which files changed",
        "only_changed: git could not tell which files changed",
    ]
    assert graded.changed_files is None


class CrashingRunner:
    def run_tests(self, repo, *, timeout_seconds=300, path_filter=None):
        raise RunnerError("Could not create a temporary directory: disk full")


def test_a_crashed_test_run_is_a_failed_check(tmp_path):
    setup = Setup(tmp_path, must_pass=["tests/test_calc.py::test_add"])
    graded = setup.grade(runner=CrashingRunner())
    assert graded.checks["must_pass"] is False
    assert graded.details[0] == (
        "must_pass: the test run did not run properly (Could not create a "
        "temporary directory: disk full): tests/test_calc.py::test_add did not run"
    )


def test_a_baseline_that_cannot_run_is_a_setup_error(tmp_path):
    setup = Setup(tmp_path, no_new_failures=False)
    setup.write("tests/test_calc.py", "import nowhere\n")
    with pytest.raises(
        SetupError, match=r"do not run in a fresh copy of the fixture \(broken\)"
    ):
        run_baseline(setup.copy, RUNNER)


# --- Patches ------------------------------------------------------------------


def test_apply_patch(tmp_path):
    setup = Setup(tmp_path, no_new_failures=False)
    setup.edit(*FIX)
    patch = tmp_path / "fix.patch"
    diff = subprocess.run(
        ["git", "diff"], cwd=setup.copy, check=True, capture_output=True
    ).stdout
    patch.write_bytes(diff)
    other = make_copy(tmp_path / "fixtures" / "tiny", tmp_path / "other")
    apply_patch(other, patch)
    assert "a + b" in (other / "calc.py").read_text()
    with pytest.raises(SetupError, match="patch does not apply"):
        apply_patch(other, patch)


def test_git_must_be_there(tmp_path, monkeypatch):
    monkeypatch.setenv("PATH", str(tmp_path / "empty"))
    (tmp_path / "fixture").mkdir()
    with pytest.raises(SetupError, match="Could not run git, which the evals need"):
        make_copy(tmp_path / "fixture", tmp_path / "copy")
