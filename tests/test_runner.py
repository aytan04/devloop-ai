import json
import shlex
import shutil
import subprocess
import sys
import tempfile
import textwrap
import time
from pathlib import Path

import pytest

from devloop.contracts import RunnerError
from devloop.runner import SubprocessRunner

PROJECT = Path(__file__).resolve().parent.parent
SAMPLE_REPO = PROJECT / "fixtures" / "sample_repo"


def shell_quote(argument):
    if sys.platform == "win32":
        return subprocess.list2cmdline([argument])
    return shlex.quote(argument)


PYTHON = shell_quote(sys.executable)

PASSING = """\
def test_one():
    assert 1 + 1 == 2


class TestGroup:
    def test_two(self):
        assert "a".upper() == "A"
"""


def project(tmp_path, files):
    """Create a small pytest project with the given test files."""
    root = tmp_path / "repo"
    root.mkdir()
    (root / "pyproject.toml").write_text("[tool.pytest.ini_options]\n")
    for name, text in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(textwrap.dedent(text))
    return root


def snapshot(root):
    """Return every path under root, with the bytes of the files."""
    return {
        path.relative_to(root).as_posix(): path.read_bytes() if path.is_file() else None
        for path in root.rglob("*")
    }


def test_passing_suite(tmp_path):
    repo = project(tmp_path, {"tests/test_math.py": PASSING})
    result = SubprocessRunner().run_tests(repo)

    assert result.status == "completed"
    assert result.succeeded
    assert sorted(case.id for case in result.cases) == [
        "tests/test_math.py::TestGroup::test_two",
        "tests/test_math.py::test_one",
    ]
    assert "2 passed" in result.output


def test_failing_test_is_reported_with_its_message(tmp_path):
    code = PASSING + "\n\ndef test_broken():\n    total = 1\n    assert total == 2\n"
    repo = project(tmp_path, {"tests/test_math.py": code})
    result = SubprocessRunner().run_tests(repo)

    assert result.status == "completed"
    assert not result.succeeded
    [failure] = result.failures
    assert failure.id == "tests/test_math.py::test_broken"
    assert failure.outcome == "failed"
    assert "assert 1 == 2" in failure.message
    assert len(failure.message) <= 2_000


def test_parametrized_skipped_and_setup_errors(tmp_path):
    code = """\
        import pytest

        @pytest.mark.parametrize("value", [1, "a b"])
        def test_param(value):
            pass

        @pytest.mark.skip(reason="not today")
        def test_skipped():
            pass

        @pytest.fixture
        def broken():
            raise RuntimeError("fixture boom")

        def test_uses_broken(broken):
            pass
    """
    repo = project(tmp_path, {"tests/unit/test_kinds.py": code})
    result = SubprocessRunner().run_tests(repo)

    assert result.status == "completed"
    outcomes = {case.id: case.outcome for case in result.cases}
    assert outcomes == {
        "tests/unit/test_kinds.py::test_param[1]": "passed",
        "tests/unit/test_kinds.py::test_param[a b]": "passed",
        "tests/unit/test_kinds.py::test_skipped": "skipped",
        "tests/unit/test_kinds.py::test_uses_broken": "error",
    }
    [error] = result.failures
    assert "fixture boom" in error.message


def test_import_error_in_a_test_file_is_broken(tmp_path):
    repo = project(
        tmp_path,
        {
            "tests/test_math.py": PASSING,
            "tests/test_bad.py": "import no_such_module_xyz\n",
        },
    )
    result = SubprocessRunner().run_tests(repo)

    assert result.status == "broken"
    assert not result.succeeded
    [error] = result.failures
    assert (error.id, error.outcome) == ("tests/test_bad.py", "error")
    assert "no_such_module_xyz" in error.message
    assert result.output.endswith(
        "pytest exited with code 2: the run was interrupted, often by errors "
        "while collecting tests."
    )


def test_no_tests_is_broken(tmp_path):
    repo = project(tmp_path, {"src/app.py": "X = 1\n"})
    result = SubprocessRunner().run_tests(repo)

    assert result.status == "broken"
    assert result.cases == ()
    assert result.output.endswith("pytest exited with code 5: no tests were collected.")


def test_endless_test_times_out(tmp_path):
    repo = project(
        tmp_path,
        {"tests/test_loop.py": "def test_loop():\n    while True:\n        pass\n"},
    )
    start = time.monotonic()
    result = SubprocessRunner().run_tests(repo, timeout_seconds=3)

    assert time.monotonic() - start < 20
    assert result.status == "timed_out"
    assert not result.succeeded


def test_repo_is_left_unchanged(tmp_path, monkeypatch):
    repo = project(tmp_path, {"tests/test_math.py": PASSING, "app.py": "X = 1\n"})
    (repo / "tests" / "test_app.py").write_text(
        "from app import X\n\ndef test_x():\n    assert X == 1\n"
    )
    (repo / "pyproject.toml").write_text(
        '[tool.pytest.ini_options]\npythonpath = ["."]\n'
    )
    reports = tmp_path / "temp"
    reports.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(reports))
    before = snapshot(repo)

    result = SubprocessRunner().run_tests(repo)

    assert result.succeeded
    # No JUnit report, .pytest_cache or __pycache__ in the repo.
    assert snapshot(repo) == before
    # The report went to a temporary directory, which was removed.
    assert list(reports.iterdir()) == []


def test_command_that_is_not_pytest(tmp_path):
    repo = project(tmp_path, {})
    failing = f"{PYTHON} -c \"import sys; print('boom happened'); sys.exit(1)\""
    result = SubprocessRunner(failing).run_tests(repo)

    assert result.status == "completed"
    [case] = result.cases
    assert (case.id, case.outcome) == ("test_command", "failed")
    assert "exited with code 1" in case.message
    assert "boom happened" in case.message

    passing = f'{PYTHON} -c "print(1)"'
    result = SubprocessRunner(passing).run_tests(repo)
    assert result.succeeded
    assert [(c.id, c.outcome) for c in result.cases] == [("test_command", "passed")]


def test_command_that_runs_pytest_gets_a_report(tmp_path):
    repo = project(tmp_path, {"tests/test_math.py": PASSING})
    before = snapshot(repo)
    result = SubprocessRunner(f"{PYTHON} -m pytest").run_tests(repo)

    assert result.status == "completed"
    assert len(result.cases) == 2
    assert snapshot(repo) == before


def test_pytest_that_writes_no_report_is_broken(tmp_path):
    # Looks like pytest, but exits 0 without running anything.
    repo = project(tmp_path, {"tests/test_math.py": PASSING})
    result = SubprocessRunner(f'{PYTHON} -c "import sys" -m pytest').run_tests(repo)

    assert result.status == "broken"
    assert "wrote no report" in result.output


def test_path_filter_runs_only_the_selected_tests(tmp_path):
    repo = project(
        tmp_path,
        {
            "tests/test_math.py": PASSING,
            "tests/test_other.py": "def test_other():\n    assert False\n",
        },
    )
    runner = SubprocessRunner()
    result = runner.run_tests(repo, path_filter="tests/test_math.py::TestGroup")
    assert [case.id for case in result.cases] == [
        "tests/test_math.py::TestGroup::test_two"
    ]
    result = runner.run_tests(repo, path_filter="tests/test_other.py")
    assert [case.id for case in result.failures] == ["tests/test_other.py::test_other"]


def test_path_filter_needs_the_default_command(tmp_path):
    with pytest.raises(ValueError, match="path_filter"):
        SubprocessRunner("make test").run_tests(tmp_path, path_filter="tests")


def test_command_that_cannot_start_is_broken(tmp_path):
    result = SubprocessRunner().run_tests(tmp_path / "missing")
    assert result.status == "broken"
    assert "not a directory" in result.output


def test_runner_failure_raises_runner_error(tmp_path, monkeypatch):
    def fail(*args, **kwargs):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(tempfile, "TemporaryDirectory", fail)
    with pytest.raises(RunnerError, match="No space left"):
        SubprocessRunner().run_tests(tmp_path)


def test_sample_repo_fails_where_the_answer_key_says(tmp_path):
    repo = shutil.copytree(SAMPLE_REPO, tmp_path / "sample_repo")
    key = json.loads((PROJECT / "fixtures" / "sample_repo.eval.json").read_text())
    result = SubprocessRunner().run_tests(repo)

    assert result.status == "completed"
    assert {case.id for case in result.failures} == {
        failure["test"] for failure in key["expected_failures"]
    }
    assert all(case.outcome == "failed" for case in result.failures)
    assert sum(case.outcome == "passed" for case in result.cases) == 15
