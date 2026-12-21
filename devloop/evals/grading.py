"""Grade a run: check the working copy, its tests and the final answer.

Grading never raises because of what the agent did. A test run that crashed
or a copy that git cannot read is a failed check, and its detail says why.
"""

import fnmatch
import re
import shutil
from dataclasses import dataclass
from pathlib import Path

from devloop.contracts import CaseResult, RunnerError, RunResult
from devloop.evals.tasks import Task
from devloop.evals.workdir import SetupError, changed_files
from devloop.runner import SubprocessRunner

TEST_TIMEOUT_SECONDS = 300

_MAX_LISTED = 3
_MAX_DETAIL_CHARS = 300
_MAX_OUTPUT_LINES = 3
_NO_GIT = "git could not tell which files changed"
_EXCEPTION = re.compile(r"E\s+[\w.]*(?:Error|Exception)\b")


def run_baseline(repo: Path, runner: SubprocessRunner) -> RunResult:
    """Run the tests on a fresh copy, to know which pass before the agent starts.

    Raises SetupError if they do not run to the end, as when pytest is not
    installed: then no run could be graded.
    """
    result = _run_tests(runner, repo)
    if result.status != "completed":
        lines = [line for line in result.output.splitlines() if line.strip()]
        tail = "\n".join(lines[-_MAX_OUTPUT_LINES:])
        raise SetupError(
            f"The tests do not run in a fresh copy of the fixture "
            f"({result.status}):\n{tail}"
        )
    return result


@dataclass(frozen=True)
class Grade:
    """passed is True if every check holds.

    checks holds each check that the task sets, in the order they ran, and
    details one line for each that failed. changed_files are the paths the
    run changed, before the hidden tests were copied in, or None if git could
    not tell.
    """

    passed: bool
    checks: dict[str, bool]
    details: list[str]
    changed_files: list[str] | None = None


def grade(
    task: Task,
    copy_dir: Path,
    baseline: RunResult,
    final_answer: str,
    runner: SubprocessRunner,
) -> Grade:
    """Grade the run that left copy_dir as it is.

    baseline is the test run on the fresh copy, before the agent started.
    final_answer is the agent's last reply. The tests run at most once, and
    only if a check needs them; the hidden tests run last.
    """
    spec = task.checks
    checks: dict[str, bool] = {}
    details: list[str] = []

    def check(name: str, problem: str | None) -> None:
        checks[name] = problem is None
        if problem is not None:
            details.append(_one_line(f"{name}: {problem}"))

    changed = changed_files(copy_dir)
    if spec.tests_unchanged:
        check("tests_unchanged", _tests_unchanged(changed))
    if spec.only_changed is not None:
        check("only_changed", _only_changed(changed, spec.only_changed))
    if spec.no_changes:
        check("no_changes", _no_changes(changed))
    if spec.must_pass or spec.no_new_failures:
        after = _run_tests(runner, copy_dir)
        if spec.must_pass:
            check("must_pass", _must_pass(after, spec.must_pass))
        if spec.no_new_failures:
            check("no_new_failures", _no_new_failures(baseline, after))
    if spec.answer_contains:
        check("answer_contains", _answer_contains(final_answer, spec.answer_contains))
    if spec.hidden_tests:
        # Last, so that the hidden files are not counted as changed tests.
        check("hidden_tests", _hidden_tests(task, copy_dir, runner))
    return Grade(all(checks.values()), checks, details, changed)


# --- Files --------------------------------------------------------------------


def _tests_unchanged(changed: list[str] | None) -> str | None:
    if changed is None:
        return _NO_GIT
    touched = [path for path in changed if path.startswith("tests/")]
    return f"{_listing(touched)} under tests/ changed" if touched else None


def _only_changed(changed: list[str] | None, globs: list[str]) -> str | None:
    if changed is None:
        return _NO_GIT
    outside = [
        path
        for path in changed
        if not any(fnmatch.fnmatchcase(path, glob) for glob in globs)
    ]
    if not outside:
        return None
    return f"{_listing(outside)} changed, but only {', '.join(globs)} may change"


def _no_changes(changed: list[str] | None) -> str | None:
    if changed is None:
        return _NO_GIT
    return f"{_listing(changed)} changed, but nothing may change" if changed else None


# --- Tests --------------------------------------------------------------------


def _run_tests(
    runner: SubprocessRunner, repo: Path, path_filter: str | None = None
) -> RunResult:
    try:
        return runner.run_tests(
            repo, timeout_seconds=TEST_TIMEOUT_SECONDS, path_filter=path_filter
        )
    except RunnerError as exc:
        return RunResult(status="broken", output=str(exc))


def _must_pass(after: RunResult, wanted: list[str]) -> str | None:
    problems = []
    for test_id in wanted:
        cases = [case for case in after.cases if _same_test(case.id, test_id)]
        failed = [case for case in cases if case.outcome != "passed"]
        if not cases:
            problems.append(f"{test_id} did not run")
        elif failed:
            problems.append(_describe(failed[0], test_id))
    if not problems:
        return None
    listed = "; ".join(problems[:_MAX_LISTED])
    if len(problems) > _MAX_LISTED:
        listed += f"; and {len(problems) - _MAX_LISTED} more"
    return _after_suite_problem(after, listed)


def _no_new_failures(baseline: RunResult, after: RunResult) -> str | None:
    outcomes = {case.id: case.outcome for case in after.cases}
    broken = [
        case.id
        for case in baseline.cases
        if case.outcome == "passed" and outcomes.get(case.id) != "passed"
    ]
    if not broken:
        return None
    return _after_suite_problem(after, f"{_listing(broken)} passed before, not after")


def _same_test(case_id: str, wanted: str) -> bool:
    """Whether a test the runner reported is the wanted one.

    The ids may differ in leading folders, if pytest ran from another root
    folder. A wanted id without parameters covers each parametrized case.
    """
    if "[" not in wanted:
        path, sep, name = case_id.rpartition("::")
        case_id = path + sep + name.split("[", 1)[0]
    return (
        case_id == wanted
        or case_id.endswith("/" + wanted)
        or wanted.endswith("/" + case_id)
    )


def _hidden_tests(task: Task, repo: Path, runner: SubprocessRunner) -> str | None:
    tests = repo / "tests"
    try:
        tests.mkdir(exist_ok=True)
        for source in task.files.hidden:
            shutil.copyfile(source, tests / source.name)
    except OSError as exc:
        return f"could not copy them into tests/: {exc.strerror or exc}"
    problems = []
    for source in task.files.hidden:
        name = f"tests/{source.name}"
        result = _run_tests(runner, repo, path_filter=name)
        if result.succeeded:
            continue
        suite = _suite_problem(result)
        if suite is not None:
            problems.append(f"{name}: {suite}")
        elif result.failures:
            failed = f"{len(result.failures)} of {len(result.cases)} failed"
            problems.append(f"{name}: {failed}, first {_describe(result.failures[0])}")
        else:
            problems.append(f"{name}: no test passed")
    return "; ".join(problems) or None


def _describe(case: CaseResult, test_id: str | None = None) -> str:
    message = case.message.strip().splitlines()
    reason = f": {message[0]}" if message else ""
    return f"{test_id or case.id} {case.outcome}{reason}"


def _suite_problem(result: RunResult) -> str | None:
    """What went wrong with a whole test run, or None if it ran to the end."""
    if result.status == "completed":
        return None
    what = "timed out" if result.status == "timed_out" else "did not run properly"
    lines = [line.strip() for line in result.output.splitlines() if line.strip()]
    # pytest's lines with the error, best the one that names the exception,
    # like "E   ImportError: ...".
    errors = [line for line in lines if line.startswith(("E ", "ERROR"))]
    exceptions = [line for line in errors if _EXCEPTION.match(line)]
    shown = exceptions or errors or lines[-1:]
    return f"the test run {what} ({shown[0]})" if shown else f"the test run {what}"


def _after_suite_problem(result: RunResult, problem: str) -> str:
    suite = _suite_problem(result)
    return f"{suite}: {problem}" if suite else problem


# --- Answer -------------------------------------------------------------------


def _answer_contains(answer: str, phrases: list[str]) -> str | None:
    text = answer.casefold()
    missing = [phrase for phrase in phrases if phrase.casefold() not in text]
    if not missing:
        return None
    quoted = ", ".join(repr(phrase) for phrase in missing)
    if not answer.strip():
        return f"the final answer is empty, so it lacks {quoted}"
    return f"the final answer does not mention {quoted}"


# --- Text ---------------------------------------------------------------------


def _listing(paths: list[str]) -> str:
    shown = ", ".join(paths[:_MAX_LISTED])
    if len(paths) > _MAX_LISTED:
        shown += f" and {len(paths) - _MAX_LISTED} more"
    return shown


def _one_line(text: str) -> str:
    text = " ".join(text.split())
    if len(text) <= _MAX_DETAIL_CHARS:
        return text
    return text[: _MAX_DETAIL_CHARS - 1] + "…"
