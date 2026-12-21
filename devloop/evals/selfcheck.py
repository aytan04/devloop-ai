"""Check the tasks themselves, without the agent or a model.

A task that an untouched copy passes cannot tell a finished job from one never
started, and a task that its reference solution fails cannot be passed at
all. Either way, its results would mean nothing.
"""

from dataclasses import dataclass
from pathlib import Path

from devloop.contracts import RunResult
from devloop.evals.grading import Grade, grade, run_baseline
from devloop.evals.tasks import Task
from devloop.evals.workdir import SetupError, apply_patch, make_copy
from devloop.runner import SubprocessRunner


@dataclass(frozen=True)
class TaskCheck:
    """How a task graded an untouched copy of its fixture, with an empty answer,
    and a copy with its reference solution and reference answer."""

    task: Task
    untouched: Grade
    reference: Grade

    @property
    def ok(self) -> bool:
        return not self.untouched.passed and self.reference.passed

    @property
    def problems(self) -> list[str]:
        """Why the task misbehaves, one line each. Empty if it is ok."""
        problems = []
        if self.untouched.passed:
            problems.append(
                "an untouched copy with an empty answer passes, so the checks "
                "cannot tell that nothing was done"
            )
        if not self.reference.passed:
            problems += [f"reference: {line}" for line in self.reference.details]
        return problems


def fixture_baseline(
    fixture: Path, work_dir: Path, runner: SubprocessRunner | None = None
) -> RunResult:
    """Run the tests on a fresh copy of a fixture, made in work_dir.

    Raises SetupError if they do not run to the end.
    """
    copy = make_copy(fixture, work_dir / "baseline")
    return run_baseline(copy, runner or SubprocessRunner())


def check_task(
    task: Task,
    work_dir: Path,
    *,
    baseline: RunResult,
    runner: SubprocessRunner | None = None,
) -> TaskCheck:
    """Grade the task on two copies of its fixture, made in work_dir.

    baseline is the test run on a fresh copy, from fixture_baseline.
    """
    runner = runner or SubprocessRunner()
    untouched = make_copy(task.files.fixture, work_dir / "untouched")
    first = grade(task, untouched, baseline, "", runner)
    solved = make_copy(task.files.fixture, work_dir / "reference")
    if task.files.solution is not None:
        try:
            apply_patch(solved, task.files.solution)
        except SetupError as exc:
            detail = " ".join(f"solution_applies: {exc}".split())
            failed = Grade(False, {"solution_applies": False}, [detail])
            return TaskCheck(task, first, failed)
    second = grade(task, solved, baseline, task.reference_answer or "", runner)
    return TaskCheck(task, first, second)
