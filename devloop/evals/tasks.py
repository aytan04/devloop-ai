"""The eval tasks: one TOML file each in evals/tasks/, named after its id.

Next to the tasks folder, hidden/<id>/ holds a task's hidden tests, and
solutions/<id>.patch its reference solution: a diff against the fixture that
git apply can apply. Fix and feature tasks must have a solution. A question
has a reference_answer instead, so that devloop eval check-tasks can show
that the task can be passed.
"""

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PrivateAttr,
    StringConstraints,
    ValidationError,
)

from devloop.evals import FIXTURES_DIR, TASKS_DIR

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib

Kind = Literal["fix", "question", "feature"]
Difficulty = Literal["easy", "medium", "hard"]

_Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
# A file name that pytest collects, so a kept working copy runs it too.
_TestFile = Annotated[str, StringConstraints(pattern=r"^test_[A-Za-z0-9_]+\.py$")]


class TaskError(Exception):
    """A task, or a file it needs, is missing or invalid. The message names the file."""


class _Model(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Checks(_Model):
    """What a run must achieve to pass. Every check that is set must hold.

    must_pass: tests, by pytest node id, that must pass after the run.
    no_new_failures: every test that passed before the run still passes.
    tests_unchanged: no file under tests/ was changed, added or deleted.
    only_changed: if set, globs that every changed path must match.
    no_changes: no file was changed, added or deleted.
    answer_contains: phrases that the final answer must all contain, in any case.
    hidden_tests: files in evals/hidden/<id>/. After the other checks, they
        are copied into tests/ and run, and all their tests must pass.
    """

    must_pass: list[_Text] = []
    no_new_failures: bool = True
    tests_unchanged: bool = True
    only_changed: list[_Text] | None = None
    no_changes: bool = False
    answer_contains: list[_Text] = []
    hidden_tests: list[_TestFile] = []


@dataclass(frozen=True)
class TaskFiles:
    """Where load_task found the files of a task. The paths are absolute.

    fixture is the folder that each run works on a copy of, hidden the hidden
    tests in the order the task names them, and solution the reference patch,
    or None if the task has none.
    """

    source: Path
    fixture: Path
    hidden: tuple[Path, ...]
    solution: Path | None


class Task(_Model):
    id: str = Field(pattern=r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
    title: _Text
    kind: Kind
    difficulty: Difficulty
    # A folder in fixtures/.
    fixture: str = Field(default="sample_repo", pattern=r"^[A-Za-z0-9_-][\w.-]*$")
    prompt: _Text
    checks: Checks = Checks()
    # devloop run accepts from 1 to 100.
    max_steps: int = Field(default=25, ge=1, le=100)
    # An answer that passes the task, for devloop eval check-tasks.
    reference_answer: _Text | None = None

    _files: TaskFiles | None = PrivateAttr(default=None)

    @property
    def files(self) -> TaskFiles:
        """The task's files. Only tasks read by load_task know them."""
        if self._files is None:
            raise TaskError(f"Task {self.id} was not read from a file.")
        return self._files


def load_tasks(
    tasks_dir: Path = TASKS_DIR, *, fixtures_dir: Path = FIXTURES_DIR
) -> list[Task]:
    """Read every *.toml file in tasks_dir, and return the tasks sorted by id.

    Raises TaskError if there are none, or if one is invalid or misses a file.
    """
    if not tasks_dir.is_dir():
        raise TaskError(f"There is no tasks folder at {tasks_dir}.")
    paths = sorted(tasks_dir.glob("*.toml"))
    if not paths:
        raise TaskError(f"There are no tasks (*.toml files) in {tasks_dir}.")
    tasks = [load_task(path, fixtures_dir=fixtures_dir) for path in paths]
    return sorted(tasks, key=lambda task: task.id)


def load_task(path: Path, *, fixtures_dir: Path = FIXTURES_DIR) -> Task:
    """Read one task file.

    Raises TaskError naming the file if it is not valid, or if a file the
    task needs is missing: its fixture, a hidden test, or its solution.
    """
    try:
        with path.open("rb") as file:
            data = tomllib.load(file)
    except OSError as exc:
        reason = exc.strerror or type(exc).__name__
        raise TaskError(f"{path}: could not read it: {reason}.") from exc
    except (tomllib.TOMLDecodeError, UnicodeDecodeError) as exc:
        raise TaskError(f"{path}: invalid TOML: {exc}.") from exc
    try:
        task = Task.model_validate(data)
    except ValidationError as exc:
        raise TaskError(f"{path}: {_problems(exc)}") from None
    if task.id != path.stem:
        raise TaskError(
            f"{path}: the id is {task.id!r}, so the file must be named {task.id}.toml."
        )
    task._files = _find_files(path, task, fixtures_dir)
    return task


def _find_files(path: Path, task: Task, fixtures_dir: Path) -> TaskFiles:
    evals_dir = path.resolve().parent.parent
    fixture = (fixtures_dir / task.fixture).resolve()
    if not fixture.is_dir():
        raise TaskError(f"{path}: there is no fixture folder {fixture}.")

    hidden_dir = evals_dir / "hidden" / task.id
    hidden = tuple(hidden_dir / name for name in task.checks.hidden_tests)
    for file in hidden:
        if not file.is_file():
            raise TaskError(f"{path}: the hidden test {file} does not exist.")
        if (fixture / "tests" / file.name).exists():
            raise TaskError(
                f"{path}: the hidden test {file.name} would replace a test of "
                f"the fixture, {fixture / 'tests' / file.name}. Rename it."
            )

    patch = evals_dir / "solutions" / f"{task.id}.patch"
    solution = patch if patch.is_file() else None
    if solution is None and task.kind != "question":
        raise TaskError(
            f"{path}: a {task.kind} task needs a reference solution, {patch}."
        )
    if task.reference_answer is None and (
        task.kind == "question" or task.checks.answer_contains
    ):
        raise TaskError(
            f"{path}: the task checks the answer, so it needs a reference_answer."
        )
    return TaskFiles(path.resolve(), fixture, hidden, solution)


def _problems(exc: ValidationError) -> str:
    return "; ".join(
        f"{'.'.join(map(str, error['loc'])) or 'task'}: {error['msg']}"
        for error in exc.errors()
    )
