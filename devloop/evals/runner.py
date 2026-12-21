"""Run the agent once on a task, in a fresh copy of its fixture, and grade the run."""

import os
import shutil
import sys
import tempfile
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from devloop.contracts import ModelReplied, RunFinished, StepStarted
from devloop.evals import PROJECT_DIR
from devloop.evals.grading import grade, run_baseline
from devloop.evals.tasks import Difficulty, Kind, Task
from devloop.evals.workdir import SetupError, make_copy
from devloop.fileutil import count
from devloop.process import ProcessError, run_command
from devloop.runner import SubprocessRunner
from devloop.transcript import TranscriptError, list_runs, load_transcript

# How much of the agent's output a result keeps when the agent left no
# transcript to explain what happened.
_MAX_OUTPUT_LINES = 3


class Variant(BaseModel):
    """One way to run the agent: a name, and the options devloop gets for it."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
    flags: list[str] = []


class TaskResult(BaseModel):
    """One run of the agent on a task, and its grade.

    status is the agent's RunStatus from its transcript, or "unfinished" if the
    transcript has no end, "no_transcript", "unreadable", or "skipped" for a
    run that never started. steps and tokens come from the transcript, and are
    0 without one. duration_s is how long the agent ran. transcript is the
    copy of it in the results, and workdir the kept copy of the fixture as
    the run left it, with the hidden tests added; None if not kept.
    """

    model_config = ConfigDict(extra="forbid")

    task_id: str
    kind: Kind
    difficulty: Difficulty
    variant: str
    repeat: int
    passed: bool
    checks: dict[str, bool] = {}
    details: list[str] = []
    status: str
    exit_code: int | None = None
    timed_out: bool = False
    steps: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    duration_s: float = 0.0
    changed_files: list[str] = []
    transcript: Path | None = None
    workdir: Path | None = None

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    @property
    def skipped(self) -> bool:
        return self.status == "skipped"


def run_name(task_id: str, variant: str, repeat: int) -> str:
    """The folder in the results for one run."""
    return f"{task_id}_{variant}_{repeat}"


def run_task(
    task: Task,
    *,
    repeat: int,
    variant: Variant,
    agent_cmd: Sequence[str] | None = None,
    timeout_s: float = 600,
    keep_failed: bool = True,
    keep_passed: bool = False,
    out_dir: Path,
    runner: SubprocessRunner | None = None,
) -> TaskResult:
    """Run the agent on the task in a temporary copy of its fixture, and grade it.

    The tests run on the fresh copy first, to know which passed before. The
    agent is this Python's devloop, given the variant's flags, unless
    agent_cmd is another command, in whose arguments {repo} is replaced by
    the copy and {prompt} by the task's prompt. It gets this process's
    environment, API keys included, and is stopped after timeout_s seconds.

    The run's transcript is copied to out_dir/<run_name>/transcript.jsonl.
    The copy is kept there as workdir if the run failed and keep_failed is
    set, or it passed and keep_passed is set.

    Raises SetupError if the copy cannot be made, its tests do not run before
    the agent starts, or the agent cannot be started: then no run can pass.
    """
    runner = runner or SubprocessRunner()
    run_dir = out_dir / run_name(task.id, variant.name, repeat)
    with tempfile.TemporaryDirectory(
        prefix="devloop-eval-", ignore_cleanup_errors=True
    ) as temp:
        copy = make_copy(task.files.fixture, Path(temp) / task.fixture)
        baseline = run_baseline(copy, runner)
        command = agent_command(task, variant, copy, agent_cmd)
        start = time.monotonic()
        try:
            process = run_command(
                command,
                cwd=copy,
                timeout=timeout_s,
                shell=False,
                env=_agent_environment(),
                keep_secrets=True,
            )
        except ProcessError as exc:
            raise SetupError(f"Could not start the agent: {exc}") from exc
        duration = time.monotonic() - start

        agent = _read_run(copy)
        graded = grade(task, copy, baseline, agent.answer, runner)
        checks: dict[str, bool] = {}
        details: list[str] = []
        if process.timed_out:
            checks["finished_in_time"] = False
            details.append(f"finished_in_time: stopped after {timeout_s:g} s")
        if agent.path is None:
            details.append(_no_transcript(process.exit_code, process.output))
        checks.update(graded.checks)
        details.extend(graded.details)
        passed = graded.passed and not process.timed_out

        transcript: Path | None = None
        workdir: Path | None = None
        if agent.path is not None:
            transcript = _keep(agent.path, run_dir / "transcript.jsonl", details)
        if keep_passed if passed else keep_failed:
            workdir = _keep(copy, run_dir / "workdir", details)

    return TaskResult(
        task_id=task.id,
        kind=task.kind,
        difficulty=task.difficulty,
        variant=variant.name,
        repeat=repeat,
        passed=passed,
        checks=checks,
        details=details,
        status=agent.status,
        exit_code=process.exit_code,
        timed_out=process.timed_out,
        steps=agent.steps,
        input_tokens=agent.input_tokens,
        output_tokens=agent.output_tokens,
        duration_s=round(duration, 3),
        changed_files=graded.changed_files or [],
        transcript=transcript,
        workdir=workdir,
    )


def skipped_result(
    task: Task, variant: Variant, repeat: int, reason: str
) -> TaskResult:
    """The result for a run that never started, with the reason as its detail."""
    return TaskResult(
        task_id=task.id,
        kind=task.kind,
        difficulty=task.difficulty,
        variant=variant.name,
        repeat=repeat,
        passed=False,
        details=[reason],
        status="skipped",
    )


def agent_command(
    task: Task, variant: Variant, repo: Path, agent_cmd: Sequence[str] | None = None
) -> list[str]:
    """The command that runs the agent on the task in repo."""
    if agent_cmd is None:
        return [
            sys.executable,
            *("-m", "devloop", "--yes", "-C", str(repo)),
            *("--max-steps", str(task.max_steps)),
            *variant.flags,
            task.prompt,
        ]
    return [
        arg.replace("{repo}", str(repo)).replace("{prompt}", task.prompt)
        for arg in agent_cmd
    ]


def _agent_environment() -> dict[str, str]:
    """Let the agent import this devloop, even if it is not installed."""
    path = os.environ.get("PYTHONPATH")
    return {"PYTHONPATH": os.pathsep.join(filter(None, [str(PROJECT_DIR), path]))}


# --- The agent's transcript ---------------------------------------------------


@dataclass(frozen=True)
class _AgentRun:
    """What the transcript of the run says. path is None if there is none."""

    status: str
    steps: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    answer: str = ""
    path: Path | None = None


def _read_run(repo: Path) -> _AgentRun:
    """Read the newest transcript in repo.

    The answer is the run's summary, or else its last reply with text. A run
    that did not finish is counted up to where its transcript ends.
    """
    runs = list_runs(repo)
    if not runs:
        return _AgentRun("no_transcript")
    path = runs[0].path
    try:
        transcript = load_transcript(path)
    except TranscriptError:
        return _AgentRun("unreadable", path=path)
    steps = input_tokens = output_tokens = 0
    answer = ""
    for _, event in transcript.events:
        if isinstance(event, StepStarted):
            steps = max(steps, event.step)
        elif isinstance(event, ModelReplied):
            input_tokens += event.response.usage.input_tokens
            output_tokens += event.response.usage.output_tokens
            answer = event.response.message.content.strip() or answer
        elif isinstance(event, RunFinished):
            usage = event.usage
            return _AgentRun(
                event.status,
                event.steps,
                usage.input_tokens,
                usage.output_tokens,
                event.summary.strip() or answer,
                path,
            )
    return _AgentRun("unfinished", steps, input_tokens, output_tokens, answer, path)


def _no_transcript(exit_code: int | None, output: str) -> str:
    """The detail for an agent that left no transcript, with its last output."""
    ended = "was stopped" if exit_code is None else f"exited with code {exit_code}"
    tail = " ".join(_tail(output).split())
    return f"agent: {ended} and wrote no transcript" + (f": {tail}" if tail else "")


def _tail(output: str) -> str:
    lines = [line for line in output.strip().splitlines() if line.strip()]
    return "\n".join(lines[-_MAX_OUTPUT_LINES:])


def _keep(source: Path, dest: Path, details: list[str]) -> Path | None:
    """Copy a file, or a working copy, into the results, and return the copy.

    A working copy is kept without its .agent folder: the transcript in it is
    kept on its own, and its long name could make a path too long for Windows.
    If copying fails, add a detail that says why and return None.
    """
    try:
        dest.parent.mkdir(parents=True, exist_ok=True)
        if source.is_dir():
            shutil.copytree(source, dest, symlinks=True, ignore=_without_agent(source))
        else:
            shutil.copyfile(source, dest)
    except shutil.Error as exc:  # Some files of a folder could not be copied.
        failures = exc.args[0]
        reason = failures[0][2] if failures else exc
        details.append(
            f"results: {count(len(failures), 'file', 'files')} of {source.name} "
            f"could not be kept, the first because: {reason}"
        )
        return dest
    except OSError as exc:
        details.append(f"results: could not keep {source.name}: {exc}")
        return None
    return dest


def _without_agent(root: Path) -> Callable[[str, list[str]], list[str]]:
    """A filter for shutil.copytree that leaves out root/.agent."""
    return lambda folder, names: [".agent"] if Path(folder) == root else []
