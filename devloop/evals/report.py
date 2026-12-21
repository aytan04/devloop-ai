"""Save the results of an eval run, and summarize and compare them in Markdown."""

import statistics
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from pydantic import BaseModel, ConfigDict, ValidationError

from devloop.evals import PROJECT_DIR
from devloop.evals.runner import TaskResult, Variant
from devloop.evals.workdir import SetupError, git
from devloop.fileutil import count
from devloop.transcript import slug

SUMMARY_COLUMNS = ("Task", "Passed", "Steps", "Tokens", "Time")
COMPARE_COLUMNS = (
    *("Task", "Passed A", "Passed B", "Δ"),
    *("Steps A", "Steps B", "Δ"),
    *("Tokens A", "Tokens B", "Δ"),
)

# Like 2026-12-22T14-03-11: Windows allows no ":" in file names.
_NAME_TIME = "%Y-%m-%dT%H-%M-%S"
_NONE = "–"


class ReportError(Exception):
    """A results file cannot be read. The message names it and says why."""


class EvalRun(BaseModel):
    """An eval run: its settings, and the result of each run of a task.

    model is the model devloop uses unless a variant sets another, and empty
    if agent_cmd ran instead of devloop. stopped says why the eval ended
    before all its runs were done, or is empty.
    """

    model_config = ConfigDict(extra="forbid")

    started_at: datetime
    label: str
    devloop_version: str
    git_commit: str
    model: str
    agent_cmd: list[str] | None = None
    variants: list[Variant]
    repeats: int
    stopped: str = ""
    results: list[TaskResult] = []


def devloop_commit() -> str:
    """The commit that the devloop checkout is at, or "unknown"."""
    try:
        commit = git(PROJECT_DIR, "rev-parse", "--short", "HEAD", raw=True)
    except SetupError:
        return "unknown"
    return commit.strip() or "unknown"


# --- Files --------------------------------------------------------------------


@dataclass(frozen=True)
class ResultFiles:
    """Where an eval run is saved. folder holds the transcripts and kept copies."""

    json: Path
    markdown: Path
    folder: Path


def result_files(results_dir: Path, started_at: datetime, label: str) -> ResultFiles:
    """Name the files of an eval run after its start and label.

    A number is added to the name if files of that name exist already.
    """
    base = f"{started_at:{_NAME_TIME}}_{slug(label)}"
    name, number = base, 1
    while any(
        (results_dir / f"{name}{suffix}").exists() for suffix in (".json", ".md", "")
    ):
        number += 1
        name = f"{base}-{number}"
    return ResultFiles(
        results_dir / f"{name}.json", results_dir / f"{name}.md", results_dir / name
    )


def save_run(run: EvalRun, files: ResultFiles) -> None:
    """Write the run as JSON, and its summary as Markdown next to it."""
    files.json.parent.mkdir(parents=True, exist_ok=True)
    files.json.write_text(run.model_dump_json(indent=2) + "\n", encoding="utf-8")
    summary = summarize(run, relative_to=files.markdown.parent)
    files.markdown.write_text(summary, encoding="utf-8")


def load_run(path: Path) -> EvalRun:
    """Read the JSON results of an eval run. Raises ReportError if it cannot."""
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        reason = exc.strerror or type(exc).__name__
        raise ReportError(f"Could not read {path}: {reason}.") from exc
    except UnicodeDecodeError as exc:
        raise ReportError(f"{path} is not a text file.") from exc
    try:
        return EvalRun.model_validate_json(text)
    except ValidationError as exc:
        error = exc.errors()[0]
        where = ".".join(map(str, error["loc"]))
        problem = f"{where}: {error['msg']}" if where else error["msg"]
        raise ReportError(
            f"{path} is not the results of devloop eval run ({problem})."
        ) from None


# --- Numbers ------------------------------------------------------------------


@dataclass(frozen=True)
class Stats:
    """The runs of a group that were done, and how many were skipped."""

    runs: int
    passes: int
    skipped: int
    steps: list[int]
    tokens: list[int]
    times: list[float]

    @property
    def pass_rate(self) -> float | None:
        return self.passes / self.runs if self.runs else None


def stats(results: Iterable[TaskResult]) -> Stats:
    results = list(results)
    done = [result for result in results if not result.skipped]
    return Stats(
        runs=len(done),
        passes=sum(result.passed for result in done),
        skipped=len(results) - len(done),
        steps=[result.steps for result in done],
        tokens=[result.total_tokens for result in done],
        times=[result.duration_s for result in done],
    )


def median(values: list[int] | list[float]) -> float | None:
    return statistics.median(values) if values else None


def mean(values: list[int] | list[float]) -> float | None:
    return statistics.fmean(values) if values else None


def by_task(results: Iterable[TaskResult]) -> dict[str, list[TaskResult]]:
    """The results of each task, in the order the tasks first appear."""
    groups: dict[str, list[TaskResult]] = {}
    for result in results:
        groups.setdefault(result.task_id, []).append(result)
    return groups


# --- Summary ------------------------------------------------------------------


def summary_rows(results: list[TaskResult]) -> tuple[list[list[str]], list[str]]:
    """A variant's summary table: one row per task, and the totals row.

    A task's steps, tokens and time are medians over its runs.
    """
    rows = []
    for task_id, group in by_task(results).items():
        task = stats(group)
        rows.append(
            [
                task_id,
                _passes(task),
                _number(median(task.steps)),
                _number(median(task.tokens), whole=True),
                format_duration(median(task.times)),
            ]
        )
    total = stats(results)
    tokens = [
        f"mean {_number(mean(total.tokens), whole=True)}",
        f"median {_number(median(total.tokens), whole=True)}",
        f"total {_number(sum(total.tokens))}",
    ]
    totals = [
        "All tasks",
        _passes(total, rate=True),
        f"mean {_number(mean(total.steps))} · median {_number(median(total.steps))}",
        " · ".join(tokens),
        f"total {format_duration(sum(total.times))}",
    ]
    return rows, totals


def summarize(run: EvalRun, *, relative_to: Path | None = None) -> str:
    """The run's summary in Markdown: a table per variant, then the failures.

    Paths inside relative_to are shown relative to it.
    """
    total = stats(run.results)
    started = run.started_at.strftime("%Y-%m-%d %H:%M:%S %z").rstrip()
    agent = (
        f"Agent: `{' '.join(run.agent_cmd)}`"
        if run.agent_cmd
        else f"Model: {run.model}"
    )
    done = f"Runs: {total.runs + total.skipped} · {total.runs} done"
    if total.skipped:
        done += f" · {total.skipped} skipped"
        if run.stopped:
            done += f" ({run.stopped})"
    lines = [
        f"# devloop eval: {run.label}",
        "",
        f"- Started: {started}",
        f"- devloop {run.devloop_version}, commit {run.git_commit}",
        f"- {agent}",
        f"- Repeats: {run.repeats}",
        f"- {done}",
    ]
    for variant in run.variants:
        flags = " ".join(variant.flags)
        lines += [
            "",
            f"## Variant {variant.name}",
            "",
            f"Flags: `{flags}`" if flags else "Flags: none",
            "",
        ]
        results = [result for result in run.results if result.variant == variant.name]
        lines += _markdown_table(SUMMARY_COLUMNS, *summary_rows(results))
        lines += ["", "Steps, tokens and time of a task are medians over its runs."]

    lines += ["", "## Failures", ""]
    failed = [
        result for result in run.results if not result.passed and not result.skipped
    ]
    for result in failed:
        lines.append(
            f"- **{result.task_id}** · {result.variant} · repeat {result.repeat} · "
            f"{result.status} · {count(result.steps, 'step', 'steps')}"
        )
        lines += [f"  - {detail}" for detail in result.details]
        for name, path in (
            ("Transcript", result.transcript),
            ("Working copy", result.workdir),
        ):
            if path is not None:
                lines.append(f"  - {name}: `{_shown(path, relative_to)}`")
    if not failed:
        lines.append("None.")
    return "\n".join(lines) + "\n"


# --- Comparison ---------------------------------------------------------------


def compare_rows(a: EvalRun, b: EvalRun) -> tuple[list[list[str]], list[str]]:
    """The comparison table of two runs: one row per task, and the totals row.

    The runs of every variant of a task count together. Δ is B minus A.
    """
    tasks_a, tasks_b = by_task(a.results), by_task(b.results)
    rows = []
    for task_id in [*tasks_a, *(task for task in tasks_b if task not in tasks_a)]:
        rows.append(
            [task_id, *_compared(tasks_a.get(task_id, []), tasks_b.get(task_id, []))]
        )
    return rows, ["All tasks", *_compared(a.results, b.results)]


def compare(a: EvalRun, b: EvalRun) -> str:
    """Compare two eval runs per task, in a Markdown table with a totals row."""
    lines = [
        f"- A: {_describe_run(a)}",
        f"- B: {_describe_run(b)}",
        "",
        *_markdown_table(COMPARE_COLUMNS, *compare_rows(a, b)),
        "",
        "Steps and tokens are medians over the runs. Δ is B minus A.",
    ]
    return "\n".join(lines) + "\n"


def _compared(a: list[TaskResult], b: list[TaskResult]) -> list[str]:
    first, second = stats(a), stats(b)
    cells = [_passes(first, rate=True), _passes(second, rate=True)]
    if first.pass_rate is None or second.pass_rate is None:
        cells.append(_NONE)
    else:
        points = 100 * (second.pass_rate - first.pass_rate)
        cells.append(f"{_signed(points, whole=True)} pp")
    for values, whole in (
        ((first.steps, second.steps), False),
        ((first.tokens, second.tokens), True),
    ):
        before, after = median(values[0]), median(values[1])
        delta = _NONE
        if before is not None and after is not None:
            delta = _signed(after - before, whole=whole)
        cells += [_number(before, whole=whole), _number(after, whole=whole), delta]
    return cells


def _describe_run(run: EvalRun) -> str:
    started = run.started_at.strftime("%Y-%m-%d %H:%M")
    return f"{run.label}, started {started}, commit {run.git_commit}"


# --- Formatting ---------------------------------------------------------------


def _markdown_table(
    header: Iterable[str], rows: list[list[str]], totals: list[str]
) -> list[str]:
    header = list(header)
    lines = [
        "| " + " | ".join(header) + " |",
        "|" + "|".join(["---", *["---:"] * (len(header) - 1)]) + "|",
    ]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    lines.append("| " + " | ".join(f"**{cell}**" for cell in totals) + " |")
    return lines


def _passes(group: Stats, *, rate: bool = False) -> str:
    text = f"{group.passes}/{group.runs}"
    if rate and group.pass_rate is not None:
        text += f" ({group.pass_rate:.0%})"
    if group.skipped:
        text += f", {group.skipped} skipped"
    return text


def _number(value: float | None, *, whole: bool = False) -> str:
    if value is None:
        return _NONE
    if whole or value == int(value):
        return f"{value:,.0f}"
    return f"{value:,.1f}"


def _signed(value: float, *, whole: bool = False) -> str:
    if round(value, 0 if whole else 1) == 0:
        return "0"
    if whole or value == int(value):
        return f"{value:+,.0f}"
    return f"{value:+,.1f}"


def format_duration(seconds: float | None) -> str:
    if seconds is None:
        return _NONE
    if seconds < 60:
        return f"{seconds:.1f} s"
    minutes, rest = divmod(round(seconds), 60)
    if minutes < 60:
        return f"{minutes}m {rest:02d}s"
    hours, minutes = divmod(minutes, 60)
    return f"{hours}h {minutes:02d}m"


def _shown(path: Path, relative_to: Path | None) -> str:
    if relative_to is not None and path.is_relative_to(relative_to):
        path = path.relative_to(relative_to)
    return path.as_posix()
