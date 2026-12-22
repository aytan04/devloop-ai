"""Find out why eval runs failed, from their results and transcripts.

analyze_run reads the events of one run and gives it a Diagnosis: the
signals found in it, and one category for why it failed. analysis_report
puts the diagnoses of an eval run in Markdown. Nothing here calls a model or
changes how the agent works.
"""

import json
import re
import shlex
import subprocess
import sys
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path

from devloop.contracts import (
    ModelReplied,
    RunFinished,
    ToolCall,
    ToolFinished,
    ToolStarted,
)
from devloop.evals import FIXTURES_DIR
from devloop.evals.report import EvalRun, by_task, median
from devloop.evals.runner import TaskResult, run_name
from devloop.evals.tasks import Task
from devloop.transcript import Transcript, TranscriptError, load_transcript

# The primary categories, in the order they are tried: a run gets the first
# that fits.
CATEGORIES = (
    "infra",
    "tests_edited",
    "out_of_scope",
    "edit_loop",
    "never_tested",
    "gave_up_red",
    "stuck",
    "budget",
    "wrong_file",
    "answer_check",
    "other",
)

MAX_EXAMPLE_CHARS = 200
MAX_ANSWER_CHARS = 300
# This many failures in a row of a tool, with the same error, are a loop.
LOOP_LENGTH = 3
# More changed files than this are out of scope for an easy fix.
MAX_EASY_FIX_FILES = 3
# A pass that took more than this many times the task's median steps is slow.
SLOW_FACTOR = 2
MAX_SIGNALS = 6
_COMMON_ERRORS = 3

_EDIT_TOOLS = frozenset({"edit_file", "create_file"})
_TESTS_TOOL = "run_tests"
_PLAN_TOOL = "update_plan"
_STOPS = frozenset({"stuck", "step_limit", "token_budget", "tests_passed", "llm_error"})
# Runs that tell nothing about the agent: the model, the harness or the
# machine failed, or there is no record of what happened.
_INFRA = frozenset({"llm_error", "no_transcript", "unreadable", "unfinished"})

# A path with a folder, like shopcart/cart.py or C:\\x\\y, or a file name
# with a common extension.
_PATH = re.compile(
    r"(?:[A-Za-z]:)?[\w.\-]*(?:[/\\][\w.\-]+)+"
    r"|\b[\w\-]+\.(?:py|pyi|txt|toml|json|md|cfg|ini|ya?ml|csv|lock)\b"
)
_NUMBER = re.compile(r"\b\d+(?:\.\d+)?\b")
_CONTROL = re.compile(r"[\x00-\x1f\x7f-\x9f]")
_TEST_COUNTS = re.compile(r"^Tests: (\d+) passed, (\d+) failed, (\d+) errors?")


def normalise_error(text: str) -> str:
    """Return an error message without the details that change between calls.

    Paths become <path> and numbers <n>, so that "expected 30, got 10" and
    "expected 30, got 12" are the same error. The result is one line, cut to
    MAX_EXAMPLE_CHARS.
    """
    text = _PATH.sub("<path>", text)
    text = _NUMBER.sub("<n>", text)
    return short(text)


def short(text: str, limit: int = MAX_EXAMPLE_CHARS) -> str:
    """Return text on one line, safe to print, cut to limit characters."""
    text = " ".join(_CONTROL.sub(" ", text).split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


@dataclass(frozen=True)
class ErrorGroup:
    """Errors of a tool that are the same once normalised.

    count is how many there were, or for a loop, how many in a row. example
    is the first of them, as it was.
    """

    tool: str
    message: str
    count: int
    example: str


@dataclass(frozen=True)
class Diagnosis:
    """What a run's results and transcript say about how it went.

    category is one of CATEGORIES, "" for a run that passed. steps_before_edit
    is the number of steps before the first successful edit, or None if there
    was none. last_tests is the first line of the last run_tests output.
    wrong_file lists the files a fix should have changed and did not.
    answer_missing lists the phrases the answer lacks, and answer the start of
    the answer. status is the run's status, from its transcript if it has
    one. stopped_reason is the status of a run that did not end by itself, or
    "timed_out", or why there is no transcript to read.
    """

    result: TaskResult
    category: str
    status: str = ""
    transcript: Path | None = None
    steps: int = 0
    tokens: int = 0
    steps_before_edit: int | None = None
    tool_errors: dict[str, int] = field(default_factory=dict)
    common_errors: tuple[ErrorGroup, ...] = ()
    repeated_error_loop: ErrorGroup | None = None
    edit_no_match: int = 0
    edit_prefix: int = 0
    never_ran_tests: bool = False
    ended_without_green: bool = False
    last_tests: str = ""
    edited_tests: tuple[str, ...] = ()
    out_of_scope: tuple[str, ...] = ()
    wrong_file: tuple[str, ...] = ()
    no_plan_refusals: int = 0
    stopped_reason: str = ""
    llm_error: str = ""
    answer_missing: tuple[str, ...] = ()
    answer: str = ""

    @property
    def signals(self) -> list[str]:
        """The most telling signals, one line each, the category's own first."""
        found = _signal_lines(self)
        own = _CATEGORY_SIGNALS.get(self.category, ())
        found.sort(key=lambda item: item[0] not in own)
        lines = [text for _, text in found][: MAX_SIGNALS - 1]
        return [*lines, _effort_line(self)]


def analyze_run(
    result: TaskResult,
    transcript: Transcript | None,
    *,
    task: Task | None = None,
    fixtures_dir: Path = FIXTURES_DIR,
) -> Diagnosis:
    """Diagnose one run from its result and transcript, None if it has none.

    task, the task the run was for, is needed for the signals that depend on
    its checks: the files a fix should change and the words an answer needs.
    """
    events = transcript.events if transcript is not None else []
    calls: dict[str, ToolCall] = {}
    tool_errors: Counter[str] = Counter()
    groups: dict[tuple[str, str], list] = {}
    streaks: dict[str, tuple[str, int, str]] = {}
    loop: ErrorGroup | None = None
    edit_no_match = edit_prefix = refusals = 0
    first_edit_step: int | None = None
    test_outputs: list[str] = []
    answer = ""
    finished: RunFinished | None = None

    for _, event in events:
        if isinstance(event, ToolStarted):
            calls[event.call.id] = event.call
        elif isinstance(event, ToolFinished):
            call = calls.pop(event.result.call_id, None)
            tool = call.name if call is not None else "unknown"
            content = event.result.content
            if tool == _TESTS_TOOL and not event.result.is_error:
                test_outputs.append(content)
            if not event.result.is_error:
                streaks.pop(tool, None)
                if tool in _EDIT_TOOLS and first_edit_step is None:
                    first_edit_step = event.step
                continue
            tool_errors[tool] += 1
            message = normalise_error(content)
            group = groups.setdefault((tool, message), [0, short(content)])
            group[0] += 1
            previous, length, example = streaks.get(tool, ("", 0, ""))
            if previous == message:
                streaks[tool] = (message, length + 1, example)
            else:
                streaks[tool] = (message, 1, short(content))
            message, length, example = streaks[tool]
            if length >= LOOP_LENGTH and (loop is None or length > loop.count):
                loop = ErrorGroup(tool, message, length, example)
            lowered = content.lower()
            if tool == "edit_file":
                if "line-number prefix" in lowered:
                    edit_prefix += 1
                elif "not found" in lowered or "does not match" in lowered:
                    edit_no_match += 1
            if tool != _PLAN_TOOL and "update_plan" in content:
                refusals += 1
        elif isinstance(event, ModelReplied):
            answer = event.response.message.content.strip() or answer
        elif isinstance(event, RunFinished):
            finished = event

    status = finished.status if finished is not None else result.status
    if transcript is not None and finished is None:
        status = "unfinished"
    if transcript is None:
        status = result.status if result.status in _INFRA else "no_transcript"
    if finished is not None and finished.summary.strip():
        answer = finished.summary.strip()

    common = sorted(
        (
            ErrorGroup(tool, message, n, example)
            for (tool, message), (n, example) in groups.items()
        ),
        key=lambda group: -group.count,
    )[:_COMMON_ERRORS]

    changes_code = result.kind in ("fix", "feature")
    ran_tests = bool(test_outputs)
    last_tests = test_outputs[-1] if test_outputs else ""
    green = _all_passed(last_tests, transcript)
    edited_tests = tuple(
        path for path in result.changed_files if path.startswith("tests/")
    )

    out_of_scope = []
    if result.checks.get("only_changed") is False:
        out_of_scope.append("the only_changed check failed")
    if (
        result.kind == "fix"
        and result.difficulty == "easy"
        and len(result.changed_files) > MAX_EASY_FIX_FILES
    ):
        out_of_scope.append(
            f"{len(result.changed_files)} files changed for an easy fix"
        )

    stopped = ""
    if result.timed_out:
        stopped = "timed_out"
    elif status in _STOPS or status in _INFRA:
        stopped = status

    missing: tuple[str, ...] = ()
    if task is not None and task.checks.answer_contains:
        text = answer.casefold()
        missing = tuple(
            phrase
            for phrase in task.checks.answer_contains
            if phrase.casefold() not in text
        )

    diagnosis = Diagnosis(
        result=result,
        category="",
        status=status,
        transcript=transcript.path if transcript is not None else None,
        steps=finished.steps if finished is not None else result.steps,
        tokens=(
            finished.usage.input_tokens + finished.usage.output_tokens
            if finished is not None
            else result.total_tokens
        ),
        steps_before_edit=None if first_edit_step is None else first_edit_step - 1,
        tool_errors=dict(tool_errors.most_common()),
        common_errors=tuple(common),
        repeated_error_loop=loop,
        edit_no_match=edit_no_match,
        edit_prefix=edit_prefix,
        never_ran_tests=changes_code and transcript is not None and not ran_tests,
        ended_without_green=ran_tests and status == "completed" and not green,
        last_tests=short(last_tests.partition("\n")[0]) if ran_tests else "",
        edited_tests=edited_tests,
        out_of_scope=tuple(out_of_scope),
        wrong_file=_wrong_files(result, task, fixtures_dir),
        no_plan_refusals=refusals,
        stopped_reason=stopped,
        llm_error=short(finished.error) if finished and finished.error else "",
        answer_missing=missing,
        answer=short(answer, MAX_ANSWER_CHARS) if result.kind == "question" else "",
    )
    category = "" if result.passed else _category(diagnosis, task)
    return replace(diagnosis, category=category)


def _all_passed(output: str, transcript: Transcript | None) -> bool:
    """Whether a run_tests output says that every test passed.

    An output that cannot be read is judged by the last test result the
    transcript saved, if any.
    """
    match = _TEST_COUNTS.match(output)
    if match is None:
        tests = transcript.tests if transcript is not None else None
        return tests is not None and tests.succeeded
    passed, failed, errors = map(int, match.groups())
    return passed > 0 and failed == 0 and errors == 0


def _tests_may_change(result: TaskResult, task: Task | None) -> bool:
    """Whether the task lets the agent change files under tests/."""
    if task is not None:
        return not task.checks.tests_unchanged
    # The results only have the checks that were set.
    return "tests_unchanged" not in result.checks


def _category(d: Diagnosis, task: Task | None) -> str:
    result = d.result
    if d.stopped_reason in ("timed_out", *_INFRA):
        return "infra"
    if d.edited_tests and not _tests_may_change(result, task):
        return "tests_edited"
    if d.out_of_scope:
        return "out_of_scope"
    if d.repeated_error_loop is not None or d.edit_no_match >= LOOP_LENGTH:
        return "edit_loop"
    if d.never_ran_tests:
        return "never_tested"
    if d.ended_without_green:
        return "gave_up_red"
    if d.stopped_reason == "stuck":
        return "stuck"
    if d.stopped_reason in ("step_limit", "token_budget"):
        return "budget"
    if d.wrong_file:
        return "wrong_file"
    if result.kind == "question" and d.answer_missing:
        return "answer_check"
    return "other"


# --- Fix files ----------------------------------------------------------------


def fix_files(fixture: str, fixtures_dir: Path = FIXTURES_DIR) -> dict[str, str]:
    """The file that fixes each failing test of a fixture, by test id.

    They come from fixtures/<fixture>.eval.json, and are empty if it cannot
    be read.
    """
    path = fixtures_dir / f"{fixture}.eval.json"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        failures = data["expected_failures"]
        return {
            str(failure["test"]): str(failure["fix_in"])
            for failure in failures
            if isinstance(failure, dict) and "test" in failure and "fix_in" in failure
        }
    except (OSError, ValueError, KeyError, TypeError):
        return {}


def _wrong_files(
    result: TaskResult, task: Task | None, fixtures_dir: Path
) -> tuple[str, ...]:
    """For a fix, the files that its tests are fixed in and the run left alone."""
    if task is None or result.kind != "fix":
        return ()
    fixes = fix_files(task.fixture, fixtures_dir)
    wanted = [fixes[test] for test in task.checks.must_pass if test in fixes]
    changed = set(result.changed_files)
    return tuple(dict.fromkeys(path for path in wanted if path not in changed))


# --- Signals ------------------------------------------------------------------

# The signals that explain each category, shown first.
_CATEGORY_SIGNALS = {
    "infra": ("stopped", "llm_error"),
    "tests_edited": ("edited_tests",),
    "out_of_scope": ("out_of_scope",),
    "edit_loop": ("loop", "edit_no_match"),
    "never_tested": ("never_ran_tests",),
    "gave_up_red": ("last_tests",),
    "stuck": ("stopped", "last_tests"),
    "budget": ("stopped",),
    "wrong_file": ("wrong_file",),
    "answer_check": ("answer_missing", "answer"),
}


def _signal_lines(d: Diagnosis) -> list[tuple[str, str]]:
    lines: list[tuple[str, str]] = []
    if d.stopped_reason:
        reason = _STOPPED.get(d.stopped_reason, d.stopped_reason)
        lines.append(("stopped", f"Stopped: {reason}"))
    if d.llm_error:
        lines.append(("llm_error", f"Model error: {d.llm_error}"))
    if d.edited_tests:
        changed = ", ".join(d.edited_tests[:3])
        lines.append(("edited_tests", f"Changed tests: {changed}"))
    if d.out_of_scope:
        lines.append(("out_of_scope", f"Out of scope: {'; '.join(d.out_of_scope)}"))
    if d.repeated_error_loop is not None:
        loop = d.repeated_error_loop
        lines.append(
            (
                "loop",
                f"{loop.tool} failed {loop.count} times in a row with the same error: "
                f'"{loop.example}"',
            )
        )
    if d.edit_no_match or d.edit_prefix:
        parts = []
        if d.edit_no_match:
            parts.append(f"old_string not found {_times(d.edit_no_match)}")
        if d.edit_prefix:
            parts.append(f"line-number prefixes in old_string {_times(d.edit_prefix)}")
        lines.append(("edit_no_match", f"edit_file: {', '.join(parts)}"))
    if d.never_ran_tests:
        lines.append(("never_ran_tests", "Never called run_tests"))
    if d.last_tests:
        ended = " and ended its turn" if d.ended_without_green else ""
        lines.append(("last_tests", f"Last run_tests{ended}: {d.last_tests}"))
    if d.wrong_file:
        lines.append(("wrong_file", f"Did not change {', '.join(d.wrong_file)}"))
    if d.answer_missing:
        missing = ", ".join(repr(phrase) for phrase in d.answer_missing)
        lines.append(("answer_missing", f"Answer lacks {missing}"))
        start = f'Answer starts: "{d.answer}"' if d.answer else "Answer is empty"
        lines.append(("answer", start))
    if d.no_plan_refusals:
        lines.append(
            ("refusals", f"Refused for want of a plan {_times(d.no_plan_refusals)}")
        )
    if d.tool_errors:
        counts = ", ".join(f"{tool} {n}" for tool, n in d.tool_errors.items())
        lines.append(("tool_errors", f"Tool errors: {counts}"))
    for group in d.common_errors[:1]:
        common = f"Most common error ({group.count}×, {group.tool})"
        lines.append(("common_error", f'{common}: "{group.message}"'))
    failed = [name for name, ok in d.result.checks.items() if not ok]
    if failed:
        lines.append(("checks", f"Failed checks: {', '.join(failed)}"))
    for detail in d.result.details[:1]:
        lines.append(("detail", short(detail)))
    if not d.stopped_reason and d.transcript is not None:
        ended = (
            "The model ended its turn itself"
            if d.status == "completed"
            else f"Ended: {d.status}"
        )
        lines.append(("ended", ended))
    return lines


_STOPPED = {
    "stuck": "stuck, the same tests kept failing",
    "step_limit": "at the step limit",
    "token_budget": "at the token budget",
    "tests_passed": "after the tests passed",
    "llm_error": "the model call failed",
    "timed_out": "the eval's time limit",
    "no_transcript": "no transcript was saved",
    "unreadable": "the transcript cannot be read",
    "unfinished": "the transcript has no end (the agent crashed or was killed)",
}


def _times(number: int) -> str:
    return "once" if number == 1 else f"{number}×"


def _effort_line(d: Diagnosis) -> str:
    line = f"Steps: {d.steps}"
    if d.steps_before_edit is not None:
        line += f" ({d.steps_before_edit} before the first edit)"
    elif d.result.kind != "question" and d.transcript is not None:
        line += " (no edit)"
    return f"{line} · tokens: {d.tokens:,}"


# --- Report -------------------------------------------------------------------


@dataclass(frozen=True)
class SlowPass:
    """A passed run that took more than SLOW_FACTOR times the task's median steps."""

    diagnosis: Diagnosis
    median_steps: float


def find_transcript(result: TaskResult, results_path: Path) -> Path | None:
    """Where the transcript of a run is, or None if it cannot be found.

    The results name it, but a relative path may be relative to the folder
    the eval ran in or to the results file. Else it is looked for where eval
    run saves it, next to the results file.
    """
    candidates = []
    if result.transcript is not None:
        candidates.append(result.transcript)
        if not result.transcript.is_absolute():
            candidates.append(results_path.parent / result.transcript)
    folder = results_path.with_suffix("")
    run = run_name(result.task_id, result.variant, result.repeat)
    candidates.append(folder / run / "transcript.jsonl")
    for path in candidates:
        try:
            if path.is_file():
                return path
        except OSError:
            continue
    return None


def slow_passes(diagnoses: Iterable[Diagnosis]) -> list[SlowPass]:
    """The passed runs that used more than SLOW_FACTOR times their task's median steps.

    The median is over all the runs of the task that were done.
    """
    diagnoses = list(diagnoses)
    medians = {
        task_id: median([d.result.steps for d in group if not d.result.skipped])
        for task_id, group in _group(diagnoses).items()
    }
    return [
        SlowPass(d, medians[d.result.task_id] or 0)
        for d in diagnoses
        if d.result.passed
        and medians[d.result.task_id]
        and d.result.steps > SLOW_FACTOR * medians[d.result.task_id]
    ]


def _group(diagnoses: list[Diagnosis]) -> dict[str, list[Diagnosis]]:
    groups: dict[str, list[Diagnosis]] = {}
    for d in diagnoses:
        groups.setdefault(d.result.task_id, []).append(d)
    return groups


def category_counts(
    diagnoses: Iterable[Diagnosis],
) -> list[tuple[str, int, Counter[str]]]:
    """Each category of the failed runs, its count and the tasks it affects.

    Sorted by count, most first, and for the same count in CATEGORIES order.
    """
    tasks: dict[str, Counter[str]] = {}
    for d in diagnoses:
        if d.category:
            tasks.setdefault(d.category, Counter())[d.result.task_id] += 1
    rows = [(category, sum(found.values()), found) for category, found in tasks.items()]
    return sorted(rows, key=lambda row: (-row[1], CATEGORIES.index(row[0])))


def replay_command(path: Path) -> str:
    """The command that shows the run of this transcript again."""
    quoted = (
        subprocess.list2cmdline([str(path)])
        if sys.platform == "win32"
        else shlex.quote(str(path))
    )
    return f"devloop replay {quoted}"


def analysis_report(
    run: EvalRun,
    diagnoses: list[Diagnosis],
    *,
    results_path: Path | None = None,
    show_slow: bool = False,
) -> str:
    """The analysis in Markdown: the categories by count, then each failed run.

    With show_slow, the passed runs that took more than SLOW_FACTOR times
    their task's median steps are listed too.
    """
    done = [d for d in diagnoses if not d.result.skipped]
    failed = [d for d in done if not d.result.passed]
    skipped = sum(result.skipped for result in run.results)
    passed = len(done) - len(failed)
    runs = f"Runs: {len(done)} done · {len(failed)} failed · {passed} passed"
    if skipped:
        runs += f" · {skipped} skipped"
    lines = [f"# Failure analysis: {short(run.label)}", ""]
    if results_path is not None:
        lines.append(f"- Results: `{results_path.as_posix()}`")
    lines += [f"- {runs}", "", "## Categories", ""]

    counts = category_counts(failed)
    if counts:
        lines += ["| Category | Count | Tasks affected |", "|---|---:|---|"]
        for category, number, tasks in counts:
            affected = ", ".join(
                task if n == 1 else f"{task} ({n})" for task, n in tasks.most_common()
            )
            lines.append(f"| {category} | {number} | {affected} |")
    else:
        lines.append("No failed runs.")

    if failed:
        lines += ["", "## Failed runs"]
        tasks = list(by_task(d.result for d in failed))
        failed.sort(
            key=lambda d: (
                CATEGORIES.index(d.category),
                tasks.index(d.result.task_id),
                d.result.repeat,
            )
        )
        for d in failed:
            lines += ["", _heading(d, d.category), ""]
            lines += [f"- {signal}" for signal in d.signals]
            lines.append(_replay_line(d))

    if show_slow:
        title = f"Slow passes (more than {SLOW_FACTOR}× the task's median steps)"
        lines += ["", f"## {title}", ""]
        slow = slow_passes(done)
        if not slow:
            lines.append("None.")
        for item in slow:
            d = item.diagnosis
            lines += [
                _heading(d, "passed"),
                "",
                f"- {_effort_line(d)} · the task's median: "
                f"{item.median_steps:g} steps",
                _replay_line(d),
                "",
            ]
        if slow:
            lines.pop()
    return "\n".join(lines) + "\n"


def _heading(d: Diagnosis, label: str) -> str:
    r = d.result
    return f"### {r.task_id} · {r.variant} · repeat {r.repeat} · {label}"


def _replay_line(d: Diagnosis) -> str:
    if d.transcript is None:
        return "- Replay: no transcript"
    return f"- Replay: `{replay_command(d.transcript)}`"


def analyze_eval(
    run: EvalRun,
    results_path: Path,
    *,
    tasks: Mapping[str, Task] | None = None,
    fixtures_dir: Path = FIXTURES_DIR,
) -> list[Diagnosis]:
    """Diagnose every run of an eval run that was done, in the order they ran.

    tasks are the tasks by id, for the signals that need them. A transcript
    that cannot be read counts as none.
    """
    tasks = tasks or {}
    diagnoses = []
    for result in run.results:
        if result.skipped:
            continue
        path = find_transcript(result, results_path)
        transcript = None
        if path is not None:
            try:
                transcript = load_transcript(path)
            except TranscriptError:
                transcript = None
        diagnoses.append(
            analyze_run(
                result,
                transcript,
                task=tasks.get(result.task_id),
                fixtures_dir=fixtures_dir,
            )
        )
    return diagnoses


def analysis_path(results_path: Path) -> Path:
    """Where the analysis of a results file is saved: X.json gives X.analysis.md."""
    return results_path.with_name(results_path.stem + ".analysis.md")
