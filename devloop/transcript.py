"""Save the events of every run as a transcript, and read them back.

A transcript is a JSON Lines file in <repo>/.agent/runs/, named after the time
the run started and its task. The first line describes the run. Each line
after it holds one event, with the seconds since the run started:

    {"type": "meta", "schema": 1, "devloop_version": "0.1.0", "task": ...}
    {"t": 0.0, "event": {"type": "run_started", "task": "Fix the tests"}}
    {"t": 0.002, "event": {"type": "step_started", "step": 1}}

The run_finished line also holds what the final panel shows and the event
leaves out: the last test result as "tests", without its output, and, if old
tool outputs were trimmed, how many and the tokens saved as "context".

Before anything is written, values that look like secrets are replaced with
[REDACTED], and provider_data is left out of model replies.
"""

import json
import math
import os
import re
import secrets
import time
from collections.abc import Callable, Iterable, Mapping
from contextlib import suppress
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import IO, Any

from pydantic import TypeAdapter, ValidationError

from devloop import __version__
from devloop.contracts import Event, ModelReplied, RunFinished, RunResult
from devloop.process import is_secret
from devloop.stop import run_succeeded

SCHEMA_VERSION = 1
RUNS_DIR = Path(".agent") / "runs"
KEEP_RUNS = 50

REDACTED = "[REDACTED]"

# Shorter values of secret variables would match ordinary text.
MIN_SECRET_LENGTH = 8

_SLUG_LENGTH = 40
# Like 2026-12-19T13-47-05_fix-the-tests_3fa2.jsonl. Only files with such
# names are listed or deleted.
_NAME = re.compile(r"\d{4}-\d\d-\d\dT\d\d-\d\d-\d\d_[a-z0-9-]{1,40}_[0-9a-f]{4}\.jsonl")
_NAME_TIME = "%Y-%m-%dT%H-%M-%S"
_MAX_LISTED_MATCHES = 10

# Keys and tokens in well-known formats. A key must not follow a letter,
# digit, "_" or "-", so that names like "task-runner-configuration" are kept.
# A private key without its end line is hidden up to the end of the text.
_SECRET = re.compile(
    r"(?<![\w-])(?:AIza[0-9A-Za-z_\-]{35}"  # Google API key
    r"|sk-[A-Za-z0-9_\-]{20,}"  # OpenAI-style key
    r"|gh[pousr]_[A-Za-z0-9]{30,}"  # GitHub token
    r"|AKIA[0-9A-Z]{16})"  # AWS access key
    r"|-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----"
    r"(?:.*?-----END [A-Z0-9 ]*PRIVATE KEY-----|.*)",
    re.DOTALL,
)

_EVENT: TypeAdapter[Event] = TypeAdapter(Event)


class TranscriptError(Exception):
    """A transcript cannot be found or read. The message says why."""


# --- Writing ------------------------------------------------------------------


class TranscriptWriter:
    """Saves the events of one run in a new file in <repo_root>/.agent/runs/.

    Call it with every event of the run, and call close when the run is over,
    however it ended. A transcript must never stop a run: the first error is
    passed to on_error, and from then on the writer does nothing.

    meta holds the task and the settings of the run, for the first line.
    """

    def __init__(
        self,
        repo_root: Path,
        *,
        meta: Mapping[str, Any],
        on_error: Callable[[str], None] = lambda message: None,
        clock: Callable[[], float] = time.monotonic,
        now: Callable[[], datetime] = datetime.now,
    ):
        self._on_error = on_error
        self._clock = clock
        self._runs_dir = repo_root / RUNS_DIR
        self._path: Path | None = None
        self._file: IO[str] | None = None
        self._failed = False
        self._closed = False
        self._tests: RunResult | None = None
        self._context = (0, 0)
        try:
            # Read once: the environment does not change during a run.
            self._secrets = secret_values()
            self._start = clock()
            started = now()
            if started.tzinfo is None:
                started = started.astimezone()  # Local time, with its offset.
            clean = self._clean(dict(meta))
            task = clean.get("task", "")
            line = {
                "type": "meta",
                "schema": SCHEMA_VERSION,
                "devloop_version": __version__,
                "started_at": started.isoformat(),
                "task": task,
                "repo": self._clean(str(repo_root)),
            }
            line.update((key, value) for key, value in clean.items() if key not in line)

            _make_runs_dir(repo_root)
            name = f"{started:{_NAME_TIME}}_{slug(str(task))}_{secrets.token_hex(2)}"
            path = self._runs_dir / f"{name}.jsonl"
            # Lone surrogates, from file names that are not valid UTF-8, are
            # written as JSON escapes, so that they read back unchanged.
            self._file = path.open(
                "x", encoding="utf-8", errors="backslashreplace", newline="\n"
            )
            self._path = path
            self._write(line)
        except Exception as exc:  # noqa: BLE001
            self._fail(exc)

    @property
    def path(self) -> Path | None:
        """The transcript's file, or None if it could not be written."""
        return None if self._failed else self._path

    def set_test_result(self, result: RunResult | None) -> None:
        """Set the last test result, saved with run_finished. None if none ran."""
        self._tests = result

    def set_context_stats(self, trimmed_outputs: int, saved_tokens: int) -> None:
        """Set how many old outputs the run trimmed, saved with run_finished."""
        self._context = (trimmed_outputs, saved_tokens)

    def __call__(self, event: Event) -> None:
        if self._file is None:
            return
        try:
            data = event.model_dump(mode="json")
            if isinstance(event, ModelReplied):
                # Opaque content for the provider, such as thinking blocks.
                data["response"]["message"].pop("provider_data", None)
            line = {
                "t": round(self._clock() - self._start, 3),
                "event": self._clean(data),
            }
            if isinstance(event, RunFinished):
                if self._tests is not None:
                    tests = self._tests.model_dump(mode="json", exclude={"output"})
                    line["tests"] = self._clean(tests)
                trimmed, saved = self._context
                if trimmed:
                    context = {"trimmed_outputs": trimmed, "saved_tokens": saved}
                    line["context"] = context
            self._write(line)
        # Whatever goes wrong here must not stop the run.
        except Exception as exc:  # noqa: BLE001
            self._fail(exc)

    def close(self) -> None:
        """Close the file, and delete the oldest transcripts beyond KEEP_RUNS.

        Safe to call more than once.
        """
        if self._closed:
            return
        self._closed = True
        if self._file is not None:
            with suppress(OSError, ValueError):
                self._file.close()
            self._file = None
        _prune(self._runs_dir, keep=self._path)

    def _write(self, line: dict[str, Any]) -> None:
        assert self._file is not None
        self._file.write(json.dumps(line, ensure_ascii=False) + "\n")
        # Each line reaches the file at once, so a crash loses nothing.
        self._file.flush()

    def _clean(self, value: Any) -> Any:
        """Return a JSON value with the secrets in its strings replaced."""
        if isinstance(value, str):
            return redact(value, self._secrets)
        if isinstance(value, list):
            return [self._clean(item) for item in value]
        if isinstance(value, dict):
            return {key: self._clean(item) for key, item in value.items()}
        return value

    def _fail(self, exc: Exception) -> None:
        """Report the first error and stop writing."""
        if self._failed:
            return
        self._failed = True
        if self._file is not None:
            with suppress(OSError, ValueError):
                self._file.close()
            self._file = None
        with suppress(Exception):
            self._on_error(f"Could not save the transcript: {_describe(exc)}")


def slug(text: str) -> str:
    """Return text as a short part of a file name: a-z, 0-9 and single dashes."""
    words = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return words[:_SLUG_LENGTH].rstrip("-") or "run"


def _make_runs_dir(repo_root: Path) -> None:
    agent_dir = repo_root / RUNS_DIR.parent
    agent_dir.mkdir(exist_ok=True)
    # Like the one in .pytest_cache: git ignores the folder, this file
    # included, so runs never leave uncommitted changes.
    gitignore = agent_dir / ".gitignore"
    with (
        suppress(FileExistsError),
        gitignore.open("x", encoding="utf-8", newline="\n") as file,
    ):
        file.write("*\n")
    (repo_root / RUNS_DIR).mkdir(exist_ok=True)


def _prune(runs_dir: Path, keep: Path | None) -> None:
    """Delete all but the newest KEEP_RUNS transcripts, but never keep itself.

    Only files named like transcripts are deleted. Errors are ignored.
    """
    try:
        paths = sorted(
            (path for path in runs_dir.iterdir() if _is_transcript_name(path)),
            key=lambda path: path.name,
        )
    except OSError:
        return
    for path in paths[:-KEEP_RUNS]:
        if path != keep:
            with suppress(OSError):
                path.unlink()


def _is_transcript_name(path: Path) -> bool:
    return _NAME.fullmatch(path.name) is not None and _is_file(path)


def _is_file(path: Path) -> bool:
    # Before Python 3.14, is_file raises some errors, such as PermissionError.
    try:
        return path.is_file()
    except (OSError, ValueError):
        return False


def _describe(exc: Exception) -> str:
    if isinstance(exc, OSError):
        reason = exc.strerror or type(exc).__name__
        return f"{reason}: {exc.filename}" if exc.filename else reason
    return f"{type(exc).__name__}: {exc}" if str(exc) else type(exc).__name__


# --- Secrets ------------------------------------------------------------------


def secret_values(environ: Mapping[str, str] | None = None) -> tuple[str, ...]:
    """Return the values of the environment variables that commands never see.

    Values shorter than MIN_SECRET_LENGTH are left out. The longest come
    first, so that a value is hidden whole even if it contains another.
    """
    environ = os.environ if environ is None else environ
    values = {
        value.strip()
        for name, value in environ.items()
        if is_secret(name) and len(value.strip()) >= MIN_SECRET_LENGTH
    }
    return tuple(sorted(values, key=len, reverse=True))


def redact(text: str, values: Iterable[str] | None = None) -> str:
    """Return text with secrets replaced by [REDACTED].

    Secrets are the given values, by default those of secret_values(), and
    keys, tokens and private keys in well-known formats.
    """
    for value in secret_values() if values is None else values:
        text = text.replace(value, REDACTED)
    return _SECRET.sub(REDACTED, text)


# --- Reading ------------------------------------------------------------------


@dataclass(frozen=True)
class Transcript:
    """A transcript read back from its file.

    events holds each event with the seconds since the run started. skipped
    counts the lines that could not be read: invalid JSON, like a last line
    cut short by a crash, or events this version does not know. finished says
    whether the run's run_finished event is there. Saved with it are tests,
    the last test result or None, and trimmed_outputs and saved_tokens, how
    many old tool outputs were trimmed and the tokens that saved.
    """

    path: Path
    meta: dict[str, Any]
    events: list[tuple[float, Event]]
    skipped: int
    finished: bool
    tests: RunResult | None = None
    trimmed_outputs: int = 0
    saved_tokens: int = 0

    @property
    def started_at(self) -> datetime | None:
        """When the run started, or None if the transcript does not say."""
        return _parse_time(self.meta.get("started_at"))


@dataclass(frozen=True)
class RunSummary:
    """A run, as list_runs shows it.

    status is the run's RunStatus, "unfinished" if it has no run_finished
    event, or "unreadable" if the file is not a transcript this version can
    read. steps and total_tokens are None unless the run finished. succeeded
    says whether the run did its job, as its final panel shows it.
    """

    path: Path
    started_at: datetime | None
    task: str
    status: str
    steps: int | None
    total_tokens: int | None
    model: str
    succeeded: bool = False


def load_transcript(path: Path) -> Transcript:
    """Read a transcript.

    Raises TranscriptError if the file cannot be read, or is not a transcript
    of a schema this version knows. Lines that are not valid are skipped.
    """
    events: list[tuple[float, Event]] = []
    skipped = 0
    tests = None
    context = (0, 0)
    try:
        with path.open(encoding="utf-8", errors="replace") as file:
            meta = _read_meta(path, file.readline())
            for line in file:
                if not line.strip():
                    continue
                parsed = _parse_line(line)
                if parsed is None:
                    skipped += 1
                    continue
                t, event, extra = parsed
                if isinstance(event, RunFinished):
                    tests = _parse_tests(extra.get("tests"))
                    context = _parse_context(extra.get("context"))
                events.append((t, event))
    except OSError as exc:
        reason = exc.strerror or type(exc).__name__
        raise TranscriptError(f"Could not read {path}: {reason}.") from exc
    finished = any(isinstance(event, RunFinished) for _, event in events)
    return Transcript(path, meta, events, skipped, finished, tests, *context)


def list_runs(repo_root: Path) -> list[RunSummary]:
    """Return the runs saved in <repo_root>/.agent/runs, newest first."""
    try:
        paths = [p for p in (repo_root / RUNS_DIR).iterdir() if _is_transcript_name(p)]
    except OSError:
        return []  # The folder does not exist before the first run.
    runs = [_summarize(path) for path in paths]
    # The time in the name is only to the second, so started_at comes first.
    runs.sort(key=lambda run: (_timestamp(run.started_at), run.path.name), reverse=True)
    return runs


def _timestamp(value: datetime | None) -> float:
    return -math.inf if value is None else value.timestamp()


def find_run(repo_root: Path, ref: str) -> Path:
    """Return the transcript of the run that ref names.

    ref is "last" for the newest run, a number from list_runs (1 is the
    newest), the path of a file, or the start or any part of a file name in
    <repo_root>/.agent/runs. Raises TranscriptError if no run matches, or more
    than one does.
    """
    runs_dir = repo_root / RUNS_DIR
    runs = list_runs(repo_root)
    if ref == "last" or (ref.isascii() and ref.isdigit()):
        if not runs:
            raise TranscriptError(f"No runs yet in {runs_dir}.")
        number = 1 if ref == "last" else int(ref)
        if not 1 <= number <= len(runs):
            raise TranscriptError(
                f"There is no run {ref}: the runs are numbered from 1 to "
                f"{len(runs)}. See devloop runs."
            )
        return runs[number - 1].path
    if not ref.strip():
        raise TranscriptError(
            "Name a run: last, a number from devloop runs, or part of a file name."
        )
    for path in (Path(ref), repo_root / ref):
        if _is_file(path):
            return path
    if not runs:
        raise TranscriptError(f"No runs yet in {runs_dir}.")
    needle = ref.casefold()
    for matches in (
        [run for run in runs if run.path.name.casefold().startswith(needle)],
        [run for run in runs if needle in run.path.name.casefold()],
    ):
        if len(matches) == 1:
            return matches[0].path
        if matches:
            raise TranscriptError(_ambiguous(ref, [run.path.name for run in matches]))
    raise TranscriptError(f"No run in {runs_dir} matches '{ref}'. See devloop runs.")


def _ambiguous(ref: str, names: list[str]) -> str:
    shown = [f"  {name}" for name in names[:_MAX_LISTED_MATCHES]]
    if len(names) > len(shown):
        shown.append(f"  … and {len(names) - len(shown)} more")
    return "\n".join(
        [
            f"'{ref}' matches {len(names)} runs:",
            *shown,
            "Use more of the name, or the number from devloop runs.",
        ]
    )


def _read_meta(path: Path, line: str) -> dict[str, Any]:
    try:
        meta = json.loads(line)
    except (ValueError, RecursionError):
        meta = None
    schema = meta.get("schema") if isinstance(meta, dict) else None
    if (
        not isinstance(meta, dict)
        or meta.get("type") != "meta"
        or not isinstance(schema, int)
        or isinstance(schema, bool)
        or schema < 1
    ):
        raise TranscriptError(f"{path.name} is not a devloop transcript.")
    if schema > SCHEMA_VERSION:
        raise TranscriptError(
            f"{path.name} was made by a newer devloop (schema {schema}). "
            "Update devloop to read it."
        )
    return meta


def _parse_line(line: str) -> tuple[float, Event, dict[str, Any]] | None:
    """Return the time, the event and the whole line, or None if it is invalid."""
    try:
        data = json.loads(line)
    except (ValueError, RecursionError):
        return None
    if not isinstance(data, dict):
        return None
    t = data.get("t")
    if not isinstance(t, (int, float)) or isinstance(t, bool) or not math.isfinite(t):
        return None
    try:
        event = _EVENT.validate_python(data.get("event"))
    except ValidationError:
        return None
    return float(t), event, data


def _parse_tests(data: Any) -> RunResult | None:
    try:
        return None if data is None else RunResult.model_validate(data)
    except ValidationError:
        return None


def _parse_context(data: Any) -> tuple[int, int]:
    """Return the trimmed outputs and saved tokens, or zeros if not valid."""
    if isinstance(data, dict):
        trimmed, saved = data.get("trimmed_outputs"), data.get("saved_tokens")
        if isinstance(trimmed, int) and isinstance(saved, int):
            return trimmed, saved
    return 0, 0


def _summarize(path: Path) -> RunSummary:
    """Read the first line and the last run_finished event of a transcript."""
    started = _name_time(path.name)
    finished = None
    try:
        with path.open(encoding="utf-8", errors="replace") as file:
            meta = _read_meta(path, file.readline())
            for line in file:
                if '"run_finished"' not in line:
                    continue  # Most lines, and the longest, are other events.
                parsed = _parse_line(line)
                if parsed is not None and isinstance(parsed[1], RunFinished):
                    finished = parsed
    except (OSError, TranscriptError):
        return RunSummary(path, started, "", "unreadable", None, None, "")
    task = meta.get("task")
    model = meta.get("model")
    started = _parse_time(meta.get("started_at")) or started
    summary = RunSummary(
        path,
        started,
        task if isinstance(task, str) else "",
        "unfinished",
        None,
        None,
        model if isinstance(model, str) else "",
    )
    if finished is None:
        return summary
    _, event, data = finished
    assert isinstance(event, RunFinished)
    return RunSummary(
        path,
        summary.started_at,
        summary.task,
        event.status,
        event.steps,
        event.usage.input_tokens + event.usage.output_tokens,
        summary.model,
        succeeded=run_succeeded(event.status, _parse_tests(data.get("tests"))),
    )


def _parse_time(value: Any) -> datetime | None:
    if not isinstance(value, str):
        return None
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.astimezone()


def _name_time(name: str) -> datetime | None:
    """The start time in a transcript's name, in the local time zone."""
    try:
        return datetime.strptime(name[:19], _NAME_TIME).astimezone()
    except ValueError:
        return None
