import json
import os
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from pydantic import BaseModel

import devloop
from devloop import transcript
from devloop.agent import Tool, run_agent
from devloop.contracts import (
    AssistantMessage,
    CaseResult,
    LLMResponse,
    ModelReplied,
    RunFinished,
    RunResult,
    RunStarted,
    StepStarted,
    ToolCall,
    ToolFinished,
    ToolResult,
    Usage,
)
from devloop.fakes import FakeLLMClient
from devloop.process import is_secret
from devloop.transcript import (
    KEEP_RUNS,
    REDACTED,
    RUNS_DIR,
    SCHEMA_VERSION,
    TranscriptError,
    TranscriptWriter,
    find_run,
    list_runs,
    load_transcript,
    redact,
    secret_values,
    slug,
)

TZ = timezone(timedelta(hours=4))
NOW = datetime(2026, 12, 19, 13, 47, 5, 123456, tzinfo=TZ)
NAME = re.compile(r"2026-12-19T13-47-05_fix-the-tests_[0-9a-f]{4}\.jsonl")
META = {
    "task": "Fix the tests",
    "model": "test-model",
    "max_steps": 5,
    "options": {"auto_approve": True, "test_command": None},
}

# Each split in two, so that no scanner takes this file for a leak.
GOOGLE_KEY = "AIza" + "SyD-0123456789abcdefghijklmnopqrstu"
OPENAI_KEY = "sk-" + "proj-abcdefghijklmnopqrstuvwxyz012345"
GITHUB_TOKEN = "ghp_" + "abcdefghijklmnopqrstuvwxyz0123456789"
AWS_KEY = "AKIA" + "IOSFODNN7EXAMPLE"
PRIVATE_KEY = (
    "-----BEGIN RSA " + "PRIVATE KEY-----\nMIIEowIBAAKCAQEA0Z3VS5\nJJcds3xfn/ygWyF8\n"
    "-----END RSA " + "PRIVATE KEY-----"
)


@pytest.fixture(autouse=True)
def no_secrets_in_the_environment(monkeypatch):
    """Keep this machine's secret variables from changing what is written."""
    for name in list(os.environ):
        if is_secret(name):
            monkeypatch.delenv(name)


class Clock:
    """A monotonic clock that only moves when a test sets it."""

    def __init__(self, time=100.0):
        self.time = time

    def __call__(self):
        return self.time


@pytest.fixture
def new_writer(tmp_path):
    """Return a function that makes writers, and close them all afterwards."""
    writers = []

    def make(root=tmp_path, *, meta=META, now=NOW, clock=None, on_error=None):
        writer = TranscriptWriter(
            root,
            meta=meta,
            on_error=on_error or pytest.fail,
            clock=clock or Clock(),
            now=lambda: now,
        )
        writers.append(writer)
        return writer

    yield make
    for writer in writers:
        writer.close()


def lines(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def finished(status="completed", steps=1, usage=None):
    return RunFinished(status=status, steps=steps, usage=usage or Usage())


def write_run(new_writer, root, *, task, now, events=(), tests=None):
    """Save a transcript with these events, and return its path."""
    writer = new_writer(root, meta={**META, "task": task}, now=now)
    for event in events:
        if isinstance(event, RunFinished):
            writer.set_test_result(tests)
        writer(event)
    writer.close()
    return writer.path


# --- Writing ------------------------------------------------------------------


def test_the_writer_makes_the_folders_and_starts_with_the_meta_line(
    tmp_path, new_writer
):
    writer = new_writer()

    assert (tmp_path / ".agent" / ".gitignore").read_bytes() == b"*\n"
    assert writer.path.parent == tmp_path / ".agent" / "runs"
    assert NAME.fullmatch(writer.path.name)
    assert ":" not in writer.path.name
    assert lines(writer.path) == [
        {
            "type": "meta",
            "schema": SCHEMA_VERSION,
            "devloop_version": devloop.__version__,
            "started_at": "2026-12-19T13:47:05.123456+04:00",
            "task": "Fix the tests",
            "repo": str(tmp_path),
            "model": "test-model",
            "max_steps": 5,
            "options": {"auto_approve": True, "test_command": None},
        }
    ]
    assert SCHEMA_VERSION == 1


def test_a_time_without_a_zone_is_saved_with_the_local_offset(new_writer):
    writer = new_writer(now=datetime(2026, 12, 19, 13, 47, 5))
    assert writer.path.name.startswith("2026-12-19T13-47-05_")
    started_at = datetime.fromisoformat(lines(writer.path)[0]["started_at"])
    assert started_at.utcoffset() is not None
    assert started_at.replace(tzinfo=None) == datetime(2026, 12, 19, 13, 47, 5)


def test_an_existing_gitignore_is_kept(tmp_path, new_writer):
    (tmp_path / ".agent").mkdir()
    (tmp_path / ".agent" / ".gitignore").write_text("mine\n")
    new_writer()
    assert (tmp_path / ".agent" / ".gitignore").read_text() == "mine\n"


@pytest.mark.parametrize(
    "task, expected",
    [
        ("Fix the tests", "fix-the-tests"),
        ("  Fix: page_count() rounds DOWN!  ", "fix-page-count-rounds-down"),
        ("C:\\repo\\file.py", "c-repo-file-py"),
        ("düzəlt testləri", "d-z-lt-testl-ri"),
        ("a" * 50, "a" * 40),
        ("word " * 10, "word-word-word-word-word-word-word-word"),
        ("", "run"),
        ("!?: ...", "run"),
    ],
)
def test_slug(task, expected):
    assert slug(task) == expected


def test_each_event_is_one_line_on_disk_at_once(new_writer):
    clock = Clock(100.0)
    writer = new_writer(clock=clock)
    clock.time = 100.5
    writer(RunStarted(task="Fix the tests"))
    clock.time = 102.125
    writer(StepStarted(step=1))
    clock.time = 102.125 + 1 / 3
    writer(StepStarted(step=2))

    # Read before close: every line must be in the file already.
    meta, *events = lines(writer.path)
    assert meta["type"] == "meta"
    assert events == [
        {"t": 0.5, "event": {"type": "run_started", "task": "Fix the tests"}},
        {"t": 2.125, "event": {"type": "step_started", "step": 1}},
        {"t": 2.458, "event": {"type": "step_started", "step": 2}},
    ]


def test_provider_data_is_left_out(new_writer):
    writer = new_writer()
    reply = LLMResponse(
        message=AssistantMessage(content="hi", provider_data={"thought": "secret"}),
        stop_reason="end_turn",
    )
    writer(ModelReplied(step=1, response=reply))
    writer.close()

    message = lines(writer.path)[1]["event"]["response"]["message"]
    assert message == {"role": "assistant", "content": "hi", "tool_calls": []}
    [(_, event)] = load_transcript(writer.path).events
    assert event.response.message.provider_data is None


def test_secrets_are_redacted_and_other_text_is_kept(monkeypatch, new_writer):
    monkeypatch.setenv("GEMINI_API_KEY", "gemini-secret-value")
    monkeypatch.setenv("SHORT_TOKEN", "short")  # Too short to look for.
    text = "\n".join(
        [
            "key=gemini-secret-value",
            f"google={GOOGLE_KEY}",
            f"Authorization: Bearer {OPENAI_KEY}",
            f'"token": "{GITHUB_TOKEN}"',
            f"aws_access_key_id = {AWS_KEY}",
            PRIVATE_KEY,
            "short task-runner-configuration-for-all-the-builds AIza sk-short",
        ]
    )
    writer = new_writer(meta={**META, "task": f"Use {GOOGLE_KEY} to test"})
    writer(ToolFinished(step=1, result=ToolResult(call_id="1", content=text)))
    writer.close()

    saved = writer.path.read_text(encoding="utf-8")
    for secret in [
        "gemini-secret-value",
        GOOGLE_KEY,
        OPENAI_KEY,
        GITHUB_TOKEN,
        AWS_KEY,
        "MIIEowIBAAKCAQEA0Z3VS5",
    ]:
        assert secret not in saved
    meta, event = lines(writer.path)
    assert meta["task"] == f"Use {REDACTED} to test"
    # The task is in the file name too.
    assert "_use-redacted-to-test_" in writer.path.name
    assert event["event"]["result"]["content"] == "\n".join(
        [
            f"key={REDACTED}",
            f"google={REDACTED}",
            f"Authorization: Bearer {REDACTED}",
            f'"token": "{REDACTED}"',
            f"aws_access_key_id = {REDACTED}",
            REDACTED,
            "short task-runner-configuration-for-all-the-builds AIza sk-short",
        ]
    )


@pytest.mark.parametrize(
    "text, expected",
    [
        (f"{GOOGLE_KEY}!", f"{REDACTED}!"),
        (f"x {GITHUB_TOKEN.replace('ghp_', 'ghs_')}", f"x {REDACTED}"),
        # A private key that was cut off is hidden to the end.
        ("ok\n-----BEGIN PRIVATE KEY-----\nMIIE...", f"ok\n{REDACTED}"),
        (f"{PRIVATE_KEY}\nafter", f"{REDACTED}\nafter"),
        ("risk-assessment-for-the-release", "risk-assessment-for-the-release"),
        (f"xAKIA{AWS_KEY[4:]}", f"xAKIA{AWS_KEY[4:]}"),
        ("Hello, world. sk-12345", "Hello, world. sk-12345"),
    ],
)
def test_redact(text, expected):
    assert redact(text, ()) == expected


def test_redact_uses_the_secret_environment_variables_by_default(monkeypatch):
    monkeypatch.setenv("MY_SERVICE_PASSWORD", "  correct-horse-battery  ")
    monkeypatch.setenv("DB_PASSWORD", "correct-horse")
    monkeypatch.setenv("TOKEN_FILE_COUNT", "1234567")
    monkeypatch.setenv("PATH_TO_DATA", "not-a-secret-at-all")
    assert secret_values() == ("correct-horse-battery", "correct-horse")
    # The longer value goes first, so it is hidden whole.
    assert redact("a correct-horse-battery b correct-horse c") == (
        f"a {REDACTED} b {REDACTED} c"
    )


def test_a_full_run_reads_back_as_it_was_written(new_writer):
    class EchoInput(BaseModel):
        text: str

    echo = Tool(
        name="echo",
        description="Repeat the text.",
        input_model=EchoInput,
        run=lambda args: args.text,
    )
    client = FakeLLMClient(
        [
            LLMResponse(
                message=AssistantMessage(
                    content="Let me check.",
                    tool_calls=(
                        ToolCall(id="1", name="echo", input={"text": "ü ✓ \x1b["}),
                        ToolCall(id="2", name="missing", input={"n": [1, 2.5]}),
                    ),
                ),
                stop_reason="tool_use",
                usage=Usage(input_tokens=100, output_tokens=20),
            ),
            LLMResponse(
                message=AssistantMessage(content="Done."),
                stop_reason="end_turn",
                usage=Usage(input_tokens=150, output_tokens=5),
            ),
        ]
    )
    tests = RunResult(
        status="completed",
        cases=(CaseResult(id="tests/test_a.py::test_a", outcome="passed"),),
        output="1 passed",
    )
    writer = new_writer()
    events = []

    def on_event(event):
        events.append(event)
        if isinstance(event, RunFinished):
            writer.set_test_result(tests)
        writer(event)

    run_agent(client, "Fix the tests", tools=[echo], on_event=on_event)
    writer.close()
    loaded = load_transcript(writer.path)

    assert [type(event).__name__ for event in events] == [
        *("RunStarted", "StepStarted", "ModelReplied"),
        *("ToolStarted", "ToolFinished", "ToolStarted", "ToolFinished"),
        *("StepStarted", "ModelReplied", "RunFinished"),
    ]
    assert [event.model_dump() for _, event in loaded.events] == [
        event.model_dump() for event in events
    ]
    assert loaded.finished
    assert loaded.skipped == 0
    assert loaded.meta["task"] == "Fix the tests"
    assert loaded.started_at == NOW
    # The output is left out: the run_tests result holds what the model saw.
    assert loaded.tests == tests.model_copy(update={"output": ""})


def test_trimming_totals_are_saved_with_run_finished(new_writer):
    writer = new_writer()
    writer.set_context_stats(3, 4_100)
    writer(StepStarted(step=1))
    writer(finished())
    writer.close()

    _, step, end = lines(writer.path)
    assert "context" not in step
    assert end["context"] == {"trimmed_outputs": 3, "saved_tokens": 4_100}
    loaded = load_transcript(writer.path)
    assert (loaded.trimmed_outputs, loaded.saved_tokens) == (3, 4_100)


def test_nothing_is_saved_when_nothing_was_trimmed(new_writer):
    writer = new_writer()
    writer.set_context_stats(0, 0)
    writer(finished())
    writer.close()
    assert "context" not in lines(writer.path)[1]
    loaded = load_transcript(writer.path)
    assert (loaded.trimmed_outputs, loaded.saved_tokens) == (0, 0)


@pytest.mark.parametrize(
    "context",
    [None, "3", {"trimmed_outputs": "3", "saved_tokens": 1}, {"trimmed_outputs": 3}],
)
def test_invalid_trimming_totals_read_as_zero(tmp_path, context):
    path = tmp_path / "run.jsonl"
    event = {"type": "run_finished", "status": "completed", "steps": 1, "usage": {}}
    meta = {"type": "meta", "schema": 1}
    line = {"t": 1, "event": event, "context": context}
    path.write_text(f"{json.dumps(meta)}\n{json.dumps(line)}\n")
    loaded = load_transcript(path)
    assert loaded.finished
    assert (loaded.trimmed_outputs, loaded.saved_tokens) == (0, 0)


def test_lone_surrogates_from_odd_file_names_read_back(new_writer):
    writer = new_writer()
    result = ToolResult(call_id="1", content="bad\udcffname.py")
    writer(ToolFinished(step=1, result=result))
    writer.close()
    [(_, event)] = load_transcript(writer.path).events
    assert event.result == result


# --- Reading ------------------------------------------------------------------


def test_bad_lines_are_skipped_and_counted(new_writer):
    writer = new_writer()
    writer(RunStarted(task="Fix the tests"))
    writer(StepStarted(step=1))
    writer.close()
    with writer.path.open("a", encoding="utf-8") as file:
        file.write("not json\n")
        file.write("\n")
        file.write('{"t": 1.5, "event": {"type": "step_started", "step": "x"}}\n')
        file.write('{"t": 2, "event": {"type": "plan_changed", "step": 1}}\n')
        file.write('{"event": {"type": "step_started", "step": 2}}\n')
        file.write('{"t": 3, "event": {"type": "model_rep')  # Cut off by a crash.

    loaded = load_transcript(writer.path)
    assert [event.type for _, event in loaded.events] == ["run_started", "step_started"]
    assert loaded.skipped == 5
    assert not loaded.finished
    assert loaded.tests is None


@pytest.mark.parametrize(
    "first_line",
    [
        "",
        "hello\n",
        "[1, 2]\n",
        '{"type": "event", "schema": 1}\n',
        '{"type": "meta"}\n',
        '{"type": "meta", "schema": "1"}\n',
        '{"type": "meta", "schema": true}\n',
        '{"type": "meta", "schema": 0}\n',
    ],
)
def test_files_that_are_not_transcripts_are_rejected(tmp_path, first_line):
    path = tmp_path / "notes.jsonl"
    event = '{"t": 0, "event": {"type": "step_started", "step": 1}}'
    path.write_text(first_line + event)
    with pytest.raises(TranscriptError, match="notes.jsonl is not a devloop"):
        load_transcript(path)


def test_a_transcript_from_a_newer_devloop_is_rejected(tmp_path):
    path = tmp_path / "new.jsonl"
    path.write_text('{"type": "meta", "schema": 2}\n')
    with pytest.raises(TranscriptError, match=r"made by a newer devloop \(schema 2\)"):
        load_transcript(path)


def test_a_missing_file_cannot_be_read(tmp_path):
    with pytest.raises(TranscriptError, match="Could not read"):
        load_transcript(tmp_path / "missing.jsonl")


# --- Errors -------------------------------------------------------------------


@pytest.fixture
def failing_files(monkeypatch):
    """Make transcripts fail to open, or to take lines after the first one."""
    real_open = Path.open
    mode = {"fail": "open"}

    class FullDisk:
        def __init__(self, file):
            self._file = file
            self._lines = 0

        def write(self, text):
            self._lines += 1
            if self._lines > 1:
                raise OSError(28, "No space left on device")
            return self._file.write(text)

        def __getattr__(self, name):
            return getattr(self._file, name)

    def fake_open(self, *args, **kwargs):
        if self.suffix != ".jsonl" or "x" not in args[:1]:
            return real_open(self, *args, **kwargs)
        if mode["fail"] == "open":
            raise PermissionError(13, "Permission denied", str(self))
        return FullDisk(real_open(self, *args, **kwargs))

    monkeypatch.setattr(Path, "open", fake_open)
    return mode


@pytest.mark.parametrize("failure", ["folder", "open", "write"])
def test_errors_are_reported_once_and_never_raised(
    tmp_path, new_writer, failing_files, failure
):
    if failure == "folder":
        (tmp_path / ".agent").write_text("a file where the folder should be")
    failing_files["fail"] = failure
    errors = []
    writer = new_writer(on_error=errors.append)
    writer(RunStarted(task="Fix the tests"))
    writer(StepStarted(step=1))
    writer.close()
    writer.close()

    [message] = errors
    assert message.startswith("Could not save the transcript: ")
    assert writer.path is None
    reason = {
        "folder": "",
        "open": "Permission denied",
        "write": "No space left on device",
    }[failure]
    assert reason in message
    if failure == "write":
        [path] = (tmp_path / RUNS_DIR).iterdir()
        # Only the meta line got through.
        assert [line["type"] for line in lines(path)] == ["meta"]


def test_an_error_in_on_error_is_not_raised(tmp_path, new_writer):
    (tmp_path / ".agent").write_text("a file")

    def broken(message):
        raise RuntimeError("the console is gone")

    writer = new_writer(on_error=broken)
    writer(RunStarted(task="Fix the tests"))
    assert writer.path is None


# --- Pruning ------------------------------------------------------------------


def test_close_keeps_the_newest_runs_and_other_files(tmp_path, new_writer):
    runs = tmp_path / RUNS_DIR
    runs.mkdir(parents=True)
    old = [runs / f"2026-01-01T00-00-{n:02}_old-run_abcd.jsonl" for n in range(55)]
    for path in old:
        path.write_text("{}\n")
    others = [
        runs / "notes.txt",
        runs / "mine.jsonl",
        runs / "2026-01-01T00-00-00_Upper-Case_abcd.jsonl",
        runs / "2025-01-01T00-00-00_old-run_abcd.jsonl.bak",
    ]
    for path in others:
        path.write_text("keep me")
    (runs / "2025-01-01T00-00-00_a-folder_abcd.jsonl").mkdir()

    writer = new_writer()
    assert len(list(runs.iterdir())) == 55 + 4 + 1 + 1
    writer.close()

    # The new run and the 49 newest old runs are kept, and nothing else goes.
    kept = [path for path in runs.iterdir() if path.is_file() and path not in others]
    assert len(kept) == KEEP_RUNS == 50
    assert sorted(kept) == sorted([*old[6:], writer.path])
    assert all(path.read_text() == "keep me" for path in others)
    assert (runs / "2025-01-01T00-00-00_a-folder_abcd.jsonl").is_dir()


# --- Listing and finding runs -------------------------------------------------


def at(minute, second=0, microsecond=0):
    return NOW.replace(minute=minute, second=second, microsecond=microsecond)


def test_list_runs_newest_first_with_status_steps_and_tokens(tmp_path, new_writer):
    passed, failed = (
        RunResult(status="completed", cases=(CaseResult(id="a", outcome=outcome),))
        for outcome in ("passed", "failed")
    )
    usage = Usage(input_tokens=1_200, output_tokens=34)
    good = write_run(
        new_writer,
        tmp_path,
        task="passing run",
        now=at(1),
        events=[RunStarted(task="x"), finished("completed", 3, usage)],
        tests=passed,
    )
    red = write_run(
        new_writer,
        tmp_path,
        task="tests still fail",
        now=at(2),
        events=[finished("completed", 2)],
        tests=failed,
    )
    limit = write_run(
        new_writer,
        tmp_path,
        task="too long",
        now=at(3),
        events=[finished("step_limit", 20)],
    )
    stopped = write_run(
        new_writer,
        tmp_path,
        task="interrupted",
        now=at(4),
        events=[StepStarted(step=1)],
    )
    broken = tmp_path / RUNS_DIR / "2026-12-19T13-05-00_broken_0000.jsonl"
    broken.write_text("garbage\n")
    (tmp_path / RUNS_DIR / "notes.txt").write_text("not a run")

    runs = list_runs(tmp_path)

    assert [run.path for run in runs] == [broken, stopped, limit, red, good]
    assert [
        (run.task, run.status, run.steps, run.total_tokens, run.succeeded)
        for run in runs
    ] == [
        ("", "unreadable", None, None, False),
        ("interrupted", "unfinished", None, None, False),
        ("too long", "step_limit", 20, 0, False),
        ("tests still fail", "completed", 2, 0, False),
        ("passing run", "completed", 3, 1_234, True),
    ]
    assert runs[-1].started_at == at(1)
    assert runs[-1].model == "test-model"
    # Without a meta line, the time comes from the name.
    assert runs[0].started_at == datetime(2026, 12, 19, 13, 5).astimezone()


def test_runs_in_the_same_second_are_ordered_by_their_start(tmp_path, new_writer):
    first = write_run(new_writer, tmp_path, task="zzz first", now=at(1, 5, 100))
    second = write_run(new_writer, tmp_path, task="aaa second", now=at(1, 5, 900_000))
    assert [run.path for run in list_runs(tmp_path)] == [second, first]


def test_list_runs_without_runs(tmp_path):
    assert list_runs(tmp_path) == []


@pytest.fixture
def three_runs(tmp_path, new_writer):
    """Return the paths of three runs, oldest first."""
    tasks = [("Fix the tests", 47), ("fix the docs", 48), ("Add a feature", 49)]
    return [
        write_run(new_writer, tmp_path, task=task, now=at(minute))
        for task, minute in tasks
    ]


def test_find_run(tmp_path, three_runs, monkeypatch):
    tests, docs, feature = three_runs
    assert find_run(tmp_path, "last") == feature
    assert find_run(tmp_path, "1") == feature
    assert find_run(tmp_path, "3") == tests
    assert find_run(tmp_path, str(docs)) == docs
    assert find_run(tmp_path, f".agent/runs/{docs.name}") == docs
    assert find_run(tmp_path, "2026-12-19T13-48") == docs
    assert find_run(tmp_path, "2026-12-19t13-48") == docs
    assert find_run(tmp_path, "DOCS") == docs
    monkeypatch.chdir(tmp_path / RUNS_DIR)
    assert find_run(tmp_path, tests.name) == Path(tests.name)


def test_find_run_names_the_runs_a_vague_name_matches(tmp_path, three_runs):
    tests, docs, feature = three_runs
    with pytest.raises(TranscriptError) as excinfo:
        find_run(tmp_path, "fix")
    message = str(excinfo.value)
    assert message.startswith("'fix' matches 2 runs:\n")
    assert f"\n  {docs.name}\n  {tests.name}\n" in message
    assert feature.name not in message
    assert message.endswith("Use more of the name, or the number from devloop runs.")

    with pytest.raises(TranscriptError, match="'2026-12-19T13-4' matches 3 runs"):
        find_run(tmp_path, "2026-12-19T13-4")


@pytest.mark.parametrize(
    "ref, message",
    [
        ("0", "There is no run 0: the runs are numbered from 1 to 3."),
        ("4", "There is no run 4: the runs are numbered from 1 to 3."),
        ("nothing-like-it", "matches 'nothing-like-it'"),
        ("  ", "Name a run"),
    ],
)
def test_find_run_errors(tmp_path, three_runs, ref, message):
    with pytest.raises(TranscriptError, match=re.escape(message)):
        find_run(tmp_path, ref)


@pytest.mark.parametrize("ref", ["last", "1", "fix"])
def test_find_run_without_runs(tmp_path, ref):
    with pytest.raises(TranscriptError, match="No runs yet in "):
        find_run(tmp_path, ref)


def test_the_module_uses_the_names_it_promises():
    assert RUNS_DIR == Path(".agent", "runs")
    assert transcript.KEEP_RUNS == 50
