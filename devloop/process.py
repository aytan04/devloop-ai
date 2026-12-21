"""Run commands for the agent: no input, no secrets, a timeout, bounded output."""

import codecs
import os
import re
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Mapping
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import IO

# Removed from the environment, along with every variable whose name contains
# one of _SECRET_WORDS, so that a command cannot read or leak them.
_SECRET_NAMES = frozenset(
    {"GEMINI_API_KEY", "GOOGLE_API_KEY", "ANTHROPIC_API_KEY", "OPENAI_API_KEY"}
)
_SECRET_WORDS = ("KEY", "TOKEN", "SECRET", "PASSWORD", "PASSWD", "CREDENTIAL")
# Never removed: commands need these, and none of them holds a secret.
_KEPT_NAMES = frozenset(
    {
        "PATH",
        "PATHEXT",
        "HOME",
        "USERPROFILE",
        "SYSTEMROOT",
        "SYSTEMDRIVE",
        "WINDIR",
        "COMSPEC",
        "TEMP",
        "TMP",
        "TMPDIR",
        "PYTHONPATH",
        "PYTHONHOME",
        "VIRTUAL_ENV",
    }
)
# Plain output, and no program waits for a pager, an editor or a password.
_FORCED = {
    "PYTHONUNBUFFERED": "1",
    "PYTHONIOENCODING": "utf-8",
    "NO_COLOR": "1",
    "TERM": "dumb",
    "PAGER": "cat",
    "GIT_PAGER": "cat",
    "GIT_EDITOR": "true",
    "GIT_TERMINAL_PROMPT": "0",
    "CI": "1",
}

_CHUNK_BYTES = 64 * 1024
# The longest single wait for a command. On Windows, Ctrl+C is only noticed
# between waits.
_WAIT_SLICE_SECONDS = 0.25
# How long a command may take to exit after SIGTERM before it is killed.
_TERM_GRACE_SECONDS = 3.0
# How long to wait for the rest of the output once the command has exited.
_DRAIN_SECONDS = 2.0
_REAP_SECONDS = 5.0

# CSI sequences such as colours, OSC sequences such as window titles, and the
# other two-character escapes.
_ANSI = re.compile(
    r"\x1b(?:\[[0-?]*[ -/]*[@-~]|\][^\x07\x1b]*(?:\x07|\x1b\\)|[@-Z\\-_])"
)
_CONTINUATION_BYTES = bytes(range(0x80, 0xC0))


class ProcessError(Exception):
    """The command could not be started. The message is short enough to show."""


@dataclass(frozen=True)
class ProcessResult:
    """What a command did. exit_code is None if it was stopped at the timeout.

    output holds stdout and stderr together, in the order they were written,
    cleaned up for reading. output_truncated_bytes counts the bytes left out of
    its middle to stay within max_output_bytes.
    """

    exit_code: int | None
    output: str
    timed_out: bool
    duration_seconds: float
    output_truncated_bytes: int


def run_command(
    args: list[str] | str,
    *,
    cwd: Path,
    timeout: float,
    shell: bool,
    max_output_bytes: int = 2_000_000,
    env: Mapping[str, str] | None = None,
    raw: bool = False,
    keep_secrets: bool = False,
) -> ProcessResult:
    """Run a command and wait for it to finish, or stop it at the timeout.

    args is a list of arguments, or with shell=True one command line for
    /bin/sh, or cmd.exe on Windows. The command gets no input and an
    environment without secrets, plus env. At the timeout, the command and the
    processes it started are stopped. Raises ProcessError if it cannot start.

    raw is for output that a program parses: it holds stdout alone, without the
    cleaning that makes output easier to read but can remove parts of it.

    keep_secrets passes the secret variables on as well, for a command that
    needs them, such as devloop itself when the evals run it.
    """
    if shell != isinstance(args, str):
        raise ValueError("use a command line with shell=True, else a list of arguments")
    if not args:
        raise ValueError("the command is empty")
    if max_output_bytes < 1:
        raise ValueError("max_output_bytes must be at least 1")
    if not cwd.is_dir():
        raise ProcessError(f"Cannot run a command in {cwd}: it is not a directory.")

    start = time.monotonic()
    try:
        proc = subprocess.Popen(
            args,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL if raw else subprocess.STDOUT,
            cwd=cwd,
            env=_environment(env, keep_secrets),
            shell=shell,
            **_own_process_group(),
        )
    except (OSError, ValueError) as exc:
        raise ProcessError(_start_error(args, exc)) from exc

    assert proc.stdout is not None
    output = _Output(max_output_bytes)
    reader = threading.Thread(target=_read, args=(proc.stdout, output), daemon=True)
    timed_out = False
    try:
        reader.start()
        try:
            _wait(proc, timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            _stop(proc)
        reader.join(_DRAIN_SECONDS)
        if reader.is_alive():
            # Something the command started still holds the output open.
            _stop(proc)
            reader.join(_DRAIN_SECONDS)
        # The reader closes the pipe. Closing it here could block while a
        # process that was not stopped keeps it open.
    except BaseException:
        # The command has its own process group, so Ctrl+C does not reach it.
        _stop(proc)
        raise
    duration = time.monotonic() - start

    head, tail, dropped = output.snapshot()
    return ProcessResult(
        exit_code=None if timed_out else proc.returncode,
        output=_decode(head, tail, dropped, str if raw else _clean),
        timed_out=timed_out,
        duration_seconds=duration,
        output_truncated_bytes=dropped,
    )


def _environment(extra: Mapping[str, str] | None, keep_secrets: bool) -> dict[str, str]:
    env = {
        name: value
        for name, value in os.environ.items()
        if keep_secrets or not is_secret(name)
    }
    env.update(_FORCED)
    env.update(extra or {})
    return env


def _wait(proc: subprocess.Popen, timeout: float) -> None:
    """Wait like proc.wait(timeout), but in short waits.

    On Windows, one long wait cannot be interrupted, so Ctrl+C would only be
    noticed once the command had finished.
    """
    deadline = time.monotonic() + timeout
    while True:
        remaining = max(deadline - time.monotonic(), 0)
        try:
            proc.wait(min(remaining, _WAIT_SLICE_SECONDS))
            return
        except subprocess.TimeoutExpired:
            if remaining <= _WAIT_SLICE_SECONDS:
                raise subprocess.TimeoutExpired(proc.args, timeout) from None


def is_secret(name: str) -> bool:
    """Return whether the environment variable name may hold a secret.

    Commands never see such variables, and transcripts hide their values.
    """
    upper = name.upper()
    if upper in _KEPT_NAMES:
        return False
    return upper in _SECRET_NAMES or any(word in upper for word in _SECRET_WORDS)


def _own_process_group() -> dict:
    """Popen arguments that start the command in a new process group.

    That lets _stop reach the processes the command starts, and keeps Ctrl+C
    for devloop.
    """
    if sys.platform == "win32":
        return {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
    return {"start_new_session": True}


def _start_error(args: list[str] | str, exc: OSError | ValueError) -> str:
    if isinstance(args, str):
        return f"Could not start the shell: {_reason(exc)}."
    if isinstance(exc, FileNotFoundError):
        return f"Command not found: {args[0]}"
    return f"Could not run {args[0]}: {_reason(exc)}."


def _reason(exc: OSError | ValueError) -> str:
    if isinstance(exc, OSError):
        return exc.strerror or type(exc).__name__
    return str(exc)


# --- Stopping -----------------------------------------------------------------


def _stop(proc: subprocess.Popen) -> None:
    """Stop the command and the processes it started. Safe to call twice."""
    if sys.platform == "win32":
        # taskkill /T follows the parent of each process, so it finds every
        # process the command started that is still running, unless its
        # parent has already exited.
        taskkill = Path(os.environ.get("SYSTEMROOT", r"C:\Windows"), "System32")
        with suppress(OSError, subprocess.SubprocessError):
            subprocess.run(
                [str(taskkill / "taskkill.exe"), "/T", "/F", "/PID", str(proc.pid)],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=_REAP_SECONDS,
                check=False,  # It fails if everything has exited already.
            )
        with suppress(OSError):
            proc.kill()
    else:
        # The command leads its own process group, whose id is its pid.
        _signal_group(proc.pid, signal.SIGTERM)
        with suppress(subprocess.TimeoutExpired):
            proc.wait(_TERM_GRACE_SECONDS)
        _signal_group(proc.pid, signal.SIGKILL)
    with suppress(subprocess.TimeoutExpired):
        proc.wait(_REAP_SECONDS)


def _signal_group(pgid: int, sig: int) -> None:
    if sys.platform != "win32":  # os.killpg exists only on POSIX.
        # The group is gone once all its processes have exited.
        with suppress(ProcessLookupError, PermissionError):
            os.killpg(pgid, sig)


# --- Output -------------------------------------------------------------------


class _Output:
    """The first half and a rolling last half of everything a command prints."""

    def __init__(self, limit: int):
        self._head_limit = limit // 2
        self._tail_limit = limit - self._head_limit
        self._head = bytearray()
        self._tail = bytearray()
        self._dropped = 0
        self._lock = threading.Lock()

    def add(self, chunk: bytes) -> None:
        with self._lock:
            room = self._head_limit - len(self._head)
            if room > 0:
                self._head += chunk[:room]
                chunk = chunk[room:]
            self._tail += chunk
            excess = len(self._tail) - self._tail_limit
            if excess > 0:
                del self._tail[:excess]
                self._dropped += excess

    def snapshot(self) -> tuple[bytes, bytes, int]:
        with self._lock:
            return bytes(self._head), bytes(self._tail), self._dropped


def _read(stream: IO[bytes], output: _Output) -> None:
    try:
        while chunk := os.read(stream.fileno(), _CHUNK_BYTES):
            output.add(chunk)
    except (OSError, ValueError):
        pass  # The pipe broke. Keep what was read.
    finally:
        with suppress(OSError):
            stream.close()


def _decode(
    head: bytes, tail: bytes, dropped: int, clean: Callable[[str], str]
) -> str:
    if not dropped:
        return clean((head + tail).decode("utf-8", "replace"))
    # Leave out the halves of a character that the cut split in two.
    first = codecs.getincrementaldecoder("utf-8")("replace").decode(head)
    last = tail.lstrip(_CONTINUATION_BYTES).decode("utf-8", "replace")
    marker = f"\n… {dropped:,} bytes of output cut …\n"
    return clean(first) + marker + clean(last)


def _clean(text: str) -> str:
    """Remove terminal escape codes, and keep what a progress bar showed last."""
    text = _ANSI.sub("", text).replace("\r\n", "\n")
    if "\r" not in text:
        return text
    return "\n".join(line.rstrip("\r").rpartition("\r")[2] for line in text.split("\n"))
