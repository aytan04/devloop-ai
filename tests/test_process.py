import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
import tracemalloc

import pytest

from devloop.process import ProcessError, run_command


def python(code, cwd, **kwargs):
    """Run Python code in a child process."""
    kwargs.setdefault("timeout", 30)
    return run_command([sys.executable, "-c", code], cwd=cwd, shell=False, **kwargs)


@pytest.mark.parametrize("code", [0, 3])
def test_exit_code_is_returned(tmp_path, code):
    result = python(f"import sys; sys.exit({code})", tmp_path)
    assert (result.exit_code, result.timed_out) == (code, False)
    assert result.output_truncated_bytes == 0
    assert result.duration_seconds > 0


def test_stdout_and_stderr_are_captured_in_order(tmp_path):
    code = (
        "import sys\n"
        "print('out 1', flush=True)\n"
        "print('err 1', file=sys.stderr, flush=True)\n"
        "print('out 2', flush=True)\n"
    )
    assert python(code, tmp_path).output == "out 1\nerr 1\nout 2\n"


def test_shell_command_line(tmp_path):
    result = run_command("echo hello", cwd=tmp_path, timeout=30, shell=True)
    assert result.exit_code == 0
    assert result.output.strip() == "hello"


def test_shell_must_match_the_type_of_args(tmp_path):
    with pytest.raises(ValueError):
        run_command(["echo", "hi"], cwd=tmp_path, timeout=30, shell=True)
    with pytest.raises(ValueError):
        run_command("echo hi", cwd=tmp_path, timeout=30, shell=False)


def test_timeout_stops_the_command(tmp_path):
    start = time.monotonic()
    result = python(
        "import time; print('started', flush=True); time.sleep(30)", tmp_path, timeout=1
    )
    assert time.monotonic() - start < 10
    assert result.timed_out
    assert result.exit_code is None
    assert "started" in result.output


GRANDCHILD = (
    "import pathlib, sys, time\n"
    "pathlib.Path(sys.argv[1]).write_text('started')\n"
    "time.sleep(5)\n"
    "pathlib.Path(sys.argv[2]).write_text('still alive')\n"
)


@pytest.mark.parametrize("shell", [False, True], ids=["args", "shell"])
def test_timeout_stops_the_processes_the_command_started(tmp_path, shell):
    started, marker = tmp_path / "started", tmp_path / "marker"
    parent = (
        "import subprocess, sys\n"
        f"subprocess.Popen([sys.executable, '-c', {GRANDCHILD!r}, "
        f"{str(started)!r}, {str(marker)!r}]).wait()\n"
    )
    if shell:
        script = tmp_path / "parent.py"
        script.write_text(parent)
        command = subprocess.list2cmdline([sys.executable, str(script)])
        result = run_command(command, cwd=tmp_path, timeout=2, shell=True)
    else:
        result = python(parent, tmp_path, timeout=2)

    assert result.timed_out
    assert started.exists(), "the grandchild never started, so nothing was tested"
    time.sleep(6)
    assert not marker.exists()


def test_ctrl_c_stops_the_command(tmp_path, monkeypatch):
    marker = tmp_path / "marker"
    real_wait = subprocess.Popen.wait
    interrupted = []

    def wait(self, timeout=None):
        if not interrupted:
            interrupted.append(True)
            time.sleep(1)  # Let the child start.
            raise KeyboardInterrupt
        return real_wait(self, timeout)

    monkeypatch.setattr(subprocess.Popen, "wait", wait)
    code = f"import pathlib, time; time.sleep(3); pathlib.Path({str(marker)!r}).write_text('x')"
    with pytest.raises(KeyboardInterrupt):
        python(code, tmp_path)
    monkeypatch.undo()
    time.sleep(4)
    assert not marker.exists()


def test_background_process_holding_the_output_does_not_hang(tmp_path):
    # The child exits at once, but leaves a process that keeps the pipe open.
    code = (
        "import subprocess, sys\n"
        "subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(20)'])\n"
        "print('parent done')\n"
    )
    start = time.monotonic()
    result = python(code, tmp_path)
    assert time.monotonic() - start < 15
    assert result.exit_code == 0
    assert "parent done" in result.output


def test_stdin_is_empty(tmp_path):
    start = time.monotonic()
    result = python("input()", tmp_path)
    assert time.monotonic() - start < 10
    assert result.exit_code != 0
    assert "EOFError" in result.output


def test_secrets_are_not_passed_on(tmp_path, monkeypatch):
    for name in (
        "GEMINI_API_KEY",
        "MY_SECRET_TOKEN",
        "db_password",
        "AWS_ACCESS_KEY_ID",
    ):
        monkeypatch.setenv(name, "hunter2")
    monkeypatch.setenv("HARMLESS_SETTING", "kept")
    result = python("import json, os; print(json.dumps(dict(os.environ)))", tmp_path)
    env = {name.upper(): value for name, value in json.loads(result.output).items()}
    for name in (
        "GEMINI_API_KEY",
        "MY_SECRET_TOKEN",
        "DB_PASSWORD",
        "AWS_ACCESS_KEY_ID",
    ):
        assert name not in env
    assert "hunter2" not in result.output
    assert env["PATH"]
    assert env["HARMLESS_SETTING"] == "kept"
    assert env["NO_COLOR"] == "1"
    assert env["GIT_TERMINAL_PROMPT"] == "0"
    assert env["PYTHONUNBUFFERED"] == "1"


def test_keep_secrets_passes_them_on(tmp_path, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "hunter2-for-devloop")
    code = "import os; print(os.environ['GEMINI_API_KEY'])"
    result = python(code, tmp_path, keep_secrets=True)
    assert result.output == "hunter2-for-devloop\n"


def test_ctrl_c_is_noticed_while_a_long_command_runs(tmp_path):
    # On Windows, Ctrl+C reaches Python only between waits for the command.
    timer = threading.Timer(1, signal.raise_signal, args=(signal.SIGINT,))
    start = time.monotonic()
    timer.start()
    try:
        with pytest.raises(KeyboardInterrupt):
            python("import time; time.sleep(30)", tmp_path, timeout=60)
    finally:
        timer.cancel()
    assert time.monotonic() - start < 10


def test_extra_environment(tmp_path):
    result = run_command(
        [sys.executable, "-c", "import os; print(os.environ['DEVLOOP_TEST'])"],
        cwd=tmp_path,
        timeout=30,
        shell=False,
        env={"DEVLOOP_TEST": "yes"},
    )
    assert result.output == "yes\n"


def test_huge_output_keeps_memory_bounded(tmp_path):
    code = "import sys\nfor _ in range(500): sys.stdout.write('x' * 99_999 + '\\n')"
    tracemalloc.start()
    try:
        result = python(code, tmp_path, max_output_bytes=100_000)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert result.exit_code == 0
    assert len(result.output) <= 100_000 + 100
    assert result.output_truncated_bytes > 0
    # Bytes kept, plus bytes dropped, is everything that was printed.
    newline = 2 if sys.platform == "win32" else 1
    assert result.output_truncated_bytes == 500 * (99_999 + newline) - 100_000
    assert f"… {result.output_truncated_bytes:,} bytes of output cut …" in result.output
    assert peak < 5_000_000  # 50 MB were printed.


def test_cut_never_leaves_half_a_character(tmp_path):
    code = "import sys\nsys.stdout.write('ə' * 100_000)"
    result = python(code, tmp_path, max_output_bytes=1_001)
    head, marker, tail = result.output.split("\n")
    assert re.fullmatch(r"… [\d,]+ bytes of output cut …", marker)
    assert set(head + tail) == {"ə"}


def test_escape_codes_are_removed(tmp_path):
    code = r"print('\x1b[31mred\x1b[0m \x1b]0;title\x07plain \x1b[2Kdone')"
    assert python(code, tmp_path).output == "red plain done\n"


def test_progress_bar_shows_its_last_state(tmp_path):
    code = r"import sys; sys.stdout.write('10%\r50%\r100%\r\ndone\nx\r')"
    assert python(code, tmp_path).output == "100%\ndone\nx"


def test_invalid_utf8_does_not_crash(tmp_path):
    code = r"import sys; sys.stdout.buffer.write(b'ok \xff\xfe end\n')"
    assert (
        python(code, tmp_path).output
        == "ok \N{REPLACEMENT CHARACTER}\N{REPLACEMENT CHARACTER} end\n"
    )


def test_missing_executable_raises_process_error(tmp_path):
    with pytest.raises(
        ProcessError, match="Command not found: no-such-program-xyz"
    ) as excinfo:
        run_command(["no-such-program-xyz"], cwd=tmp_path, timeout=30, shell=False)
    assert not isinstance(excinfo.value, OSError)


@pytest.mark.parametrize("name", ["missing", "file.txt"])
def test_bad_working_directory_raises_process_error(tmp_path, name):
    (tmp_path / "file.txt").write_text("x")
    with pytest.raises(ProcessError, match="not a directory"):
        python("print(1)", tmp_path / name)


def test_nul_byte_in_args_raises_process_error(tmp_path):
    with pytest.raises(ProcessError):
        python("print(1)\0", tmp_path)


def test_working_directory_is_used(tmp_path):
    (tmp_path / "sub").mkdir()
    result = python("import os; print(os.getcwd())", tmp_path / "sub")
    assert os.path.samefile(result.output.strip(), tmp_path / "sub")


def test_raw_output_is_stdout_exactly_as_written(tmp_path):
    code = (
        "import sys; sys.stderr.write('warning'); "
        "sys.stdout.buffer.write(b'a\\0Icon\\r\\0\\x1b[1mb\\r\\n')"
    )
    result = python(code, tmp_path, timeout=30, raw=True)
    assert result.output == "a\0Icon\r\0\x1b[1mb\r\n"
