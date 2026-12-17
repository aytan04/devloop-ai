"""Run a repository's tests in a subprocess and read the results."""

import re
import shlex
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Literal

from devloop.contracts import CaseResult, RunnerError, RunResult
from devloop.output import clip_output
from devloop.process import ProcessError, ProcessResult, run_command

MAX_MESSAGE_LINES = 20
MAX_MESSAGE_CHARS = 2_000

# Compiled files would be written into the repo, and a stale one could hide an
# edit made in the same second as the last run.
_TEST_ENV = {"PYTHONDONTWRITEBYTECODE": "1"}

_PYTEST_EXIT_CODES = {
    2: "the run was interrupted, often by errors while collecting tests",
    3: "pytest hit an internal error",
    4: "pytest was given invalid options or paths",
    5: "no tests were collected",
}

_MODULE_PYTEST = re.compile(r"(?:^|\s)-m\s+pytest\b")

# The JUnit element that marks each outcome, in order of precedence.
_OUTCOMES: tuple[tuple[str, Literal["failed", "error", "skipped"]], ...] = (
    ("failure", "failed"),
    ("error", "error"),
    ("skipped", "skipped"),
)


class SubprocessRunner:
    """Runs the tests with pytest, or with a configured shell command.

    With test_command None, pytest is run by devloop's own Python. A command
    that runs pytest gets the same options, so its results can be read; any
    other command reports a single case, named test_command, that passed if
    the command exited with 0.
    """

    def __init__(self, test_command: str | None = None):
        self.test_command = test_command

    def run_tests(
        self,
        repo: Path,
        *,
        timeout_seconds: float = 300,
        path_filter: str | None = None,
    ) -> RunResult:
        """Run the tests without changing any file in repo.

        path_filter is a test file or node id relative to repo, which pytest
        gets after the other arguments. Only the default command supports it.
        """
        if path_filter is not None and self.test_command is not None:
            raise ValueError("path_filter needs the default pytest command")
        try:
            # The report is written outside the repo, so it never shows up in it.
            folder = tempfile.TemporaryDirectory(
                prefix="devloop-", ignore_cleanup_errors=True
            )
        except OSError as exc:
            raise RunnerError(
                f"Could not create a temporary directory: {exc.strerror or exc}"
            ) from exc
        with folder:
            report = Path(folder.name) / "junit.xml"
            return self._run(repo, report, timeout_seconds, path_filter)

    def _run(
        self, repo: Path, report: Path, timeout: float, path_filter: str | None
    ) -> RunResult:
        options = ["-p", "no:cacheprovider", f"--junitxml={report}"]
        command: list[str] | str
        if self.test_command is None:
            command = [sys.executable, "-m", "pytest", "-q", *options]
            if path_filter is not None:
                command.append(path_filter)
            is_pytest = True
        else:
            command = self.test_command
            is_pytest = _runs_pytest(command)
            if is_pytest:
                command += " " + " ".join(_shell_quote(option) for option in options)
        try:
            result = run_command(
                command,
                cwd=repo,
                timeout=timeout,
                shell=isinstance(command, str),
                env=_TEST_ENV,
            )
        except ProcessError as exc:
            return RunResult(status="broken", output=str(exc))

        output = clip_output(result.output)
        if result.timed_out:
            return RunResult(status="timed_out", output=output)
        if not is_pytest:
            return RunResult(
                status="completed", cases=(_command_case(result),), output=output
            )

        cases, problem = _read_report(report, repo)
        if problem:
            output = _add_note(output, problem)
        code = result.exit_code
        if code in (0, 1) and report.is_file():
            return RunResult(status="completed", cases=cases, output=output)
        if code in (0, 1):
            note = (
                f"pytest exited with code {code} but wrote no report, so the "
                "tests probably did not run."
            )
        elif code in _PYTEST_EXIT_CODES:
            note = f"pytest exited with code {code}: {_PYTEST_EXIT_CODES[code]}."
        else:
            note = f"pytest exited with code {code}."
        return RunResult(status="broken", cases=cases, output=_add_note(output, note))


def _runs_pytest(command: str) -> bool:
    words = command.split(maxsplit=1)
    first = words[0].strip("\"'").lower().removesuffix(".exe") if words else ""
    return first.endswith("pytest") or _MODULE_PYTEST.search(command) is not None


def _shell_quote(argument: str) -> str:
    if sys.platform == "win32":
        return subprocess.list2cmdline([argument])
    return shlex.quote(argument)


def _add_note(output: str, note: str) -> str:
    return f"{output.rstrip()}\n{note}" if output.strip() else note


def _command_case(result: ProcessResult) -> CaseResult:
    """The single case for a test command that is not pytest."""
    if result.exit_code == 0:
        return CaseResult(id="test_command", outcome="passed")
    first = f"The test command exited with code {result.exit_code}."
    lines = result.output.rstrip().splitlines()[-MAX_MESSAGE_LINES:]
    tail = "\n".join(lines)[-(MAX_MESSAGE_CHARS - len(first) - 1) :]
    return CaseResult(
        id="test_command",
        outcome="failed",
        message=f"{first}\n{tail}" if tail else first,
    )


# --- Reading the JUnit report -------------------------------------------------


def _read_report(report: Path, repo: Path) -> tuple[tuple[CaseResult, ...], str]:
    """Return the cases in a JUnit XML report, and a problem reading it, if any.

    A missing or empty report has no cases.
    """
    try:
        data = report.read_bytes()
    except FileNotFoundError:
        return (), ""
    except OSError as exc:
        return (), f"Could not read the test report: {exc.strerror or exc}."
    if not data.strip():
        return (), ""
    try:
        root = ET.fromstring(data)
    except ET.ParseError as exc:
        return (), f"Could not read the test report: {exc}."
    files: dict[str, tuple[str, list[str]] | None] = {}
    return tuple(_case(element, repo, files) for element in root.iter("testcase")), ""


def _case(
    element: ET.Element, repo: Path, files: dict[str, tuple[str, list[str]] | None]
) -> CaseResult:
    node_id = _node_id(
        repo, element.get("classname", ""), element.get("name", ""), files
    )
    for tag, outcome in _OUTCOMES:
        found = element.find(tag)
        if found is not None:
            return CaseResult(id=node_id, outcome=outcome, message=_message(found))
    return CaseResult(id=node_id, outcome="passed")


def _message(element: ET.Element) -> str:
    lines = (element.text or "").strip("\n").splitlines()
    shown = lines[:MAX_MESSAGE_LINES]
    if len(lines) > len(shown):
        shown.append(f"… ({len(lines) - len(shown)} more lines)")
    parts = [(element.get("message") or "").strip(), "\n".join(shown)]
    message = "\n".join(part for part in parts if part)
    if len(message) > MAX_MESSAGE_CHARS:
        message = message[: MAX_MESSAGE_CHARS - 1] + "…"
    return message


def _node_id(
    repo: Path,
    classname: str,
    name: str,
    files: dict[str, tuple[str, list[str]] | None],
) -> str:
    """Turn JUnit names back into a pytest node id, like tests/test_a.py::T::test_b.

    pytest writes the file as a dotted path, followed by any classes. Which
    dots separated folders is found by looking for the file in repo.
    """
    # A file that could not be collected has no classname; name is its path.
    dotted, rest = (classname, [name]) if classname else (name, [])
    if dotted not in files:
        files[dotted] = _find_file(repo, dotted.split("."))
    found = files[dotted]
    if found is None:
        return "::".join(part for part in (classname, name) if part)
    file, classes = found
    return "::".join([file, *classes, *rest])


def _find_file(repo: Path, parts: list[str]) -> tuple[str, list[str]] | None:
    """Return the test file that a dotted path names and the classes after it.

    Leading parts are skipped if needed, in case pytest's rootdir is a folder
    above the repo.
    """
    for start in range(len(parts)):
        for end in range(len(parts), start, -1):
            file = "/".join(parts[start:end]) + ".py"
            if (repo / file).is_file():
                return file, parts[end:]
    return None
