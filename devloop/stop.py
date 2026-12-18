"""Decide when to stop a run early, from the results of its test runs."""

import os
import re
import tempfile

from devloop.agent import StopDecision
from devloop.contracts import RunResult, RunStatus, Usage

MAX_SIGNATURE_CHARS = 200

# What failed in a test run: each test id with the start of its message.
Signature = frozenset[tuple[str, str]]

# The test id of a failure of the whole suite.
_SUITE = "<suite>"
_MAX_LISTED_TESTS = 3

_SUITE_PROBLEMS = {
    "broken": "was broken",
    "timed_out": "timed out",
    "completed": "had no passing tests",
}


def _temp_path_pattern() -> re.Pattern[str]:
    """Match a path inside a temporary folder, in lower-case text.

    The separators may be either slash, or doubled backslashes as in a repr.
    """
    sep = r"[\\/]+"
    temp = tempfile.gettempdir()
    roots = {
        r"/tmp",
        rf"[a-z]:{sep}users{sep}[^\\/\s'\"]+{sep}appdata{sep}local{sep}temp",
    }
    for root in (temp, os.path.realpath(temp)):
        root = root.lower().rstrip("\\/")
        if root:
            roots.add(sep.join(re.escape(part) for part in re.split(sep, root)))
    return re.compile(f"(?:{'|'.join(sorted(roots))}){sep}[^\\s'\"]*")


_TEMP_PATH = _temp_path_pattern()
_OBJECT_REPR = re.compile(r"<[^<>]* at 0x[0-9a-f]+>")
_HEX = re.compile(r"0x[0-9a-f]+")
_NUMBER = re.compile(r"\d+(?:\.\d+)?")


def normalise(text: str) -> str:
    """Return text without the details that change from one run to the next.

    Paths in temporary folders, object reprs, hex addresses and numbers become
    placeholders. The result is lower case, with single spaces, and at most
    MAX_SIGNATURE_CHARS long.
    """
    text = _TEMP_PATH.sub("<tmp>", text.lower())
    text = _OBJECT_REPR.sub("<object>", text)
    text = _HEX.sub("<hex>", text)
    text = _NUMBER.sub("<n>", text)
    return " ".join(text.split())[:MAX_SIGNATURE_CHARS]


def signature(result: RunResult) -> Signature:
    """Return what failed in a test run and how, to compare it with other runs.

    That is each failing test with the first line of its message. A suite that
    did not complete, or completed without failures or passes, is one failure:
    its status with the line that best names the problem.
    """
    failures = result.failures
    if result.status != "completed" or not failures:
        problem = f"{result.status} {_problem_line(result.output)}"
        return frozenset({(_SUITE, normalise(problem))})
    return frozenset(
        (case.id, normalise(_first_line(case.message))) for case in failures
    )


def _first_line(text: str) -> str:
    lines = text.strip().splitlines()
    return lines[0] if lines else ""


def _problem_line(output: str) -> str:
    """Return the last error line that pytest marks with "E", or else the last line.

    The end of the output of a suite that could not run is mostly the same for
    every problem, such as pytest's exit code. The "E" lines name the error.
    """
    lines = [line for line in output.splitlines() if line.strip()]
    errors = [line for line in lines if line.startswith("E ")]
    return (errors or lines or [""])[-1]


def run_succeeded(status: RunStatus, tests: RunResult | None) -> bool:
    """Whether a run did its job: the agent finished, and the tests, if run, pass."""
    return status in ("completed", "tests_passed") and (
        tests is None or tests.succeeded
    )


class StopPolicy:
    """Stops a run when its tests pass, or when the same tests keep failing.

    Pass should_stop to run_agent, and tell on_tests about every test run and
    on_edit about every edit. A run is stuck when the same tests fail the same
    way repeat_limit times in a row, each time after an edit. When the tests
    pass after edits, the model is told to stop, and the run is stopped if it
    calls tools for more than green_grace_steps steps after that. Tests that
    passed before the first edit do not count: then the task is something
    other than making them pass.

    last_result is the latest test run that shows whether the suite passes.
    ever_edited says whether the agent changed any file.
    """

    def __init__(self, *, repeat_limit: int = 3, green_grace_steps: int = 1):
        if repeat_limit < 1:
            raise ValueError("repeat_limit must be at least 1")
        if green_grace_steps < 0:
            raise ValueError("green_grace_steps must not be negative")
        self.repeat_limit = repeat_limit
        self.green_grace_steps = green_grace_steps
        # The step that is running, from should_stop, so that on_tests knows
        # when the tests passed.
        self.current_step = 0
        self.repeat_count = 0
        self.green_at_step: int | None = None
        self.last_result: RunResult | None = None
        self.ever_edited = False
        self._failure: Signature | None = None
        self._failure_status = ""
        self._passed_before_edits = False

    @property
    def tests_pass(self) -> bool:
        """Whether the tests passed after edits, with no edits since."""
        return self.green_at_step is not None

    def on_edit(self) -> None:
        """Record a change to a file, after which the tests must pass again."""
        self.ever_edited = True
        self.green_at_step = None

    def on_tests(
        self, result: RunResult, edits_since_last_tests: int, *, partial: bool = False
    ) -> None:
        """Record a test run, and the number of edits since the one before.

        partial means that only some of the tests ran, so a pass says nothing
        about the others.
        """
        edited = edits_since_last_tests > 0
        if edited:
            self.ever_edited = True
            self.green_at_step = None
        if not partial and not self.ever_edited:
            self._passed_before_edits = result.succeeded
        if not (partial and result.succeeded and self.last_result is not None):
            self.last_result = result
        if result.succeeded:
            if not partial:
                self.repeat_count = 0
                self._failure = None
                if (
                    self.ever_edited
                    and not self._passed_before_edits
                    and self.green_at_step is None
                ):
                    self.green_at_step = self.current_step
            return
        self.green_at_step = None
        if edited:
            # Running the tests again without changes proves nothing new.
            failure = signature(result)
            same = failure == self._failure
            self.repeat_count = self.repeat_count + 1 if same else 1
            self._failure = failure
            self._failure_status = result.status

    def should_stop(self, step: int, usage: Usage) -> StopDecision | None:
        """Return why the run must stop before this step, or None to go on."""
        self.current_step = step
        if self.repeat_count >= self.repeat_limit:
            return StopDecision("stuck", self._stuck_reason())
        if (
            self.green_at_step is not None
            and step > self.green_at_step + self.green_grace_steps
        ):
            return StopDecision("tests_passed", "All tests pass.")
        return None

    def _stuck_reason(self) -> str:
        times = f"{self.repeat_limit} times in a row after edits"
        ids = sorted(test_id for test_id, _ in self._failure or ())
        if ids == [_SUITE]:
            problem = _SUITE_PROBLEMS[self._failure_status]
            return f"The test suite {problem} the same way {times}."
        shown = ", ".join(ids[:_MAX_LISTED_TESTS])
        if len(ids) > _MAX_LISTED_TESTS:
            shown += f" and {len(ids) - _MAX_LISTED_TESTS} more"
        return f"The same tests failed the same way {times}: {shown}."
