"""Scripted stand-ins for LLMClient and Runner, for tests without I/O.

Each fake plays back its script in order, raising any exception it contains,
and records the calls it received. Running past the end of the script is an
AssertionError, so that a loop that never stops fails its test.
"""

from collections.abc import Iterable
from pathlib import Path
from typing import NamedTuple

from devloop.contracts import (
    LLMError,
    LLMRequest,
    LLMResponse,
    RunnerError,
    RunResult,
)


class FakeLLMClient:
    def __init__(self, script: Iterable[LLMResponse | LLMError]):
        self._script = list(script)
        self.requests: list[LLMRequest] = []

    def complete(self, request: LLMRequest) -> LLMResponse:
        self.requests.append(request)
        return _play(self._script, len(self.requests), "FakeLLMClient")


class RunCall(NamedTuple):
    repo: Path
    timeout_seconds: float


class FakeRunner:
    def __init__(self, script: Iterable[RunResult | RunnerError]):
        self._script = list(script)
        self.calls: list[RunCall] = []

    def run_tests(self, repo: Path, *, timeout_seconds: float = 300) -> RunResult:
        self.calls.append(RunCall(repo, timeout_seconds))
        return _play(self._script, len(self.calls), "FakeRunner")


def _play(script, call_number, name):
    if call_number > len(script):
        raise AssertionError(
            f"{name} got call {call_number} but its script has {len(script)} step(s)"
        )
    step = script[call_number - 1]
    if isinstance(step, Exception):
        raise step
    return step
