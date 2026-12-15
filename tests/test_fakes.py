import inspect
from pathlib import Path

import pytest

from devloop.contracts import (
    AssistantMessage,
    LLMClient,
    LLMError,
    LLMRequest,
    LLMResponse,
    Runner,
    RunnerError,
    RunResult,
    UserMessage,
)
from devloop.fakes import FakeLLMClient, FakeRunner

REQUEST = LLMRequest(messages=(UserMessage(content="hi"),))
REPLY = LLMResponse(message=AssistantMessage(content="hello"), stop_reason="end_turn")
RUN = RunResult(status="completed")


def test_fakes_match_the_protocol_signatures():
    for fake, protocol, method in [
        (FakeLLMClient, LLMClient, "complete"),
        (FakeRunner, Runner, "run_tests"),
    ]:
        assert inspect.signature(getattr(fake, method)) == inspect.signature(
            getattr(protocol, method)
        )


def test_fake_llm_client_plays_script_and_records_requests():
    client = FakeLLMClient([LLMError("overloaded"), REPLY])
    with pytest.raises(LLMError, match="overloaded"):
        client.complete(REQUEST)
    assert client.complete(REQUEST) == REPLY
    assert client.requests == [REQUEST, REQUEST]


def test_fake_runner_plays_script_and_records_calls():
    runner = FakeRunner([RunnerError("no python"), RUN])
    with pytest.raises(RunnerError, match="no python"):
        runner.run_tests(Path("repo"))
    assert runner.run_tests(Path("repo"), timeout_seconds=5) == RUN
    assert runner.calls == [(Path("repo"), 300), (Path("repo"), 5)]


def test_fakes_fail_when_the_script_runs_out():
    with pytest.raises(AssertionError, match="call 1 .* 0 step"):
        FakeLLMClient([]).complete(REQUEST)
    with pytest.raises(AssertionError, match="call 1 .* 0 step"):
        FakeRunner([]).run_tests(Path("repo"))
