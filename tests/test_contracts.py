from typing import get_args

import pytest
from pydantic import TypeAdapter, ValidationError

from devloop.contracts import (
    AssistantMessage,
    CaseResult,
    Event,
    LLMRequest,
    LLMResponse,
    RunFinished,
    RunResult,
    RunStatus,
    ToolCall,
    ToolResult,
    ToolResultsMessage,
    Usage,
    UserMessage,
)

USER = UserMessage(content="fix the tests")
CALLS = AssistantMessage(
    tool_calls=(
        ToolCall(id="a", name="read", input={"path": "x.py"}),
        ToolCall(id="b", name="read", input={"path": "y.py"}),
    ),
    provider_data=[{"type": "thinking", "signature": "abc"}],
)


def results(*ids):
    return ToolResultsMessage(
        results=tuple(ToolResult(call_id=i, content="ok") for i in ids)
    )


def test_request_round_trips_through_json():
    request = LLMRequest(messages=(USER, CALLS, results("b", "a")))
    assert LLMRequest.model_validate_json(request.model_dump_json()) == request


@pytest.mark.parametrize(
    "messages",
    [
        (),
        (CALLS, results("a", "b")),
        (USER, AssistantMessage(content="done")),
        (USER, CALLS, USER),
        (USER, CALLS, results("a")),
        (USER, CALLS, results("a", "b", "b")),
        (USER, results("a")),
    ],
    ids=[
        "empty",
        "starts with assistant",
        "ends with assistant",
        "unanswered calls",
        "missing result",
        "duplicate result",
        "result without call",
    ],
)
def test_request_rejects_invalid_history(messages):
    with pytest.raises(ValidationError):
        LLMRequest(messages=messages)


def test_tool_use_response_needs_a_tool_call():
    with pytest.raises(ValidationError):
        LLMResponse(message=AssistantMessage(content="hi"), stop_reason="tool_use")


@pytest.mark.parametrize(
    "status, outcomes, succeeded",
    [
        ("completed", ["passed", "skipped"], True),
        ("completed", ["passed", "failed"], False),
        ("completed", ["passed", "error"], False),
        ("completed", ["skipped"], False),
        ("completed", [], False),
        ("timed_out", ["passed"], False),
        ("broken", ["passed"], False),
    ],
)
def test_run_succeeded(status, outcomes, succeeded):
    cases = tuple(CaseResult(id=str(i), outcome=o) for i, o in enumerate(outcomes))
    assert RunResult(status=status, cases=cases).succeeded is succeeded


def test_run_statuses():
    assert get_args(RunStatus) == (
        *("completed", "step_limit", "max_tokens", "refusal", "llm_error"),
        *("token_budget", "stuck", "tests_passed"),
    )
    with pytest.raises(ValidationError):
        RunFinished(status="gave_up", steps=1, usage=Usage())


def test_run_finished_carries_a_reason_and_a_summary():
    event = RunFinished(
        status="stuck",
        steps=7,
        usage=Usage(input_tokens=10, output_tokens=2),
        reason="The same tests failed the same way 3 times in a row after edits.",
        summary="**Problem** pagination\n**What's left** Nothing",
    )
    assert TypeAdapter(Event).validate_json(event.model_dump_json()) == event


def test_run_finished_from_before_reasons_still_loads():
    event = TypeAdapter(Event).validate_python(
        {"type": "run_finished", "status": "completed", "steps": 1, "usage": {}}
    )
    assert (event.reason, event.summary, event.error) == ("", "", "")
