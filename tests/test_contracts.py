import pytest
from pydantic import ValidationError

from devloop.contracts import (
    AssistantMessage,
    CaseResult,
    LLMRequest,
    LLMResponse,
    RunResult,
    ToolCall,
    ToolResult,
    ToolResultsMessage,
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
