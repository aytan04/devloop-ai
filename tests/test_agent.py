import pytest
from pydantic import BaseModel, TypeAdapter

from devloop.agent import Tool, ToolError, run_agent
from devloop.contracts import (
    AssistantMessage,
    Event,
    LLMError,
    LLMResponse,
    ModelReplied,
    RunFinished,
    RunStarted,
    StepStarted,
    ToolCall,
    ToolFinished,
    ToolResult,
    ToolResultsMessage,
    ToolStarted,
    Usage,
    UserMessage,
)
from devloop.fakes import FakeLLMClient
from devloop.workspace import Workspace


class ReadInput(BaseModel):
    path: str


FILES = {"a.py": "A = 1", "b.py": "B = 2"}


def read(tool_input: ReadInput) -> str:
    if tool_input.path not in FILES:
        raise ToolError(f"no such file: {tool_input.path}")
    return FILES[tool_input.path]


READ = Tool("read", "Read a file.", ReadInput, read)


def call(call_id, name="read", **tool_input):
    return ToolCall(id=call_id, name=name, input=tool_input)


def reply(*calls, text="", stop_reason=None, usage=Usage(), provider_data=None):
    return LLMResponse(
        message=AssistantMessage(
            content=text, tool_calls=calls, provider_data=provider_data
        ),
        stop_reason=stop_reason or ("tool_use" if calls else "end_turn"),
        usage=usage,
    )


DONE = reply(text="done")


def test_reply_without_tools_completes_the_run():
    client = FakeLLMClient([DONE])
    result = run_agent(
        client, "say done", tools=[READ], system="be brief", max_tokens=50
    )

    assert result.status == "completed"
    assert result.steps == 1
    assert result.messages == (UserMessage(content="say done"), DONE.message)
    [request] = client.requests
    assert request.system == "be brief"
    assert request.max_tokens == 50
    assert request.tools == (READ.spec,)
    assert request.tools[0].input_schema["required"] == ["path"]


def test_history_accumulates_and_replies_are_sent_back_unchanged():
    first = reply(
        call("1", path="a.py"), text="reading", provider_data=[{"signature": "x"}]
    )
    second = reply(call("2", path="b.py"))
    client = FakeLLMClient([first, second, DONE])
    result = run_agent(client, "go", tools=[READ])

    history = (
        UserMessage(content="go"),
        first.message,
        ToolResultsMessage(results=(ToolResult(call_id="1", content="A = 1"),)),
        second.message,
        ToolResultsMessage(results=(ToolResult(call_id="2", content="B = 2"),)),
        DONE.message,
    )
    assert [r.messages for r in client.requests] == [
        history[:1],
        history[:3],
        history[:5],
    ]
    assert result.messages == history


def test_parallel_calls_are_answered_in_order_in_one_message():
    calls = [call("1", path="b.py"), call("2", path="nope"), call("3", path="a.py")]
    client = FakeLLMClient([reply(*calls), DONE])
    run_agent(client, "go", tools=[READ])

    assert client.requests[1].messages[-1] == ToolResultsMessage(
        results=(
            ToolResult(call_id="1", content="B = 2"),
            ToolResult(call_id="2", content="no such file: nope", is_error=True),
            ToolResult(call_id="3", content="A = 1"),
        )
    )


@pytest.mark.parametrize(
    "bad_call, expected",
    [
        (call("1", "write", path="a.py"), "Unknown tool 'write'. Available tools: read"),
        (call("1"), "Invalid input for read: path: Field required"),
        (call("1", path=3), "Invalid input for read: path: Input should be a valid string"),
        (call("1", path="nope"), "no such file: nope"),
    ],
    ids=["unknown tool", "missing field", "wrong type", "tool error"],
)
def test_tool_failures_are_reported_to_the_model(bad_call, expected):
    client = FakeLLMClient([reply(bad_call), DONE])
    result = run_agent(client, "go", tools=[READ])

    assert result.status == "completed"
    [tool_result] = client.requests[1].messages[-1].results
    assert tool_result == ToolResult(call_id="1", content=expected, is_error=True)


def test_blocked_path_is_reported_to_the_model(tmp_path):
    workspace = Workspace(tmp_path)
    tool = Tool(
        "read", "", ReadInput, lambda i: workspace.resolve(i.path).read_text()
    )
    client = FakeLLMClient([reply(call("1", path="../secret.txt")), DONE])
    result = run_agent(client, "go", tools=[tool])

    assert result.status == "completed"
    [tool_result] = client.requests[1].messages[-1].results
    assert tool_result.is_error
    assert "'../secret.txt'" in tool_result.content


def test_unexpected_tool_exception_aborts_the_run():
    def broken(tool_input):
        raise KeyError("bug")

    client = FakeLLMClient([reply(call("1", path="a.py"))])
    with pytest.raises(KeyError):
        run_agent(client, "go", tools=[Tool("read", "", ReadInput, broken)])


def test_step_limit_stops_after_running_the_last_tool_calls():
    client = FakeLLMClient([reply(call(str(i), path="a.py")) for i in range(5)])
    result = run_agent(client, "go", tools=[READ], max_steps=2)

    assert result.status == "step_limit"
    assert result.steps == 2
    assert len(client.requests) == 2
    assert result.messages[-1] == ToolResultsMessage(
        results=(ToolResult(call_id="1", content="A = 1"),)
    )


def test_finishing_on_the_last_allowed_step_is_completed():
    client = FakeLLMClient([reply(call("1", path="a.py")), DONE])
    assert run_agent(client, "go", tools=[READ], max_steps=2).status == "completed"


@pytest.mark.parametrize("stop_reason", ["max_tokens", "refusal"])
def test_tools_are_not_run_when_the_reply_was_cut_short(stop_reason):
    ran = []
    tool = Tool("read", "", ReadInput, lambda i: ran.append(i) or "")
    client = FakeLLMClient([reply(call("1", path="a.py"), stop_reason=stop_reason)])
    result = run_agent(client, "go", tools=[tool])

    assert result.status == stop_reason
    assert ran == []


def test_llm_error_ends_the_run_and_keeps_the_history():
    events = []
    client = FakeLLMClient([reply(call("1", path="a.py")), LLMError("overloaded")])
    result = run_agent(client, "go", tools=[READ], on_event=events.append)

    assert (result.status, result.error, result.steps) == ("llm_error", "overloaded", 2)
    assert len(result.messages) == 3
    assert events[-1] == RunFinished(
        status="llm_error", steps=2, usage=Usage(), error="overloaded"
    )


def test_events_are_emitted_in_order_with_total_usage():
    first = reply(
        call("1", path="a.py"),
        call("2", path="b.py"),
        usage=Usage(input_tokens=10, output_tokens=3),
    )
    last = reply(text="done", usage=Usage(input_tokens=20, output_tokens=4))
    events = []
    result = run_agent(
        FakeLLMClient([first, last]), "go", tools=[READ], on_event=events.append
    )

    total = Usage(input_tokens=30, output_tokens=7)
    assert result.usage == total
    assert events == [
        RunStarted(task="go"),
        StepStarted(step=1),
        ModelReplied(step=1, response=first),
        ToolStarted(step=1, call=call("1", path="a.py")),
        ToolFinished(step=1, result=ToolResult(call_id="1", content="A = 1")),
        ToolStarted(step=1, call=call("2", path="b.py")),
        ToolFinished(step=1, result=ToolResult(call_id="2", content="B = 2")),
        StepStarted(step=2),
        ModelReplied(step=2, response=last),
        RunFinished(status="completed", steps=2, usage=total),
    ]
    adapter = TypeAdapter(Event)
    assert [adapter.validate_json(e.model_dump_json()) for e in events] == events


def test_invalid_configuration_is_rejected():
    with pytest.raises(ValueError, match="max_steps"):
        run_agent(FakeLLMClient([]), "go", max_steps=0)
    with pytest.raises(ValueError, match="unique"):
        run_agent(FakeLLMClient([]), "go", tools=[READ, READ])
