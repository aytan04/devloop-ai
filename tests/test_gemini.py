import inspect
import json
import os
from types import SimpleNamespace

import httpx2
import pytest
from google.genai import errors, types
from pydantic import BaseModel

from devloop.agent import Tool, run_agent
from devloop.context import ContextTrimmer
from devloop.contracts import (
    AssistantMessage,
    LLMClient,
    LLMError,
    LLMRequest,
    ToolCall,
    ToolResult,
    ToolResultsMessage,
    ToolSpec,
    Usage,
    UserMessage,
)
from devloop.gemini import GeminiClient

USER = UserMessage(content="hi")
REQUEST = LLMRequest(messages=(USER,))
SIGNATURE = b"\xff\xfe\x00signature>>??"


class FakeGenai:
    """Stands in for genai.Client: plays a script and records each call."""

    def __init__(self, *script):
        self._script = list(script)
        self.calls = []
        self.models = self

    def generate_content(self, *, model, contents, config):
        self.calls.append(
            SimpleNamespace(model=model, contents=contents, config=config)
        )
        step = self._script.pop(0)
        if isinstance(step, Exception):
            raise step
        return step


def make_client(*script, **kwargs):
    fake = FakeGenai(*script)
    sleeps = []
    client = GeminiClient(genai_client=fake, sleep=sleeps.append, **kwargs)
    return client, fake, sleeps


def response(*parts, finish="STOP", usage=None):
    return types.GenerateContentResponse(
        candidates=[
            types.Candidate(
                content=types.Content(role="model", parts=list(parts)),
                finish_reason=finish,
            )
        ],
        usage_metadata=usage,
    )


def text(value, **kwargs):
    return types.Part(text=value, **kwargs)


def function_call(name, args, id=None, signature=None):
    return types.Part(
        function_call=types.FunctionCall(name=name, args=args, id=id),
        thought_signature=signature,
    )


def api_error(code, message="boom", headers=None, details=None):
    body = {"error": {"code": code, "message": message, "details": details or []}}
    return errors.APIError(code, body, SimpleNamespace(headers=headers or {}))


def results(*items):
    return ToolResultsMessage(results=tuple(items))


# --- Requests -----------------------------------------------------------------


def test_signature_matches_the_protocol():
    assert inspect.signature(GeminiClient.complete) == inspect.signature(
        LLMClient.complete
    )


def test_request_settings_and_tool_schema_conversion():
    schema = {"type": "object", "properties": {"a": {"type": "integer"}}}
    client, fake, _ = make_client(response(text("ok")))
    client.complete(
        LLMRequest(
            system="be brief",
            messages=(USER,),
            tools=(ToolSpec(name="inc", description="Add 1.", input_schema=schema),),
            max_tokens=99,
        )
    )

    [call] = fake.calls
    assert call.model == "gemini-3.8-flash"
    assert call.contents == [types.Content(role="user", parts=[text("hi")])]
    assert call.config.system_instruction == "be brief"
    assert call.config.max_output_tokens == 99
    assert call.config.automatic_function_calling.disable is True
    assert call.config.tools == [
        types.Tool(
            function_declarations=[
                types.FunctionDeclaration(
                    name="inc", description="Add 1.", parameters_json_schema=schema
                )
            ]
        )
    ]


def test_system_and_tools_are_omitted_when_empty():
    client, fake, _ = make_client(response(text("ok")))
    client.complete(REQUEST)
    assert fake.calls[0].config.system_instruction is None
    assert fake.calls[0].config.tools is None


def test_tool_results_are_sent_with_names_and_ids_in_call_order():
    first = response(
        function_call("read", {"path": "a"}, id="x1"),
        function_call("write", {"path": "b"}, id="x2"),
    )
    client, fake, _ = make_client(first, response(text("done")))
    reply = client.complete(REQUEST).message
    client.complete(
        LLMRequest(
            messages=(
                USER,
                reply,
                results(
                    ToolResult(call_id="x2", content="denied", is_error=True),
                    ToolResult(call_id="x1", content="A = 1"),
                ),
            )
        )
    )

    assert fake.calls[1].contents[2] == types.Content(
        role="user",
        parts=[
            types.Part.from_function_response(
                name="read", id="x1", response={"result": "A = 1"}
            ),
            types.Part.from_function_response(
                name="write", id="x2", response={"error": "denied"}
            ),
        ],
    )


def test_original_content_is_replayed_unchanged_after_a_json_round_trip():
    first = response(
        text("let me think", thought=True),
        text("Reading."),
        function_call("read", {"path": "a", "limit": None}, "x1", SIGNATURE),
        function_call("read", {"path": "b"}, "x2"),
    )
    original = first.candidates[0].content.model_copy(deep=True)
    client, fake, _ = make_client(first, response(text("done")))
    reply = client.complete(REQUEST).message
    json.dumps(reply.provider_data)

    follow_up = LLMRequest(
        messages=(
            USER,
            AssistantMessage.model_validate_json(reply.model_dump_json()),
            results(
                ToolResult(call_id="x1", content="1"),
                ToolResult(call_id="x2", content="2"),
            ),
        )
    )
    client.complete(follow_up)

    replayed = fake.calls[1].contents[1]
    assert replayed == original
    assert replayed.parts[2].thought_signature == SIGNATURE


def test_consecutive_user_turns_are_sent_as_one():
    """A run that is stopped adds a message right after the tool results."""
    call = ToolCall(id="x1", name="read", input={"path": "a"})
    stop = UserMessage(content="STOP. Reply with a summary.")
    client, fake, _ = make_client(response(text("done")), response(text("done")))
    client.complete(
        LLMRequest(
            messages=(
                USER,
                AssistantMessage(tool_calls=(call,)),
                results(ToolResult(call_id="x1", content="1")),
                stop,
            )
        )
    )
    client.complete(LLMRequest(messages=(USER, stop)))

    first, second = (c.contents for c in fake.calls)
    assert [content.role for content in first] == ["user", "model", "user"]
    assert first[2] == types.Content(
        role="user",
        parts=[
            types.Part.from_function_response(
                name="read", id="x1", response={"result": "1"}
            ),
            text("STOP. Reply with a summary."),
        ],
    )
    assert second == [
        types.Content(
            role="user", parts=[text("hi"), text("STOP. Reply with a summary.")]
        )
    ]


def test_assistant_message_without_provider_data_is_rebuilt():
    call = ToolCall(id="x1", name="read", input={"path": "a"})
    client, fake, _ = make_client(response(text("done")))
    client.complete(
        LLMRequest(
            messages=(
                USER,
                AssistantMessage(content="Reading.", tool_calls=(call,)),
                results(ToolResult(call_id="x1", content="1")),
            )
        )
    )
    assert fake.calls[0].contents[1] == types.Content(
        role="model",
        parts=[text("Reading."), function_call("read", {"path": "a"}, "x1")],
    )


def test_trimming_keeps_the_original_content_and_thought_signature():
    first = response(
        text("let me think", thought=True),
        text("Reading."),
        function_call("read", {"path": "a"}, "x1", SIGNATURE),
    )
    original = first.candidates[0].content.model_copy(deep=True)
    client, fake, _ = make_client(first, *(response(text("done")) for _ in range(2)))
    reply = client.complete(REQUEST).message

    big = "\n".join(f"line {n}" for n in range(300))
    later = ToolCall(id="x2", name="read", input={"path": "b"})
    history = (
        USER,
        reply,
        results(ToolResult(call_id="x1", content=big)),
        AssistantMessage(content="Now b.", tool_calls=(later,)),
        results(ToolResult(call_id="x2", content="short")),
    )
    trimmer = ContextTrimmer(high_tokens=200, low_tokens=100, keep_recent_steps=1)
    view = trimmer(history, "")
    assert view[1] is reply
    client.complete(LLMRequest(messages=history))
    client.complete(LLMRequest(messages=view))

    full, trimmed = (call.contents for call in fake.calls[1:])
    assert trimmed[1] == full[1] == original
    assert trimmed[1].parts[2].thought_signature == SIGNATURE
    assert trimmed[3:] == full[3:]
    [answer] = trimmed[2].parts
    assert answer.function_response.id == "x1"
    assert answer.function_response.name == "read"
    stub = answer.function_response.response["result"]
    assert stub.startswith("line 0\nline 1\nline 2\n[Trimmed to save space: 297 more")
    assert full[2].parts[0].function_response.response["result"] == big


# --- Responses ----------------------------------------------------------------


def test_text_reply_ends_the_turn_and_leaves_out_thoughts():
    client, _, _ = make_client(
        response(text("hmm", thought=True), text("Hel"), text("lo"))
    )
    reply = client.complete(REQUEST)
    assert reply.stop_reason == "end_turn"
    assert reply.message.content == "Hello"
    assert reply.message.tool_calls == ()


def test_parallel_calls_keep_their_ids():
    client, _, _ = make_client(
        response(function_call("f", {"a": 1}, "x1"), function_call("g", None, "x2"))
    )
    reply = client.complete(REQUEST)
    assert reply.stop_reason == "tool_use"
    assert reply.message.tool_calls == (
        ToolCall(id="x1", name="f", input={"a": 1}),
        ToolCall(id="x2", name="g", input={}),
    )


def test_missing_ids_are_generated_but_not_sent_to_gemini():
    calls = [function_call("f", {"a": 1}), function_call("f", {"a": 2})]
    client, fake, _ = make_client(
        response(*calls), response(*calls), response(text("done"))
    )
    first = client.complete(REQUEST).message
    assert [c.id for c in first.tool_calls] == ["call_1_1", "call_1_2"]

    history = (
        USER,
        first,
        results(
            ToolResult(call_id="call_1_2", content="two"),
            ToolResult(call_id="call_1_1", content="one"),
        ),
    )
    second = client.complete(LLMRequest(messages=history)).message
    assert [c.id for c in second.tool_calls] == ["call_2_1", "call_2_2"]
    assert fake.calls[1].contents[2].parts == [
        types.Part.from_function_response(name="f", response={"result": "one"}),
        types.Part.from_function_response(name="f", response={"result": "two"}),
    ]


@pytest.mark.parametrize(
    "finish, expected",
    [
        ("STOP", "end_turn"),
        ("MAX_TOKENS", "max_tokens"),
        ("SAFETY", "refusal"),
        ("PROHIBITED_CONTENT", "refusal"),
        ("BLOCKLIST", "refusal"),
        ("SPII", "refusal"),
        ("RECITATION", "refusal"),
    ],
)
def test_finish_reasons(finish, expected):
    client, _, _ = make_client(response(text("partial"), finish=finish))
    assert client.complete(REQUEST).stop_reason == expected


def test_truncated_reply_with_a_call_is_not_tool_use():
    client, _, _ = make_client(
        response(function_call("f", {}, "x1"), finish="MAX_TOKENS")
    )
    assert client.complete(REQUEST).stop_reason == "max_tokens"


def test_refusal_without_content():
    candidate = types.Candidate(finish_reason="SAFETY")
    client, _, _ = make_client(types.GenerateContentResponse(candidates=[candidate]))
    reply = client.complete(REQUEST)
    assert reply.stop_reason == "refusal"
    assert reply.message == AssistantMessage()


def test_blocked_prompt_is_a_refusal():
    feedback = types.GenerateContentResponsePromptFeedback(block_reason="SAFETY")
    client, _, _ = make_client(types.GenerateContentResponse(prompt_feedback=feedback))
    assert client.complete(REQUEST).stop_reason == "refusal"


@pytest.mark.parametrize(
    "bad_response, message",
    [
        (response(finish="MALFORMED_FUNCTION_CALL"), "MALFORMED_FUNCTION_CALL"),
        (response(text("x"), finish=None), "no finish reason"),
        (types.GenerateContentResponse(), "no candidates"),
    ],
)
def test_unusable_responses_raise_llm_error(bad_response, message):
    client, _, _ = make_client(bad_response)
    with pytest.raises(LLMError, match=message):
        client.complete(REQUEST)


@pytest.mark.parametrize(
    "counts, expected",
    [
        ((10, 5, 7), Usage(input_tokens=10, output_tokens=12)),
        ((10, 5, None), Usage(input_tokens=10, output_tokens=5)),
        ((None, None, None), Usage()),
    ],
)
def test_usage(counts, expected):
    prompt, candidates, thoughts = counts
    metadata = types.GenerateContentResponseUsageMetadata(
        prompt_token_count=prompt,
        candidates_token_count=candidates,
        thoughts_token_count=thoughts,
    )
    client, _, _ = make_client(response(text("ok"), usage=metadata))
    assert client.complete(REQUEST).usage == expected


# --- Retries ------------------------------------------------------------------


@pytest.mark.parametrize(
    "error",
    [
        *(api_error(code) for code in (429, 500, 503, 504)),
        httpx2.ConnectError("refused"),
        httpx2.ReadTimeout("slow"),
    ],
    ids=["429", "500", "503", "504", "connect", "timeout"],
)
def test_transient_error_is_retried(error):
    client, fake, sleeps = make_client(error, response(text("ok")))
    assert client.complete(REQUEST).message.content == "ok"
    assert len(fake.calls) == 2
    assert len(sleeps) == 1
    assert 1 <= sleeps[0] <= 1.25


def test_gives_up_after_max_retries():
    client, fake, sleeps = make_client(
        *(api_error(503, "overloaded") for _ in range(3)), max_retries=2
    )
    with pytest.raises(LLMError, match="503: overloaded .*after 3 attempts"):
        client.complete(REQUEST)
    assert len(fake.calls) == 3
    assert len(sleeps) == 2


def test_backoff_doubles_up_to_the_cap():
    client, _, sleeps = make_client(*(api_error(503) for _ in range(8)), max_retries=7)
    with pytest.raises(LLMError):
        client.complete(REQUEST)
    for delay, base in zip(sleeps, [1, 2, 4, 8, 16, 30, 30], strict=True):
        assert base <= delay <= min(30, base * 1.25)


@pytest.mark.parametrize(
    "error",
    [
        api_error(429, headers={"retry-after": "42"}),
        api_error(
            429,
            details=[
                {
                    "@type": "type.googleapis.com/google.rpc.RetryInfo",
                    "retryDelay": "42s",
                }
            ],
        ),
    ],
    ids=["header", "retry info"],
)
def test_server_retry_hint_is_honoured(error):
    client, _, sleeps = make_client(error, response(text("ok")))
    client.complete(REQUEST)
    assert sleeps == [42]


def test_very_long_retry_hint_gives_up():
    client, fake, sleeps = make_client(api_error(429, headers={"retry-after": "3600"}))
    with pytest.raises(LLMError, match="wait 3600s"):
        client.complete(REQUEST)
    assert (len(fake.calls), sleeps) == (1, [])


@pytest.mark.parametrize("code", [400, 401, 403, 404])
def test_permanent_errors_are_not_retried(code):
    client, fake, sleeps = make_client(api_error(code, "nope\nlong details"))
    with pytest.raises(LLMError, match=rf"^Gemini API error {code}: nope$"):
        client.complete(REQUEST)
    assert (len(fake.calls), sleeps) == (1, [])


def test_unexpected_sdk_error_becomes_llm_error():
    client, fake, _ = make_client(ValueError("bad json"))
    with pytest.raises(LLMError, match="bad json"):
        client.complete(REQUEST)
    assert len(fake.calls) == 1


def test_missing_api_key_is_reported(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(ValueError, match="GEMINI_API_KEY"):
        GeminiClient()


# --- Live ---------------------------------------------------------------------


class AddInput(BaseModel):
    a: int
    b: int


@pytest.mark.live
@pytest.mark.skipif(not os.environ.get("GEMINI_API_KEY"), reason="no GEMINI_API_KEY")
def test_live_agent_calls_a_tool():
    calls = []

    def add(tool_input: AddInput) -> str:
        calls.append((tool_input.a, tool_input.b))
        return str(tool_input.a + tool_input.b)

    result = run_agent(
        GeminiClient(),
        "Use the add tool to work out 48213 + 90417, then reply with the sum.",
        tools=[Tool("add", "Add two integers.", AddInput, add)],
        max_steps=5,
    )

    assert result.status == "completed", result.error
    assert (48213, 90417) in calls
    assert "138630" in result.messages[-1].content.replace(",", "")
