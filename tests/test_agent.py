import pytest
from pydantic import BaseModel, TypeAdapter

from devloop.agent import StopDecision, Tool, ToolError, run_agent, say_no_changes
from devloop.context import ContextTrimmer
from devloop.contracts import (
    AssistantMessage,
    Event,
    LLMError,
    LLMRequest,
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
    result = run_agent(client, "go", tools=[READ], max_steps=2, wrap_up=False)

    assert result.status == "step_limit"
    assert result.steps == 2
    assert len(client.requests) == 2
    assert result.messages[-1] == ToolResultsMessage(
        results=(ToolResult(call_id="1", content="A = 1"),)
    )
    assert (result.reason, result.summary) == ("Reached the limit of 2 steps.", "")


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
        RunFinished(status="completed", steps=2, usage=total, summary="done"),
    ]
    adapter = TypeAdapter(Event)
    assert [adapter.validate_json(e.model_dump_json()) for e in events] == events


def test_invalid_configuration_is_rejected():
    with pytest.raises(ValueError, match="max_steps"):
        run_agent(FakeLLMClient([]), "go", max_steps=0)
    with pytest.raises(ValueError, match="unique"):
        run_agent(FakeLLMClient([]), "go", tools=[READ, READ])
    with pytest.raises(ValueError, match="max_tokens_total"):
        run_agent(FakeLLMClient([]), "go", max_tokens_total=0)


# --- Stopping early -----------------------------------------------------------

SUMMARY = reply(text="**Problem** x\n**Changes** a.py\n**Tests** 1 failed")


def wrap_up_prompt(reason):
    return UserMessage(
        content=f"STOP. {reason} Do not call any tools. Reply now with a short "
        "summary using exactly these headings: **Problem**, **Changes** (files and "
        "one line each), **Tests** (the last result), **What's left** (or "
        "'Nothing')."
    )


def stop_at(stop_step, status="stuck", reason="Going in circles."):
    """Return a should_stop that stops before stop_step, and the calls it got."""
    calls = []

    def should_stop(step, usage):
        calls.append((step, usage))
        return StopDecision(status, reason) if step == stop_step else None

    return should_stop, calls


def test_completed_run_makes_no_wrap_up_call_and_its_reply_is_the_summary():
    client = FakeLLMClient([reply(call("1", path="a.py")), DONE])
    result = run_agent(client, "go", tools=[READ])
    assert (result.status, result.reason, result.summary) == ("completed", "", "done")
    assert len(client.requests) == 2


def test_token_budget_stops_before_the_next_call_and_asks_for_a_summary():
    used = Usage(input_tokens=5_000, output_tokens=1_000)
    summary = reply(text="Summary.", usage=Usage(input_tokens=700, output_tokens=50))
    client = FakeLLMClient(
        [
            reply(call("1", path="a.py"), usage=used),
            reply(call("2", path="b.py"), usage=used),
            summary,
        ]
    )
    result = run_agent(
        client, "go", tools=[READ], system="be brief", max_tokens_total=10_000
    )

    reason = "Used 12,000 tokens; the budget is 10,000."
    assert (result.status, result.steps, result.reason) == ("token_budget", 2, reason)
    assert result.summary == "Summary."
    assert result.usage == Usage(input_tokens=10_700, output_tokens=2_050)
    assert len(client.requests) == 3
    wrap_up = client.requests[-1]
    assert wrap_up.tools == ()
    assert wrap_up.max_tokens == 1_500
    assert wrap_up.system == "be brief"
    assert wrap_up.messages[-1] == wrap_up_prompt(reason)
    assert wrap_up.messages[-2] == ToolResultsMessage(
        results=(ToolResult(call_id="2", content="B = 2"),)
    )


def test_token_budget_counts_input_and_output_and_stops_when_it_is_reached():
    used = Usage(input_tokens=60, output_tokens=40)
    client = FakeLLMClient([reply(call("1", path="a.py"), usage=used), SUMMARY])
    result = run_agent(client, "go", tools=[READ], max_tokens_total=100)
    assert (result.status, result.steps) == ("token_budget", 1)


def test_step_limit_asks_for_a_summary_in_a_call_that_is_not_a_step():
    events = []
    client = FakeLLMClient(
        [reply(call("1", path="a.py")), reply(call("2", path="b.py")), SUMMARY]
    )
    result = run_agent(client, "go", tools=[READ], max_steps=2, on_event=events.append)

    reason = "Reached the limit of 2 steps."
    assert (result.status, result.steps, result.reason) == ("step_limit", 2, reason)
    assert result.summary == SUMMARY.message.content
    assert result.messages[-2:] == (wrap_up_prompt(reason), SUMMARY.message)
    assert [e.step for e in events if isinstance(e, StepStarted)] == [1, 2]
    assert events[-2:] == [
        ModelReplied(step=3, response=SUMMARY),
        RunFinished(
            status="step_limit",
            steps=2,
            usage=Usage(),
            reason=reason,
            summary=SUMMARY.message.content,
        ),
    ]


def test_without_wrap_up_no_summary_is_asked_for():
    client = FakeLLMClient([reply(call("1", path="a.py"))])
    result = run_agent(client, "go", tools=[READ], max_steps=1, wrap_up=False)
    assert (result.status, result.summary) == ("step_limit", "")
    assert len(client.requests) == 1


def test_should_stop_ends_the_run_before_the_step_it_stops():
    should_stop, calls = stop_at(3)
    used = Usage(input_tokens=10, output_tokens=1)
    client = FakeLLMClient(
        [
            reply(call("1", path="a.py"), usage=used),
            reply(call("2", path="b.py"), usage=used),
            SUMMARY,
        ]
    )
    events = []
    result = run_agent(
        client, "go", tools=[READ], should_stop=should_stop, on_event=events.append
    )

    assert (result.status, result.steps) == ("stuck", 2)
    assert result.reason == "Going in circles."
    twice = Usage(input_tokens=20, output_tokens=2)
    assert calls == [(1, Usage()), (2, used), (3, twice)]
    assert client.requests[-1].messages[-1] == wrap_up_prompt("Going in circles.")
    assert not any(isinstance(e, StepStarted) and e.step == 3 for e in events)
    assert events[-1].reason == "Going in circles."


def test_stop_after_parallel_calls_answers_them_all_first():
    should_stop, _ = stop_at(2)
    client = FakeLLMClient(
        [reply(call("1", path="a.py"), call("2", path="nope")), SUMMARY]
    )
    run_agent(client, "go", tools=[READ], should_stop=should_stop)

    wrap_up = client.requests[-1]
    assert [r.call_id for r in wrap_up.messages[-2].results] == ["1", "2"]
    # LLMRequest checks the history; it must hold after a round trip too.
    assert LLMRequest.model_validate_json(wrap_up.model_dump_json()) == wrap_up


def test_stop_before_the_first_call_still_asks_for_a_summary():
    should_stop, _ = stop_at(1)
    client = FakeLLMClient([SUMMARY])
    result = run_agent(client, "go", should_stop=should_stop)
    assert (result.status, result.steps) == ("stuck", 0)
    assert result.summary == SUMMARY.message.content
    assert client.requests[0].messages == (
        UserMessage(content="go"),
        wrap_up_prompt("Going in circles."),
    )


def test_failed_wrap_up_ends_the_run_without_a_summary():
    events = []
    client = FakeLLMClient([reply(call("1", path="a.py")), LLMError("overloaded")])
    result = run_agent(client, "go", tools=[READ], max_steps=1, on_event=events.append)

    assert (result.status, result.summary, result.error) == ("step_limit", "", "")
    assert len(client.requests) == 2
    # The request that got no answer is not kept.
    assert result.messages[-1] == ToolResultsMessage(
        results=(ToolResult(call_id="1", content="A = 1"),)
    )
    assert [type(e) for e in events[-2:]] == [ToolFinished, RunFinished]


def test_tool_calls_in_the_wrap_up_reply_are_never_run():
    ran = []
    tool = Tool("read", "", ReadInput, lambda i: ran.append(i.path) or "")
    sneaky = reply(call("2", path="b.py"), text="Summary, and one more read.")
    events = []
    client = FakeLLMClient([reply(call("1", path="a.py")), sneaky])
    result = run_agent(
        client, "go", tools=[tool], max_steps=1, on_event=events.append
    )

    assert ran == ["a.py"]
    assert result.status == "step_limit"
    assert result.summary == "Summary, and one more read."
    assert [e.call.id for e in events if isinstance(e, ToolStarted)] == ["1"]
    assert result.messages[-1] == sneaky.message


# --- Preparing the messages sent ------------------------------------------------

STUB = "[Trimmed to save space:"


def dump(tool_input: ReadInput) -> str:
    return "\n".join(f"{tool_input.path} line {n}" for n in range(100))


DUMP = Tool("dump", "Show a big file.", ReadInput, dump)


def dumps(count):
    return [reply(call(f"d{n}", "dump", path=f"f{n}.py")) for n in range(1, count + 1)]


def sent_results(request):
    return {
        result.call_id: result.content
        for message in request.messages
        if isinstance(message, ToolResultsMessage)
        for result in message.results
    }


def test_later_requests_are_trimmed_but_the_history_is_complete():
    client = FakeLLMClient([*dumps(5), DONE])
    trimmer = ContextTrimmer(high_tokens=1_000, low_tokens=600, keep_recent_steps=1)
    result = run_agent(client, "go", tools=[DUMP], prepare_messages=trimmer)

    assert result.status == "completed"
    assert trimmer.trimmed_count > 0
    first, *_, last = client.requests
    assert STUB not in str(first.messages)
    assert sent_results(last)["d1"].startswith("f1.py line 0\nf1.py line 1\n")
    assert STUB in sent_results(last)["d1"]
    assert sent_results(last)["d5"] == dump(ReadInput(path="f5.py"))
    # The history keeps every output in full.
    history = sent_results(LLMRequest(messages=result.messages[:-1]))
    assert history == {f"d{n}": dump(ReadInput(path=f"f{n}.py")) for n in range(1, 6)}
    # Replies are sent back as they came.
    assert [m for m in last.messages if isinstance(m, AssistantMessage)] == [
        r.message for r in dumps(5)
    ]


def test_the_wrap_up_request_is_prepared_too():
    seen = []
    trimmer = ContextTrimmer(high_tokens=1_000, low_tokens=600, keep_recent_steps=1)

    def prepare(messages, system):
        seen.append(messages)
        return trimmer(messages, system)

    client = FakeLLMClient([*dumps(4), SUMMARY])
    result = run_agent(
        client, "go", tools=[DUMP], system="be brief", max_steps=4,
        prepare_messages=prepare,
    )

    assert result.status == "step_limit"
    assert len(seen) == len(client.requests) == 5
    wrap_up = client.requests[-1]
    assert seen[-1][-1] == wrap_up.messages[-1] == wrap_up_prompt(
        "Reached the limit of 4 steps."
    )
    assert STUB in sent_results(wrap_up)["d1"]
    assert result.messages[-2:] == (wrap_up.messages[-1], SUMMARY.message)
    assert STUB not in str(result.messages)


def test_parallel_calls_and_a_wrap_up_stay_valid_when_trimmed():
    """Every request is checked by LLMRequest when the loop builds it."""
    script = [
        reply(*(call(f"{n}-{k}", "dump", path=f"f{n}{k}.py") for k in "abc"))
        for n in range(1, 7)
    ]
    client = FakeLLMClient([*script, SUMMARY])
    trimmer = ContextTrimmer(high_tokens=1_500, low_tokens=800, keep_recent_steps=1)
    result = run_agent(
        client, "go", tools=[DUMP], max_steps=6, prepare_messages=trimmer
    )

    assert result.status == "step_limit"
    assert trimmer.trim_events > 1
    for request in client.requests:
        for message in request.messages:
            if isinstance(message, ToolResultsMessage):
                ids = [result.call_id for result in message.results]
                assert ids == sorted(ids)


def test_a_trimmer_that_changes_nothing_sends_the_same_requests():
    def requests(**options):
        client = FakeLLMClient([*dumps(3), SUMMARY])
        run_agent(client, "go", tools=[DUMP], system="s", max_steps=3, **options)
        return client.requests

    assert requests() == requests(prepare_messages=lambda messages, system: messages)


def test_an_error_in_prepare_messages_aborts_the_run():
    def broken(messages, system):
        raise RuntimeError("bug")

    with pytest.raises(RuntimeError, match="bug"):
        run_agent(FakeLLMClient([DONE]), "go", prepare_messages=broken)

    calls = []

    def broken_at_wrap_up(messages, system):
        calls.append(messages)
        if len(calls) == 2:
            raise RuntimeError("bug")
        return messages

    with pytest.raises(RuntimeError, match="bug"):
        run_agent(
            FakeLLMClient([reply(call("1", path="a.py"))]),
            "go",
            tools=[READ],
            max_steps=1,
            prepare_messages=broken_at_wrap_up,
        )


# --- What the summary says about changed files -------------------------------

CLAIMS_CHANGES = reply(
    text="**Problem:** x\n\n**Changes:**\n- a.py: fixed it\n\n**Tests:** 1 passed"
)


def stopped_run(summary, changed):
    """A run stopped at its step limit, with changed_files giving changed."""
    asked = []

    def changed_files():
        asked.append(True)
        return changed

    client = FakeLLMClient([reply(call("1", path="a.py")), summary])
    result = run_agent(
        client, "go", tools=[READ], max_steps=1, changed_files=changed_files
    )
    return result, client.requests[-1].messages[-1].content, asked


def test_the_wrap_up_prompt_names_the_files_that_really_changed():
    result, prompt, asked = stopped_run(SUMMARY, ["a.py", "src/b.py"])
    assert prompt == (
        wrap_up_prompt("Reached the limit of 1 steps.").content
        + " Files actually changed in this run: a.py, src/b.py. Only report these "
        "as changes."
    )
    assert asked == [True]
    assert result.summary == SUMMARY.message.content


def test_a_run_without_changes_says_so_whatever_the_model_claims():
    events = []
    client = FakeLLMClient([reply(call("1", path="a.py")), CLAIMS_CHANGES])
    result = run_agent(
        client,
        "go",
        tools=[READ],
        max_steps=1,
        on_event=events.append,
        changed_files=lambda: [],
    )
    prompt = client.requests[-1].messages[-1].content
    assert prompt.endswith(
        "Files actually changed in this run: none. Only report these as changes."
    )
    assert result.summary == (
        "**Problem:** x\n\n**Changes:** No files were changed.\n- a.py: fixed it"
        "\n\n**Tests:** 1 passed"
    )
    assert events[-1].summary == result.summary
    # The history keeps what the model really said.
    assert result.messages[-1] == CLAIMS_CHANGES.message


def test_an_empty_wrap_up_reply_stays_empty():
    result, _, _ = stopped_run(reply(text=""), [])
    assert result.summary == ""


def test_long_lists_of_changes_are_cut_and_names_kept_on_one_line():
    paths = [f"f{n}.py" for n in range(35)]
    _, prompt, _ = stopped_run(SUMMARY, ["two\nlines.py", *paths])
    assert "two lines.py, f0.py," in prompt
    assert "f28.py, and 6 more." in prompt and "f29.py" not in prompt


def test_without_changed_files_the_wrap_up_is_as_before():
    client = FakeLLMClient([reply(call("1", path="a.py")), CLAIMS_CHANGES])
    result = run_agent(client, "go", tools=[READ], max_steps=1)
    reason = "Reached the limit of 1 steps."
    assert client.requests[-1].messages[-1] == wrap_up_prompt(reason)
    assert result.summary == CLAIMS_CHANGES.message.content


def test_changed_files_is_not_asked_when_the_model_finishes_by_itself():
    def changed_files():
        raise AssertionError("not needed")

    client = FakeLLMClient([reply(text="**Changes:** a.py")])
    result = run_agent(client, "go", changed_files=changed_files)
    assert result.summary == "**Changes:** a.py"


@pytest.mark.parametrize(
    ("summary", "expected"),
    [
        ("**Changes:** None", "**Changes:** No files were changed. None"),
        ("**Changes**: a.py", "**Changes**: No files were changed. a.py"),
        ("**Changes** a.py", "**Changes** No files were changed. a.py"),
        ("Changes: a.py", "Changes: No files were changed. a.py"),
        ("**Changes:**\n- a.py", "**Changes:** No files were changed.\n- a.py"),
        ("## Changes\n- a.py", "## Changes\nNo files were changed.\n- a.py"),
        ("### **Changes:**\n- a", "### **Changes:**\nNo files were changed.\n- a"),
        ("x\n**changes:** a.py", "x\n**changes:** No files were changed. a.py"),
        # Not a heading: the sentence goes first.
        ("Changes were planned.", "No files were changed.\n\nChanges were planned."),
        ("## Changes made", "No files were changed.\n\n## Changes made"),
        ("Fixed a.py.", "No files were changed.\n\nFixed a.py."),
        ("  \n", "  \n"),
    ],
)
def test_say_no_changes(summary, expected):
    assert say_no_changes(summary) == expected
