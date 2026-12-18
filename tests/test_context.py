import itertools

import pytest

from devloop.agent import run_agent
from devloop.context import ContextTrimmer, estimate_tokens, keep_all, message_tokens
from devloop.contracts import (
    AssistantMessage,
    LLMRequest,
    LLMResponse,
    ToolCall,
    ToolResult,
    ToolResultsMessage,
    UserMessage,
)
from devloop.fakes import FakeLLMClient
from devloop.read_tools import make_read_tools
from devloop.workspace import Workspace

TASK = UserMessage(content="Fix the bug.")
_ids = itertools.count(1)


def big(tag, chars=800):
    """Text of about chars characters, in short numbered lines."""
    lines = []
    while sum(len(line) + 1 for line in lines) < chars:
        lines.append(f"{tag} line {len(lines) + 1}")
    return "\n".join(lines)


def call(name, **tool_input):
    return ToolCall(id=f"c{next(_ids)}", name=name, input=tool_input)


def step(*pairs, text="", provider_data=None):
    """One step: an assistant message with the calls, and their results.

    Each pair is (call, content) or (call, content, is_error).
    """
    calls = tuple(pair[0] for pair in pairs)
    results = tuple(
        ToolResult(call_id=pair[0].id, content=pair[1], is_error=pair[2:] == (True,))
        for pair in pairs
    )
    return (
        AssistantMessage(content=text, tool_calls=calls, provider_data=provider_data),
        ToolResultsMessage(results=results),
    )


def history(*steps):
    return (TASK, *(message for one_step in steps for message in one_step))


def read(path, content=None):
    return step((call("read_file", path=path), content or big(path)))


# With big() reads of about 200 tokens, the last three steps fit under LOW.
HIGH, LOW = 1000, 700


def seven_reads():
    return [read(f"f{n}.py") for n in range(1, 8)]


def total(messages, system=""):
    return estimate_tokens(system) + sum(map(message_tokens, messages))


def results(messages):
    """Every result in the history, by call id."""
    return {
        result.call_id: result
        for message in messages
        if isinstance(message, ToolResultsMessage)
        for result in message.results
    }


def trimmed_ids(original, view):
    old = results(original)
    return {
        call_id
        for call_id, result in results(view).items()
        if result.content != old[call_id].content
    }


def first_trimmed(messages, **options):
    """Return the id of the one result trimmed when one trim is enough."""
    size = total(messages)
    options.setdefault("keep_recent_steps", 1)
    trimmer = ContextTrimmer(high_tokens=size - 1, low_tokens=size - 2, **options)
    [trimmed] = trimmed_ids(messages, trimmer(messages, ""))
    return trimmed


def check_request(view):
    """The view is a valid request with the same results in the same order."""
    LLMRequest(messages=view)


# --- Estimates ----------------------------------------------------------------


def test_estimates():
    assert estimate_tokens("") == 0
    assert estimate_tokens("abcd") == 1
    assert estimate_tokens("abcde") == 2
    assert message_tokens(UserMessage(content="x" * 40)) == 10
    calls = (ToolCall(id="1", name="read_file", input={"path": "a.py"}),)
    # Text, then the name and the input as JSON: "hi" "read_file" {"path": "a.py"}
    assistant = AssistantMessage(
        content="hi", tool_calls=calls, provider_data={"huge": "x" * 10_000}
    )
    assert message_tokens(assistant) == estimate_tokens('hiread_file{"path": "a.py"}')
    tool_results = ToolResultsMessage(
        results=(
            ToolResult(call_id="1", content="x" * 30),
            ToolResult(call_id="2", content="y" * 10),
        )
    )
    assert message_tokens(tool_results) == 10


def test_keep_all_returns_its_input():
    messages = history(read("a.py"))
    assert keep_all(messages, "system") is messages


# --- When to trim -------------------------------------------------------------


def test_under_the_high_mark_nothing_changes():
    messages = history(read("a.py"), read("b.py"), read("c.py"), read("d.py"))
    trimmer = ContextTrimmer(high_tokens=total(messages), low_tokens=10)
    view = trimmer(messages, "")

    assert view is messages
    stats = (trimmer.trimmed_count, trimmer.trim_events, trimmer.saved_tokens)
    assert stats == (0, 0, 0)
    assert trimmer.last_total == total(messages)


def test_over_the_high_mark_trims_until_under_the_low_mark():
    data = {"key": [1, 2]}
    steps = [read(f"file{n}.py") for n in range(1, 7)]
    steps[0] = step(
        (call("read_file", path="file1.py"), big("file1.py")),
        text="Let me look.",
        provider_data=data,
    )
    steps += [read(f"small{n}.py", f"small {n}") for n in range(1, 4)]
    messages = history(*steps)
    trimmer = ContextTrimmer(high_tokens=HIGH, low_tokens=LOW)
    view = trimmer(messages, "")

    assert total(messages) > HIGH
    assert trimmer.last_total == total(view) <= LOW
    assert len(view) == len(messages)
    # Steps 7 to 9, the last three, are the same objects.
    assert all(view[i] is messages[i] for i in range(13, 19))
    # The task and every assistant message are the same objects.
    for original, sent in zip(messages, view):
        if not isinstance(original, ToolResultsMessage):
            assert sent is original
    assert view[1].provider_data is messages[1].provider_data == data
    # Trimming stopped once the history was short enough: step 6 is untrimmed,
    # and without the last trim, the history would be over the low mark.
    trimmed = trimmed_ids(messages, view)
    assert 0 < len(trimmed) < 6
    assert view[12] is messages[12]
    last_index = max(i for i, m in enumerate(view) if m is not messages[i])
    undone = (*view[:last_index], messages[last_index], *view[last_index + 1 :])
    assert total(undone) > LOW
    check_request(view)


def test_the_system_prompt_counts():
    messages = history(*(read(f"f{n}.py") for n in range(1, 6)))
    size = total(messages)
    without = ContextTrimmer(high_tokens=size, low_tokens=100)
    assert without(messages, "") is messages
    with_system = ContextTrimmer(high_tokens=size, low_tokens=100)
    assert with_system(messages, "s" * 40) is not messages
    assert with_system.last_total == total(with_system(messages, "s" * 40), "s" * 40)


def test_every_trimmed_view_is_a_valid_request():
    """Parallel calls, results in another order, errors and a closing message."""
    steps = []
    for n in range(1, 10):
        first = call("read_file", path=f"m{n}.py")
        second = call("search", pattern=f"p{n}")
        assistant = AssistantMessage(tool_calls=(first, second))
        answers = ToolResultsMessage(
            results=(
                ToolResult(call_id=second.id, content=big(f"s{n}", 500), is_error=True),
                ToolResult(call_id=first.id, content=big(f"r{n}", 900)),
            )
        )
        steps.append((assistant, answers))
    trimmer = ContextTrimmer(high_tokens=600, low_tokens=300, keep_recent_steps=2)
    for count in range(1, len(steps) + 1):
        messages = history(*steps[:count])
        for sent in (messages, (*messages, UserMessage(content="STOP. Summarise."))):
            view = trimmer(sent, "")
            check_request(view)
            for original, new in zip(sent, view):
                assert type(new) is type(original)
                if isinstance(original, ToolResultsMessage):
                    assert [(r.call_id, r.is_error) for r in new.results] == [
                        (r.call_id, r.is_error) for r in original.results
                    ]
    assert trimmer.trimmed_count > 4


# --- What to trim first -------------------------------------------------------


def test_a_file_read_again_or_changed_later_goes_first():
    old_b = read("b.py", big("b.py", 2000))
    a = read("a.py", big("a.py", 800))
    edit = call("edit_file", path="./a.py", old_string="x", new_string="y")
    edit_a = step((edit, "ok"))
    messages = history(old_b, a, edit_a, read("c.py", "short"))
    assert first_trimmed(messages) == a[1].results[0].call_id

    # Reading the file again counts too, and so does creating it.
    for later in (
        read("src/../a.py", "short"),
        step((call("create_file", path="a.py", content="x"), "ok")),
    ):
        messages = history(old_b, a, later, read("c.py", "short"))
        assert first_trimmed(messages) == a[1].results[0].call_id

    # Without a later call about a.py, the larger read goes first.
    messages = history(old_b, a, read("c.py", "short"))
    assert first_trimmed(messages) == old_b[1].results[0].call_id


def test_an_old_test_run_goes_first_once_a_newer_one_exists():
    other = read("c.py", big("c.py", 3000))
    tests = step((call("run_tests"), big("Tests: 1 failed", 1000)))
    newer = step((call("run_tests"), "Tests: 1 passed"))
    messages = history(other, tests, read("d.py", "short"), newer)
    assert first_trimmed(messages) == tests[1].results[0].call_id

    messages = history(other, tests, read("d.py", "short"))
    assert first_trimmed(messages) == other[1].results[0].call_id


def test_a_listing_or_search_repeated_with_the_same_input_goes_first():
    other = read("c.py", big("c.py", 3000))
    tools = [("list_files", {"path": "."}), ("search", {"pattern": "x"})]
    for name, tool_input in tools:
        first = step((call(name, **tool_input), big(name, 1000)))
        again = step((call(name, **tool_input), "short"))
        messages = history(other, first, again, read("d.py", "short"))
        assert first_trimmed(messages) == first[1].results[0].call_id

        changed = step((call(name, **tool_input, max_results=5), "short"))
        messages = history(other, first, changed, read("d.py", "short"))
        assert first_trimmed(messages) == other[1].results[0].call_id


def test_within_a_group_larger_goes_first_then_older():
    small = read("a.py", big("a.py", 600))
    large = read("b.py", big("b.py", 1200))
    same = read("c.py", big("c.py", 600))
    assert first_trimmed(history(small, large, read("z.py", "x"))) == (
        large[1].results[0].call_id
    )
    assert first_trimmed(history(small, same, read("z.py", "x"))) == (
        small[1].results[0].call_id
    )
    # The same among outputs that are out of date.
    rereads = (read("a.py", "x"), read("b.py", "x"), read("c.py", "x"))
    assert first_trimmed(history(small, large, same, *rereads)) == (
        large[1].results[0].call_id
    )
    assert first_trimmed(history(small, same, *rereads)) == small[1].results[0].call_id


def test_plans_and_short_outputs_are_never_trimmed():
    plan_call = call("update_plan", steps=[{"text": "x", "status": "pending"}])
    plan = step((plan_call, big("Plan saved:", 2000)))
    short = read("a.py", "x" * 199)
    edge = read("b.py", "\n".join(f"line {n}" for n in range(30))[:200])
    assert len(edge[1].results[0].content) == 200
    messages = history(plan, short, edge)
    trimmer = ContextTrimmer(high_tokens=2, low_tokens=1, keep_recent_steps=0)
    view = trimmer(messages, "")
    assert trimmed_ids(messages, view) == {edge[1].results[0].call_id}
    assert trimmer.trimmed_count == 1


def test_an_output_whose_stub_would_be_longer_is_not_trimmed():
    # Three long lines: the stub keeps 200 characters of each, plus its note.
    lines = read("a.py", "\n".join("x" * 199 for _ in range(3)))
    messages = history(lines)
    trimmer = ContextTrimmer(high_tokens=2, low_tokens=1, keep_recent_steps=0)
    assert trimmer(messages, "") is messages


# --- Stubs --------------------------------------------------------------------


def test_stub_keeps_the_first_lines_and_says_what_was_cut():
    more = [f"more {n}" for n in range(7)]
    content = "\n".join(["A" * 300, "second", "third", *more])
    target = step((call("read_file", path="a.py"), content, True))
    messages = history(read("z.py", "x"), target, read("y.py", "x"))
    trimmer = ContextTrimmer(high_tokens=2, low_tokens=1, keep_recent_steps=1)
    view = trimmer(messages, "")
    assert trimmed_ids(messages, view) == {target[0].tool_calls[0].id}
    result = results(view)[target[0].tool_calls[0].id]

    kept = "\n".join(["A" * 200, "second", "third"])
    assert result.content == (
        f"{kept}\n[Trimmed to save space: 7 more lines ({len(content) - len(kept):,} "
        "characters) of read_file output from step 2. Call read_file again if you "
        "need it.]"
    )
    assert result.is_error
    assert result.call_id == target[0].tool_calls[0].id


def test_test_runs_have_their_own_hint():
    trimmer = ContextTrimmer()
    stub = trimmer.stub(big("Tests: 1 failed", 1000), "run_tests", 4)
    assert stub.startswith("Tests: 1 failed line 1\nTests: 1 failed line 2\n")
    assert stub.endswith(
        "of run_tests output from step 4. Call run_tests again for the current result.]"
    )


def test_stub_details():
    trimmer = ContextTrimmer(keep_head_lines=0)
    assert trimmer.stub("a\nb\n", "search", 1) == (
        "[Trimmed to save space: 2 more lines (4 characters) of search output from "
        "step 1. Call search again if you need it.]"
    )
    one = ContextTrimmer(keep_head_lines=1).stub("a\nb", "search", 1)
    assert "1 more line (2 characters)" in one


def test_stubs_are_the_same_every_time():
    messages = history(*seven_reads())
    first, second = (
        ContextTrimmer(high_tokens=HIGH, low_tokens=LOW)(messages, "") for _ in range(2)
    )
    assert first == second
    trimmer = ContextTrimmer(high_tokens=HIGH, low_tokens=LOW)
    assert trimmer(messages, "") == trimmer(messages, "") == first
    assert trimmer.trimmed_count == len(trimmed_ids(messages, first))


# --- Over time ----------------------------------------------------------------


def test_trimmed_outputs_stay_trimmed_and_new_trims_wait_for_the_high_mark():
    trimmer = ContextTrimmer(high_tokens=HIGH, low_tokens=LOW)
    steps = seven_reads()
    view = trimmer(history(*steps), "")
    assert trimmer.trim_events == 1
    trimmed = trimmed_ids(history(*steps), view)
    assert trimmed

    # A small step, still under the high mark: nothing earlier changes.
    steps.append(read("small.py", "x"))
    later = trimmer(history(*steps), "")
    assert trimmer.last_total <= HIGH
    assert later[: len(view)] == view
    assert trimmer.trim_events == 1

    # More steps: no new trim until the high mark is crossed again.
    calls_without_trim = 0
    while True:
        steps.append(read(f"g{len(steps)}.py", big("g", 400)))
        messages = history(*steps)
        # What the trimmer finds before trimming: the last view and the new step.
        found = trimmer.last_total + message_tokens(messages[-2]) + message_tokens(
            messages[-1]
        )
        sent = trimmer(messages, "")
        check_request(sent)
        # Earlier stubs are kept exactly.
        for call_id in trimmed:
            assert results(sent)[call_id] == results(view)[call_id]
        if trimmer.trim_events == 1:
            assert found <= HIGH
            assert sent[: len(later)] == later
            calls_without_trim += 1
        else:
            assert found > HIGH
            break
    assert calls_without_trim >= 1
    assert trimmer.trim_events == 2
    assert trimmer.last_total <= LOW


def test_protected_steps_become_trimmable_as_the_run_goes_on():
    steps = [read(f"f{n}.py", big(f"f{n}.py", 2000)) for n in range(1, 4)]
    trimmer = ContextTrimmer(high_tokens=500, low_tokens=300, keep_recent_steps=3)
    messages = history(*steps)
    assert total(messages) > 500
    assert trimmer(messages, "") is messages
    assert trimmer.trim_events == 0

    steps.append(read("small.py", "x"))
    messages = history(*steps)
    view = trimmer(messages, "")
    assert trimmed_ids(messages, view) == {steps[0][1].results[0].call_id}


def test_ids_that_repeat_in_later_steps_are_not_mixed_up():
    def same_id_step(path, content=None):
        tool_call = ToolCall(id="1", name="read_file", input={"path": path})
        return step((tool_call, content or big(path)))

    steps = [same_id_step(f"f{n}.py") for n in range(1, 8)]
    trimmer = ContextTrimmer(high_tokens=HIGH, low_tokens=LOW)
    messages = history(*steps)
    view = trimmer(messages, "")
    for index in range(9, 15):  # The last three steps.
        assert view[index] is messages[index]
    assert view[2] is not messages[2]
    # Still the same after another step.
    steps.append(same_id_step("small.py", "x"))
    again = trimmer(history(*steps), "")
    assert trimmer.trim_events == 1
    assert again[: len(view)] == view
    assert again[-1] is steps[-1][1]


def test_a_stored_stub_only_replaces_the_output_it_was_made_for():
    trimmer = ContextTrimmer(high_tokens=HIGH, low_tokens=LOW)
    messages = history(*seven_reads())
    trimmer(messages, "")
    assert trimmer.trim_events == 1
    other = history(*(read(f"other{n}.py") for n in range(1, 3)))
    assert trimmer(other, "") is other


def test_a_stored_stub_is_not_used_for_other_content_with_the_same_id():
    def same_id_history(tag):
        steps = []
        for n in range(1, 8):
            tool_call = ToolCall(id="1", name="read_file", input={"path": f"f{n}.py"})
            steps.append(step((tool_call, big(f"{tag}{n}"))))
        return history(*steps)

    trimmer = ContextTrimmer(high_tokens=HIGH, low_tokens=LOW)
    first = same_id_history("one")
    trimmed = trimmer(first, "")
    assert trimmed is not first
    # Under the high mark, so only stored stubs could change it.
    other = same_id_history("two")[:6]
    assert trimmer(other, "") is other


def test_invalid_settings():
    for low, high in [(0, 10), (-1, 10), (10, 10), (11, 10)]:
        with pytest.raises(ValueError, match="low_tokens"):
            ContextTrimmer(high_tokens=high, low_tokens=low)
    for name in ("keep_recent_steps", "min_trim_chars", "keep_head_lines"):
        with pytest.raises(ValueError, match=name):
            ContextTrimmer(**{name: -1})


def test_stats():
    trimmer = ContextTrimmer(high_tokens=500, low_tokens=300)
    steps = [read(f"f{n}.py") for n in range(1, 8)]
    messages = history(*steps)
    view = trimmer(messages, "")
    first_count = len(trimmed_ids(messages, view))
    assert trimmer.trimmed_count == first_count
    assert trimmer.saved_tokens == total(messages) - total(view)
    assert trimmer.trim_events == 1
    assert trimmer.last_total == total(view)

    while trimmer.trim_events == 1:
        steps.append(read(f"g{len(steps)}.py"))
        messages = history(*steps)
        view = trimmer(messages, "")
    assert trimmer.trim_events == 2
    assert trimmer.trimmed_count == len(trimmed_ids(messages, view)) > first_count
    assert trimmer.saved_tokens == total(messages) - total(view)
    assert trimmer.last_total == total(view)


# --- With the agent -----------------------------------------------------------


def test_a_run_that_reads_big_files_stays_under_the_high_mark(tmp_path):
    for n in range(1, 7):
        lines = [f"value_{n}_{i} = {i:04d}  # some code in file {n}" for i in range(72)]
        (tmp_path / f"f{n}.py").write_text("\n".join(lines) + "\n")
    replies = [
        LLMResponse(
            message=AssistantMessage(
                tool_calls=(
                    ToolCall(id=f"r{n}", name="read_file", input={"path": f"f{n}.py"}),
                )
            ),
            stop_reason="tool_use",
        )
        for n in range(1, 7)
    ]
    done = LLMResponse(
        message=AssistantMessage(content="Read them all."), stop_reason="end_turn"
    )
    client = FakeLLMClient([*replies, done])
    trimmer = ContextTrimmer(high_tokens=4000, low_tokens=2500)
    result = run_agent(
        client,
        "Read every file.",
        tools=make_read_tools(Workspace(tmp_path)),
        system="Be brief.",
        prepare_messages=trimmer,
    )

    assert result.status == "completed"
    full = results(result.messages)
    assert all(3000 < len(full[f"r{n}"].content) < 4000 for n in range(1, 7))
    assert total(result.messages, "Be brief.") > 4000
    for request in client.requests:
        assert total(request.messages, request.system) <= 4000
    assert trimmer.trimmed_count >= 2
    last = results(client.requests[-1].messages)
    for n in (4, 5, 6):
        assert last[f"r{n}"] == full[f"r{n}"]
    assert last["r1"].content.startswith("    1| value_1_0 = 0000")
    assert "[Trimmed to save space:" in last["r1"].content
