import pytest
from pydantic import BaseModel

from devloop.agent import Tool, ToolError, run_agent
from devloop.contracts import (
    AssistantMessage,
    LLMResponse,
    ToolCall,
    ToolResultsMessage,
)
from devloop.fakes import FakeLLMClient
from devloop.nudge import MAX_NUDGES, NUDGE, NUDGE_AFTER_CALLS, NudgeState, nudge_tools
from devloop.plan import PlanState, make_plan_tool


class PathInput(BaseModel):
    path: str


def read(args: PathInput) -> str:
    if args.path == "missing.py":
        raise ToolError("no such file")
    return f"contents of {args.path}"


def edit(args: PathInput) -> str:
    if args.path == "bad.py":
        raise ToolError("old_string not found")
    return f"Edited {args.path}"


def broken(args: PathInput) -> str:
    raise ToolError("")


TOOLS = [
    Tool("read_file", "Read.", PathInput, read),
    Tool("edit_file", "Edit.", PathInput, edit),
    Tool("create_file", "Create.", PathInput, edit),
    Tool("broken", "Fails without a message.", PathInput, broken),
]

PLAN = ("update_plan", {"steps": [{"text": "Fix it", "status": "in_progress"}]})
READ = ("read_file", {"path": "a.py"})
MISSING = ("read_file", {"path": "missing.py"})
EDIT = ("edit_file", {"path": "a.py"})
CREATE = ("create_file", {"path": "new.py"})
BAD_EDIT = ("edit_file", {"path": "bad.py"})


def run(*calls, nudge=True):
    """Run the calls one per step. Return the result contents and the states."""
    plan = PlanState()
    state = NudgeState()
    tools = [*TOOLS, make_plan_tool(plan)]
    if nudge:
        tools = nudge_tools(tools, plan, state)
    script = [
        LLMResponse(
            message=AssistantMessage(
                tool_calls=(ToolCall(id=str(n), name=name, input=args),)
            ),
            stop_reason="tool_use",
        )
        for n, (name, args) in enumerate(calls)
    ]
    script.append(
        LLMResponse(message=AssistantMessage(content="done"), stop_reason="end_turn")
    )
    result = run_agent(FakeLLMClient(script), "go", tools=tools, max_steps=100)
    results = [
        message.results[0]
        for message in result.messages
        if isinstance(message, ToolResultsMessage)
    ]
    return results, state


def nudged(results):
    """The 1-based numbers of the calls whose results carry the nudge."""
    return [n for n, result in enumerate(results, 1) if NUDGE in result.content]


def test_the_threshold_and_limit_are_what_the_task_asks_for():
    assert (NUDGE_AFTER_CALLS, MAX_NUDGES) == (6, 2)


def test_the_nudge_comes_with_exactly_the_sixth_call_after_the_plan():
    results, state = run(PLAN, *[READ] * 8)
    # Call 1 is the plan; calls 2-7 are the six after it.
    assert nudged(results) == [7]
    assert results[6].content == f"contents of a.py\n\n{NUDGE}"
    assert not results[6].is_error
    assert state.nudges == 1


def test_calls_before_the_plan_do_not_count():
    results, _ = run(*[READ] * 10, PLAN, *[READ] * 5)
    assert nudged(results) == []
    results, _ = run(*[READ] * 10, PLAN, *[READ] * 6)
    assert nudged(results) == [17]


def test_a_run_without_a_plan_is_never_nudged():
    results, state = run(*[READ] * 20)
    assert nudged(results) == []
    assert state.nudges == 0


def test_a_second_nudge_needs_six_more_calls_and_there_are_at_most_two():
    results, state = run(PLAN, *[READ] * 30)
    assert nudged(results) == [7, 13]
    assert state.nudges == 2


@pytest.mark.parametrize("change", [EDIT, CREATE])
def test_a_successful_edit_starts_the_count_again(change):
    results, _ = run(PLAN, *[READ] * 5, change, *[READ] * 5)
    assert nudged(results) == []
    results, _ = run(PLAN, *[READ] * 5, change, *[READ] * 6)
    assert nudged(results) == [13]


def test_the_limit_holds_across_edits():
    calls = [PLAN, *[READ] * 6, EDIT, *[READ] * 6, EDIT, *[READ] * 6]
    results, state = run(*calls)
    assert nudged(results) == [7, 14]
    assert state.nudges == 2


def test_a_failed_edit_counts_as_exploring_and_carries_the_nudge_in_its_error():
    results, _ = run(PLAN, *[READ] * 5, BAD_EDIT)
    assert nudged(results) == [7]
    assert results[6].is_error
    assert results[6].content == f"old_string not found\n\n{NUDGE}"


def test_an_error_result_can_carry_the_nudge():
    results, _ = run(PLAN, *[READ] * 5, MISSING)
    assert results[6].is_error
    assert results[6].content == f"no such file\n\n{NUDGE}"
    results, _ = run(PLAN, *[READ] * 5, ("broken", {"path": "x"}))
    assert results[6].content == f"broken failed\n\n{NUDGE}"


def test_errors_before_the_threshold_are_unchanged():
    results, _ = run(PLAN, MISSING, BAD_EDIT)
    assert [r.content for r in results[1:]] == ["no such file", "old_string not found"]


def test_later_plans_count_as_calls_without_an_edit():
    results, _ = run(PLAN, *[READ, PLAN] * 3)
    assert nudged(results) == [7]
    assert results[6].content.startswith("Plan saved:")


def test_without_the_nudge_tools_the_results_are_unchanged():
    calls = [PLAN, *[READ] * 13]
    plain, _ = run(*calls, nudge=False)
    with_nudge, _ = run(*calls)
    assert nudged(plain) == []
    assert [r.content.replace(f"\n\n{NUDGE}", "") for r in with_nudge] == [
        r.content for r in plain
    ]
