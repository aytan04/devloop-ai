import os
import shutil
import tempfile
from pathlib import Path

import pytest

from devloop.agent import StopDecision, run_agent
from devloop.config import DevloopConfig
from devloop.contracts import (
    AssistantMessage,
    CaseResult,
    LLMResponse,
    RunResult,
    ToolCall,
    ToolResultsMessage,
    Usage,
)
from devloop.edit_tools import make_edit_tools
from devloop.fakes import FakeLLMClient
from devloop.plan import (
    PlanState,
    RecordingRunner,
    guard_tools,
    make_plan_tool,
    track_tools,
)
from devloop.read_tools import make_read_tools
from devloop.runner import SubprocessRunner
from devloop.shell_tools import make_shell_tools
from devloop.stop import StopPolicy, normalise, run_succeeded, signature
from devloop.workspace import Workspace

SAMPLE_REPO = Path(__file__).resolve().parent.parent / "fixtures" / "sample_repo"

NO_USAGE = Usage()


def case(id, outcome="failed", message=""):
    return CaseResult(id=id, outcome=outcome, message=message)


def failing(*cases):
    return RunResult(status="completed", cases=(case("t.py::ok", "passed"), *cases))


PASSED = RunResult(status="completed", cases=(case("t.py::ok", "passed"),))
FAILURE = failing(case("t.py::a", message="AssertionError: expected 30, got 10"))
SAME_FAILURE = failing(case("t.py::a", message="AssertionError: expected 30, got 12"))
OTHER_FAILURE = failing(case("t.py::b", message="AssertionError: expected 30, got 10"))

SYNTAX_ERROR = """\
____________ ERROR collecting tests/test_cart.py ____________
E     File "/tmp/tmp1/repo/shopcart/cart.py", line 10
E       def add(self,, product):
E                    ^
E   SyntaxError: invalid syntax
=========================== short test summary info ===========================
ERROR tests/test_cart.py
pytest exited with code 2: the run was interrupted, often by errors while \
collecting tests.
"""


def broken(output=SYNTAX_ERROR):
    collection = case("tests/test_cart.py", "error", "collection failure")
    return RunResult(status="broken", cases=(collection,), output=output)


# --- normalise ----------------------------------------------------------------


@pytest.mark.parametrize(
    "first, second",
    [
        ("expected 30, got 10", "expected 30, got 12"),
        ("assert 2.5 == 3", "assert 17.25 == 3"),
        ("<shopcart.Cart object at 0x7f3a2b1c0d90> != 1", "<Cart object at 0x1a> != 1"),
        ("address 0xDEADbeef", "address 0xcafe"),
        ("AssertionError:   assert\t1  ==\n 2", "assertionerror: assert 1 == 2"),
    ],
)
def test_details_that_change_between_runs_are_ignored(first, second):
    assert normalise(first) == normalise(second)


@pytest.mark.parametrize(
    "path",
    [
        os.path.join(tempfile.gettempdir(), "tmpab12", "repo", "cart.py"),
        "/tmp/pytest-of-ci/pytest-3/test_a0/cart.py",
        r"C:\Users\runneradmin\AppData\Local\Temp\pytest-7\cart.py",
        r"C:\\Users\\RUNNER~1\\AppData\\Local\\Temp\\x\\cart.py",
        "C:/Users/someone/AppData/Local/Temp/x/cart.py",
    ],
)
def test_temporary_paths_become_a_placeholder(path):
    assert normalise(f'File "{path}", line 3') == 'file "<tmp>", line <n>'


def test_other_differences_are_kept():
    assert normalise("KeyError: 'MUG'") != normalise("KeyError: 'PEN'")
    assert normalise("File 'src/app.py'") != normalise("File 'src/other.py'")


def test_normalised_text_is_at_most_200_characters():
    assert len(normalise("word " * 100)) == 200


# --- signature ----------------------------------------------------------------


def test_signature_is_each_failing_test_with_the_first_line_of_its_message():
    result = failing(
        case("t.py::a", message="\nAssertionError: assert 1 == 2\n +  where 1 = f()"),
        case("t.py::b", "error", "fixture 'db' not found"),
    )
    assert signature(result) == {
        ("t.py::a", "assertionerror: assert <n> == <n>"),
        ("t.py::b", "fixture 'db' not found"),
    }


def test_signature_does_not_depend_on_the_order_of_failures():
    a, b = case("t.py::a", message="x"), case("t.py::b", message="y")
    assert signature(failing(a, b)) == signature(failing(b, a))


def test_signature_changes_when_another_test_fails():
    a, b = case("t.py::a", message="x"), case("t.py::b", message="x")
    assert signature(failing(a)) != signature(failing(a, b))
    assert signature(failing(a)) != signature(failing(b))


def test_broken_suite_is_one_failure_named_by_its_error():
    assert signature(broken()) == {("<suite>", "broken e syntaxerror: invalid syntax")}
    other = SYNTAX_ERROR.replace("SyntaxError: invalid syntax", "ImportError: no")
    assert signature(broken(other)) != signature(broken())


def test_timed_out_suite_is_named_by_its_last_line():
    result = RunResult(status="timed_out", output="..F..\n.....F.\n")
    assert signature(result) == {("<suite>", "timed_out .....f.")}


# --- Stuck --------------------------------------------------------------------


def test_the_same_failure_three_times_after_edits_is_stuck():
    policy = StopPolicy()
    for step, result in enumerate([FAILURE, SAME_FAILURE, FAILURE], start=1):
        assert policy.should_stop(step, NO_USAGE) is None
        policy.on_tests(result, 1)
    assert policy.should_stop(4, NO_USAGE) == StopDecision(
        "stuck",
        "The same tests failed the same way 3 times in a row after edits: t.py::a.",
    )


def test_failures_without_edits_in_between_do_not_count():
    policy = StopPolicy()
    for edits in (0, 1, 0, 0, 2, 0):
        policy.on_tests(FAILURE, edits)
    assert policy.repeat_count == 2
    assert policy.should_stop(7, NO_USAGE) is None


def test_a_different_failure_starts_the_count_again():
    policy = StopPolicy()
    for result in (FAILURE, FAILURE, OTHER_FAILURE):
        policy.on_tests(result, 1)
    assert policy.repeat_count == 1
    policy.on_tests(OTHER_FAILURE, 1)
    assert policy.repeat_count == 2


def test_passing_tests_reset_the_count():
    policy = StopPolicy()
    for result in (FAILURE, FAILURE, PASSED):
        policy.on_tests(result, 1)
    assert policy.repeat_count == 0
    policy.on_tests(FAILURE, 1)
    assert policy.repeat_count == 1


def test_repeat_limit_of_two():
    policy = StopPolicy(repeat_limit=2)
    policy.on_tests(FAILURE, 1)
    assert policy.should_stop(2, NO_USAGE) is None
    policy.on_tests(SAME_FAILURE, 1)
    decision = policy.should_stop(3, NO_USAGE)
    assert decision.status == "stuck"
    assert "the same way 2 times in a row" in decision.reason


def test_broken_suites_repeat_too():
    policy = StopPolicy()
    for line in (10, 11, 12):
        policy.on_tests(broken(SYNTAX_ERROR.replace("line 10", f"line {line}")), 1)
    assert policy.should_stop(4, NO_USAGE) == StopDecision(
        "stuck",
        "The test suite was broken the same way 3 times in a row after edits.",
    )


def test_stuck_reason_lists_at_most_three_tests():
    many = failing(*(case(f"t.py::t{n}", message="boom") for n in range(5)))
    policy = StopPolicy(repeat_limit=2)
    policy.on_tests(many, 1)
    policy.on_tests(many, 1)
    assert policy.should_stop(3, NO_USAGE).reason == (
        "The same tests failed the same way 2 times in a row after edits: "
        "t.py::t0, t.py::t1, t.py::t2 and 2 more."
    )


# --- Tests pass ---------------------------------------------------------------


def test_passing_after_an_edit_is_remembered_with_its_step():
    policy = StopPolicy()
    policy.should_stop(1, NO_USAGE)
    policy.on_tests(FAILURE, 0)
    policy.should_stop(2, NO_USAGE)
    policy.on_tests(PASSED, 1)
    assert (policy.green_at_step, policy.tests_pass) == (2, True)
    assert policy.ever_edited


def test_passing_before_any_edit_is_not_remembered():
    policy = StopPolicy()
    policy.should_stop(1, NO_USAGE)
    policy.on_tests(PASSED, 0)
    assert policy.green_at_step is None
    assert not policy.ever_edited


def test_tests_that_passed_before_the_first_edit_never_count():
    """Then the task is something other than making the tests pass."""
    policy = StopPolicy()
    policy.should_stop(1, NO_USAGE)
    policy.on_tests(PASSED, 0)
    policy.should_stop(2, NO_USAGE)
    policy.on_tests(PASSED, 1)
    assert policy.green_at_step is None
    assert policy.should_stop(9, NO_USAGE) is None


def test_the_model_gets_one_more_step_after_the_tests_pass():
    policy = StopPolicy()
    policy.on_tests(FAILURE, 0)
    policy.should_stop(4, NO_USAGE)
    policy.on_tests(PASSED, 1)
    assert policy.should_stop(5, NO_USAGE) is None
    assert policy.should_stop(6, NO_USAGE) == StopDecision(
        "tests_passed", "All tests pass."
    )


def test_grace_steps_can_be_changed():
    policy = StopPolicy(green_grace_steps=0)
    policy.should_stop(4, NO_USAGE)
    policy.on_tests(PASSED, 1)
    assert policy.should_stop(5, NO_USAGE).status == "tests_passed"


def test_running_the_tests_again_does_not_extend_the_grace():
    policy = StopPolicy()
    policy.should_stop(4, NO_USAGE)
    policy.on_tests(PASSED, 1)
    policy.should_stop(5, NO_USAGE)
    policy.on_tests(PASSED, 0)
    assert policy.should_stop(6, NO_USAGE).status == "tests_passed"


def test_an_edit_or_a_failure_after_passing_cancels_it():
    policy = StopPolicy()
    policy.should_stop(4, NO_USAGE)
    policy.on_tests(PASSED, 1)
    policy.on_edit()
    assert not policy.tests_pass
    assert policy.should_stop(6, NO_USAGE) is None
    policy.on_tests(PASSED, 1)
    assert policy.green_at_step == 6
    policy.on_tests(FAILURE, 0)
    assert not policy.tests_pass


def test_passing_part_of_the_suite_is_not_all_tests_passing():
    policy = StopPolicy()
    policy.on_tests(FAILURE, 0)
    policy.on_tests(PASSED, 1, partial=True)
    assert not policy.tests_pass
    assert policy.last_result == FAILURE
    assert policy.repeat_count == 0


def test_failing_part_of_the_suite_counts():
    policy = StopPolicy(repeat_limit=2)
    policy.on_tests(PASSED, 0)
    policy.on_tests(FAILURE, 1, partial=True)
    policy.on_tests(FAILURE, 1, partial=True)
    assert policy.last_result == FAILURE
    assert policy.should_stop(1, NO_USAGE).status == "stuck"


def test_last_result():
    policy = StopPolicy()
    assert policy.last_result is None
    policy.on_tests(PASSED, 0, partial=True)
    assert policy.last_result == PASSED
    policy.on_tests(FAILURE, 1)
    assert policy.last_result == FAILURE


@pytest.mark.parametrize(
    "status, tests, succeeded",
    [
        ("completed", None, True),
        ("completed", PASSED, True),
        ("completed", FAILURE, False),
        ("tests_passed", PASSED, True),
        ("stuck", None, False),
        ("step_limit", PASSED, False),
        ("llm_error", None, False),
    ],
)
def test_run_succeeded(status, tests, succeeded):
    assert run_succeeded(status, tests) is succeeded


def test_invalid_settings_are_rejected():
    with pytest.raises(ValueError, match="repeat_limit"):
        StopPolicy(repeat_limit=0)
    with pytest.raises(ValueError, match="green_grace_steps"):
        StopPolicy(green_grace_steps=-1)


# --- Whole runs on the sample repo --------------------------------------------

PAGINATION = "shopcart/pagination.py"
# Fixes for the four bugs planted in fixtures/sample_repo.
FIXES = [
    (
        PAGINATION,
        "return total_items // per_page",
        "return -(-total_items // per_page)",
    ),
    (
        "shopcart/cart.py",
        "        self._lines[product.sku] = (product, quantity)\n",
        (
            "        _, existing = self._lines.get(product.sku, (product, 0))\n"
            "        self._lines[product.sku] = (product, existing + quantity)\n"
        ),
    ),
    (
        "shopcart/inventory.py",
        "            self._stock[sku] -= quantity\n",
        (
            "        for sku, quantity in items.items():\n"
            "            self._stock[sku] -= quantity\n"
        ),
    ),
    ("shopcart/money.py", '.replace(",", ".")', '.replace(",", "")'),
]
# Edits to page_count that still round down, so the same tests fail.
WRONG_FIXES = [
    (
        PAGINATION,
        "return total_items // per_page",
        "return int(total_items / per_page)",
    ),
    (PAGINATION, "int(total_items / per_page)", "round(total_items / per_page)"),
    (
        PAGINATION,
        "return round(total_items / per_page)",
        "return total_items // per_page",
    ),
]
PASS_HINT = (
    "\n\nAll tests pass. Stop now: do not make more changes. Reply with your summary."
)


def use(*calls):
    """A reply that calls tools, each given as (name, input)."""
    tool_calls = tuple(
        ToolCall(id=f"call_{n}", name=name, input=tool_input)
        for n, (name, tool_input) in enumerate(calls, start=1)
    )
    return LLMResponse(
        message=AssistantMessage(tool_calls=tool_calls), stop_reason="tool_use"
    )


def edit(path, old, new):
    return "edit_file", {"path": path, "old_string": old, "new_string": new}


PLAN = use(("update_plan", {"steps": [{"text": "Fix it", "status": "in_progress"}]}))
RUN_TESTS = use(("run_tests", {}))
FIX_ALL = use(*(edit(*fix) for fix in FIXES))
DONE = LLMResponse(
    message=AssistantMessage(content="**Problem** Four bugs. **Tests** 19 passed."),
    stop_reason="end_turn",
)
SUMMARY = LLMResponse(
    message=AssistantMessage(content="**Problem** page_count. **What's left** All."),
    stop_reason="end_turn",
)


def run_on_sample_repo(tmp_path, script, *, plan=True):
    """Run the agent with the CLI's tools and stop rules, without approval."""
    repo = shutil.copytree(SAMPLE_REPO, tmp_path / "repo")
    workspace = Workspace(repo)
    state = PlanState()
    policy = StopPolicy()
    runner = RecordingRunner(SubprocessRunner(), state, policy)
    tools = [
        *make_read_tools(workspace),
        *make_edit_tools(workspace, None),
        *make_shell_tools(workspace, runner, DevloopConfig(), None),
    ]
    if plan:
        tools = guard_tools([*tools, make_plan_tool(state)], state, policy)
    else:
        tools = track_tools(tools, state, policy)
    client = FakeLLMClient(script)
    result = run_agent(
        client, "Make the tests pass.", tools=tools, should_stop=policy.should_stop
    )
    results = [
        r
        for m in result.messages
        if isinstance(m, ToolResultsMessage)
        for r in m.results
    ]
    return result, results, client, policy


def test_agent_that_repeats_the_same_failure_is_stopped(tmp_path):
    script = [
        *(PLAN, use(edit(*WRONG_FIXES[0])), RUN_TESTS),
        *(PLAN, use(edit(*WRONG_FIXES[1])), RUN_TESTS),
        *(PLAN, use(edit(*WRONG_FIXES[2])), RUN_TESTS),
        SUMMARY,
    ]
    result, results, client, policy = run_on_sample_repo(tmp_path, script)

    assert not any(r.is_error for r in results)
    assert (result.status, result.steps) == ("stuck", 9)
    assert result.reason == (
        "The same tests failed the same way 3 times in a row after edits: "
        "tests/test_cart.py::test_adding_same_product_accumulates_quantity, "
        "tests/test_catalog.py::test_load_catalog_with_thousands_separator, "
        "tests/test_inventory.py::test_failed_reservation_leaves_stock_unchanged "
        "and 1 more."
    )
    assert result.summary == SUMMARY.message.content
    wrap_up = client.requests[-1]
    assert wrap_up.tools == ()
    assert wrap_up.messages[-1].content.startswith("STOP. The same tests failed")
    assert len(policy.last_result.failures) == 4


def test_agent_is_told_to_stop_when_the_tests_pass(tmp_path):
    script = [RUN_TESTS, PLAN, FIX_ALL, RUN_TESTS, DONE]
    result, results, client, policy = run_on_sample_repo(tmp_path, script)

    assert not any(r.is_error for r in results)
    before, after = results[0].content, results[-1].content
    assert before.startswith("Tests: 15 passed, 4 failed")
    assert PASS_HINT not in before
    assert after.startswith("Tests: 19 passed, 0 failed")
    assert after.endswith(PASS_HINT)
    assert (result.status, result.summary) == ("completed", DONE.message.content)
    assert len(client.requests) == 5
    assert policy.last_result.succeeded


def test_agent_that_keeps_going_after_the_tests_pass_is_stopped(tmp_path):
    read = use(("read_file", {"path": "shopcart/cart.py"}))
    script = [PLAN, FIX_ALL, RUN_TESTS, read, SUMMARY]
    result, results, _, policy = run_on_sample_repo(tmp_path, script)

    tests, _ = results[-2:]
    assert tests.content.endswith(PASS_HINT)
    assert (result.status, result.steps) == ("tests_passed", 4)
    assert result.reason == "All tests pass."
    assert result.summary == SUMMARY.message.content
    assert policy.last_result.succeeded


def test_edits_are_tracked_without_a_plan(tmp_path):
    script = [FIX_ALL, RUN_TESTS, DONE]
    result, results, client, _ = run_on_sample_repo(tmp_path, script, plan=False)
    assert "update_plan" not in {tool.name for tool in client.requests[0].tools}
    assert results[-1].content.endswith(PASS_HINT)
    assert result.status == "completed"


def test_passing_tests_of_one_file_do_not_stop_the_agent(tmp_path):
    only_pagination = use(("run_tests", {"path_filter": "tests/test_pagination.py"}))
    script = [PLAN, use(edit(*FIXES[0])), only_pagination, DONE]
    _, results, _, policy = run_on_sample_repo(tmp_path, script)
    assert results[-1].content.startswith("Tests: 4 passed, 0 failed")
    assert PASS_HINT not in results[-1].content
    assert not policy.tests_pass
