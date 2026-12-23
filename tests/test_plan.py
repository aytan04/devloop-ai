import shutil
from pathlib import Path

import pytest

from devloop.agent import Tool, ToolError, run_agent
from devloop.config import DevloopConfig
from devloop.contracts import (
    AssistantMessage,
    CaseResult,
    LLMResponse,
    RunnerError,
    RunResult,
    ToolCall,
)
from devloop.edit_tools import make_edit_tools
from devloop.fakes import FakeLLMClient, FakeRunner
from devloop.fileutil import ToolInput
from devloop.plan import (
    PlanState,
    RecordingRunner,
    UpdatePlanInput,
    guard_tools,
    make_plan_tool,
    track_tools,
)
from devloop.read_tools import make_read_tools
from devloop.runner import SubprocessRunner
from devloop.shell_tools import make_shell_tools
from devloop.stop import StopPolicy
from devloop.workspace import Workspace

SAMPLE_REPO = Path(__file__).resolve().parent.parent / "fixtures" / "sample_repo"

PASSED = RunResult(
    status="completed", cases=(CaseResult(id="a", outcome="passed"),)
)
FAILED = RunResult(
    status="completed", cases=(CaseResult(id="a", outcome="failed"),)
)
BROKEN = RunResult(status="broken", output="ImportError")

HINT = "Your changes did not make the tests pass."
PASS_HINT = (
    "All tests pass. Stop now: do not make more changes. Reply with your summary."
)


class Setup:
    """The guarded tools of the CLI, with a scripted runner and a spy approver.

    With plan=False, the tools are those of a run without the update_plan tool.
    """

    def __init__(self, repo, *results, approve=True, policy=None, plan=True):
        self.repo = repo
        self.state = PlanState()
        self.asked = []
        workspace = Workspace(repo)
        runner = RecordingRunner(FakeRunner(list(results)), self.state, policy)

        def approver(summary, detail):
            self.asked.append(summary)
            return approve

        tools = [
            *make_read_tools(workspace),
            *make_edit_tools(workspace, approver),
            *make_shell_tools(workspace, runner, DevloopConfig(), approver),
        ]
        if plan:
            tools = guard_tools(
                [*tools, make_plan_tool(self.state)], self.state, policy
            )
        else:
            tools = track_tools(tools, self.state, policy)
        self.tools = {tool.name: tool for tool in tools}

    def call(self, name, **tool_input):
        tool = self.tools[name]
        return tool.run(tool.input_model.model_validate(tool_input))

    def plan(self, note=""):
        return self.call("update_plan", **plan_input("in_progress", note=note))

    def edit(self, old="x = 1", new="x = 2"):
        return self.call("edit_file", path="a.py", old_string=old, new_string=new)


def plan_input(*statuses, note=""):
    steps = [
        {"text": f"Step {n}", "status": status}
        for n, status in enumerate(statuses, start=1)
    ]
    return {"steps": steps, "note": note}


@pytest.fixture
def repo(tmp_path):
    (tmp_path / "a.py").write_text("x = 1\n")
    return tmp_path


# --- update_plan --------------------------------------------------------------


def test_update_plan_stores_and_lists_the_steps(repo):
    setup = Setup(repo)
    output = setup.call(
        "update_plan", **plan_input("done", "in_progress", "pending", note="Why")
    )
    assert output == "Plan saved:\n[x] Step 1\n[>] Step 2\n[ ] Step 3"
    assert [step.status for step in setup.state.steps] == [
        "done",
        "in_progress",
        "pending",
    ]
    assert setup.state.has_plan
    assert setup.state.replans == 0


def test_only_one_step_may_be_in_progress(repo):
    setup = Setup(repo)
    with pytest.raises(ToolError, match="2 steps are in_progress"):
        setup.call("update_plan", **plan_input("in_progress", "in_progress"))
    assert not setup.state.has_plan


@pytest.mark.parametrize(
    "tool_input",
    [
        plan_input(),
        plan_input(*["pending"] * 13),
        plan_input("started"),
        {"steps": [{"text": "", "status": "pending"}]},
        {"steps": [{"text": "  ", "status": "pending"}]},
        {"steps": [{"text": "x" * 201, "status": "pending"}]},
        {"steps": [{"text": "x", "status": "pending", "extra": 1}]},
        plan_input("pending", note="x" * 501),
    ],
)
def test_invalid_plans_are_reported_to_the_model(tool_input):
    state = PlanState()
    client = FakeLLMClient([use_tool("update_plan", **tool_input), DONE])
    run_agent(client, "go", tools=[make_plan_tool(state)])
    result = results(client)[0]
    assert result.is_error
    assert result.content.startswith("Invalid input for update_plan")
    assert not state.has_plan


def test_limits_are_accepted():
    UpdatePlanInput.model_validate(
        {"steps": [{"text": "x" * 200, "status": "done"}] * 12, "note": "x" * 500}
    )


def test_schema_has_no_docstrings():
    schema = make_plan_tool(PlanState()).spec.input_schema
    assert "description" not in schema
    assert "description" not in schema["$defs"]["PlanStep"]
    assert schema["additionalProperties"] is False


# --- The state ----------------------------------------------------------------


def test_failing_tests_need_a_new_plan_only_after_an_edit():
    state = PlanState()
    plan = UpdatePlanInput.model_validate(plan_input("pending"))
    state.record_plan(plan)
    state.record_tests(FAILED)
    assert not state.needs_replan

    state.record_edit()
    state.record_tests(PASSED)
    assert not state.needs_replan
    state.record_tests(BROKEN)
    assert state.needs_replan

    state.record_plan(plan)
    assert not state.needs_replan
    assert state.edits_since_plan == 0
    assert state.replans == 1


def test_status_updates_are_not_new_plans():
    state = PlanState()
    state.record_plan(UpdatePlanInput.model_validate(plan_input("pending", "pending")))
    state.record_edit()
    state.record_plan(UpdatePlanInput.model_validate(plan_input("done", "pending")))
    assert state.steps[0].status == "done"
    assert (state.edits_since_plan, state.replans) == (1, 0)

    # Marking a step done must not hide that the edit left tests failing.
    state.record_tests(FAILED)
    assert state.needs_replan
    # The same steps are accepted as the new plan when one is required.
    state.record_plan(UpdatePlanInput.model_validate(plan_input("done", "pending")))
    assert not state.needs_replan
    assert (state.edits_since_plan, state.replans) == (0, 1)


def test_changed_steps_are_a_new_plan():
    state = PlanState()
    state.record_plan(UpdatePlanInput.model_validate(plan_input("pending")))
    state.record_edit()
    state.record_plan(UpdatePlanInput.model_validate(plan_input("done", "pending")))
    assert (state.edits_since_plan, state.replans) == (0, 1)


def test_recording_runner_passes_everything_on(tmp_path):
    inner = FakeRunner([FAILED, RunnerError("no docker")])
    state = PlanState(has_plan=True, edits_since_plan=1)
    runner = RecordingRunner(inner, state)
    assert runner.run_tests(tmp_path, timeout_seconds=5) is FAILED
    assert inner.calls[0].timeout_seconds == 5
    assert state.needs_replan
    with pytest.raises(RunnerError, match="no docker"):
        runner.run_tests(tmp_path)


def test_recording_runner_looks_like_the_runner_it_wraps():
    """run_tests checks this to find out if path_filter can be used."""
    real = RecordingRunner(SubprocessRunner(), PlanState())
    fake = RecordingRunner(FakeRunner([]), PlanState())
    assert isinstance(real, SubprocessRunner)
    assert not isinstance(fake, SubprocessRunner)


# --- The guard ----------------------------------------------------------------

CHANGES = [
    ("edit_file", {"path": "a.py", "old_string": "x = 1", "new_string": "x = 2"}),
    ("create_file", {"path": "b.py", "content": "y"}),
    ("run_shell", {"command": "echo hi > b.py"}),
]


@pytest.mark.parametrize("name, tool_input", CHANGES)
def test_changes_need_a_plan(repo, name, tool_input):
    setup = Setup(repo)
    with pytest.raises(ToolError, match="^Make a short plan with update_plan"):
        setup.call(name, **tool_input)
    assert setup.asked == []
    assert (repo / "a.py").read_text() == "x = 1\n"
    assert not (repo / "b.py").exists()
    assert setup.state.edits_since_plan == 0


@pytest.mark.parametrize("name, tool_input", CHANGES)
def test_changes_need_a_new_plan_after_failing_tests(repo, name, tool_input):
    setup = Setup(repo)
    setup.plan()
    setup.state.needs_replan = True
    with pytest.raises(ToolError, match="^Your last changes left tests failing"):
        setup.call(name, **tool_input)
    assert setup.asked == []
    setup.plan()
    setup.call(name, **tool_input)
    assert len(setup.asked) == 1
    assert setup.state.replans == 1


def test_exploring_needs_no_plan(repo):
    setup = Setup(repo, FAILED)
    assert "x = 1" in setup.call("read_file", path="a.py")
    assert "a.py" in setup.call("list_files")
    assert "a.py" in setup.call("search", pattern="x")
    assert HINT not in setup.call("run_tests")


def test_edits_are_counted_but_commands_are_not(repo):
    setup = Setup(repo)
    setup.plan()
    setup.call("run_shell", command="echo hi")
    assert setup.state.edits_since_plan == 0
    setup.edit()
    assert (repo / "a.py").read_text() == "x = 2\n"
    assert setup.state.edits_since_plan == 1
    setup.call("create_file", path="b.py", content="y")
    assert setup.state.edits_since_plan == 2


def test_failed_and_rejected_edits_are_not_counted(repo):
    setup = Setup(repo, approve=False)
    setup.plan()
    with pytest.raises(ToolError, match="not found"):
        setup.edit(old="missing")
    with pytest.raises(ToolError, match="rejected"):
        setup.edit()
    assert setup.state.edits_since_plan == 0


def test_hint_is_given_when_a_new_plan_becomes_needed(repo):
    setup = Setup(repo, FAILED, PASSED, FAILED, PASSED, FAILED)
    setup.plan()
    assert HINT not in setup.call("run_tests")  # Nothing was edited yet.
    setup.edit()
    assert HINT not in setup.call("run_tests")  # The tests passed.
    assert setup.call("run_tests").endswith(
        f"\n\n{HINT} Update your plan with update_plan, saying what you learned, "
        "before editing again."
    )
    assert HINT not in setup.call("run_tests")  # Passing now, so it would be false.
    setup.plan()
    assert HINT not in setup.call("run_tests")


def test_other_tools_and_missing_tools_are_left_alone():
    class NoInput(ToolInput):
        pass

    tool = Tool(name="other", description="", input_model=NoInput, run=lambda _: "ok")
    assert guard_tools([tool], PlanState()) == [tool]
    assert guard_tools([], PlanState()) == []
    assert track_tools([tool], PlanState()) == [tool]


# --- The stop policy ----------------------------------------------------------


class SpyPolicy(StopPolicy):
    """A StopPolicy that records what it is told."""

    def __init__(self):
        super().__init__()
        self.runs = []
        self.edits = 0

    def on_tests(self, result, edits_since_last_tests, *, partial=False):
        self.runs.append((result, edits_since_last_tests, partial))
        super().on_tests(result, edits_since_last_tests, partial=partial)

    def on_edit(self):
        self.edits += 1
        super().on_edit()


def test_edits_since_the_last_test_run_are_counted():
    state = PlanState()
    state.record_edit()
    state.record_edit()
    assert (state.edits_since_plan, state.edits_since_last_tests) == (2, 2)
    state.record_tests(FAILED)
    assert (state.edits_since_plan, state.edits_since_last_tests) == (2, 0)
    assert state.needs_replan


def test_recording_runner_tells_the_policy_how_many_edits_came_before(tmp_path):
    policy = SpyPolicy()
    state = PlanState(edits_since_last_tests=2)
    runner = RecordingRunner(FakeRunner([FAILED, PASSED]), state, policy)
    runner.run_tests(tmp_path)
    runner.run_tests(tmp_path)
    assert policy.runs == [(FAILED, 2, False), (PASSED, 0, False)]


def test_recording_runner_tells_the_policy_when_only_some_tests_ran(tmp_path):
    class FilteringRunner:
        def run_tests(self, repo, *, timeout_seconds=300, path_filter=None):
            return PASSED

    policy = SpyPolicy()
    runner = RecordingRunner(FilteringRunner(), PlanState(), policy)
    runner.run_tests(tmp_path, path_filter="tests/test_a.py")
    runner.run_tests(tmp_path)
    assert [partial for *_, partial in policy.runs] == [True, False]


def test_run_tests_says_to_stop_when_the_tests_pass_after_edits(repo):
    setup = Setup(repo, FAILED, PASSED, PASSED, policy=StopPolicy())
    assert PASS_HINT not in setup.call("run_tests")
    setup.plan()
    setup.edit()
    assert setup.call("run_tests").endswith(f"\n\n{PASS_HINT}")
    # Still true when the tests run again without changes.
    assert setup.call("run_tests").endswith(PASS_HINT)


def test_run_tests_says_nothing_if_the_tests_passed_before_any_edit(repo):
    setup = Setup(repo, PASSED, PASSED, policy=StopPolicy())
    assert PASS_HINT not in setup.call("run_tests")
    setup.plan()
    setup.edit()
    assert PASS_HINT not in setup.call("run_tests")


def test_edits_but_not_commands_are_reported_to_the_policy(repo):
    policy = SpyPolicy()
    setup = Setup(repo, policy=policy)
    setup.plan()
    setup.edit()
    setup.call("create_file", path="b.py", content="y")
    setup.call("run_shell", command="echo hi")
    assert policy.edits == 2


def test_without_a_plan_edits_are_recorded_and_nothing_is_refused(repo):
    policy = SpyPolicy()
    setup = Setup(repo, FAILED, policy=policy, plan=False)
    assert "update_plan" not in setup.tools
    setup.edit()
    output = setup.call("run_tests")
    assert HINT not in output
    setup.call("run_shell", command="echo hi")
    setup.edit(old="x = 2", new="x = 3")
    assert (repo / "a.py").read_text() == "x = 3\n"
    assert setup.asked == ["Edit a.py", "Run command in .", "Edit a.py"]
    assert (policy.edits, setup.state.edits_since_last_tests) == (2, 1)
    assert policy.runs == [(FAILED, 1, False)]


# --- A whole run --------------------------------------------------------------

DONE = LLMResponse(message=AssistantMessage(content="Done."), stop_reason="end_turn")


def use_tool(name, **tool_input):
    call = ToolCall(id="1", name=name, input=tool_input)
    return LLMResponse(
        message=AssistantMessage(tool_calls=(call,)), stop_reason="tool_use"
    )


def results(client):
    """Return the result of every tool call, in order."""
    return [
        result
        for message in client.requests[-1].messages
        if message.role == "tool_results"
        for result in message.results
    ]


def test_agent_must_plan_and_replan(tmp_path):
    repo = shutil.copytree(SAMPLE_REPO, tmp_path / "repo")
    file = repo / "shopcart" / "pagination.py"
    original = file.read_text()
    buggy = "return total_items // per_page"
    wrong = "return total_items // per_page + 1"
    right = "return -(-total_items // per_page)"

    def edit(old, new):
        return use_tool(
            "edit_file", path="shopcart/pagination.py", old_string=old, new_string=new
        )

    run_tests = use_tool("run_tests", path_filter="tests/test_pagination.py")
    client = FakeLLMClient(
        [
            run_tests,
            edit(buggy, wrong),
            use_tool("update_plan", **plan_input("in_progress", "pending")),
            edit(buggy, wrong),
            run_tests,
            edit(wrong, right),
            use_tool("update_plan", **plan_input("done", "in_progress", note="+1")),
            edit(wrong, right),
            run_tests,
            DONE,
        ]
    )
    state = PlanState()
    workspace = Workspace(repo)
    runner = RecordingRunner(SubprocessRunner(), state)
    contents = []
    result = run_agent(
        client,
        "fix pagination",
        tools=guard_tools(
            [
                *make_read_tools(workspace),
                *make_edit_tools(workspace, None),
                *make_shell_tools(workspace, runner, DevloopConfig(), None),
                make_plan_tool(state),
            ],
            state,
        ),
        on_event=lambda event: event.type == "tool_finished"
        and contents.append(file.read_text()),
    )

    assert result.status == "completed"
    outcomes = results(client)
    assert [outcome.is_error for outcome in outcomes] == [
        *(False, True, False, False, False, True, False, False, False)
    ]
    assert outcomes[0].content.startswith("Tests: 3 passed, 1 failed")
    assert HINT not in outcomes[0].content
    assert outcomes[1].content.startswith("Make a short plan")
    assert contents[1] == original
    assert outcomes[4].content.startswith("Tests: 3 passed, 1 failed")
    assert HINT in outcomes[4].content
    assert outcomes[5].content.startswith("Your last changes left tests failing")
    assert contents[5] == original.replace(buggy, wrong)
    assert outcomes[8].content.startswith("Tests: 4 passed, 0 failed")
    assert HINT not in outcomes[8].content
    assert file.read_text() == original.replace(buggy, right)
    assert state.replans == 1


def test_edited_paths_are_kept_as_git_shows_them():
    state = PlanState()
    for path in ("./a.py", "sub\\b.py", "sub//c.py", "a.py", ""):
        state.record_edit(path)
    state.record_edit()
    assert state.edited_paths == {"a.py", "sub/b.py", "sub/c.py"}
    assert state.edits_since_plan == 6
