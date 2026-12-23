"""Make the agent plan before it edits, and again when its edits fail the tests.

The same wrappers record edits and test runs for the stop rules of a run.
"""

from collections.abc import Callable
from dataclasses import dataclass, field, replace
from functools import partial
from pathlib import Path, PurePosixPath
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from devloop.agent import Tool, ToolError
from devloop.contracts import Runner, RunResult
from devloop.stop import StopPolicy

PLAN_TOOL = "update_plan"

EDIT_TOOLS = frozenset({"edit_file", "create_file"})
_GUARDED_TOOLS = EDIT_TOOLS | {"run_shell"}

_MARKS = {"done": "[x]", "in_progress": "[>]", "pending": "[ ]"}

_NO_PLAN = (
    "Make a short plan with update_plan before changing files or running commands. "
    "Explore with read_file, search and run_tests first if you need to."
)
_REPLAN = (
    "Your last changes left tests failing. Call update_plan with what you learned "
    "and your new approach before editing again."
)
_REPLAN_HINT = (
    "\n\nYour changes did not make the tests pass. Update your plan with "
    "update_plan, saying what you learned, before editing again."
)
_PASS_HINT = (
    "\n\nAll tests pass. Stop now: do not make more changes. Reply with your summary."
)


# The limits are in the descriptions too, because a model may not be shown the
# length limits of a schema. Like other input models, these have no docstrings.
class _PlanModel(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class PlanStep(_PlanModel):
    text: str = Field(
        min_length=1,
        max_length=200,
        description="One concrete step, like 'Round up in page_count'. At most "
        "200 characters.",
    )
    status: Literal["pending", "in_progress", "done"] = Field(
        description="Where this step stands. At most one step may be in_progress."
    )


class UpdatePlanInput(_PlanModel):
    steps: list[PlanStep] = Field(
        min_length=1,
        max_length=12,
        description="The whole plan in order, including the steps already done. It "
        "replaces the previous plan. Aim for 2-6 steps.",
    )
    note: str = Field(
        default="",
        max_length=500,
        description="One sentence with your diagnosis or, after a failed attempt, "
        "what you learned and what changes. At most 500 characters.",
    )


@dataclass
class PlanState:
    """The current plan of one run, and whether the agent must make a new one.

    An update that only changes the status of steps is not a new plan: it does
    not count as a replan, and edits made before it still count.
    edits_since_last_tests counts the edits since the tests last ran.
    edited_paths holds the paths that edits succeeded on, as the model gave them.
    """

    steps: tuple[PlanStep, ...] = ()
    has_plan: bool = False
    needs_replan: bool = False
    edits_since_plan: int = 0
    replans: int = 0
    edits_since_last_tests: int = 0
    edited_paths: set[str] = field(default_factory=set)

    def record_plan(self, plan: UpdatePlanInput) -> None:
        old_texts = [step.text for step in self.steps]
        self.steps = tuple(plan.steps)
        same_steps = [step.text for step in self.steps] == old_texts
        if self.has_plan and same_steps and not self.needs_replan:
            return
        if self.has_plan:
            self.replans += 1
        self.has_plan = True
        self.needs_replan = False
        self.edits_since_plan = 0

    def record_edit(self, path: str | None = None) -> None:
        self.edits_since_plan += 1
        if path:
            self.edited_paths.add(_clean_path(path))
        self.edits_since_last_tests += 1

    def record_tests(self, result: RunResult) -> None:
        if self.edits_since_plan > 0 and not result.succeeded:
            self.needs_replan = True
        self.edits_since_last_tests = 0


def _clean_path(path: str) -> str:
    """The path as git would show it: with slashes, and no "." parts."""
    return PurePosixPath(path.replace("\\", "/")).as_posix().removeprefix("./")


def make_plan_tool(state: PlanState) -> Tool:
    """Return the update_plan tool, which stores the plan in state."""
    return Tool(
        name=PLAN_TOOL,
        description=(
            "Store your plan for the task. Call it before your first edit, and again "
            "when tests still fail after your edits, saying in the note what you "
            "learned. Give 2-6 short, concrete steps. Keep the statuses current: "
            "send the whole plan again with finished steps marked done, after "
            "run_tests has confirmed them."
        ),
        input_model=UpdatePlanInput,
        run=partial(_update_plan, state),
    )


def _update_plan(state: PlanState, args: UpdatePlanInput) -> str:
    active = sum(step.status == "in_progress" for step in args.steps)
    if active > 1:
        raise ToolError(
            f"{active} steps are in_progress, but only one may be. Mark the others "
            "pending or done."
        )
    state.record_plan(args)
    lines = [f"{_MARKS[step.status]} {step.text}" for step in args.steps]
    return "\n".join(["Plan saved:", *lines])


class RecordingRunner:
    """A Runner that passes every test run on to another, and its result to state.

    With a policy, the result goes to the policy as well.
    """

    def __init__(
        self, runner: Runner, state: PlanState, policy: StopPolicy | None = None
    ):
        self._runner = runner
        self._state = state
        self._policy = policy

    # run_tests accepts a path_filter only if its runner is an instance of
    # SubprocessRunner. Let isinstance see the runner that does the work, so
    # that wrapping it does not take that away.
    @property
    def __class__(self) -> type:
        return type(self._runner)

    def run_tests(
        self, repo: Path, *, timeout_seconds: float = 300, **options: Any
    ) -> RunResult:
        result = self._runner.run_tests(
            repo, timeout_seconds=timeout_seconds, **options
        )
        if self._policy is not None:
            # Before record_tests, which forgets the edits since the last run.
            self._policy.on_tests(
                result,
                self._state.edits_since_last_tests,
                partial=options.get("path_filter") is not None,
            )
        self._state.record_tests(result)
        return result


def guard_tools(
    tools: list[Tool], state: PlanState, policy: StopPolicy | None = None
) -> list[Tool]:
    """Return tools that refuse changes and commands until the plan is up to date.

    A refused call reaches neither the tool nor the user. Edits are recorded
    as by track_tools. The runner behind run_tests must be a RecordingRunner
    with the same state and policy.
    """
    return [_guard(tool, state, policy, require_plan=True) for tool in tools]


def track_tools(
    tools: list[Tool], state: PlanState, policy: StopPolicy | None = None
) -> list[Tool]:
    """Return tools that record edits in state and policy, without a plan.

    run_tests tells the model to stop when the policy finds that the tests
    pass. The runner behind it must be a RecordingRunner with the same state
    and policy.
    """
    return [_guard(tool, state, policy, require_plan=False) for tool in tools]


def _guard(
    tool: Tool, state: PlanState, policy: StopPolicy | None, require_plan: bool
) -> Tool:
    # Edits are always recorded. Commands only need wrapping to be refused.
    if tool.name in EDIT_TOOLS or (require_plan and tool.name in _GUARDED_TOOLS):
        is_edit = tool.name in EDIT_TOOLS
        run = partial(_run_guarded, tool.run, state, policy, is_edit, require_plan)
        return replace(tool, run=run)
    if tool.name == "run_tests":
        run = partial(_run_tests, tool.run, state, policy, require_plan)
        return replace(tool, run=run)
    return tool


def _run_guarded(
    run: Callable[[Any], str],
    state: PlanState,
    policy: StopPolicy | None,
    is_edit: bool,
    require_plan: bool,
    args: Any,
) -> str:
    if require_plan and not state.has_plan:
        raise ToolError(_NO_PLAN)
    if require_plan and state.needs_replan:
        raise ToolError(_REPLAN)
    output = run(args)
    if is_edit:
        state.record_edit(getattr(args, "path", None))
        if policy is not None:
            policy.on_edit()
    return output


def _run_tests(
    run: Callable[[Any], str],
    state: PlanState,
    policy: StopPolicy | None,
    require_plan: bool,
    args: Any,
) -> str:
    # Only the run that failed gets the hint. A later run can pass, for example
    # with a path_filter, while a new plan is still needed.
    needed_before = state.needs_replan
    output = run(args)
    if require_plan and state.needs_replan and not needed_before:
        output += _REPLAN_HINT
    if policy is not None and policy.tests_pass:
        output += _PASS_HINT
    return output
