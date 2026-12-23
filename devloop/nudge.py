"""Nudge the agent to write its change when it explores for long after planning."""

from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import partial
from typing import Any

from devloop.agent import Tool, ToolError
from devloop.plan import EDIT_TOOLS, PlanState

# Tool calls after the plan, or after the last edit, before the nudge is sent.
NUDGE_AFTER_CALLS = 6
MAX_NUDGES = 2

NUDGE = (
    "You have explored for a while without changing any file. If you know where "
    "the change goes, write it now and let the tests tell you about edge cases."
)


@dataclass
class NudgeState:
    """Tool calls since the plan or the last successful edit, and nudges sent."""

    calls_without_edit: int = 0
    nudges: int = 0


def nudge_tools(
    tools: list[Tool], plan: PlanState, state: NudgeState | None = None
) -> list[Tool]:
    """Return tools that add the nudge to a result once the agent explores too long.

    Only calls made once a plan exists count, so a run without a plan is never
    nudged. The NUDGE_AFTER_CALLS-th call in a row that is not a successful
    edit gets the nudge at the end of its result, error or not, and the count
    starts again. A successful edit_file or create_file also starts it again.
    At most MAX_NUDGES are sent in a run.
    """
    state = NudgeState() if state is None else state
    return [
        replace(tool, run=partial(_run, tool.run, tool.name, plan, state))
        for tool in tools
    ]


def _run(
    run: Callable[[Any], str], name: str, plan: PlanState, state: NudgeState, args: Any
) -> str:
    # The update_plan call that makes the first plan does not count.
    counts = plan.has_plan
    try:
        output = run(args)
    except ToolError as exc:
        note = _note(state) if counts else ""
        if not note:
            raise
        raise ToolError((str(exc) or f"{name} failed") + note) from exc
    if name in EDIT_TOOLS:
        state.calls_without_edit = 0
        return output
    return output + (_note(state) if counts else "")


def _note(state: NudgeState) -> str:
    state.calls_without_edit += 1
    if state.calls_without_edit < NUDGE_AFTER_CALLS or state.nudges >= MAX_NUDGES:
        return ""
    state.calls_without_edit = 0
    state.nudges += 1
    return f"\n\n{NUDGE}"
