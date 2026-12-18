"""The agent loop: call the model, run the tools it asks for, repeat."""

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Generic, TypeVar

from pydantic import BaseModel, ValidationError

from devloop.contracts import (
    Event,
    LLMClient,
    LLMError,
    LLMRequest,
    Message,
    ModelReplied,
    RunFinished,
    RunStarted,
    RunStatus,
    StepStarted,
    ToolCall,
    ToolFinished,
    ToolResult,
    ToolResultsMessage,
    ToolSpec,
    ToolStarted,
    Usage,
    UserMessage,
)

# The summary asked for when a run is stopped early is short.
WRAP_UP_MAX_TOKENS = 1_500

_WRAP_UP = (
    "Do not call any tools. Reply now with a short summary using exactly these "
    "headings: **Problem**, **Changes** (files and one line each), **Tests** (the "
    "last result), **What's left** (or 'Nothing')."
)

InputT = TypeVar("InputT", bound=BaseModel)

# Given the history and the system prompt, returns the messages to send.
PrepareMessages = Callable[[tuple[Message, ...], str], tuple[Message, ...]]


class ToolError(Exception):
    """Raised by a tool to report a failure that the model should see."""


@dataclass(frozen=True)
class Tool(Generic[InputT]):
    """A tool the agent can use.

    The model's input is validated against input_model before run is called.
    run returns the text shown to the model, or raises ToolError. Any other
    exception is treated as a bug and aborts the agent run.
    """

    name: str
    description: str
    input_model: type[InputT]
    run: Callable[[InputT], str]

    @property
    def spec(self) -> ToolSpec:
        return ToolSpec(
            name=self.name,
            description=self.description,
            input_schema=self.input_model.model_json_schema(),
        )


@dataclass(frozen=True)
class StopDecision:
    """A reason to stop a run before the next model call."""

    status: RunStatus
    reason: str


@dataclass(frozen=True)
class AgentResult:
    """How a run ended. messages is the full history, including the last reply.

    steps counts model calls, including one that failed, but not the wrap-up
    call. error is set only for "llm_error". reason says why a run was stopped.
    summary is the model's final summary: its last reply, or its answer to the
    wrap-up call.
    """

    status: RunStatus
    messages: tuple[Message, ...]
    steps: int
    usage: Usage
    error: str = ""
    reason: str = ""
    summary: str = ""


def run_agent(
    client: LLMClient,
    task: str,
    *,
    tools: Iterable[Tool] = (),
    system: str = "",
    max_steps: int = 20,
    max_tokens: int = 16_000,
    on_event: Callable[[Event], None] = lambda event: None,
    should_stop: Callable[[int, Usage], StopDecision | None] = lambda step, usage: None,
    wrap_up: bool = True,
    max_tokens_total: int | None = None,
    prepare_messages: PrepareMessages = lambda messages, system: messages,
) -> AgentResult:
    """Work on the task until the model stops, or the run is stopped.

    Before each model call, the run is stopped if max_tokens_total tokens have
    been used, or if should_stop, given the number of the step about to start
    and the usage so far, returns a decision. It is stopped as well after
    max_steps model calls. Tool calls from the last step are still run, so the
    history never ends with unanswered calls.

    When a run is stopped and wrap_up is true, the model is asked for a summary
    in one more call, without tools. That call is not a step, tool calls in its
    reply are never run, and if it fails the run ends without a summary.

    Every request, the wrap-up call's too, sends prepare_messages(history,
    system) instead of the history itself, for example to shorten old tool
    outputs. The history and AgentResult.messages stay complete. An exception
    from prepare_messages is a bug, so it aborts the run.
    """
    if max_steps < 1:
        raise ValueError("max_steps must be at least 1")
    if max_tokens_total is not None and max_tokens_total < 1:
        raise ValueError("max_tokens_total must be at least 1")
    tools = tuple(tools)
    tools_by_name = {tool.name: tool for tool in tools}
    if len(tools_by_name) != len(tools):
        raise ValueError("tool names must be unique")
    specs = tuple(tool.spec for tool in tools)

    messages: list[Message] = [UserMessage(content=task)]
    usage = Usage()

    def finish(
        status: RunStatus,
        steps: int,
        *,
        error: str = "",
        reason: str = "",
        summary: str = "",
    ) -> AgentResult:
        on_event(
            RunFinished(
                status=status,
                steps=steps,
                usage=usage,
                error=error,
                reason=reason,
                summary=summary,
            )
        )
        return AgentResult(
            status, tuple(messages), steps, usage, error, reason, summary
        )

    def stop(decision: StopDecision, steps: int) -> AgentResult:
        nonlocal usage
        summary = ""
        if wrap_up:
            # Stops only happen between steps, after the tool results of the
            # last one, so this message cannot leave tool calls unanswered.
            prompt = UserMessage(
                content=" ".join(filter(None, ["STOP.", decision.reason, _WRAP_UP]))
            )
            request = LLMRequest(
                system=system,
                messages=prepare_messages((*messages, prompt), system),
                max_tokens=WRAP_UP_MAX_TOKENS,
            )
            try:
                response = client.complete(request)
            except LLMError:
                pass  # The run still ends, only without a summary.
            else:
                messages.extend((prompt, response.message))
                usage = _add(usage, response.usage)
                on_event(ModelReplied(step=steps + 1, response=response))
                summary = response.message.content
        return finish(decision.status, steps, reason=decision.reason, summary=summary)

    on_event(RunStarted(task=task))
    for step in range(1, max_steps + 1):
        decision = _over_budget(usage, max_tokens_total) or should_stop(step, usage)
        if decision is not None:
            return stop(decision, step - 1)
        on_event(StepStarted(step=step))
        request = LLMRequest(
            system=system,
            messages=prepare_messages(tuple(messages), system),
            tools=specs,
            max_tokens=max_tokens,
        )
        try:
            response = client.complete(request)
        except LLMError as exc:
            return finish("llm_error", step, error=str(exc) or type(exc).__name__)

        messages.append(response.message)
        usage = _add(usage, response.usage)
        on_event(ModelReplied(step=step, response=response))

        if response.stop_reason == "end_turn":
            # The last reply is the summary, so no wrap-up call is needed.
            return finish("completed", step, summary=response.message.content)
        if response.stop_reason != "tool_use":
            # Tool calls in a truncated or refused reply may be incomplete.
            return finish(response.stop_reason, step)

        results = []
        for call in response.message.tool_calls:
            on_event(ToolStarted(step=step, call=call))
            result = _dispatch(tools_by_name, call)
            results.append(result)
            on_event(ToolFinished(step=step, result=result))
        messages.append(ToolResultsMessage(results=tuple(results)))

    limit = StopDecision("step_limit", f"Reached the limit of {max_steps} steps.")
    return stop(limit, max_steps)


def _over_budget(usage: Usage, budget: int | None) -> StopDecision | None:
    used = usage.input_tokens + usage.output_tokens
    if budget is None or used < budget:
        return None
    return StopDecision(
        "token_budget", f"Used {used:,} tokens; the budget is {budget:,}."
    )


def _add(usage: Usage, more: Usage) -> Usage:
    return Usage(
        input_tokens=usage.input_tokens + more.input_tokens,
        output_tokens=usage.output_tokens + more.output_tokens,
    )


def _dispatch(tools_by_name: dict[str, Tool], call: ToolCall) -> ToolResult:
    """Run one tool call, turning failures the model can act on into results."""

    def failure(message: str) -> ToolResult:
        return ToolResult(call_id=call.id, content=message, is_error=True)

    tool = tools_by_name.get(call.name)
    if tool is None:
        available = ", ".join(tools_by_name) or "none"
        return failure(f"Unknown tool {call.name!r}. Available tools: {available}")
    try:
        tool_input = tool.input_model.model_validate(call.input)
    except ValidationError as exc:
        problems = "; ".join(
            f"{'.'.join(map(str, error['loc'])) or 'input'}: {error['msg']}"
            for error in exc.errors()
        )
        return failure(f"Invalid input for {call.name}: {problems}")
    try:
        return ToolResult(call_id=call.id, content=tool.run(tool_input))
    except ToolError as exc:
        return failure(str(exc) or f"{call.name} failed")
