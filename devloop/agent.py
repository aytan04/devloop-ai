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

InputT = TypeVar("InputT", bound=BaseModel)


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
class AgentResult:
    """How a run ended. messages is the full history, including the last reply.

    steps counts model calls, including one that failed. error is set only for
    "llm_error".
    """

    status: RunStatus
    messages: tuple[Message, ...]
    steps: int
    usage: Usage
    error: str = ""


def run_agent(
    client: LLMClient,
    task: str,
    *,
    tools: Iterable[Tool] = (),
    system: str = "",
    max_steps: int = 20,
    max_tokens: int = 16_000,
    on_event: Callable[[Event], None] = lambda event: None,
) -> AgentResult:
    """Work on the task until the model stops or max_steps model calls are made.

    Tool calls from the final allowed step are still run, so the history never
    ends with unanswered calls when the step limit is reached.
    """
    if max_steps < 1:
        raise ValueError("max_steps must be at least 1")
    tools = tuple(tools)
    tools_by_name = {tool.name: tool for tool in tools}
    if len(tools_by_name) != len(tools):
        raise ValueError("tool names must be unique")
    specs = tuple(tool.spec for tool in tools)

    messages: list[Message] = [UserMessage(content=task)]
    usage = Usage()

    def finish(status: RunStatus, steps: int, error: str = "") -> AgentResult:
        on_event(RunFinished(status=status, steps=steps, usage=usage, error=error))
        return AgentResult(status, tuple(messages), steps, usage, error)

    on_event(RunStarted(task=task))
    for step in range(1, max_steps + 1):
        on_event(StepStarted(step=step))
        request = LLMRequest(
            system=system,
            messages=tuple(messages),
            tools=specs,
            max_tokens=max_tokens,
        )
        try:
            response = client.complete(request)
        except LLMError as exc:
            return finish("llm_error", step, str(exc) or type(exc).__name__)

        messages.append(response.message)
        usage = Usage(
            input_tokens=usage.input_tokens + response.usage.input_tokens,
            output_tokens=usage.output_tokens + response.usage.output_tokens,
        )
        on_event(ModelReplied(step=step, response=response))

        if response.stop_reason == "end_turn":
            return finish("completed", step)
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

    return finish("step_limit", max_steps)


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
