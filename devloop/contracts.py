"""Interfaces between the agent loop and the outside world.

The loop depends only on LLMClient and Runner. Real implementations and the
fakes in devloop.fakes both satisfy these protocols.
"""

from pathlib import Path
from typing import Annotated, Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field, JsonValue, model_validator


class _Model(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


# --- LLM client ---------------------------------------------------------------


class ToolSpec(_Model):
    """A tool the model may call. input_schema is a JSON Schema object."""

    name: str
    description: str
    input_schema: dict[str, JsonValue]


class ToolCall(_Model):
    """A call requested by the model.

    The input has not been checked against the tool's schema; the loop must
    validate it before running the tool.
    """

    id: str
    name: str
    input: dict[str, JsonValue]


class ToolResult(_Model):
    call_id: str
    content: str
    is_error: bool = False


class UserMessage(_Model):
    role: Literal["user"] = "user"
    content: str


class AssistantMessage(_Model):
    """A model reply. Append it to the history unchanged.

    provider_data is opaque to the loop. Adapters use it for content that must
    be sent back verbatim on later turns, such as thinking blocks.
    """

    role: Literal["assistant"] = "assistant"
    content: str = ""
    tool_calls: tuple[ToolCall, ...] = ()
    provider_data: JsonValue = None


class ToolResultsMessage(_Model):
    """Results for every tool call in the preceding assistant message."""

    role: Literal["tool_results"] = "tool_results"
    results: tuple[ToolResult, ...] = Field(min_length=1)


Message = Annotated[
    UserMessage | AssistantMessage | ToolResultsMessage, Field(discriminator="role")
]


class LLMRequest(_Model):
    """One model call. The client is stateless, so messages is the full history."""

    system: str = ""
    messages: tuple[Message, ...] = Field(min_length=1)
    tools: tuple[ToolSpec, ...] = ()
    max_tokens: int = Field(default=16_000, gt=0)

    @model_validator(mode="after")
    def _check_history(self) -> "LLMRequest":
        if self.messages[0].role != "user":
            raise ValueError("the first message must be a user message")
        if self.messages[-1].role == "assistant":
            raise ValueError("the last message must not be an assistant message")
        pending: list[str] = []
        for message in self.messages:
            answered = (
                [result.call_id for result in message.results]
                if isinstance(message, ToolResultsMessage)
                else []
            )
            if sorted(answered) != sorted(pending):
                raise ValueError(
                    f"tool calls {pending} must be answered exactly once in the "
                    f"next message, got results for {answered}"
                )
            pending = (
                [call.id for call in message.tool_calls]
                if isinstance(message, AssistantMessage)
                else []
            )
        return self


class Usage(_Model):
    """Token counts. input_tokens is the total, including cached tokens."""

    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)


StopReason = Literal["end_turn", "tool_use", "max_tokens", "refusal"]


class LLMResponse(_Model):
    """Check stop_reason first: run tool calls only when it is "tool_use"."""

    message: AssistantMessage
    stop_reason: StopReason
    usage: Usage = Usage()

    @model_validator(mode="after")
    def _check_tool_use(self) -> "LLMResponse":
        if self.stop_reason == "tool_use" and not self.message.tool_calls:
            raise ValueError("stop_reason is tool_use but there are no tool calls")
        return self


class LLMError(Exception):
    """The call failed. Clients retry transient errors before raising this."""


class LLMClient(Protocol):
    """Model choice, credentials and retries belong to the implementation."""

    def complete(self, request: LLMRequest) -> LLMResponse:
        """Return the model's reply, or raise LLMError."""
        ...


# --- Runner -------------------------------------------------------------------


class CaseResult(_Model):
    """One test. id is the pytest node id, relative to the repo."""

    id: str
    outcome: Literal["passed", "failed", "error", "skipped"]
    message: str = ""


class RunResult(_Model):
    """The outcome of a test run.

    status is "completed" when the suite ran to the end, even if tests failed,
    "timed_out" when it was stopped, and "broken" when it could not run
    properly, for example because of an import error. cases may be partial
    unless status is "completed".
    """

    status: Literal["completed", "timed_out", "broken"]
    cases: tuple[CaseResult, ...] = ()
    output: str = ""

    @property
    def failures(self) -> tuple[CaseResult, ...]:
        return tuple(c for c in self.cases if c.outcome in ("failed", "error"))

    @property
    def succeeded(self) -> bool:
        """True if the suite completed, at least one test passed and none failed."""
        return (
            self.status == "completed"
            and not self.failures
            and any(c.outcome == "passed" for c in self.cases)
        )


class RunnerError(Exception):
    """The runner itself failed, as opposed to the code under test."""


class Runner(Protocol):
    def run_tests(self, repo: Path, *, timeout_seconds: float = 300) -> RunResult:
        """Run the repo's whole test suite without changing its source files.

        Failing tests, timeouts and broken suites are returned as a RunResult.
        RunnerError is raised only when the runner itself fails.
        """
        ...


# --- Agent events -------------------------------------------------------------

RunStatus = Literal[
    "completed",
    "step_limit",
    "max_tokens",
    "refusal",
    "llm_error",
    "token_budget",
    "stuck",
    "tests_passed",
]


class RunStarted(_Model):
    type: Literal["run_started"] = "run_started"
    task: str


class StepStarted(_Model):
    """The model is about to be called. Steps are numbered from 1."""

    type: Literal["step_started"] = "step_started"
    step: int


class ModelReplied(_Model):
    type: Literal["model_replied"] = "model_replied"
    step: int
    response: LLMResponse


class ToolStarted(_Model):
    type: Literal["tool_started"] = "tool_started"
    step: int
    call: ToolCall


class ToolFinished(_Model):
    type: Literal["tool_finished"] = "tool_finished"
    step: int
    result: ToolResult


class RunFinished(_Model):
    """Always the last event, unless the run is aborted by an exception.

    usage is the total for the run. error is set only for "llm_error". reason
    says in one sentence why a run was stopped. summary is the model's final
    summary: its last reply, or its answer to the wrap-up call.
    """

    type: Literal["run_finished"] = "run_finished"
    status: RunStatus
    steps: int
    usage: Usage
    error: str = ""
    reason: str = ""
    summary: str = ""


Event = Annotated[
    RunStarted | StepStarted | ModelReplied | ToolStarted | ToolFinished | RunFinished,
    Field(discriminator="type"),
]
