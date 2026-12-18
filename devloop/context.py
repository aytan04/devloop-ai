"""Shorten old tool outputs in the history sent to the model when it grows long.

The agent keeps the full history. A ContextTrimmer, passed to run_agent as
prepare_messages, returns the view of it that is sent: the same messages,
except that some old tool results are replaced by a short stub. Only tool
results change. User and assistant messages are passed through as the same
objects, so provider_data such as thought signatures is never touched.
"""

import json
import math
import posixpath
from collections.abc import Sequence
from dataclasses import dataclass

from devloop.contracts import (
    AssistantMessage,
    Message,
    ToolCall,
    ToolResult,
    ToolResultsMessage,
)
from devloop.plan import PLAN_TOOL

# Each line kept at the start of a trimmed output is cut to this length.
MAX_HEAD_LINE_CHARS = 200

_READ_TOOL = "read_file"
_WRITE_TOOLS = frozenset({"edit_file", "create_file"})
_TESTS_TOOL = "run_tests"
_REPEATABLE_TOOLS = frozenset({"list_files", "search"})


def estimate_tokens(text: str) -> int:
    """Roughly how many tokens text takes: one for every four characters."""
    return math.ceil(len(text) / 4)


def message_tokens(message: Message) -> int:
    """Roughly how many tokens a message takes.

    That is its text, the names and inputs of its tool calls, and the contents
    of its tool results. provider_data is opaque, so it is not counted.
    """
    if isinstance(message, AssistantMessage):
        parts = [message.content]
        for call in message.tool_calls:
            parts += [call.name, json.dumps(call.input, ensure_ascii=False)]
    elif isinstance(message, ToolResultsMessage):
        parts = [result.content for result in message.results]
    else:
        parts = [message.content]
    return estimate_tokens("".join(parts))


def keep_all(messages: tuple[Message, ...], system: str) -> tuple[Message, ...]:
    """A prepare_messages that sends the whole history unchanged."""
    return messages


@dataclass(frozen=True)
class _Output:
    """A tool result in the history, with the call it answers."""

    message_index: int  # Of its ToolResultsMessage in the history.
    result_index: int  # In that message's results.
    step: int  # The number of the assistant message with the call, from 1.
    order: int  # Of the call among all calls in the history, from 0.
    call: ToolCall
    result: ToolResult

    @property
    def key(self) -> tuple[int, int]:
        return (self.step, self.result_index)


@dataclass(frozen=True)
class _Trim:
    call_id: str
    original: str
    stub: str


class ContextTrimmer:
    """Trims old tool outputs when the history gets longer than high_tokens.

    Then outputs are replaced by stubs until the estimate is at most
    low_tokens, or nothing more can be trimmed. The gap between the two marks
    means that trims happen in batches, now and then, rather than a little at
    every step.

    The last keep_recent_steps steps are never trimmed, nor update_plan
    results, nor outputs shorter than min_trim_chars. Outputs that a later call
    made out of date go first: a read_file of a file read or changed again
    later, a run_tests followed by another, and a list_files or search repeated
    with the same input. Within each group, larger outputs go first, then
    older ones.

    An output once trimmed stays trimmed, with the same stub, so the start of
    the history sent stays the same from one call to the next. That needs the
    history to only grow, as the agent's does.

    trimmed_count and saved_tokens are totals for the run so far, trim_events
    counts the calls that trimmed anything, and last_total is the estimate for
    the last view returned.
    """

    def __init__(
        self,
        *,
        high_tokens: int = 60_000,
        low_tokens: int = 35_000,
        keep_recent_steps: int = 3,
        min_trim_chars: int = 200,
        keep_head_lines: int = 3,
    ):
        if not 0 < low_tokens < high_tokens:
            raise ValueError(
                "low_tokens must be more than 0 and less than high_tokens, got "
                f"low_tokens={low_tokens} and high_tokens={high_tokens}"
            )
        for name, value in [
            ("keep_recent_steps", keep_recent_steps),
            ("min_trim_chars", min_trim_chars),
            ("keep_head_lines", keep_head_lines),
        ]:
            if value < 0:
                raise ValueError(f"{name} must not be negative, got {value}")
        self.high_tokens = high_tokens
        self.low_tokens = low_tokens
        self.keep_recent_steps = keep_recent_steps
        self.min_trim_chars = min_trim_chars
        self.keep_head_lines = keep_head_lines
        self.trimmed_count = 0
        self.saved_tokens = 0
        self.trim_events = 0
        self.last_total = 0
        # By step and position rather than by call id alone, because ids may
        # repeat from one step to the next.
        self._trimmed: dict[tuple[int, int], _Trim] = {}

    def __call__(
        self, messages: Sequence[Message], system: str
    ) -> tuple[Message, ...]:
        """Return the history to send: the same messages, or a trimmed copy."""
        messages = tuple(messages)
        outputs = _outputs(messages)
        view = list(messages)
        # The stubs of each rebuilt ToolResultsMessage, by result position.
        stubs: dict[int, dict[int, str]] = {}

        for output in outputs:
            trim = self._trimmed.get(output.key)
            if (
                trim is not None
                and trim.call_id == output.result.call_id
                and trim.original == output.result.content
            ):
                stubs.setdefault(output.message_index, {})[output.result_index] = (
                    trim.stub
                )
        for index, replacements in stubs.items():
            view[index] = _replace_results(messages[index], replacements)

        total = estimate_tokens(system) + sum(map(message_tokens, view))
        if total > self.high_tokens:
            trimmed = 0
            for output, stub in self._candidates(messages, outputs):
                if total <= self.low_tokens:
                    break
                index = output.message_index
                before = message_tokens(view[index])
                replacements = stubs.setdefault(index, {})
                replacements[output.result_index] = stub
                view[index] = _replace_results(messages[index], replacements)
                saved = before - message_tokens(view[index])
                self._trimmed[output.key] = _Trim(
                    output.result.call_id, output.result.content, stub
                )
                total -= saved
                self.saved_tokens += saved
                trimmed += 1
            if trimmed:
                self.trimmed_count += trimmed
                self.trim_events += 1

        self.last_total = total
        return tuple(view) if stubs else messages

    def stub(self, output: str, tool: str, step: int) -> str:
        """Return the text that replaces a trimmed output. Always the same for the
        same arguments."""
        lines = output.split("\n")
        if lines[-1] == "":
            lines.pop()
        head = [line[:MAX_HEAD_LINE_CHARS] for line in lines[: self.keep_head_lines]]
        kept = "\n".join(head)
        more = len(lines) - len(head)
        noun = "line" if more == 1 else "lines"
        again = (
            "Call run_tests again for the current result."
            if tool == _TESTS_TOOL
            else f"Call {tool} again if you need it."
        )
        note = (
            f"[Trimmed to save space: {more:,} more {noun} "
            f"({len(output) - len(kept):,} characters) of {tool} output from step "
            f"{step}. {again}]"
        )
        return f"{kept}\n{note}" if kept else note

    def _candidates(
        self, messages: tuple[Message, ...], outputs: list[_Output]
    ) -> list[tuple[_Output, str]]:
        """The outputs that may be trimmed, with their stubs, in the order to trim."""
        steps = sum(isinstance(message, AssistantMessage) for message in messages)
        first_protected = steps - self.keep_recent_steps + 1
        superseded = _superseded(outputs)
        candidates = []
        for output in outputs:
            content = output.result.content
            if (
                output.step >= first_protected
                or output.key in self._trimmed
                or len(content) < self.min_trim_chars
                or output.call.name == PLAN_TOOL
            ):
                continue
            stub = self.stub(content, output.call.name, output.step)
            # A short output with long lines can have a longer stub.
            if len(stub) < len(content):
                candidates.append((output, stub))
        candidates.sort(
            key=lambda item: (
                item[0].order not in superseded,
                -len(item[0].result.content),
                item[0].step,
                item[0].order,
            )
        )
        return candidates


def _outputs(messages: tuple[Message, ...]) -> list[_Output]:
    """Every tool result in the history that answers a call it can find."""
    outputs = []
    step = 0
    order = 0
    previous: Message | None = None
    calls: dict[str, tuple[int, ToolCall]] = {}
    for message_index, message in enumerate(messages):
        if isinstance(message, AssistantMessage):
            step += 1
            calls = {}
            for call in message.tool_calls:
                calls.setdefault(call.id, (order, call))
                order += 1
        elif isinstance(message, ToolResultsMessage) and isinstance(
            previous, AssistantMessage
        ):
            for result_index, result in enumerate(message.results):
                if result.call_id in calls:
                    call_order, call = calls[result.call_id]
                    outputs.append(
                        _Output(
                            message_index, result_index, step, call_order, call, result
                        )
                    )
        previous = message
    return outputs


def _superseded(outputs: list[_Output]) -> set[int]:
    """The orders of the outputs that a later call made out of date."""
    last_order: dict[tuple[str, ...], int] = {}
    for output in outputs:
        for key in _keys(output.call, written=True):
            last_order[key] = max(last_order.get(key, -1), output.order)
    return {
        output.order
        for output in outputs
        for key in _keys(output.call, written=False)
        if last_order.get(key, -1) > output.order
    }


def _keys(call: ToolCall, *, written: bool) -> list[tuple[str, ...]]:
    """What a call is about, to find later calls about the same thing.

    With written, a call that changes a file counts as one about that file.
    """
    if call.name == _TESTS_TOOL:
        return [("tests",)]
    if call.name in _REPEATABLE_TOOLS:
        return [("same", call.name, json.dumps(call.input, sort_keys=True))]
    if call.name == _READ_TOOL or (written and call.name in _WRITE_TOOLS):
        path = call.input.get("path")
        if isinstance(path, str):
            return [("file", _normalise_path(path))]
    return []


def _normalise_path(path: str) -> str:
    # So that "./a.py", "a.py" and "src/../a.py" are the same file.
    return posixpath.normpath(path.replace("\\", "/"))


def _replace_results(
    message: Message, replacements: dict[int, str]
) -> ToolResultsMessage:
    assert isinstance(message, ToolResultsMessage)
    results = tuple(
        result.model_copy(update={"content": replacements[index]})
        if index in replacements
        else result
        for index, result in enumerate(message.results)
    )
    return message.model_copy(update={"results": results})
