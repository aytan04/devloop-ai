"""LLMClient implementation for the Gemini API."""

import os
import random
import time
from collections.abc import Callable
from typing import Any

import httpx2
from google import genai
from google.genai import errors, types

from devloop.contracts import (
    AssistantMessage,
    LLMError,
    LLMRequest,
    LLMResponse,
    Message,
    StopReason,
    ToolCall,
    ToolResultsMessage,
    Usage,
    UserMessage,
)

REQUEST_TIMEOUT_SECONDS = 600
MAX_BACKOFF_SECONDS = 30
# If the server asks for a longer wait than this, give up instead.
MAX_RETRY_AFTER_SECONDS = 120

_RETRYABLE_CODES = {429, 500, 503, 504}

_REFUSALS = {
    types.FinishReason.SAFETY,
    types.FinishReason.PROHIBITED_CONTENT,
    types.FinishReason.BLOCKLIST,
    types.FinishReason.SPII,
    types.FinishReason.RECITATION,
}


class GeminiClient:
    """Calls Gemini, retrying rate limits, server errors and network errors.

    The API key comes from api_key or the GEMINI_API_KEY environment variable.
    max_retries is the number of extra attempts after the first one.
    """

    def __init__(
        self,
        model: str = "gemini-3.8-flash",
        api_key: str | None = None,
        max_retries: int = 5,
        *,
        genai_client: Any = None,
        sleep: Callable[[float], None] = time.sleep,
    ):
        if genai_client is None:
            api_key = api_key or os.environ.get("GEMINI_API_KEY")
            if not api_key:
                raise ValueError("pass api_key or set GEMINI_API_KEY")
            genai_client = genai.Client(
                api_key=api_key,
                enterprise=False,
                http_options=types.HttpOptions(timeout=REQUEST_TIMEOUT_SECONDS * 1000),
            )
        self._model = model
        self._max_retries = max_retries
        self._client = genai_client
        self._sleep = sleep

    def complete(self, request: LLMRequest) -> LLMResponse:
        contents = _to_contents(request.messages)
        config = _to_config(request)
        step = 1 + sum(isinstance(m, AssistantMessage) for m in request.messages)
        return _to_response(self._generate(contents, config), step)

    def _generate(
        self, contents: list[types.Content], config: types.GenerateContentConfig
    ) -> types.GenerateContentResponse:
        attempt = 0
        while True:
            try:
                return self._client.models.generate_content(
                    model=self._model, contents=contents, config=config
                )
            except Exception as exc:
                if not _is_retryable(exc):
                    raise LLMError(_describe(exc)) from exc
                if attempt >= self._max_retries:
                    raise LLMError(
                        f"{_describe(exc)} (gave up after {attempt + 1} attempts)"
                    ) from exc
                delay = _retry_after(exc)
                if delay is None:
                    delay = min(
                        MAX_BACKOFF_SECONDS, 2**attempt * random.uniform(1, 1.25)
                    )
                elif delay > MAX_RETRY_AFTER_SECONDS:
                    raise LLMError(
                        f"{_describe(exc)} (server asked to wait {delay:.0f}s)"
                    ) from exc
            self._sleep(delay)
            attempt += 1


# --- Request ------------------------------------------------------------------


def _to_config(request: LLMRequest) -> types.GenerateContentConfig:
    declarations = [
        types.FunctionDeclaration(
            name=tool.name,
            description=tool.description,
            parameters_json_schema=tool.input_schema,
        )
        for tool in request.tools
    ]
    return types.GenerateContentConfig(
        system_instruction=request.system or None,
        max_output_tokens=request.max_tokens,
        tools=[types.Tool(function_declarations=declarations)] if declarations else None,
        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
    )


def _to_contents(messages: tuple[Message, ...]) -> list[types.Content]:
    contents: list[types.Content] = []
    previous = None
    for message in messages:
        if isinstance(message, UserMessage):
            content = types.Content(
                role="user", parts=[types.Part.from_text(text=message.content)]
            )
        elif isinstance(message, AssistantMessage):
            content = _assistant_content(message)
        else:
            # LLMRequest guarantees that results follow the matching calls.
            content = _tool_results_content(message, previous)
        if contents and contents[-1].role == content.role == "user":
            # Turns must alternate, so tool results followed by a message, as
            # when a run is stopped, are sent as one turn.
            parts = [*(contents[-1].parts or []), *(content.parts or [])]
            contents[-1] = types.Content(role="user", parts=parts)
        else:
            contents.append(content)
        previous = message
    return contents


def _assistant_content(message: AssistantMessage) -> types.Content:
    if message.provider_data is not None:
        return types.Content.model_validate(message.provider_data)
    # Not produced by this client, so there are no original parts to replay.
    parts = [types.Part.from_text(text=message.content)] if message.content else []
    parts += [
        types.Part(
            function_call=types.FunctionCall(id=c.id, name=c.name, args=c.input)
        )
        for c in message.tool_calls
    ]
    return types.Content(role="model", parts=parts)


def _tool_results_content(
    message: ToolResultsMessage, assistant: AssistantMessage
) -> types.Content:
    """Answer the calls in the order they were made.

    An id that _to_response generated is left out, because Gemini never saw it
    and matches such results by name and order.
    """
    sent_ids = {
        part.function_call.id
        for part in _assistant_content(assistant).parts or []
        if part.function_call
    }
    results = {result.call_id: result for result in message.results}
    parts = []
    for call in assistant.tool_calls:
        result = results[call.id]
        parts.append(
            types.Part.from_function_response(
                name=call.name,
                id=call.id if call.id in sent_ids else None,
                response={"error" if result.is_error else "result": result.content},
            )
        )
    return types.Content(role="user", parts=parts)


# --- Response -----------------------------------------------------------------


def _to_response(response: types.GenerateContentResponse, step: int) -> LLMResponse:
    usage = _to_usage(response.usage_metadata)
    if not response.candidates:
        feedback = response.prompt_feedback
        if feedback and feedback.block_reason:
            return LLMResponse(
                message=AssistantMessage(), stop_reason="refusal", usage=usage
            )
        raise LLMError("Gemini returned no candidates")

    candidate = response.candidates[0]
    message = _to_message(candidate.content, step)
    return LLMResponse(
        message=message,
        stop_reason=_to_stop_reason(candidate, has_calls=bool(message.tool_calls)),
        usage=usage,
    )


def _to_message(content: types.Content | None, step: int) -> AssistantMessage:
    if content is None:
        return AssistantMessage()
    parts = content.parts or []
    calls = [part.function_call for part in parts if part.function_call]
    return AssistantMessage(
        content="".join(part.text for part in parts if part.text and not part.thought),
        tool_calls=tuple(
            ToolCall(
                id=call.id or f"call_{step}_{n}",
                name=call.name or "",
                input=call.args or {},
            )
            for n, call in enumerate(calls, start=1)
        ),
        # JSON mode turns thought_signature bytes into base64.
        provider_data=content.model_dump(mode="json", exclude_none=True),
    )


def _to_stop_reason(candidate: types.Candidate, *, has_calls: bool) -> StopReason:
    reason = candidate.finish_reason
    if reason == types.FinishReason.STOP:
        return "tool_use" if has_calls else "end_turn"
    if reason == types.FinishReason.MAX_TOKENS:
        return "max_tokens"
    if reason in _REFUSALS:
        return "refusal"
    name = reason.value if reason else "no finish reason"
    detail = f": {candidate.finish_message}" if candidate.finish_message else ""
    raise LLMError(f"Gemini stopped unexpectedly ({name}){detail}")


def _to_usage(
    metadata: types.GenerateContentResponseUsageMetadata | None,
) -> Usage:
    if metadata is None:
        return Usage()
    return Usage(
        input_tokens=metadata.prompt_token_count or 0,
        output_tokens=(metadata.candidates_token_count or 0)
        + (metadata.thoughts_token_count or 0),
    )


# --- Errors -------------------------------------------------------------------


def _is_retryable(exc: Exception) -> bool:
    if isinstance(exc, errors.APIError):
        return exc.code in _RETRYABLE_CODES
    return isinstance(exc, httpx2.TransportError)


def _describe(exc: Exception) -> str:
    if isinstance(exc, errors.APIError):
        prefix, text = f"Gemini API error {exc.code}", exc.message or exc.status
    elif isinstance(exc, httpx2.TransportError):
        prefix, text = "Could not reach Gemini", str(exc) or type(exc).__name__
    else:
        prefix, text = "Gemini request failed", str(exc) or type(exc).__name__
    first_line = (text or "").strip().partition("\n")[0][:300]
    return f"{prefix}: {first_line}" if first_line else prefix


def _retry_after(exc: Exception) -> float | None:
    """The wait the server asked for, from Retry-After or Google's RetryInfo."""
    if not isinstance(exc, errors.APIError):
        return None
    headers = getattr(exc.response, "headers", None) or {}
    hints = [headers.get("retry-after")]
    body = exc.details if isinstance(exc.details, dict) else {}
    error = body.get("error", body)
    details = error.get("details") if isinstance(error, dict) else None
    for detail in details if isinstance(details, list) else []:
        if isinstance(detail, dict) and "retryDelay" in detail:
            hints.append(str(detail["retryDelay"]).removesuffix("s"))
    for hint in hints:
        try:
            seconds = float(hint)
        except (TypeError, ValueError):
            continue
        if seconds >= 0:
            return seconds
    return None
