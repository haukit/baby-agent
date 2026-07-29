"""The LLM boundary: retrying calls, cost accounting, response-to-request bridging."""

import hashlib
import json
import random
import time
from typing import Any

from openai import APIConnectionError, InternalServerError, OpenAI, RateLimitError
from openai.types.chat import (
    ChatCompletion,
    ChatCompletionAssistantMessageParam,
    ChatCompletionMessage,
    ChatCompletionMessageParam,
)

from baby_agent import config, tracing


def make_client() -> OpenAI:
    """Build the client that create_completion uses.

    SDK retries are off because create_completion layers its own backoff on top."""
    return OpenAI(max_retries=0)


def _message_prefix_digests(
    messages: list[ChatCompletionMessageParam],
) -> list[str]:
    """Cumulative digest of the transcript after each message.

    Element i covers messages[0:i+1], so one call's transcript is byte-identical
    to the head of a later one exactly when their digests match at that index.
    Providers only discount a byte-identical prefix, so emitting these makes the
    caching property measurable instead of assumed.
    """
    digests: list[str] = []
    running = hashlib.sha256()
    for message in messages:
        running.update(json.dumps(message, separators=(",", ":")).encode())
        digests.append(running.hexdigest()[:12])

    return digests


def _tool_schema_digest(tools: Any) -> str | None:
    """Digest of a call's tool list; a change would explain a broken cache prefix."""
    if tools is None:
        return None
    encoded = json.dumps(tools, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()[:12]


def response_message_to_param(
    message: ChatCompletionMessage,
) -> ChatCompletionAssistantMessageParam:
    """Convert a response message to a plain request dict for the transcript."""
    param: ChatCompletionAssistantMessageParam = {"role": "assistant"}
    if message.content is not None:
        param["content"] = message.content
    if message.tool_calls:
        param["tool_calls"] = [
            {
                "id": tc.id,
                "type": "function",
                "function": {
                    "name": tc.function.name,
                    "arguments": tc.function.arguments,
                },
            }
            for tc in message.tool_calls
            if tc.type == "function"
        ]
    return param


def _cached_prompt_tokens(usage: Any) -> int:
    """Return the prompt tokens served from cache, 0 if known."""
    details = getattr(usage, "prompt_tokens_details", None)
    return getattr(details, "cached_tokens", 0) or 0


def _estimate_cost_usd(usage: Any, model: str) -> float:
    """Estimate USD cost of one call, pricing cached input at its lower rate."""
    rates = config.PRICING.get(model)
    if rates is None or usage is None:
        return 0.0

    input_rate, cached_rate, output_rate = rates
    cached = _cached_prompt_tokens(usage)
    uncached = usage.prompt_tokens - cached

    return (
        uncached * input_rate
        + cached * cached_rate
        + usage.completion_tokens * output_rate
    ) / 1000000


def model_usage_record(usage: Any, model: str) -> dict[str, Any] | None:
    """Flatten one call's usage into the dict an entry carries, None if unknown."""
    if usage is None:
        return None
    return {
        "prompt_tokens": usage.prompt_tokens,
        "completion_tokens": usage.completion_tokens,
        "total_tokens": usage.total_tokens,
        "cost_usd": round(_estimate_cost_usd(usage, model), 6),
    }


def create_completion(client: OpenAI, **kwargs: Any) -> ChatCompletion:
    """Call the chat API, retrying transient failures with exponential backoff."""
    last_error: Exception | None = None
    for attempt in range(config.MAX_API_RETRIES):
        start = time.monotonic()
        try:
            response = client.chat.completions.create(**kwargs)
        except (APIConnectionError, RateLimitError, InternalServerError) as e:
            last_error = e
            delay = min(2**attempt + random.random(), 30)
            print(
                f"[api error: {type(e).__name__}; retry {attempt + 1}/{config.MAX_API_RETRIES} in {delay:.1f}s]"
            )
            tracing.emit(
                "llm_retry",
                error=type(e).__name__,
                attempt=attempt + 1,
                delay_s=round(delay, 1),
            )
            time.sleep(delay)
            continue

        usage = response.usage
        cost_usd = _estimate_cost_usd(usage, kwargs.get("model", ""))
        tracing.emit(
            "llm_call",
            model=kwargs.get("model"),
            latency_ms=int((time.monotonic() - start) * 1000),
            input_messages=len(kwargs.get("messages", [])),
            prompt_tokens=usage.prompt_tokens if usage else None,
            cached_tokens=_cached_prompt_tokens(usage) if usage else None,
            completion_tokens=usage.completion_tokens if usage else None,
            cost_usd=round(cost_usd, 6),
            finish_reason=response.choices[0].finish_reason,
            message_prefix_digests=_message_prefix_digests(kwargs.get("messages", [])),
            tool_schema_digest=_tool_schema_digest(kwargs.get("tools", [])),
        )
        return response

    raise RuntimeError(
        f"API still failing after {config.MAX_API_RETRIES} retries"
    ) from last_error
