"""The OpenAI boundary: retry policy, cost accounting, response-to-request bridging."""

from types import SimpleNamespace
from typing import Any, cast

import httpx
import pytest
from helpers import make_message, make_tool_call, make_usage
from openai import APIConnectionError, AuthenticationError, RateLimitError

from baby_agent import config, llm


def test_make_client_disables_sdk_retries(monkeypatch: pytest.MonkeyPatch) -> None:
    """The built client leaves retrying to create_completion, not the SDK."""
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")

    assert llm.make_client().max_retries == 0


def rate_limit_error() -> RateLimitError:
    """A transient 429 the retry policy should absorb."""
    response = httpx.Response(429, request=httpx.Request("POST", "http://api.test"))
    return RateLimitError("slow down", response=response, body=None)


def client_that(create: Any) -> SimpleNamespace:
    """Wrap a create callable in an object shaped like the OpenAI client."""
    return SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create))
    )


def ok_response() -> SimpleNamespace:
    """A minimal successful completion in the shape create_completion reads."""
    return SimpleNamespace(
        usage=None,
        choices=[
            SimpleNamespace(message=make_message(content="ok"), finish_reason="stop")
        ],
    )


def test_create_completion_retries_transient_failures(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A couple of 429s are absorbed and the eventual success is returned."""
    monkeypatch.setattr(llm.time, "sleep", lambda _s: None)
    attempts = {"n": 0}

    def flaky(**_kwargs: Any) -> SimpleNamespace:
        attempts["n"] += 1
        if attempts["n"] < 3:
            raise rate_limit_error()
        return ok_response()

    result = llm.create_completion(client_that(flaky), model="m")  # type: ignore[arg-type]
    assert result.choices[0].message.content == "ok"
    assert attempts["n"] == 3


def test_create_completion_gives_up_after_the_retry_cap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Persistent transient failures raise, mentioning the exhausted retry count."""
    monkeypatch.setattr(llm.time, "sleep", lambda _s: None)

    def always_429(**_kwargs: Any) -> SimpleNamespace:
        raise rate_limit_error()

    with pytest.raises(RuntimeError, match=f"{config.MAX_API_RETRIES} retries"):
        llm.create_completion(client_that(always_429), model="m")  # type: ignore[arg-type]


def test_create_completion_does_not_retry_permanent_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A non-transient error (e.g. auth) propagates immediately, not retried."""
    monkeypatch.setattr(llm.time, "sleep", lambda _s: None)
    attempts = {"n": 0}
    response = httpx.Response(401, request=httpx.Request("POST", "http://api.test"))

    def unauthorized(**_kwargs: Any) -> SimpleNamespace:
        attempts["n"] += 1
        raise AuthenticationError("bad key", response=response, body=None)

    with pytest.raises(AuthenticationError):
        llm.create_completion(client_that(unauthorized), model="m")  # type: ignore[arg-type]
    assert attempts["n"] == 1


def test_connection_errors_are_treated_as_transient(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Connection drops are retried like rate limits."""
    monkeypatch.setattr(llm.time, "sleep", lambda _s: None)
    attempts = {"n": 0}

    def flaky(**_kwargs: Any) -> SimpleNamespace:
        attempts["n"] += 1
        if attempts["n"] < 2:
            raise APIConnectionError(request=httpx.Request("POST", "http://api.test"))
        return ok_response()

    llm.create_completion(client_that(flaky), model="m")  # type: ignore[arg-type]
    assert attempts["n"] == 2


def test_cost_prices_uncached_and_cached_input_separately() -> None:
    """Cached prompt tokens are billed at the lower rate; the split is the saving."""
    # gpt-5-nano rates: input 0.05, cached 0.005, output 0.40 (USD / 1M tokens)
    usage = make_usage(prompt=1_000_000, completion=1_000_000, cached=0)
    assert llm._estimate_cost_usd(usage, "gpt-5-nano") == pytest.approx(0.05 + 0.40)

    half_cached = make_usage(prompt=1_000_000, completion=0, cached=500_000)
    assert llm._estimate_cost_usd(half_cached, "gpt-5-nano") == pytest.approx(
        0.5 * 0.05 + 0.5 * 0.005
    )


def test_cost_is_zero_when_it_cannot_be_computed() -> None:
    """An unknown model or missing usage costs nothing rather than crashing."""
    assert llm._estimate_cost_usd(make_usage(prompt=1000), "made-up-model") == 0.0
    assert llm._estimate_cost_usd(None, "gpt-5-nano") == 0.0


def test_cached_tokens_defaults_to_zero_when_absent() -> None:
    """Usage without a cached-tokens detail reads as zero cached."""
    assert llm._cached_prompt_tokens(SimpleNamespace(prompt_tokens_details=None)) == 0


def test_response_message_to_param_carries_calls_and_tolerates_null_content() -> None:
    """A tool-calling assistant message becomes a request dict with its calls."""
    message = make_message(
        content=None, tool_calls=[make_tool_call("c1", "read_file", '{"path": "a"}')]
    )
    param = cast(
        dict[str, Any],
        llm.response_message_to_param(message),  # type: ignore[arg-type]
    )

    assert param["role"] == "assistant"
    assert "content" not in param  # null content is dropped, not sent as None
    assert param["tool_calls"][0]["id"] == "c1"
    assert param["tool_calls"][0]["function"]["name"] == "read_file"


def test_response_message_to_param_keeps_plain_text() -> None:
    """A plain assistant reply keeps its content and carries no tool calls."""
    message = make_message(content="hello")
    param = cast(
        dict[str, Any],
        llm.response_message_to_param(message),  # type: ignore[arg-type]
    )
    assert param["content"] == "hello"
    assert "tool_calls" not in param


def test_message_prefix_digests_are_cumulative_over_the_transcript() -> None:
    """Each digest covers the transcript up to and including that message."""
    messages: list[Any] = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "task"},
        {"role": "assistant", "content": "reply"},
    ]

    digests = llm._message_prefix_digests(messages)

    assert len(digests) == 3
    # Appending cannot disturb the digests already computed for earlier messages.
    assert llm._message_prefix_digests(messages[:2])[:2] == digests[:2]


def test_changing_an_early_message_changes_every_later_digest() -> None:
    """A mutated prefix is detectable, which is the point of emitting these."""
    original: list[Any] = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "task"},
    ]
    tampered: list[Any] = [
        {"role": "system", "content": "sys EDITED"},
        {"role": "user", "content": "task"},
    ]

    assert (
        llm._message_prefix_digests(original)[-1]
        != llm._message_prefix_digests(tampered)[-1]
    )
