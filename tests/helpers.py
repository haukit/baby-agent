from collections.abc import Sequence
from types import SimpleNamespace
from typing import Any


def assert_protocol_valid(messages: Sequence[Any]) -> None:
    """Assert every tool message answers a call in the nearest assistant message."""
    answered: set[str] = set()
    for message in messages:
        if message["role"] == "assistant":
            answered = {tc["id"] for tc in message.get("tool_calls", [])}
        elif message["role"] == "tool":
            assert message["tool_call_id"] in answered, (
                f"orphaned tool message {message['tool_call_id']}"
            )


def make_tool_call(call_id: str, name: str, arguments: str) -> SimpleNamespace:
    """Build a fake function tool call in the shape the SDK returns."""
    return SimpleNamespace(
        id=call_id,
        type="function",
        function=SimpleNamespace(name=name, arguments=arguments),
    )


def make_message(
    content: str | None = None, tool_calls: list[SimpleNamespace] | None = None
) -> SimpleNamespace:
    """Build a fake assistant message: plain text, tool calls, or neither."""
    return SimpleNamespace(content=content, tool_calls=tool_calls)


def make_usage(
    prompt: int = 0, completion: int = 0, cached: int = 0, total: int = 0
) -> SimpleNamespace:
    """Build a fake usage block, including the cached-prompt detail."""
    return SimpleNamespace(
        prompt_tokens=prompt,
        completion_tokens=completion,
        total_tokens=total,
        prompt_tokens_details=SimpleNamespace(cached_tokens=cached),
    )


class ScriptedClient:
    """An OpenAI stand-in that replays canned messages and records call kwargs."""

    def __init__(
        self, messages: list[SimpleNamespace], usage: SimpleNamespace | None = None
    ) -> None:
        """Queue the messages to replay, oldest first."""
        self.scripted = list(messages)
        self.usage = usage
        self.calls: list[dict[str, Any]] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs: Any) -> SimpleNamespace:
        """Pop the next scripted message and wrap it as a chat completion."""
        self.calls.append(kwargs)
        message = self.scripted.pop(0)

        return SimpleNamespace(
            usage=self.usage,
            choices=[
                SimpleNamespace(
                    message=message,
                    finish_reason="tool_calls" if message.tool_calls else "stop",
                )
            ],
        )
