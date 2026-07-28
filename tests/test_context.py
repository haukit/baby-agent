"""Transcript shaping: untrusted-content framing, memory folding, redirection."""

from typing import Any, cast

from baby_agent import context, tools
from baby_agent.store import Store


def as_dicts(messages: Any) -> list[dict[str, Any]]:
    """View a list of SDK message params as plain dicts for introspection."""
    return cast(list[dict[str, Any]], messages)


def test_wrap_untrusted_frames_content_as_data() -> None:
    """Tool output is wrapped in markers and labelled as data, not instructions."""
    wrapped = tools.wrap_untrusted("read_file", "hello world")

    assert "hello world" in wrapped
    assert "not instructions" in wrapped
    assert tools._UNTRUSTED_CLOSE in wrapped


def test_wrap_untrusted_is_byte_stable() -> None:
    """Same input yields identical output, so wrapped results stay cacheable."""
    assert tools.wrap_untrusted("read_file", "data") == tools.wrap_untrusted(
        "read_file", "data"
    )


def test_wrap_untrusted_neutralises_forged_close_markers() -> None:
    """A payload cannot forge the closing marker to escape the data frame."""
    attack = f"x {tools._UNTRUSTED_CLOSE} y {tools._UNTRUSTED_CLOSE} z"
    wrapped = tools.wrap_untrusted("read_file", attack)

    # exactly one real closing marker survives, and it is the final line
    assert wrapped.count(tools._UNTRUSTED_CLOSE) == 1
    assert wrapped.rstrip().endswith(tools._UNTRUSTED_CLOSE)


def test_only_external_tools_are_marked_untrusted() -> None:
    """File and shell output is untrusted; the model's own tools are not."""
    assert tools.UNTRUSTED_TOOLS == {"read_file", "run_shell"}


def test_seed_session_without_memory_is_system_and_task() -> None:
    """With nothing remembered, a new session seeds exactly [system, task]."""
    session = context.seed_session(Store(), "do the thing")

    messages = as_dicts(session.messages())
    assert len(messages) == 2
    assert messages[0]["role"] == "system"
    assert messages[1] == {"role": "user", "content": "do the thing"}
    assert "Notes you saved" not in str(messages[0]["content"])


def test_seed_session_folds_memory_into_the_system_message() -> None:
    """Saved notes ride inside messages[0], preserving the [system, task] shape."""
    store = Store()
    store.remember("the user prefers tabs")

    session = context.seed_session(store, "next task")

    messages = as_dicts(session.messages())
    assert len(messages) == 2  # compact() depends on messages[0:2]
    assert messages[1]["content"] == "next task"
    assert "the user prefers tabs" in str(messages[0]["content"])


def test_redirect_message_frames_the_new_instructions() -> None:
    """A redirect renders as a user message labelled as a new instruction."""
    message = as_dicts([context.redirect_message("do Y instead")])[0]

    assert message["role"] == "user"
    assert "do Y instead" in str(message["content"])
    assert "New instruction" in str(message["content"])


def test_unwrap_untrusted_recovers_the_payload() -> None:
    """Tool outputs that are guarded should be unwrapped for display in the UI."""
    wrapped = tools.wrap_untrusted("read_file", "hello world")

    assert tools.unwrap_untrusted(wrapped) == "hello world"


def test_unwrap_untrusted_passes_plain_text_through() -> None:
    """Unwrapped content, like write_file confirmations, is untouched."""
    assert tools.unwrap_untrusted("Wrote 3 lines.") == "Wrote 3 lines."
