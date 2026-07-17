"""The agent loop: every way a run can terminate, and the transcript it leaves."""

import pytest
from helpers import (
    ScriptedClient,
    assert_protocol_valid,
    make_message,
    make_tool_call,
    make_usage,
)
from openai.types.chat import ChatCompletionMessageParam

from baby_agent import agent, config, persistence

START: list[ChatCompletionMessageParam] = [
    {"role": "system", "content": "sys"},
    {"role": "user", "content": "task"},
]


def install(monkeypatch: pytest.MonkeyPatch, client: ScriptedClient) -> ScriptedClient:
    """Make run_agent construct the given scripted client instead of OpenAI."""
    monkeypatch.setattr(agent, "OpenAI", lambda **kwargs: client)
    return client


def test_finish_tool_ends_the_run_with_its_summary(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A finish call terminates the loop and returns its summary argument."""
    install(
        monkeypatch,
        ScriptedClient(
            [
                make_message(
                    tool_calls=[
                        make_tool_call("c1", "run_shell", '{"command": "echo hi"}')
                    ]
                ),
                make_message(
                    tool_calls=[make_tool_call("c2", "finish", '{"summary": "did it"}')]
                ),
            ]
        ),
    )

    assert agent.run_agent(list(START), "run-finish") == "did it"


def test_finish_with_malformed_arguments_falls_back_to_raw_arguments(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unparseable finish arguments still end the run rather than crashing it."""
    install(
        monkeypatch,
        ScriptedClient(
            [make_message(tool_calls=[make_tool_call("c1", "finish", "{broken")])]
        ),
    )

    assert agent.run_agent(list(START), "run-broken-finish") == "{broken"


def test_saved_transcript_answers_every_tool_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The persisted transcript is protocol-valid, so it can be resumed."""
    install(
        monkeypatch,
        ScriptedClient(
            [
                make_message(
                    tool_calls=[
                        make_tool_call("c1", "run_shell", '{"command": "echo hi"}')
                    ]
                ),
                make_message(
                    tool_calls=[make_tool_call("c2", "finish", '{"summary": "done"}')]
                ),
            ]
        ),
    )

    agent.run_agent(list(START), "run-protocol")

    assert_protocol_valid(persistence.load_run("run-protocol"))


def test_free_text_reply_forces_a_finish_call(monkeypatch: pytest.MonkeyPatch) -> None:
    """Prose instead of a tool call is answered by forcing finish specifically."""
    client = install(
        monkeypatch,
        ScriptedClient(
            [
                make_message(content="i think i am done"),
                make_message(
                    tool_calls=[
                        make_tool_call("c1", "finish", '{"summary": "properly done"}')
                    ]
                ),
            ]
        ),
    )

    assert agent.run_agent(list(START), "run-force") == "properly done"
    assert client.calls[0]["tool_choice"] == "auto"
    assert client.calls[1]["tool_choice"] == config.FINISH_TOOL_CHOICE


def test_forced_finish_that_still_returns_prose_is_accepted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The safety valve: never loop when the model ignores the forced finish."""
    install(
        monkeypatch,
        ScriptedClient(
            [make_message(content="first answer"), make_message(content="still prose")]
        ),
    )

    assert agent.run_agent(list(START), "run-valve") == "still prose"


def test_mid_task_prose_forces_finish_only_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Forcing finish happens once per free-text reply, never oscillating."""
    install(
        monkeypatch,
        ScriptedClient(
            [
                make_message(
                    tool_calls=[
                        make_tool_call("c0", "run_shell", '{"command": "echo hi"}')
                    ]
                ),
                make_message(content="thinking out loud"),
                make_message(
                    tool_calls=[make_tool_call("c1", "finish", '{"summary": "forced"}')]
                ),
            ]
        ),
    )

    assert agent.run_agent(list(START), "run-once") == "forced"

    saved = persistence.load_run("run-once")
    forces = [
        message
        for message in saved
        if message["role"] == "user"
        and "Call finish" in str(message.get("content", ""))
    ]
    assert len(forces) == 1


def test_iteration_limit_wraps_up_with_tools_disabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Hitting the cap forces a final text answer instead of stopping silently."""
    monkeypatch.setattr(config, "MAX_ITERATIONS", 2)
    client = install(
        monkeypatch,
        ScriptedClient(
            [
                make_message(
                    tool_calls=[
                        make_tool_call("cX", "run_shell", '{"command": "echo a"}')
                    ]
                ),
                make_message(
                    tool_calls=[
                        make_tool_call("cY", "run_shell", '{"command": "echo b"}')
                    ]
                ),
                make_message(content="partial progress"),
            ]
        ),
    )

    assert agent.run_agent(list(START), "run-limit") == "partial progress"
    assert client.calls[-1]["tool_choice"] == "none"


def test_token_budget_exhausted_wraps_up(monkeypatch: pytest.MonkeyPatch) -> None:
    """Blowing the token budget ends the run through the same wrap-up path."""
    monkeypatch.setattr(config, "TOKEN_BUDGET", 50)
    client = install(
        monkeypatch,
        ScriptedClient(
            [
                make_message(
                    tool_calls=[
                        make_tool_call("cX", "run_shell", '{"command": "echo a"}')
                    ]
                ),
                make_message(content="ran out of budget"),
            ],
            usage=make_usage(prompt=100, completion=10, total=110),
        ),
    )

    assert agent.run_agent(list(START), "run-budget") == "ran out of budget"
    assert client.calls[-1]["tool_choice"] == "none"
