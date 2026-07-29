"""The agent loop: every way a run can terminate, and the session it leaves."""

from typing import Any, cast

import pytest
from helpers import (
    ScriptedClient,
    assert_protocol_valid,
    make_message,
    make_tool_call,
    make_usage,
)
from openai.types.chat import ChatCompletionMessageParam

from baby_agent import agent, config, llm, session, store, tracing

START: list[ChatCompletionMessageParam] = [
    {"role": "system", "content": "sys"},
    {"role": "user", "content": "task"},
]


def seed(session_id: str) -> session.Session:
    """A fresh [system, task] session for one test run over the file store."""
    return session.Session.create(session_id, store.Store(), list(START))


def install(monkeypatch: pytest.MonkeyPatch, client: ScriptedClient) -> ScriptedClient:
    """Make run_agent construct the given scripted client instead of OpenAI."""
    monkeypatch.setattr(llm, "make_client", lambda: client)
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

    assert agent.run_agent(seed("run-finish")) == "did it"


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

    assert agent.run_agent(seed("run-broken-finish")) == "{broken"


def test_saved_transcript_answers_every_tool_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The persisted session builds a protocol-valid context, so it can be resumed."""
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

    agent.run_agent(seed("run-protocol"))

    reloaded = session.Session.load("run-protocol", store.Store())
    assert_protocol_valid(reloaded.messages())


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

    assert agent.run_agent(seed("run-force")) == "properly done"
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

    assert agent.run_agent(seed("run-valve")) == "still prose"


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

    assert agent.run_agent(seed("run-once")) == "forced"

    saved = session.Session.load("run-once", store.Store()).messages()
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

    assert agent.run_agent(seed("run-limit")) == "partial progress"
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

    assert agent.run_agent(seed("run-budget")) == "ran out of budget"
    assert client.calls[-1]["tool_choice"] == "none"


def test_every_run_starts_with_fresh_counters_and_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A Run meters only itself; lifetime totals live on the session."""
    monkeypatch.setattr(llm, "make_client", lambda: object())
    monkeypatch.setattr(config, "TOKEN_BUDGET", 50)

    run = agent.Run(seed("run-fresh"))

    assert run.tokens_used == 0 and run.iterations == 0 and run.cost_usd == 0.0
    assert not run.over_budget()

    run.tokens_used += 60  # spend past the budget within this run
    assert run.over_budget()


def test_a_finished_run_shows_up_in_session_stats(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A completed run's spend is readable back from the session's entries."""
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
            ],
            usage=make_usage(prompt=10, completion=5, total=30),
        ),
    )

    agent.run_agent(seed("run-counters"))

    stats = session.Session.load("run-counters", store.Store()).stats()
    assert stats.iterations == 2  # one advance per model call
    assert stats.tokens_used == 60  # two calls at 30 total tokens each


def test_resuming_accumulates_onto_the_earlier_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A second run's spend lands on the same session, so totals accumulate."""
    install(
        monkeypatch,
        ScriptedClient(
            [
                make_message(
                    tool_calls=[make_tool_call("c9", "finish", '{"summary": "!"}')]
                )
            ],
            usage=make_usage(total=30),
        ),
    )

    agent.run_agent(seed("run-resumed"))

    resumed = session.Session.load("run-resumed", store.Store())
    resumed.append_message({"role": "user", "content": "carry on"})
    install(
        monkeypatch,
        ScriptedClient(
            [
                make_message(
                    tool_calls=[make_tool_call("c10", "finish", '{"summary": "!"}')]
                )
            ],
            usage=make_usage(total=30),
        ),
    )
    agent.run_agent(resumed)

    stats = session.Session.load("run-resumed", store.Store()).stats()
    assert stats.iterations == 2  # one reply per run
    assert stats.tokens_used == 60  # 30 from each run


class RecordingStore(store.Store):
    """A store that records persistence operations routed through it."""

    def __init__(self) -> None:
        """Start with no recorded entries or memory notes."""
        self.appends: list[str] = []
        self.notes: list[str] = []

    def append_entry_record(self, session_id: str, record: dict[str, Any]) -> None:
        """Record the session id, then persist normally."""
        self.appends.append(session_id)
        super().append_entry_record(session_id, record)

    def remember(self, note: str) -> str:
        """Record a memory note without writing it to the filesystem."""
        self.notes.append(note)
        return f"Saved to memory: {note}"


def test_run_agent_persists_through_the_injected_store(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The loop appends every entry via the store it is handed."""
    install(
        monkeypatch,
        ScriptedClient(
            [
                make_message(
                    tool_calls=[make_tool_call("c1", "finish", '{"summary": "ok"}')]
                )
            ]
        ),
    )
    recording = RecordingStore()

    agent.run_agent(session.Session.create("run-store", recording, list(START)))

    assert recording.appends  # the run was persisted through the injected store
    assert set(recording.appends) == {"run-store"}


def test_remember_uses_the_run_session_store(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The remember tool persists through the Store attached to this run's Session."""
    install(
        monkeypatch,
        ScriptedClient(
            [
                make_message(
                    tool_calls=[
                        make_tool_call(
                            "c1",
                            "remember",
                            '{"note": "the project targets Python 3.13"}',
                        )
                    ]
                ),
                make_message(
                    tool_calls=[make_tool_call("c2", "finish", '{"summary": "ok"}')]
                ),
            ]
        ),
    )
    recording = RecordingStore()
    run_session = session.Session.create("run-memory", recording, list(START))

    agent.run_agent(run_session)

    assert recording.notes == ["the project targets Python 3.13"]


def test_the_transcript_prefix_stays_byte_stable_across_calls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each call re-sends the previous transcript unchanged, so caching can pay out."""
    install(
        monkeypatch,
        ScriptedClient(
            [
                make_message(
                    tool_calls=[make_tool_call("c1", "run_shell", '{"command": "ls"}')]
                ),
                make_message(
                    tool_calls=[
                        make_tool_call(
                            "c2", "write_file", '{"path": "a", "content": "x"}'
                        )
                    ]
                ),
                make_message(
                    tool_calls=[make_tool_call("c3", "run_shell", '{"command": "ls"}')]
                ),
                make_message(
                    tool_calls=[make_tool_call("c4", "finish", '{"summary": "done"}')]
                ),
            ]
        ),
    )
    seen: list[dict[str, object]] = []

    class Capture:
        """Collect every emitted event for inspection."""

        def write(self, record: dict[str, object]) -> None:
            """Remember one event."""
            seen.append(record)

    monkeypatch.setattr(tracing, "active_recorder", tracing.Recorder([Capture()]))

    agent.run_agent(seed("run-stable"))

    calls = [e for e in seen if e["event"] == "llm_call"]
    assert len(calls) == 4  # the property is only meaningful across several calls

    previous: list[str] = []
    for index, call in enumerate(calls, start=1):
        prefix_digests = cast(list[str], call["message_prefix_digests"])
        assert prefix_digests[: len(previous)] == previous, (
            f"call {index} changed the transcript prefix, which would void prompt caching"
        )
        assert len(prefix_digests) > len(previous)
        previous = prefix_digests


def test_a_run_records_usage_on_its_replies(monkeypatch: pytest.MonkeyPatch) -> None:
    """Replies land with usage attached, so lifetime stats can be derived from the log."""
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
            ],
            usage=make_usage(prompt=25, completion=5, total=30),
        ),
    )

    agent.run_agent(seed("run-usage"))

    stats = session.Session.load("run-usage", store.Store()).stats()
    assert stats.iterations == 2
    assert stats.tokens_used == 60
    assert stats.cost_usd > 0


def test_wrap_up_persists_its_final_answer(monkeypatch: pytest.MonkeyPatch) -> None:
    """The wrap-up reply lands in the log like any other entry, cost included."""
    monkeypatch.setattr(config, "MAX_ITERATIONS", 1)
    install(
        monkeypatch,
        ScriptedClient(
            [
                make_message(
                    tool_calls=[
                        make_tool_call("c1", "run_shell", '{"command": "echo a"}')
                    ]
                ),
                make_message(content="partial progress"),
            ],
            usage=make_usage(prompt=25, completion=5, total=30),
        ),
    )

    assert agent.run_agent(seed("run-wrap")) == "partial progress"

    loaded = session.Session.load("run-wrap", store.Store())
    assert loaded.messages()[-1] == {"role": "assistant", "content": "partial progress"}
    assert loaded.entry_log[-1].model_usage is not None  # wrap-up call is costed
