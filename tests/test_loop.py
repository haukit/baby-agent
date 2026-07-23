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

from baby_agent import agent, config, session, store, tracing

START: list[ChatCompletionMessageParam] = [
    {"role": "system", "content": "sys"},
    {"role": "user", "content": "task"},
]


def seed(session_id: str) -> session.Session:
    """A fresh [system, task] session for one test run over the file store."""
    return session.Session.begin(session_id, store.FileStore(), list(START))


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

    reloaded = session.Session.load("run-protocol", store.FileStore())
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

    saved = session.Session.load("run-once", store.FileStore()).messages()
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


def test_a_resumed_session_seeds_its_lifetime_counters(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Resuming a session continues its cost, tokens, and iterations rather than resetting."""
    monkeypatch.setattr(agent, "OpenAI", lambda **_kwargs: object())
    recorder = tracing.Recorder([])
    monkeypatch.setattr(tracing, "recorder", recorder)

    loop = agent.AgentLoop(
        seed("run-seed"),
        store.SessionMeta(tokens_used=200, cost_usd=0.01, iterations=4),
    )

    assert loop.tokens_used == 200
    assert loop.iterations == 4
    assert recorder.cost.total_cost_usd == 0.01


def test_a_resumed_run_gets_a_fresh_token_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The budget guards each invocation, so seeded lifetime tokens do not exhaust it."""
    monkeypatch.setattr(agent, "OpenAI", lambda **_kwargs: object())
    monkeypatch.setattr(config, "TOKEN_BUDGET", 50)

    loop = agent.AgentLoop(seed("run-fresh"), store.SessionMeta(tokens_used=10_000))

    assert not loop.over_budget()  # prior spend does not count against this leg

    loop.tokens_used += 60  # spend past the budget within this invocation
    assert loop.over_budget()


def test_finished_run_persists_its_lifetime_counters(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A completed run leaves behind the token and iteration totals it accrued."""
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

    meta = store.FileStore().load_meta("run-counters")
    assert meta.iterations == 2  # one advance per model call
    assert meta.tokens_used == 60  # two calls at 30 total tokens each


def test_resuming_accumulates_onto_the_earlier_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A second leg builds its counters on top of the first, not from zero."""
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

    prior = store.SessionMeta(tokens_used=60, iterations=2)
    agent.run_agent(seed("run-resumed"), prior)

    meta = store.FileStore().load_meta("run-resumed")
    assert meta.iterations == 3  # 2 prior + 1 this leg
    assert meta.tokens_used == 90  # 60 prior + 30 this leg


class RecordingStore:
    """A store that records the append_entry calls the loop makes through it."""

    def __init__(self) -> None:
        """Start with no recorded entries."""
        self.appends: list[tuple[str, Any]] = []
        self._entries: list[dict[str, Any]] = []

    def append_entry(
        self, session_id: str, project: str, entry: dict[str, Any]
    ) -> None:
        """Record the run id and project this entry was tagged with."""
        self.appends.append((session_id, project))
        self._entries.append(entry)

    def load_entries(self, session_id: str) -> list[dict[str, Any]]:
        """Replay what was appended so far."""
        return list(self._entries)

    def save_meta(self, session_id: str, meta: store.SessionMeta) -> None:
        """Ignore meta; this test only inspects append_entry.."""

    def load_meta(self, session_id: str) -> store.SessionMeta:
        """A fresh run starts from zero counters."""
        return store.SessionMeta()

    def load_memory(self, project: str) -> str:
        """No memory in this test."""
        return ""

    def remember(self, note: str, project: str, session_id: str) -> str:
        """Unused by this test."""
        return ""


def test_run_agent_persists_through_the_injected_store_tagged_by_project(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The loop appends via the store it is handed, tagging entries with the project."""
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

    agent.run_agent(session.Session.begin("run-store", recording, list(START)))

    assert recording.appends  # the run was persisted through the injected store
    assert all(project == config.PROJECT for _session_id, project in recording.appends)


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

        def handle(self, record: dict[str, object]) -> None:
            """Remember one event."""
            seen.append(record)

    monkeypatch.setattr(tracing, "recorder", tracing.Recorder([Capture()]))

    agent.run_agent(seed("run-stable"))

    calls = [e for e in seen if e["event"] == "llm_call"]
    assert len(calls) == 4  # the property is only meaningful across several calls

    previous: list[str] = []
    for index, call in enumerate(calls, start=1):
        shas = cast(list[str], call["prefix_shas"])
        assert shas[: len(previous)] == previous, (
            f"call {index} changed the transcript prefix, which would void prompt caching"
        )
        assert len(shas) > len(previous)  # and the transcript only ever grew
        previous = shas
