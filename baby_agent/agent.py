import json
from typing import Any

from openai import OpenAI
from openai.types.chat import (
    ChatCompletionMessage,
    ChatCompletionMessageParam,
)

from baby_agent import config, context, llm, tools, tracing
from baby_agent.store import SessionMeta, Store, get_store


class AgentSession:
    """Mutable state for one run, advanced a turn at a time by run_agent."""

    def __init__(
        self,
        messages: list[ChatCompletionMessageParam],
        session_id: str,
        meta: SessionMeta | None = None,
        store: Store | None = None,
    ) -> None:
        """Start over a seeded transcript, resuming the session's earlier counters."""
        meta = meta or SessionMeta()

        self.messages = messages
        self.session_id = session_id
        self.store = store or get_store()

        self.client = OpenAI(max_retries=0)

        self.tokens_used = meta.tokens_used
        self.iterations = meta.iterations
        self._tokens_at_start = meta.tokens_used
        if tracing.recorder is not None:
            tracing.recorder.cost.total_cost_usd = meta.cost_usd

        self.forcing_finish = False
        self._last_usage: Any = None

    def over_budget(self) -> bool:
        """True once the invocation has spent its total budget (fresh on each resume)."""
        return self.tokens_used - self._tokens_at_start > config.TOKEN_BUDGET

    def advance(self) -> ChatCompletionMessage:
        """Make one model call, record cost, append the reply, and return it."""
        self.iterations += 1

        resp = llm.create_completion(
            self.client,
            model=config.MODEL,
            messages=self.messages,
            tools=tools.TOOLS,
            tool_choice=config.FINISH_TOOL_CHOICE if self.forcing_finish else "auto",
        )
        self._last_usage = resp.usage

        if resp.usage:
            self.tokens_used += resp.usage.total_tokens

        message = resp.choices[0].message
        self.messages.append(llm.to_assistant_param(message))

        return message

    def handle_free_text(self, message: ChatCompletionMessage) -> str | None:
        """After a prose reply, force one finish call; accept prose if already forced."""
        if self.forcing_finish:
            self.store.save_run(self.session_id, config.PROJECT, self.messages)
            return message.content or ""

        self.forcing_finish = True

        tracing.emit("force_finish", reason="free_text_reply")

        self.messages.append(
            {
                "role": "user",
                "content": "Call finish now with a short summary of the result.",
            }
        )

        self.store.save_run(self.session_id, config.PROJECT, self.messages)

        return None

    def run_tools(self, message: ChatCompletionMessage) -> str | None:
        """Execute the turn's tool calls; return a summary iff the model finished."""
        calls = [tc for tc in message.tool_calls or [] if tc.type == "function"]
        finish_call = next((c for c in calls if c.function.name == "finish"), None)
        others = [c for c in calls if c.function.name != "finish"]

        # Answer non-finish calls first so the transcript stays protocol-valid even
        # when the model batched finish alongside other work.
        for call_id, result in tools.execute_tool_calls(others):
            self.messages.append(
                {"role": "tool", "tool_call_id": call_id, "content": result}
            )

        if finish_call is not None:
            print(f"-> finish({finish_call.function.arguments[:200]})")

            self.messages.append(
                {
                    "role": "tool",
                    "tool_call_id": finish_call.id,
                    "content": "Run finished.",
                }
            )

            self.store.save_run(self.session_id, config.PROJECT, self.messages)
            try:
                return json.loads(finish_call.function.arguments).get("summary", "")
            except json.JSONDecodeError:
                return finish_call.function.arguments

        self.store.save_run(self.session_id, config.PROJECT, self.messages)

        return None

    def maybe_compact(self) -> None:
        """Compact the transcript once the last prompt grows past the threshold."""
        usage = self._last_usage
        if usage and usage.prompt_tokens > config.COMPACT_AT_PROMPT_TOKENS:
            print(f"[compacting: transcript hit {usage.prompt_tokens} prompt tokens]")

            self.messages = context.compact(self.client, self.messages)

    def wrap_up(self, reason: str) -> str:
        """Force a tools-disabled final answer after hitting a run limit."""
        print(f"[stopping: {reason}]")

        self.messages.append(
            {
                "role": "user",
                "content": f"Stop: {reason}. Summarize what you did and what remains.",
            }
        )

        resp = llm.create_completion(
            self.client,
            model=config.MODEL,
            messages=self.messages,
            tools=tools.TOOLS,
            tool_choice="none",
        )

        return resp.choices[0].message.content or ""

    def _meta(self) -> SessionMeta:
        """Snapshot the session's lifetime counters for persistence."""
        return SessionMeta(
            tokens_used=self.tokens_used,
            cost_usd=tracing.session_cost() or 0.0,
            iterations=self.iterations,
        )

    def save(self, *, transcript: bool = True) -> None:
        """Persist the session's counters, and by default its transcript, together."""
        if transcript:
            self.store.save_run(self.session_id, config.PROJECT, self.messages)

        self.store.save_meta(self.session_id, self._meta())


def _trace_end(session: AgentSession, outcome: str) -> None:
    """Persist final counters and emit the run_end event with them."""
    session.save(transcript=False)
    tracing.emit(
        "run_end",
        outcome=outcome,
        iterations=session.iterations,
        tokens_used=session.tokens_used,
        cost_usd=tracing.session_cost(),
    )


def run_agent(
    messages: list[ChatCompletionMessageParam],
    session_id: str,
    meta: SessionMeta | None = None,
    store: Store | None = None,
) -> str:
    """Drive the agent loop until finish, a plain answer, or a run limit."""
    session = AgentSession(messages, session_id, meta, store)
    tools.use_store(session.store, session.session_id)  # bind remember to this run

    for _ in range(config.MAX_ITERATIONS):
        if session.over_budget():
            answer = session.wrap_up(f"token budget {config.TOKEN_BUDGET} exhausted")
            _trace_end(session, "token_budget")
            return answer

        message = session.advance()

        if not message.tool_calls:
            answer = session.handle_free_text(message)
            if answer is not None:
                _trace_end(session, "free_text")
                return answer
            continue

        summary = session.run_tools(message)
        if summary is not None:
            _trace_end(session, "finished")
            return summary

        session.maybe_compact()

    answer = session.wrap_up(f"iteration limit ({config.MAX_ITERATIONS}) reached")
    _trace_end(session, "iteration_limit")

    return answer
