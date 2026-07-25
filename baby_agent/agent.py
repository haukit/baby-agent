import json
from typing import Any

from openai import OpenAI
from openai.types.chat import ChatCompletionMessage, ChatCompletionMessageParam

from baby_agent import config, context, llm, tools, tracing
from baby_agent.session import Session
from baby_agent.store import SessionMeta


class Run:
    """One invocation's mutable state over a session, driven by run_agent."""

    def __init__(
        self,
        session: Session,
        meta: SessionMeta | None = None,
    ) -> None:
        """Bind to the session, resuming counters from its earlier runs."""
        meta = meta or SessionMeta()

        self.session = session

        self.client = OpenAI(max_retries=0)

        self.tokens_used = meta.tokens_used
        self.iterations = meta.iterations
        self._tokens_at_start = meta.tokens_used
        if tracing.recorder is not None:
            tracing.recorder.cost.total_cost_usd = meta.cost_usd

        self.forcing_finish = False
        self._last_usage: Any = None

    @property
    def messages(self) -> list[ChatCompletionMessageParam]:
        """The context, built fresh from the session on each access."""
        return self.session.messages()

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
        self.session.append_message(
            llm.to_assistant_param(message),
            usage=llm.usage_of(resp.usage, config.MODEL),
        )

        return message

    def handle_free_text(self, message: ChatCompletionMessage) -> str | None:
        """After a prose reply, force one finish call; accept prose if already forced."""
        if self.forcing_finish:
            return message.content or ""

        self.forcing_finish = True

        tracing.emit("force_finish", reason="free_text_reply")

        self.session.append_message(
            {
                "role": "user",
                "content": "Call finish now with a short summary of the result.",
            }
        )

        return None

    def run_tools(self, message: ChatCompletionMessage) -> str | None:
        """Execute the turn's tool calls; return a summary iff the model finished."""
        calls = [tc for tc in message.tool_calls or [] if tc.type == "function"]
        finish_call = next((c for c in calls if c.function.name == "finish"), None)
        others = [c for c in calls if c.function.name != "finish"]

        # Answer non-finish calls first so the context stays protocol-valid even
        # when the model batched finish alongside other work.
        for call_id, result in tools.execute_tool_calls(others):
            self.session.append_message(
                {"role": "tool", "tool_call_id": call_id, "content": result}
            )

        if finish_call is not None:
            print(f"-> finish({finish_call.function.arguments[:200]})")

            self.session.append_message(
                {
                    "role": "tool",
                    "tool_call_id": finish_call.id,
                    "content": "Run finished.",
                }
            )

            try:
                return json.loads(finish_call.function.arguments).get("summary", "")
            except json.JSONDecodeError:
                return finish_call.function.arguments

        return None

    def maybe_compact(self) -> None:
        """Compact the context once the last prompt grows past the threshold."""
        usage = self._last_usage
        if usage and usage.prompt_tokens > config.COMPACT_AT_PROMPT_TOKENS:
            print(f"[compacting: context hit {usage.prompt_tokens} prompt tokens]")

            context.compact(self.client, self.session)

    def wrap_up(self, reason: str) -> str:
        """Force a tools-disabled final answer after hitting a run limit."""
        print(f"[stopping: {reason}]")

        self.session.append_message(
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

        # Persist the final answer like any other reply: the log stays complete
        # and the call's cost is counted in the session's stats.
        message = resp.choices[0].message
        self.session.append_message(
            llm.to_assistant_param(message),
            usage=llm.usage_of(resp.usage, config.MODEL),
        )

        return message.content or ""

    def save_meta(self) -> None:
        """Persist the session's lifetime counters (entries persist as they append)."""
        self.session.store.save_meta(
            self.session.id,
            SessionMeta(
                tokens_used=self.tokens_used,
                cost_usd=tracing.session_cost() or 0.0,
                iterations=self.iterations,
            ),
        )


def _trace_end(run: Run, outcome: str) -> None:
    """Persist final counters and emit the run_end event with them."""
    run.save_meta()
    tracing.emit(
        "run_end",
        outcome=outcome,
        iterations=run.iterations,
        tokens_used=run.tokens_used,
        cost_usd=tracing.session_cost(),
    )


def run_agent(
    session: Session,
    meta: SessionMeta | None = None,
) -> str:
    """Drive the agent loop until finish, a plain answer, or a run limit."""
    run = Run(session, meta)
    tools.use_store(session.store)  # bind remember to this session's store

    for _ in range(config.MAX_ITERATIONS):
        if run.over_budget():
            answer = run.wrap_up(f"token budget {config.TOKEN_BUDGET} exhausted")
            _trace_end(run, "token_budget")
            return answer

        message = run.advance()

        if not message.tool_calls:
            answer = run.handle_free_text(message)
            if answer is not None:
                _trace_end(run, "free_text")
                return answer
            continue

        summary = run.run_tools(message)
        if summary is not None:
            _trace_end(run, "finished")
            return summary

        run.maybe_compact()

    answer = run.wrap_up(f"iteration limit ({config.MAX_ITERATIONS}) reached")
    _trace_end(run, "iteration_limit")

    return answer
