import json
from typing import Any

from openai.types.chat import ChatCompletionMessage, ChatCompletionMessageParam

from baby_agent import config, context, llm, mcp, tools, tracing
from baby_agent.session import Session


class Run:
    """One invocation's mutable state over a session, driven by run_agent."""

    def __init__(self, session: Session) -> None:
        """Bind to the session with fresh counters; lifetime totals live on it."""
        self.session = session

        self.client = llm.make_client()
        # The model sees schemas for both builtin and MCP tools. This function map
        # covers builtins only; MCP calls are routed through mcp.active_registry.
        self.tool_schemas = tools.BUILTIN_TOOL_SCHEMAS + mcp.tool_schemas()
        self.tool_functions_by_name = tools.tool_functions_by_name(session.store)

        self.tokens_used = 0
        self.iterations = 0
        self.cost_usd = 0.0

        self.forcing_finish = False
        self._last_usage: Any = None

    @property
    def messages(self) -> list[ChatCompletionMessageParam]:
        """The context, built fresh from the session on each access."""
        return self.session.messages()

    def over_budget(self) -> bool:
        """True once this run has spent its token budget (each run gets its own)."""
        return self.tokens_used > config.TOKEN_BUDGET

    def advance(self) -> ChatCompletionMessage:
        """Make one model call, record cost, append the reply, and return it."""
        self.iterations += 1

        response = llm.create_completion(
            self.client,
            model=config.MODEL,
            messages=self.messages,
            tools=self.tool_schemas,
            tool_choice=config.FINISH_TOOL_CHOICE if self.forcing_finish else "auto",
        )
        self._last_usage = response.usage

        message = response.choices[0].message
        self._record(message, response.usage)

        return message

    def _record(self, message: ChatCompletionMessage, usage: Any) -> None:
        """Append the reply with its usage, and meter it against this run."""
        entry_usage = llm.model_usage_record(usage, config.MODEL)
        if entry_usage is not None:
            self.tokens_used += entry_usage["total_tokens"]
            self.cost_usd += entry_usage["cost_usd"]

        self.session.append_message(
            llm.response_message_to_param(message), model_usage=entry_usage
        )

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
        for call_id, result in tools.execute_tool_calls(
            others, self.tool_functions_by_name
        ):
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

            context.compact(self.session)

    def wrap_up(self, reason: str) -> str:
        """Force a tools-disabled final answer after hitting a run limit."""
        print(f"[stopping: {reason}]")

        self.session.append_message(
            {
                "role": "user",
                "content": f"Stop: {reason}. Summarize what you did and what remains.",
            }
        )

        response = llm.create_completion(
            self.client,
            model=config.MODEL,
            messages=self.messages,
            tools=self.tool_schemas,
            tool_choice="none",
        )

        # Persist the final answer like any other reply: the log stays complete
        # and the call's cost is counted in the session's stats.
        message = response.choices[0].message
        self._record(message, response.usage)

        return message.content or ""


def _trace_end(run: Run, outcome: str) -> None:
    """Emit the run_end event with this run's own spend and outcome."""
    tracing.emit(
        "run_end",
        outcome=outcome,
        iterations=run.iterations,
        tokens_used=run.tokens_used,
        cost_usd=round(run.cost_usd, 6),
    )


def run_agent(session: Session) -> str:
    """Drive the agent loop until finish, a plain answer, or a run limit."""
    run = Run(session)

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
