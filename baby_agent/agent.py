import json
import os
import sys
from datetime import datetime
from typing import Any

from openai import OpenAI
from openai.types.chat import (
    ChatCompletionMessage,
    ChatCompletionMessageParam,
)

from baby_agent import config, context, llm, persistence, tools, tracing


class AgentSession:
    """Mutable state for one run, advanced a turn at a time by run_agent."""

    def __init__(self, messages: list[ChatCompletionMessageParam], run_id: str) -> None:
        """Start a session over a seeded transcript."""
        self.messages = messages
        self.run_id = run_id

        self.client = OpenAI(max_retries=0)

        self.tokens_used = 0
        self.forcing_finish = False
        self._last_usage: Any = None

    def over_budget(self) -> bool:
        """True once the run has spent its token budget."""
        return self.tokens_used > config.TOKEN_BUDGET

    def advance(self) -> ChatCompletionMessage:
        """Make one model call, record cost, append the reply, and return it."""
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
            persistence.save_run(self.run_id, self.messages)
            return message.content or ""

        self.forcing_finish = True

        tracing.trace("force_finish", reason="free_text_reply")

        self.messages.append(
            {
                "role": "user",
                "content": "Call finish now with a short summary of the result.",
            }
        )

        persistence.save_run(self.run_id, self.messages)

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

            persistence.save_run(self.run_id, self.messages)
            try:
                return json.loads(finish_call.function.arguments).get("summary", "")
            except json.JSONDecodeError:
                return finish_call.function.arguments

        persistence.save_run(self.run_id, self.messages)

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


def _trace_end(session: AgentSession, outcome: str, iterations: int) -> None:
    """Emit the run_end event with the session's final counters."""
    tracing.trace(
        "run_end",
        outcome=outcome,
        iterations=iterations,
        tokens_used=session.tokens_used,
        cost_usd=tracing.run_cost(),
    )


def run_agent(messages: list[ChatCompletionMessageParam], run_id: str) -> str:
    """Drive the agent loop until finish, a plain answer, or a run limit."""
    session = AgentSession(messages, run_id)

    for iteration in range(config.MAX_ITERATIONS):
        if session.over_budget():
            answer = session.wrap_up(f"token budget {config.TOKEN_BUDGET} exhausted")
            _trace_end(session, "token_budget", iteration)
            return answer

        message = session.advance()

        if not message.tool_calls:
            answer = session.handle_free_text(message)
            if answer is not None:
                _trace_end(session, "free_text", iteration + 1)
                return answer
            continue

        summary = session.run_tools(message)
        if summary is not None:
            _trace_end(session, "finished", iteration + 1)
            return summary

        session.maybe_compact()

    answer = session.wrap_up(f"iteration limit ({config.MAX_ITERATIONS}) reached")
    _trace_end(session, "iteration_limit", config.MAX_ITERATIONS)

    return answer


def main() -> None:
    """Entry point: start a new run from a task, or resume a saved one."""
    messages: list[ChatCompletionMessageParam]
    redirect_instruction: str | None = None

    if sys.argv[1:2] == ["--resume"] and len(sys.argv) in (3, 4):
        run_id = sys.argv[2]
        messages = persistence.load_run(run_id)
        if len(sys.argv) == 4:
            redirect_instruction = sys.argv[3]
            messages = context.redirect(messages, redirect_instruction)
    elif len(sys.argv) == 2 and not sys.argv[1].startswith("--"):
        run_id = datetime.now().strftime("%Y%m%d-%H%M%S")
        messages = context.build_messages(sys.argv[1])
    else:
        sys.exit(
            'usage: uv run agent.py "<task>" | uv run agent.py --resume <run_id> ["new instruction"]'
        )

    if not os.environ.get("OPENAI_API_KEY"):
        sys.exit("OPENAI_API_KEY is not set.")

    tracing.tracer = tracing.Tracer(run_id)
    tracing.trace(
        "run_start",
        task=str(messages[1].get("content", ""))[:500],
        model=config.MODEL,
        resumed=sys.argv[1] == "--resume",
        redirect=redirect_instruction,
    )

    print(f"[run {run_id}]; trace: {tracing.tracer.path.relative_to(config.WORKDIR)}")
    try:
        print(f"\n{run_agent(messages, run_id)}")
    except KeyboardInterrupt:
        tracing.trace(
            "run_end",
            outcome="interrupted",
            cost_usd=tracing.run_cost(),
        )
        print(
            f'\n[interrupted; resume with: uv run agent.py --resume {run_id} ["optional new instruction"]]'
        )
    except Exception as e:
        tracing.trace(
            "run_end",
            outcome="crashed",
            error=repr(e),
            cost_usd=tracing.run_cost(),
        )
        raise e
    finally:
        print(f"[cost: ${tracing.tracer.total_cost_usd:.4f}]")
