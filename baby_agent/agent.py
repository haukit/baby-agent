import json
import os
import sys
from datetime import datetime

from openai import OpenAI
from openai.types.chat import (
    ChatCompletionMessageParam,
)

from baby_agent import config, context, llm, persistence, tools, tracing


def wrap_up(
    client: OpenAI, messages: list[ChatCompletionMessageParam], reason: str
) -> str:
    """Force a final answer with tools disabled after hitting a run limit."""
    print(f"[stopping: {reason}]")
    messages.append(
        {
            "role": "user",
            "content": f"Stop: {reason}. Summarize what you did and what remains.",
        }
    )

    resp = llm.create_completion(
        client,
        model=config.MODEL,
        messages=messages,
        tools=tools.TOOLS,
        tool_choice="none",
    )
    return resp.choices[0].message.content or ""


def run_agent(messages: list[ChatCompletionMessageParam], run_id: str) -> str:
    """Drive the agent loop until finish, a plain answer, or a run limit."""
    client = OpenAI(max_retries=0)
    tokens_used = 0
    forcing_finish = False

    for iteration in range(config.MAX_ITERATIONS):
        if tokens_used > config.TOKEN_BUDGET:
            answer = wrap_up(
                client, messages, f"token budget {config.TOKEN_BUDGET} exhausted"
            )
            tracing.trace(
                "run_end",
                outcome="token_budget",
                iterations=iteration,
                tokens_used=tokens_used,
                cost_usd=tracing.run_cost(),
            )
            return answer

        resp = llm.create_completion(
            client,
            model=config.MODEL,
            messages=messages,
            tools=tools.TOOLS,
            tool_choice=config.FINISH_TOOL_CHOICE if forcing_finish else "auto",
        )

        if resp.usage:
            tokens_used += resp.usage.total_tokens

        message = resp.choices[0].message
        messages.append(llm.to_assistant_param(message))

        if not message.tool_calls:
            if forcing_finish:
                # We already forced finish but the model still returned prose; accept it
                persistence.save_run(run_id, messages)
                tracing.trace(
                    "run_end",
                    outcome="free_text",
                    iterations=iteration + 1,
                    tokens_used=tokens_used,
                    cost_usd=tracing.run_cost(),
                )
                return message.content or ""

            forcing_finish = True
            tracing.trace("force_finish", reason="free_text_reply")
            messages.append(
                {
                    "role": "user",
                    "content": "Call finish now with a short summary of the result.",
                }
            )
            persistence.save_run(run_id, messages)
            continue

        function_calls = [tc for tc in message.tool_calls if tc.type == "function"]
        finish_call = next(
            (c for c in function_calls if c.function.name == "finish"),
            None,
        )
        others = [c for c in function_calls if c.function.name != "finish"]

        # Answer any non-finish calls first (in parallel) so the transcript stays
        # protocol-valid even when the model batched finish alongside other work.
        for call_id, result in tools.execute_tool_calls(others):
            messages.append(
                {"role": "tool", "tool_call_id": call_id, "content": result}
            )

        if finish_call is not None:
            print(f"-> finish({finish_call.function.arguments[:200]})")
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": finish_call.id,
                    "content": "Run finished.",
                }
            )
            persistence.save_run(run_id, messages)
            try:
                summary = json.loads(finish_call.function.arguments).get("summary", "")
            except json.JSONDecodeError:
                summary = finish_call.function.arguments

            tracing.trace(
                "run_end",
                outcome="finished",
                iterations=iteration + 1,
                tokens_used=tokens_used,
                cost_usd=tracing.run_cost(),
            )

            return summary

        persistence.save_run(run_id, messages)

        if resp.usage and resp.usage.prompt_tokens > config.COMPACT_AT_PROMPT_TOKENS:
            print(
                f"[compacting: transcript hit {resp.usage.prompt_tokens} prompt tokens]"
            )
            messages = context.compact(client, messages)

    answer = wrap_up(
        client, messages, f"iteration limit ({config.MAX_ITERATIONS}) reached"
    )
    tracing.trace(
        "run_end",
        outcome="iteration_limit",
        iterations=config.MAX_ITERATIONS,
        tokens_used=tokens_used,
        cost_usd=tracing.run_cost(),
    )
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
