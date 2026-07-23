import argparse
import os
import sys
from dataclasses import dataclass
from datetime import datetime

from openai.types.chat import ChatCompletionMessageParam

from baby_agent import agent, config, context, store, tracing


@dataclass
class Args:
    task: str | None
    resume: str | None
    message: str | None


def parse_args(argv: list[str]) -> Args:
    parser = argparse.ArgumentParser(prog="baby_agent")

    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("task", nargs="?", help="task for a new session")
    mode.add_argument(
        "--resume", metavar="SESSION_ID", help="resume a saved session by id"
    )

    parser.add_argument(
        "-m", "--message", help="new instruction to inject when resuming"
    )

    ns = parser.parse_args(argv)
    if ns.message and not ns.resume:
        parser.error("--message only applies with --resume")

    return Args(task=ns.task, resume=ns.resume, message=ns.message)


def main() -> None:
    """Entry point: start a new session from a task, or resume a saved one."""
    args = parse_args(sys.argv[1:])
    active_store = store.get_store()

    messages: list[ChatCompletionMessageParam]
    if args.resume is not None:
        session_id = args.resume
        try:
            messages = active_store.load_run(session_id)
        except LookupError:
            sys.exit(f"No saved session {session_id!r}.")

        meta = active_store.load_meta(session_id)
        if args.message is not None:
            messages = context.redirect(messages, args.message)
    else:
        session_id = datetime.now().strftime("%Y%m%d-%H%M%S")
        memory = active_store.load_memory(config.PROJECT)
        messages = context.build_messages(args.task or "", memory)
        meta = store.SessionMeta()

    if not os.environ.get("OPENAI_API_KEY"):
        sys.exit("OPENAI_API_KEY is not set.")

    trace_path = config.SESSIONS_DIR / f"{session_id}.trace.jsonl"
    sinks: list[tracing.Sink] = [tracing.JsonlSink(trace_path)]
    if isinstance(active_store, store.SqliteStore):
        sinks.append(store.SqliteSink(active_store, session_id, config.PROJECT))
    tracing.recorder = tracing.Recorder(sinks)
    tracing.emit(
        "run_start",
        task=str(messages[1].get("content", ""))[:500],
        model=config.MODEL,
        resumed=args.resume is not None,
        redirect=args.message,
        # Record how the run was configured, so a trace explains its own behaviour
        # rather than leaving it to be inferred from which commands succeeded.
        sandbox=config.SANDBOX,
        store_backend=config.STORE_BACKEND,
    )

    shown = (
        trace_path.relative_to(config.WORKDIR)
        if trace_path.is_relative_to(config.WORKDIR)
        else trace_path
    )
    print(f"[session {session_id}]; trace: {shown}")

    try:
        print(f"\n{agent.run_agent(messages, session_id, meta, active_store)}")
    except KeyboardInterrupt:
        tracing.emit(
            "run_end",
            outcome="interrupted",
            cost_usd=tracing.session_cost(),
        )

        print(
            f'\n[interrupted; resume with: python -m baby_agent --resume {session_id} --message ["optional new instruction"]]'
        )
    except Exception as e:
        tracing.emit(
            "run_end",
            outcome="crashed",
            error=repr(e),
            cost_usd=tracing.session_cost(),
        )
        raise
    finally:
        print(f"[cost: ${tracing.recorder.cost.total_cost_usd:.4f}]")
