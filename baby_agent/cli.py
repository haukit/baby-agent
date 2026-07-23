import argparse
import os
import sys
from dataclasses import dataclass
from datetime import datetime

from baby_agent import agent, config, context, session, store, tracing


@dataclass
class Args:
    task: str | None
    resume: str | None
    message: str | None
    at: str | None
    log: str | None


def parse_args(argv: list[str]) -> Args:
    parser = argparse.ArgumentParser(prog="baby_agent")

    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("task", nargs="?", help="task for a new session")
    mode.add_argument(
        "--resume", metavar="SESSION_ID", help="resume a saved session by id"
    )
    mode.add_argument("--log", metavar="SESSION_ID", help="print a session's tree")

    parser.add_argument(
        "-m", "--message", help="new instruction to inject when resuming"
    )
    parser.add_argument(
        "--at",
        metavar="ENTRY_ID",
        help="fork: move the leaf to this entry before resuming",
    )

    ns = parser.parse_args(argv)
    if ns.message and not ns.resume:
        parser.error("--message only applies with --resume")
    if ns.at and not ns.resume:
        parser.error("--at only applies with --resume")

    return Args(
        task=ns.task, resume=ns.resume, message=ns.message, at=ns.at, log=ns.log
    )


def _preview(entry: session.Entry) -> str:
    """One line describing an entry for the --log listing."""
    if entry.type == session.COMPACTION:
        return f"compaction: {entry.data.get('summary', '')[:60]}"

    message = entry.data
    role = str(message.get("role", "?"))
    calls = message.get("tool_calls", [])
    if calls:
        names = ", ".join(tc["function"]["name"] for tc in calls)
        return f"assistant -> {names}"

    return f"{role}: {str(message.get('content', ''))[:60]}"


def print_log(active_store: store.Store, session_id: str) -> None:
    """Print a session's tree with entry ids, so --at targets can be chosen."""
    entries = [
        session.Entry.from_dict(d) for d in active_store.load_entries(session_id)
    ]
    leaf_id = session.leaf_of(entries)

    children: dict[str | None, list[session.Entry]] = {}
    for entry in entries:
        if entry.type == session.LEAF:
            continue  # pointer moves are bookkeeping, not positions
        children.setdefault(entry.parent_id, []).append(entry)

    def walk(parent_id: str | None, depth: int) -> None:
        """Print a node's children depth-first, indenting each branch level."""
        for entry in children.get(parent_id, []):
            marker = "  <- leaf" if entry.id == leaf_id else ""
            print(f"{'  ' * depth}{entry.id}  {_preview(entry)}{marker}")
            walk(entry.id, depth + 1)

    walk(None, 0)


def main() -> None:
    """Entry point: start a new session, resume or fork a saved one, or print a log."""
    args = parse_args(sys.argv[1:])
    active_store = store.get_store()

    if args.log is not None:
        try:
            print_log(active_store, args.log)
        except LookupError:
            sys.exit(f"No saved session {args.log!r}.")
        return

    # Check credentials before touching any session: a resume with --at or -m
    # appends persistent entries, which must not happen on a run that cannot start.
    if not os.environ.get("OPENAI_API_KEY"):
        sys.exit("OPENAI_API_KEY is not set.")

    if args.resume is not None:
        session_id = args.resume
        try:
            run_session = session.Session.load(session_id, active_store)
        except LookupError:
            sys.exit(f"No saved session {session_id!r}.")

        meta = active_store.load_meta(session_id)
        if args.at is not None:
            try:
                landed = run_session.move_to(args.at)
            except (LookupError, ValueError) as e:
                sys.exit(f"Cannot fork at {args.at!r}: {e}")
            if landed != args.at:
                print(
                    f"[leaf snapped from {args.at} to {landed} to keep the context valid]"
                )

        if args.message is not None:
            run_session.append_message(context.redirect_message(args.message))
    else:
        session_id = datetime.now().strftime("%Y%m%d-%H%M%S")
        memory = active_store.load_memory(config.PROJECT)
        run_session = session.Session.begin(
            session_id, active_store, context.build_messages(args.task or "", memory)
        )
        meta = store.SessionMeta()

    trace_path = config.SESSIONS_DIR / f"{session_id}.trace.jsonl"
    sinks: list[tracing.Sink] = [tracing.JsonlSink(trace_path)]
    if isinstance(active_store, store.SqliteStore):
        sinks.append(store.SqliteSink(active_store, session_id, config.PROJECT))
    tracing.recorder = tracing.Recorder(sinks)
    tracing.emit(
        "run_start",
        task=str(run_session.messages()[1].get("content", ""))[:500],
        model=config.MODEL,
        resumed=args.resume is not None,
        redirect=args.message,
        forked_at=args.at,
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
        print(f"\n{agent.run_agent(run_session, meta)}")
    except KeyboardInterrupt:
        tracing.emit(
            "run_end",
            outcome="interrupted",
            cost_usd=tracing.session_cost(),
        )

        print(
            f"\n[interrupted; resume with: python -m baby_agent --resume {session_id} "
            f'--message ["optional new instruction"], or fork an earlier point with '
            f"--at ENTRY_ID (ids: --log {session_id})]"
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
