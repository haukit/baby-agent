import argparse
import os
import sys
from dataclasses import dataclass
from datetime import datetime

from baby_agent import agent, config, context, llm, mcp, repl, session, store, tracing


@dataclass
class Args:
    task: str | None
    resume: str | None
    message: str | None
    at: str | None
    tangent: str | None
    log: str | None
    tangents: str | None
    full: bool
    memory: bool


def parse_args(argv: list[str]) -> Args:
    parser = argparse.ArgumentParser(prog="baby_agent")

    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "task", nargs="?", help="task for a one-shot session (omit for the REPL)"
    )
    mode.add_argument(
        "--resume", metavar="SESSION_ID", help="resume a saved session by id"
    )
    mode.add_argument("--log", metavar="SESSION_ID", help="print a session's tree")
    mode.add_argument(
        "--tangents", metavar="SESSION_ID", help="print a session's tangent Q&As"
    )
    mode.add_argument(
        "--memory", action="store_true", help="print the project's memory file"
    )

    parser.add_argument(
        "-m", "--message", help="new instruction to inject when resuming"
    )
    parser.add_argument(
        "--at",
        metavar="ENTRY_ID",
        help="fork: move the leaf to this entry before resuming",
    )
    parser.add_argument(
        "--tangent",
        metavar="QUESTION",
        help="with --resume: answer a side question without extending the task",
    )
    parser.add_argument(
        "--full", action="store_true", help="with --log, print every entry"
    )

    ns = parser.parse_args(argv)
    if ns.message and not ns.resume:
        parser.error("--message only applies with --resume")
    if ns.at and not ns.resume:
        parser.error("--at only applies with --resume")
    if ns.tangent is not None and not ns.resume:
        parser.error("--tangent only applies with --resume")
    if ns.tangent is not None and ns.message:
        parser.error("--tangent cannot be combined with --message")
    if ns.tangent is not None and not ns.tangent.strip():
        parser.error("--tangent needs a question")
    if ns.full and ns.log is None:
        parser.error("--full only applies with --log")

    return Args(
        task=ns.task,
        resume=ns.resume,
        message=ns.message,
        at=ns.at,
        tangent=ns.tangent,
        log=ns.log,
        tangents=ns.tangents,
        full=ns.full,
        memory=ns.memory,
    )


def main() -> None:
    """Entry point: one-shot on a task or resume, the REPL otherwise."""
    args = parse_args(sys.argv[1:])
    active_store = store.Store()

    if args.memory:
        repl.print_memory(active_store)
        return

    if args.log is not None:
        try:
            repl.print_log(active_store, args.log, full=args.full)
        except LookupError:
            sys.exit(f"No saved session {args.log!r}.")
        return

    if args.tangents is not None:
        try:
            repl.print_tangents(active_store, args.tangents)
        except LookupError:
            sys.exit(f"No saved session {args.tangents!r}.")
        return

    # Check credentials before touching any session: a resume with --at or -m
    # appends persistent entries, which must not happen on a run that cannot start.
    if not os.environ.get("OPENAI_API_KEY"):
        sys.exit("OPENAI_API_KEY is not set.")

    if args.resume is not None:
        session_id = args.resume
        try:
            sess = session.Session.load(session_id, active_store)
        except LookupError:
            sys.exit(f"No saved session {session_id!r}.")

        if args.at is not None:
            try:
                landed = sess.move_to(args.at)
            except (LookupError, ValueError) as e:
                sys.exit(f"Cannot fork at {args.at!r}: {e}")
            if landed != args.at:
                print(
                    f"[leaf placed at {landed}, the nearest valid position before {args.at}"
                )

        if args.tangent is not None:
            repl.install_recorder(active_store, session_id)
            answer = context.tangent(llm.make_client(), sess, args.tangent.strip())
            print(f"\n{answer}")
            print(f"[session cost: ${sess.stats().cost_usd:.4f}]")
            return

        if args.message is None:
            repl.repl(active_store, sess)  # resume interactively
            return

        sess.append_message(context.redirect_message(args.message))

    elif args.task is not None:
        session_id = datetime.now().strftime("%Y%m%d-%H%M%S")
        memory = active_store.load_memory()
        sess = session.Session.begin(
            session_id, active_store, context.build_messages(args.task, memory)
        )

    else:
        repl.repl(active_store, None)  # no task, no resume: interactive from scratch
        return

    repl.install_recorder(active_store, session_id)

    # Servers connect after the recorder so their connect events are traced,
    # and before run_start so the emit can record which ones came up.
    with mcp.connected():
        tracing.emit(
            "run_start",
            task=str(sess.messages()[1].get("content", ""))[:500],
            model=config.MODEL,
            resumed=args.resume is not None,
            redirect=args.message,
            forked_at=args.at,
            # Record how the run was configured, so a trace explains its own behaviour
            # rather than leaving it to be inferred from which commands succeeded.
            sandbox=config.SANDBOX,
            mcp_servers=mcp.server_names(),
        )

        print(f"[session {session_id}]; trace: {active_store.trace_path(session_id)}")

        try:
            print(f"\n{agent.run_agent(sess)}")
        except KeyboardInterrupt:
            tracing.emit(
                "run_end",
                outcome="interrupted",
                cost_usd=sess.stats().cost_usd,
            )

            print(
                f"\n[interrupted; resume with: baby-agent --resume {session_id} "
                f'--message ["optional new instruction"], or fork an earlier point with '
                f"--at ENTRY_ID (ids: --log {session_id})]"
            )
        except Exception as e:
            tracing.emit(
                "run_end",
                outcome="crashed",
                error=repr(e),
                cost_usd=sess.stats().cost_usd,
            )
            raise
        finally:
            print(f"[session cost: ${sess.stats().cost_usd:.4f}]")
