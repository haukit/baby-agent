"""A line-based REPL running one run per prompt.

Each submitted line is one run over the same session; slash
commands operate on the session between runs."""

import os
import shlex
import shutil
import subprocess
import sys
from datetime import datetime

from openai import OpenAI

from baby_agent import agent, config, context, session, store, tools, tracing

try:  # line editing and input history for input(); absent on some platforms
    import readline  # noqa: F401
except ImportError:  # pragma: no cover
    pass

HELP = """
/help           show this help
/log [full]     print the session tree (full shows every entry)
/memory         print the project's memory file and its contents
/fork ENTRY_ID  move the leaf to an earlier entry; the next message forks there
/compact        force a compaction of the context
/cost           show the session's lifetime counters
/quit           exit (Ctrl-C or Ctrl-D at the prompt also exit)"""


def _preview(entry: session.Entry) -> str:
    """One line describing an entry for the tree listing."""
    if entry.type == session.COMPACTION:
        return f"compaction: {entry.data.get('summary', '')[:60]}"

    message = entry.data
    role = str(message.get("role", "?"))
    calls = message.get("tool_calls", [])
    if calls:
        names = ", ".join(tc["function"]["name"] for tc in calls)
        return f"assistant -> {names}"

    content = tools.unwrap_untrusted(str(message.get("content", "")))
    content = " ".join(content.split())  # previews stay on one line
    return f"{role}: {content[:60]}"


def _is_loop_entry(entry: session.Entry) -> bool:
    """True for the entries of a tool-use stretch: tool calls and their results."""
    if entry.type != session.MESSAGE:
        return False
    role = entry.data.get("role")
    return role == "tool" or (
        role == "assistant" and bool(entry.data.get("tool_calls"))
    )


def render_log(active_store: store.Store, session_id: str, full: bool = False) -> str:
    """Render a session's tree with entry ids, so fork targets can be chosen."""
    entries = [
        session.Entry.from_dict(d) for d in active_store.load_entries(session_id)
    ]
    leaf_id = session.leaf_of(entries)

    children: dict[str | None, list[session.Entry]] = {}
    for entry in entries:
        if entry.type == session.LEAF:
            continue  # pointer moves are bookkeeping, not positions
        children.setdefault(entry.parent_id, []).append(entry)

    lines: list[str] = []

    def emit(entry: session.Entry, depth: int) -> None:
        """Add one entry's line at the given indent."""
        marker = "  <- leaf" if entry.id == leaf_id else ""
        lines.append(f"{'  ' * depth}{entry.id} {_preview(entry)}{marker}")

    def walk(entry: session.Entry | None, depth: int) -> None:
        """Render a linear stretch in one column, nesting only at branch points."""
        pending: list[session.Entry] = []

        def flush() -> None:
            """Collapse the gathered tool-use stretch into one summary line."""
            if not pending:
                return
            names: dict[str, int] = {}
            for e in pending:
                for tc in e.data.get("tool_calls") or []:
                    name = tc["function"]["name"]
                    names[name] = names.get(name, 0) + 1
            total = sum(names.values())
            if total:
                summary = ", ".join(
                    f"{name} x{count}" if count > 1 else name
                    for name, count in names.items()
                )
                what = f"{total} tool call{'s' if total > 1 else ''} ({summary})"
            else:
                what = f"{len(pending)} tool result{'s' if len(pending) > 1 else ''}"
            lines.append(f"{'  ' * depth}· {what}  ..{pending[-1].id}")
            pending.clear()

        while entry is not None:
            kids = children.get(entry.id, [])
            collapsible = (
                not full
                and _is_loop_entry(entry)
                and entry.id != leaf_id
                and len(kids) <= 1
            )
            if collapsible:
                pending.append(entry)
            else:
                flush()
                emit(entry, depth)

            if len(kids) == 1:
                entry = kids[0]
                continue
            flush()
            for kid in kids:
                walk(kid, depth + 1)
            return

    for root in children.get(None, []):
        walk(root, 0)

    return "\n".join(lines) + ("\n" if lines else "")


def _display(text: str) -> None:
    """Print, or page when the text is taller than the terminal on a tty."""
    height = text.count("\n") + 1
    if sys.stdout.isatty() and height > shutil.get_terminal_size().lines:
        pager = os.environ.get("PAGER") or "less -RFX"
        try:
            subprocess.run(shlex.split(pager), input=text.encode())
            return
        except OSError:
            pass  # no pager available; fall back to plain printing
    print(text, end="")


def print_log(active_store: store.Store, session_id: str, full: bool = False) -> None:
    """Render the session tree and show it, paging when it outgrows the screen."""
    _display(render_log(active_store, session_id, full))


def print_memory(active_store: store.Store) -> None:
    """Print the project's memory file path and its saved notes."""
    print(f"[memory file: {active_store.memory_path().resolve()}]")
    notes = active_store.load_memory()
    print(notes if notes else "[no notes saved for this project]")


def install_recorder(active_store: store.Store, session_id: str) -> None:
    """Route trace events to the session's trace file."""
    trace_path = active_store.trace_path(session_id)
    tracing.recorder = tracing.Recorder([tracing.JsonlSink(trace_path)])


def _run_turn(
    active_store: store.Store, sess: session.Session | None, line: str
) -> session.Session:
    """Run one agent run on the instruction, creating the session if needed."""
    first = sess is None
    if sess is None:
        session_id = datetime.today().strftime("%Y%m%d-%H%M%S")
        memory = active_store.load_memory()
        sess = session.Session.begin(
            session_id, active_store, context.build_messages(line, memory)
        )
        install_recorder(active_store, session_id)
        print(f"[session {session_id}]")
    else:
        sess.append_message({"role": "user", "content": line})

    tracing.emit(
        "run_start",
        task=line[:500],
        model=config.MODEL,
        resumed=not first,
        redirect=None,
        forked_at=None,
        sandbox=config.SANDBOX,
    )

    try:
        print(f"\n{agent.run_agent(sess)}")
    except KeyboardInterrupt:
        tracing.emit("run_end", outcome="interrupted", cost_usd=sess.stats().cost_usd)
        print("\n[run interrupted]")

    print(f"[session cost: ${sess.stats().cost_usd:.4f}]")

    return sess


def _dispatch(
    active_store: store.Store, sess: session.Session | None, line: str
) -> bool:
    """Handle one slash command; return False when the REPL should exit."""
    parts = line.split()
    command = parts[0]

    if command == "/quit":
        return False
    if command == "/help":
        print(HELP)
    elif command == "/memory":  # project-scoped, so no session is needed
        print_memory(active_store)
    elif command in ("/log", "/fork", "/compact", "/cost", "/quit") and sess is None:
        print("[no session yet; type a task first]")
    elif command == "/log":
        assert sess is not None
        print_log(active_store, sess.id, full=len(parts) > 1 and parts[1] == "full")
    elif command == "/cost":
        assert sess is not None
        stats = sess.stats()
        print(
            f"[session {sess.id}: ${stats.cost_usd:.4f}, "
            f"{stats.tokens_used} tokens, {stats.iterations} iterations]"
        )
    elif command == "/fork":
        assert sess is not None
        if len(parts) != 2:
            print("[usage: /fork ENTRY_ID; ids: /log]")
        else:
            try:
                landed = sess.move_to(parts[1])
                print(f"[leaf moved to {landed}]")
            except (LookupError, ValueError) as e:
                print(f"[cannot fork: {e}]")
    elif command == "/compact":
        assert sess is not None
        context.compact(OpenAI(max_retries=0), sess)
        print(f"[context is now {len(sess.messages())} messages")
    else:
        print(f"[unknown command {command}; /help lists commands]")

    return True


def repl(active_store: store.Store, sess: session.Session | None) -> None:
    """Drive the interactive loop until /quit, Ctrl-C, or Ctrl-D at the prompt."""
    where = f"session {sess.id}" if sess is not None else "new session"
    print(f"baby-agent | {where} in {config.WORKDIR} | /help for commands")

    if sess is not None:
        install_recorder(active_store, sess.id)

    while True:
        try:
            line = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break

        if not line:
            continue
        if line.startswith("/"):
            if not _dispatch(active_store, sess, line):
                break
            continue

        sess = _run_turn(active_store, sess, line)

    if sess is not None:
        print(
            f"[session {sess.id}; resume with: python -m baby_agent --resume {sess.id}]"
        )
