"""A line-based REPL running one run per prompt.

Each submitted line is one run over the same session; slash
commands operate on the session between runs."""

import os
import shlex
import shutil
import subprocess
import sys
from datetime import datetime

from baby_agent import agent, config, context, llm, mcp, session, store, tools, tracing

try:  # line editing and input history for input(); absent on some platforms
    import readline  # noqa: F401
except ImportError:  # pragma: no cover
    pass

HELP = """
/help           show this help
/log [full]     print the session tree (full shows every entry)
/memory         print the project's memory file and its contents
/fork ENTRY_ID  move the leaf to an earlier entry; the next message forks there
/tangent TEXT   answer a side question; the task context stays untouched
/tangents       print this session's tangent Q&As, grouped by entry
/compact        force a compaction of the context
/cost           show the session's lifetime counters
/quit           exit (Ctrl-C or Ctrl-D at the prompt also exit)"""


def _oneline(text: str) -> str:
    """Collapse whitespace so previews stay on one line."""
    return " ".join(text.split())


def _preview(entry: session.Entry) -> str:
    """One line describing an entry for the tree listing."""
    if entry.type == session.COMPACTION:
        return f"compaction: {entry.data.get('summary', '')[:60]}"
    if entry.type == session.TANGENT:
        return f"tangent: {_oneline(str(entry.data.get('question', '')))[:60]}"

    message = entry.data
    role = str(message.get("role", "?"))
    calls = message.get("tool_calls", [])
    if calls:
        names = ", ".join(tc["function"]["name"] for tc in calls)
        return f"assistant -> {names}"

    content = _oneline(tools.unwrap_untrusted(str(message.get("content", ""))))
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

    tangent_parents = {e.parent_id for e in entries if e.type == session.TANGENT}

    lines: list[str] = []

    def emit(entry: session.Entry, depth: int) -> None:
        """Add one entry's line at the given indent."""
        asked = " †" if entry.id in tangent_parents else ""
        marker = "  <- leaf" if entry.id == leaf_id else ""
        lines.append(f"{'  ' * depth}{entry.id} {_preview(entry)}{asked}{marker}")

    def emit_tangents(tangents: list[session.Entry], depth: int) -> None:
        """List an entry's side Q&As; the full view adds each answer's preview."""
        for tangent in tangents:
            lines.append(f"{'  ' * depth}~ {tangent.id}: {_preview(tangent)}")
            if full:
                answer = _oneline(str(tangent.data.get("answer", "")))
                lines.append(f"{'  ' * depth}  {answer[:60]}")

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
            tangents = [k for k in kids if k.type == session.TANGENT]
            mains = [k for k in kids if k.type != session.TANGENT]
            collapsible = (
                not full
                and _is_loop_entry(entry)
                and entry.id != leaf_id
                and len(mains) <= 1
                and not tangents
            )
            if collapsible:
                pending.append(entry)
            else:
                flush()
                emit(entry, depth)
                emit_tangents(tangents, depth + 1)

            if len(mains) == 1:
                entry = mains[0]
                continue
            flush()
            for kid in mains:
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


def render_tangents(active_store: store.Store, session_id: str) -> str:
    """Render a session's tangent Q&As with full answers, grouped by entry."""
    entries = [
        session.Entry.from_dict(d) for d in active_store.load_entries(session_id)
    ]
    by_id = {e.id: e for e in entries}

    groups: dict[str | None, list[session.Entry]] = {}
    for entry in entries:
        if entry.type == session.TANGENT:
            groups.setdefault(entry.parent_id, []).append(entry)

    if not groups:
        return "[no tangents in this session]\n"

    lines: list[str] = []
    for parent_id, tangents in groups.items():
        parent = by_id.get(parent_id) if parent_id is not None else None
        lines.append(f"{parent_id} {_preview(parent)}" if parent else "(unknown entry)")
        for tangent in tangents:
            lines.append(f"  ~ {_oneline(str(tangent.data.get('question', '')))}")
            answer = str(tangent.data.get("answer", "")) or "[no answer recorded]"
            lines.extend(f"    {answer_line}" for answer_line in answer.splitlines())
        lines.append("")

    return "\n".join(lines)


def print_tangents(active_store: store.Store, session_id: str) -> None:
    """Render a session's tangent Q&As."""
    _display(render_tangents(active_store, session_id))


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
    elif (
        command
        in ("/log", "/fork", "/tangent", "/tangents", "/compact", "/cost", "/quit")
        and sess is None
    ):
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
    elif command == "/tangent":
        assert sess is not None
        rest = line.split(maxsplit=1)
        question = rest[1].strip() if len(rest) > 1 else ""
        if not question:
            print("[usage: /tangent QUESTION]")
        else:
            try:
                answer = context.tangent(llm.make_client(), sess, question)
                print(f"\n{answer}")
                print("[saved beside the branch; context unchanged; see /tangents]")
            except KeyboardInterrupt:
                print("\n[tangent interrupted; nothing saved]")
    elif command == "/tangents":
        assert sess is not None
        print_tangents(active_store, sess.id)
    elif command == "/compact":
        assert sess is not None
        context.compact(llm.make_client(), sess)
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

    # One connection for the whole REPL
    with mcp.connected():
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
        print(f"[session {sess.id}; resume with: baby-agent --resume {sess.id}]")
