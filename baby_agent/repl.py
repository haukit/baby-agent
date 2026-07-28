"""Interactive REPL over one persistent session.

Each submitted prompt starts one agent run. Slash commands inspect or mutate
session state between runs without becoming part of the model conversation."""

import os
import shlex
import shutil
import subprocess
import sys
from datetime import datetime

from baby_agent import agent, config, context, llm, mcp, tools, tracing
from baby_agent.session import COMPACTION, LEAF, MESSAGE, TANGENT, Entry, Session
from baby_agent.store import Store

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


def _preview(entry: Entry) -> str:
    """Build a compact label for one visible session-tree entry."""
    if entry.type == COMPACTION:
        return f"compaction: {entry.data.get('summary', '')[:60]}"
    if entry.type == TANGENT:
        return f"tangent: {_oneline(str(entry.data.get('question', '')))[:60]}"

    message = entry.data
    role = str(message.get("role", "?"))
    calls = message.get("tool_calls", [])
    if calls:
        names = ", ".join(tc["function"]["name"] for tc in calls)
        return f"assistant -> {names}"

    content = _oneline(tools.unwrap_untrusted(str(message.get("content", ""))))
    return f"{role}: {content[:60]}"


def _is_loop_entry(entry: Entry) -> bool:
    """Return whether this entry is routine assistant/tool-loop traffic."""
    if entry.type != MESSAGE:
        return False
    role = entry.data.get("role")
    return role == "tool" or (
        role == "assistant" and bool(entry.data.get("tool_calls"))
    )


def render_log(session: Session, full: bool = False) -> str:
    """Render the session tree, collapsing routine tool traffic by default.

    Entry ids are shown so the user can choose a /fork target; full=True
    disables collapsing and shows every stored position."""
    leaf_id = session.leaf_id

    # Re-index the append-only entry log by parent so it can be walked as a tree.
    children: dict[str | None, list[Entry]] = {}
    for entry in session.entries:
        if entry.type == LEAF:
            # LEAF entries only record pointer moves and so are not positions in the tree.
            continue
        children.setdefault(entry.parent_id, []).append(entry)

    # Mark nodes with side questions so the compact view can flag them.
    tangent_parents = {e.parent_id for e in session.entries if e.type == TANGENT}

    lines: list[str] = []

    def emit(entry: Entry, depth: int) -> None:
        """Emit one tree node with tangent and current-leaf markers."""
        asked = " †" if entry.id in tangent_parents else ""
        marker = "  <- leaf" if entry.id == leaf_id else ""
        lines.append(f"{'  ' * depth}{entry.id} {_preview(entry)}{asked}{marker}")

    def emit_tangents(tangents: list[Entry], depth: int) -> None:
        """Emit side Q&As beneath their parent; full mode also previews answers."""
        for tangent in tangents:
            lines.append(f"{'  ' * depth}~ {tangent.id}: {_preview(tangent)}")
            if full:
                answer = _oneline(str(tangent.data.get("answer", "")))
                lines.append(f"{'  ' * depth}  {answer[:60]}")

    def walk(entry: Entry | None, depth: int) -> None:
        """Walk linear history in-place, recursing only when the session forks."""
        # Compact mode buffers routine tool traffic until there is something
        # important to show, then replaces the whole stretch with one summary.
        pending: list[Entry] = []

        def flush() -> None:
            """Emit one summary for the buffered tool-use stretch, then clear it."""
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

            # Tangents hang beside history; only non-tangent children continue it.
            tangents = [k for k in kids if k.type == TANGENT]
            mains = [k for k in kids if k.type != TANGENT]

            # Never collapse a branch point, the current leaf, or an entry with
            # tangents: each carries information the compact tree needs to show.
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

            # Continue iteration when along a single path.
            if len(mains) == 1:
                entry = mains[0]
                continue

            # Recurse only where paths split.
            flush()
            for kid in mains:
                walk(kid, depth + 1)

            return

    for root in children.get(None, []):
        walk(root, 0)

    return "\n".join(lines) + ("\n" if lines else "")


def _display(text: str) -> None:
    """Show text directly, or page it when interactive output will not fit."""
    height = text.count("\n") + 1
    if sys.stdout.isatty() and height > shutil.get_terminal_size().lines:
        pager = os.environ.get("PAGER") or "less -RFX"
        try:
            subprocess.run(shlex.split(pager), input=text.encode())
            return
        except OSError:
            pass  # Pager unavailable; fall back to plain printing.
    print(text, end="")


def print_log(session: Session, full: bool = False) -> None:
    """Render the session tree and show it, paging when it outgrows the screen."""
    _display(render_log(session, full))


def render_tangents(session: Session) -> str:
    """Render every tangent beside the session position where it was asked."""
    by_id = {e.id: e for e in session.entries}

    groups: dict[str | None, list[Entry]] = {}
    for entry in session.entries:
        if entry.type == TANGENT:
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


def print_tangents(session: Session) -> None:
    """Show the session's saved tangent questions and answers."""
    _display(render_tangents(session))


def print_memory(store: Store) -> None:
    """Print the project's memory file path and its saved notes."""
    print(f"[memory file: {store.memory_path().resolve()}]")
    notes = store.load_memory()
    print(notes if notes else "[no notes saved for this project]")


def install_recorder(session: Session) -> None:
    """Route trace events to the session's trace file."""
    trace_path = session.store.trace_path(session.id)
    tracing.recorder = tracing.Recorder([tracing.JsonlSink(trace_path)])


def _run_turn(store: Store, session: Session | None, line: str) -> Session:
    """Run one prompt against the session, creating that session on the first turn."""
    first = session is None
    if session is None:
        session_id = datetime.today().strftime("%Y%m%d-%H%M%S")
        memory = store.load_memory()
        session = Session.begin(session_id, store, context.build_messages(line, memory))
        install_recorder(session)
        print(f"[session {session_id}]")
    else:
        session.append_message({"role": "user", "content": line})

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
        print(f"\n{agent.run_agent(session)}")
    except KeyboardInterrupt:
        tracing.emit(
            "run_end", outcome="interrupted", cost_usd=session.stats().cost_usd
        )
        print("\n[run interrupted]")

    print(f"[session cost: ${session.stats().cost_usd:.4f}]")

    return session


def _dispatch(store: Store, session: Session | None, line: str) -> bool:
    """Execute one REPL-only command; return False only when it requests exit."""
    parts = line.split()
    command = parts[0]

    if command == "/quit":
        return False
    if command == "/help":
        print(HELP)
    elif command == "/memory":
        # Memory belongs to the project rather than a particular session.
        print_memory(store)
    # The remaining commands inspect or mutate session-scoped state.
    elif (
        command
        in ("/log", "/fork", "/tangent", "/tangents", "/compact", "/cost", "/quit")
        and session is None
    ):
        print("[no session yet; type a task first]")
    elif command == "/log":
        assert session is not None
        print_log(session, full=len(parts) > 1 and parts[1] == "full")
    elif command == "/cost":
        assert session is not None
        stats = session.stats()
        print(
            f"[session {session.id}: ${stats.cost_usd:.4f}, "
            f"{stats.tokens_used} tokens, {stats.iterations} iterations]"
        )
    elif command == "/fork":
        assert session is not None
        if len(parts) != 2:
            print("[usage: /fork ENTRY_ID; ids: /log]")
        else:
            try:
                landed = session.move_to(parts[1])
                print(f"[leaf moved to {landed}]")
            except (LookupError, ValueError) as e:
                print(f"[cannot fork: {e}]")
    elif command == "/tangent":
        assert session is not None
        rest = line.split(maxsplit=1)
        question = rest[1].strip() if len(rest) > 1 else ""
        if not question:
            print("[usage: /tangent QUESTION]")
        else:
            try:
                answer = context.tangent(llm.make_client(), session, question)
                print(f"\n{answer}")
                print("[saved beside the branch; context unchanged; see /tangents]")
            except KeyboardInterrupt:
                print("\n[tangent interrupted; nothing saved]")
    elif command == "/tangents":
        assert session is not None
        print_tangents(session)
    elif command == "/compact":
        assert session is not None
        context.compact(llm.make_client(), session)
        print(f"[context is now {len(session.messages())} messages")
    else:
        print(f"[unknown command {command}; /help lists commands]")

    return True


def repl(store: Store, session: Session | None) -> None:
    """Run prompts and slash commands until the user exits the interactive session."""
    where = f"session {session.id}" if session is not None else "new session"
    print(f"baby-agent | {where} in {config.WORKDIR} | /help for commands")

    if session is not None:
        install_recorder(session)

    # Keep one MCP registry connected across all turns instead of reconnecting
    # and rediscovering server tools for every prompt.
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
                if not _dispatch(store, session, line):
                    break
                continue

            session = _run_turn(store, session, line)

    if session is not None:
        print(f"[session {session.id}; resume with: baby-agent --resume {session.id}]")
