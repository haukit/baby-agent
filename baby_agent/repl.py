"""A line-based REPL running one run per prompt.

Each submitted line is one run over the same session; slash
commands operate on the session between runs."""

from datetime import datetime

from openai import OpenAI

from baby_agent import agent, config, context, session, store, tracing

try:  # line editing and input history for input(); absent on some platforms
    import readline  # noqa: F401
except ImportError:  # pragma: no cover
    pass

HELP = """
/help           show this help
/log            print the session tree with entry ids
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

    return f"{role}: {str(message.get('content', ''))[:60]}"


def print_log(active_store: store.Store, session_id: str) -> None:
    """Print a session's tree with entry ids, so fork targets can be chosen."""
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


def install_recorder(active_store: store.Store, session_id: str) -> None:
    """Route trace events to the session's trace file (and DB when SQLite)."""
    trace_path = config.SESSIONS_DIR / f"{session_id}.trace.jsonl"
    sinks: list[tracing.Sink] = [tracing.JsonlSink(trace_path)]
    if isinstance(active_store, store.SqliteStore):
        sinks.append(store.SqliteSink(active_store, session_id, config.PROJECT))
    tracing.recorder = tracing.Recorder(sinks)


def _run_turn(
    active_store: store.Store, sess: session.Session | None, line: str
) -> session.Session:
    """Run one agent run on the instruction, creating the session if needed."""
    first = sess is None
    if sess is None:
        session_id = datetime.today().strftime("%Y%m%d-%H%M%S")
        memory = active_store.load_memory(config.PROJECT)
        sess = session.Session.begin(
            session_id, active_store, context.build_messages(line, memory)
        )
        install_recorder(active_store, session_id)
        print(f"[session {session_id}]")
    else:
        sess.append_message({"role": "user", "content": line})

    meta = active_store.load_meta(sess.id)
    tracing.emit(
        "run_start",
        task=line[:500],
        model=config.MODEL,
        resumed=not first,
        redirect=None,
        forked_at=None,
        sandbox=config.SANDBOX,
        store_backend=config.STORE_BACKEND,
    )

    try:
        print(f"\n{agent.run_agent(sess, meta)}")
    except KeyboardInterrupt:
        tracing.emit("run_end", outcome="interrupted", cost_usd=tracing.session_cost())
        print("\n[run interrupted]")

    print(f"[session cost: ${tracing.session_cost() or 0.0:.4f}]")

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
    elif command in ("/log", "/fork", "/compact", "/cost", "/quit") and sess is None:
        print("[no session yet; type a task first]")
    elif command == "/log":
        assert sess is not None
        print_log(active_store, sess.id)
    elif command == "/cost":
        assert sess is not None
        meta = active_store.load_meta(sess.id)
        print(
            f"[session {sess.id}: ${meta.cost_usd:.4f}, "
            f"{meta.tokens_used} tokens, {meta.iterations} iterations]"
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
        print(f"[context is not {len(sess.messages())} messages")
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
