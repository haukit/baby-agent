"""Pretty-print an agent trace for debugging.

Usage:
    uv run scripts/trace.py <session_id | path/to.trace.jsonl> [--full]

With a bare session_id it looks in the current project's directory under the
central data dir. --full prints untruncated tool arguments and results instead
of one-line previews."""

import json
import sys
from pathlib import Path

from baby_agent import config, store

SESSIONS_DIR = config.DATA_DIR / "sessions" / store.slugify_project(str(Path.cwd()))


def resolve_trace(arg: str) -> Path:
    """Turn a session_id or a path into a trace file path."""
    candidate = Path(arg)
    if candidate.is_file():
        return candidate
    by_id = SESSIONS_DIR / f"{arg}.trace.jsonl"
    if by_id.is_file():
        return by_id
    sys.exit(f"no trace found for {arg!r} (looked at {candidate} and {by_id})")


def load(path: Path) -> list[dict]:
    """Read a JSONL trace into a list of event dicts."""
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def clip(text: str, full: bool, limit: int = 100) -> str:
    """One-line preview of a value unless --full was passed."""
    text = str(text).replace("\n", " ")
    if full or len(text) <= limit:
        return text
    return text[:limit] + f" ... (+{len(text) - limit} chars)"


def render(events: list[dict], full: bool) -> None:
    """Print each event on one line, plus a summary footer."""
    llm_calls = tool_calls = errors = 0
    prompt_tokens: list[int] = []
    latencies: list[int] = []

    for e in events:
        kind = e["event"]
        ts = e.get("ts", "")[-12:]  # keep HH:MM:SS.mmm

        if kind == "run_start":
            label = "RESUME" if e.get("resumed") else "START"
            line = f"{ts}  {label}  model={e.get('model')} task={clip(e.get('task', ''), full)}"
            if e.get("redirect"):
                line += f" redirect={clip(e['redirect'], full)}"
            print(line)
        elif kind == "llm_call":
            llm_calls += 1
            if e.get("prompt_tokens") is not None:
                prompt_tokens.append(e["prompt_tokens"])
            if e.get("latency_ms") is not None:
                latencies.append(e["latency_ms"])
            cached = e.get("cached_tokens")
            cache_note = f" cached={cached}" if cached else ""
            print(
                f"{ts}  llm    {e.get('latency_ms')}ms  "
                f"{e.get('model')} "
                f"tok={e.get('prompt_tokens')}{cache_note}->{e.get('completion_tokens')} "
                f"${e.get('cost_usd')} finish={e.get('finish_reason')}"
            )
        elif kind == "llm_retry":
            print(
                f"{ts}  RETRY  {e.get('error')} attempt {e.get('attempt')} in {e.get('delay_s')}s"
            )
        elif kind == "tool_call":
            tool_calls += 1
            bad = e.get("error")
            errors += 1 if bad else 0
            flag = "ERR " if bad else "ok  "
            print(f"{ts}  {flag}{e.get('name')}  {clip(e.get('arguments', ''), full)}")
            print(f"{'':12}         -> {clip(e.get('result', ''), full)}")
        elif kind == "approval":
            verdict = "granted" if e.get("granted") else "denied"
            auto = " (auto)" if e.get("auto") else ""
            print(
                f"{ts}  APPROVE {verdict}{auto}  {clip(e.get('description', ''), full)}"
            )
        elif kind == "force_finish":
            print(f"{ts}  FORCE-FINISH  ({e.get('reason')})")
        elif kind == "compaction":
            print(
                f"{ts}  COMPACT  {e.get('messages_before')} -> {e.get('messages_after')} msgs"
            )
        elif kind == "run_end":
            cost = e.get("cost_usd")
            cost_note = f" cost=${cost}" if cost is not None else ""
            print(
                f"{ts}  END    outcome={e.get('outcome')} "
                f"iters={e.get('iterations')} tokens={e.get('tokens_used')}{cost_note}"
            )
        else:
            print(f"{ts}  {kind}  {clip(json.dumps(e), full)}")

    print("-" * 60)
    slowest = f"{max(latencies)}ms" if latencies else "n/a"
    peak = f"{max(prompt_tokens)}" if prompt_tokens else "n/a"
    total_cost = sum(e.get("cost_usd") or 0 for e in events if e["event"] == "llm_call")
    print(
        f"{llm_calls} llm calls | {tool_calls} tool calls ({errors} errors) | "
        f"slowest llm {slowest} | peak prompt tokens {peak} | cost ${total_cost:.4f}"
    )


def main() -> None:
    """Resolve the trace argument, load it, and render it."""
    args = [a for a in sys.argv[1:] if a != "--full"]
    full = "--full" in sys.argv
    if len(args) != 1:
        sys.exit(__doc__)
    render(load(resolve_trace(args[0])), full)


if __name__ == "__main__":
    main()
