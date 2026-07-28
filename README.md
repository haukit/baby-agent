# baby-agent

[![CI](https://github.com/haukit/baby-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/haukit/baby-agent/actions/workflows/ci.yml)

A minimal coding agent built from scratch in Python.

![demo](assets/demo.gif)

## Quick start

```bash
# install the baby-agent command into an isolated environment
uv tool install git+https://github.com/haukit/baby-agent

export OPENAI_API_KEY=sk-...

# the interactive REPL (a new session starts on your first message)
baby-agent

# a one-shot session
baby-agent "<user-instruction>"

# reopen a session in the REPL, or resume it one-shot with a new instruction
baby-agent --resume 20260720-153042
baby-agent --resume 20260720-153042 -m "<user-instruction>"

# fork: rewind the session to an earlier entry and try a different way
baby-agent --resume 20260720-153042 --at a1b2c3d4 -m "<user-instruction>"

# print a session's tree with entry ids (fork targets)
baby-agent --log 20260720-153042

# ask a side question about a session without touching its task context
baby-agent --resume 20260720-153042 --tangent "what are arena allocators?"

# review a session's tangent Q&As, grouped by the entry they were asked at
baby-agent --tangents 20260720-153042

# browse all sessions, costs, and traces
uv run --group dashboard streamlit run dashboard.py
```

The agent operates on whatever directory you launch it from. That directory becomes the working directory and the mount
point of the sandbox, and its path names the project that the session is filed under.

## Features

- Sessions are append-only trees of "entries", where an entry is one message (a user instruction, an agent reply, or a
  tool result), a compaction summary, or a pointer move; forking just moves the pointer, and every branch ever spawned
  stays replayable.
- You can fork back to any entry, not just earlier user instructions. This means you can do things like branch from the
  middle of a tool-use loop. Forking to a user instruction lands just before it, so your next message replaces it.
- Compaction is an entry in the session, not a rewrite of context, so you can fork to an entry before a compaction point
  and regain the full history.
- Tangents (`/tangent`) answer side questions, e.g., about unfamiliar terms in a response, without polluting the task
  context: each Q&A is a single entry beside the branch, marked specially in `/log` and reviewable with `/tangents`.
- The context is rebuilt per LLM call as a deterministic projection, so prompt-cache stability is guaranteed.
- Cost accounting is session-wide and derived from the log, covering abandoned branches and tangents.
- The REPL and the one-shot CLI share the same sessions; you can use slash commands (`/fork`, `/log`, `/tangent`,
  `/tangents`, `/compact`, `/cost`) in the REPL between runs.
- Security: path jail, allowlisted shell with human approval, untrusted framing of tool output, Docker sandbox.
- When loading a session, the branch is snapped back to the last protocol-valid boundary, so you can always resume after
  a crash or termination.
- MCP support: stdio servers declared per project in the working directory's
  `.mcp.json` ([find servers](https://github.com/modelcontextprotocol/servers)) plug in as `mcp__<server>__<tool>`
  tools. Servers are treated as semi-trusted: they launch with a minimal environment that excludes the agent's
  credentials, their output gets the same untrusted-data framing as file and shell output, and a server's calls are
  gated behind human approval. To sandbox a server, you can declare its command as `docker run -i ...`.
- Benchmarking code included: a [Harbor](https://github.com/harbor-framework/harbor) adapter runs the agent against
  Terminal-Bench 2.0 (see [bench/README.md](bench/README.md) for further details).

## Configuration

| Variable                | Default            | Effect                                          |
|-------------------------|--------------------|-------------------------------------------------|
| `OPENAI_API_KEY`        | required           | API credential (never enters the sandbox)       |
| `OPENAI_MODEL`          | `gpt-5-nano`       | Main loop model                                 |
| `OPENAI_SUMMARY_MODEL`  | main model         | Cheaper model for compaction summaries          |
| `AGENT_DATA_DIR`        | platform data dir  | Where all sessions, traces, and memory live     |
| `AGENT_SANDBOX`         | `off`              | `docker` runs shell commands in containers      |
| `AGENT_SANDBOX_IMAGE`   | `python:3.13-slim` | Sandbox container image                         |
| `AGENT_SANDBOX_NETWORK` | `none`             | Container network mode                          |
| `AGENT_AUTO_APPROVE`    | unset              | `1` skips approval prompts (for headless evals) |
| `AGENT_MCP_CONFIG`      | `.mcp.json`        | MCP server config file, relative to the workdir |

More parameters (iteration cap, token budget, compaction threshold, timeouts, parallelism, pricing, MCP timeouts) can be
found in `baby_agent/config.py`.

## Known limitations

- Tool calls returned in the same model response execute concurrently. The harness assumes the model will not return
  conflicting calls in the same batch, e.g., multiple writes to the same file, a read that depends on an earlier write,
  overlapping shell commands, etc. One possible solution is to run only explicitly read-only tools concurrently and
  serialize every other batch in model order. 