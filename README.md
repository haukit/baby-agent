# baby-agent

[![CI](https://github.com/haukit/baby-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/haukit/baby-agent/actions/workflows/ci.yml)

A minimal coding agent built from scratch in Python, directly on the OpenAI Chat Completions API, with no agent
framework.

The point of this project is understanding, not features.
Every mechanism that production agent frameworks hide behind abstractions exists here in plain, readable form: the loop,
the tools, the context management, the security boundaries, the persistence, and the observability.
The whole core is a few hundred lines across ten small modules, covered by a 141-test suite.

This README explains how the agent works end to end.
The final section connects it to three studies of production frameworks in [docs/](docs/), which are written against the
concepts defined here.

## Quick start

```bash
export OPENAI_API_KEY=sk-...

# a new run in the current directory
uv run python -m baby_agent "add a --verbose flag to cli.py"

# resume an interrupted run, optionally redirecting it
uv run python -m baby_agent --resume 20260720-153042 -m "use argparse instead"

# from any other project directory
uv run --project /path/to/baby-agent python -m baby_agent "your task"

# browse all past runs, costs, and traces
uv run --group dashboard streamlit run dashboard.py
```

The agent operates on whatever directory you launch it from.
That directory becomes the working directory jail, the project tag on every persisted row, and the mount point of the
sandbox.

## The mental model

An agent is three things: a model, a loop, and tools.

The model is stateless.
Each API call sends the entire conversation so far (the `messages` list) plus a catalog of tool schemas, and the model
replies with either prose or a batch of tool calls.
The conversation list is therefore the agent's only working state, and almost every design problem in this codebase
reduces to managing that list well: keeping it small enough to afford, stable enough to cache, valid enough to replay,
and safe enough to trust.

The loop is the agent.
It calls the model, executes whatever tool calls come back, appends the results to the conversation, and calls the model
again, until the model declares the task done.
Everything else in the repository (compaction, tracing, persistence, sandboxing) is scaffolding around that dozen-line
cycle.

Tools are the hands.
Each tool is a plain Python function advertised to the model as a JSON schema.
The model never executes anything itself; it only emits structured requests, and the harness decides what actually runs
and under which guards.

## Anatomy of a run

This traces one invocation end to end through the real code paths.

**1. Entry (`baby_agent/cli.py`).**
`main()` parses the arguments: either a positional task for a new run, or `--resume RUN_ID` with an optional `-m`
redirect message.
It builds the active `Store` via `store.get_store()`.
For a new run it generates a timestamp run id, loads this project's long-term memory from the store, and calls
`context.build_messages(task, memory)`, which seeds the transcript as exactly `[system, task]` with memory folded into
the system message.
For a resume it loads the saved transcript and the run's `RunMeta` counters from the store, and appends the redirect
message if one was given.
It then installs the tracing recorder: a `JsonlSink` writing `.agent-runs/<run>.trace.jsonl`, plus a `SqliteSink`
mirroring events into the central database when the SQLite backend is active.

**2. The loop (`baby_agent/agent.py`).**
`run_agent` constructs an `AgentSession`, which holds the messages, the run id, the store, and the counters (tokens,
iterations, and cost, seeded from `RunMeta` on resume).
It also binds the `remember` tool to this run's store via `tools.use_store`.
Each iteration then does four things.
First, `session.over_budget()` checks the per-invocation token budget; if exhausted, `wrap_up` forces one final
tools-disabled model call that summarizes progress.
Second, `session.advance()` makes the model call through `llm.create_completion`, adds the reply to the transcript, and
accumulates token counts.
Third, the reply is dispatched: prose goes to `handle_free_text`, tool calls go to `run_tools`.
Fourth, `maybe_compact()` shrinks the transcript if the last prompt crossed the compaction threshold.
The loop is bounded by `MAX_ITERATIONS`, so a confused model cannot spin forever.

**3. The LLM boundary (`baby_agent/llm.py`).**
`create_completion` is the only place the OpenAI client is called.
It retries transient failures (connection errors, rate limits, 5xx) with exponential backoff and jitter, up to
`MAX_API_RETRIES`; permanent errors like bad auth propagate immediately.
On success it computes the dollar cost of the call from per-model pricing, billing cached prompt tokens at their
discounted rate, and emits an `llm_call` trace event carrying latency, token splits, and cost.
`to_assistant_param` converts the SDK response object into a plain request dict so the reply can be appended to the
transcript.

**4. Tool execution (`baby_agent/tools.py`).**
`run_tools` separates a possible `finish` call from the rest, executes the others first, and answers every call id, so
the transcript never contains an unanswered tool call.
`execute_tool_calls` runs a multi-call batch in parallel with a thread pool.
`execute_tool` is the dispatch point: it parses the arguments, looks up the function, and converts every expected
failure (unknown tool, bad arguments, `ToolError`) into an `"Error: ..."` string result instead of an exception.
This matters because the model reads tool results: a well-written error is a self-correction instruction, and the loop
continues instead of crashing.
Results are truncated to a size cap, and output from untrusted tools (`read_file`, `run_shell`) is wrapped in fixed
markers by `wrap_untrusted` before entering the transcript (see the security section).

**5. Termination.**
The task ends when the model calls the `finish` tool with a summary; the loop returns that summary.
If the model instead replies with prose, `handle_free_text` appends a user message telling it to call `finish` and
forces the next call with `tool_choice` pinned to the finish tool.
If it still answers in prose, that prose is accepted as the answer; the agent never oscillates.
An explicit finish tool makes termination an auditable event in the transcript rather than an inference from message
shape.

**6. Persistence.**
At every protocol-valid boundary the session saves the transcript and its lifetime counters through the store.
A crash or Ctrl-C therefore always leaves a resumable run, and a resume continues the run's cost, token, and iteration
totals rather than resetting them (while the budget guard resets, since a human resume is a deliberate new grant).

## Module map

```
cli ──▶ agent ──▶ context ──▶ llm ──▶ tracing
         │          │          │
         ▼          ▼          ▼
       tools ───▶ config     errors
         │
         ▼
       store  (also used by cli, agent)
       sandbox (used by tools)
```

| Module       | Responsibility                                                          |
|--------------|-------------------------------------------------------------------------|
| `config.py`  | Constants, prompts, per-model pricing, environment switches             |
| `errors.py`  | `ToolError`: a failure the model can correct by reading the message     |
| `llm.py`     | The single API call site: retries, cost accounting, response conversion |
| `tools.py`   | Tool schemas, tool functions, dispatch, parallelism, untrusted framing  |
| `sandbox.py` | Docker containment for `run_shell`                                      |
| `context.py` | Transcript seeding, LLM-summary compaction, mid-run redirection         |
| `agent.py`   | `AgentSession` state and the driver loop                                |
| `store.py`   | The `Store` protocol, file and SQLite backends, the SQLite trace sink   |
| `tracing.py` | Observer pattern: a `Recorder` fans events out to pluggable sinks       |
| `cli.py`     | Argument parsing and wiring it all together                             |

The dependency graph is acyclic and shallow on purpose.
`tracing`, `config`, and `errors` are leaves; everything can emit events, and nothing needs to know who consumes them.

## Mechanisms in depth

### Context management and compaction

Transcripts grow with every tool result, and prompt size is both a cost and a context-window problem.
When the last prompt exceeds `COMPACT_AT_PROMPT_TOKENS`, `context.compact` replaces the middle of the transcript with an
LLM-written summary (using a cheaper model if `OPENAI_SUMMARY_MODEL` is set), keeping the system prompt and task
verbatim and a recent tail intact.
One invariant governs all transcript surgery: an assistant message containing tool calls and the tool messages answering
it are an atomic unit, and no boundary (compaction cut, save point, resume point) may separate them.
The tail selection walks backwards past tool messages to respect this, and the persistence layer only saves at valid
boundaries, which is what makes `--resume` safe to implement as a simple append.

### Prompt caching and byte stability

Providers discount prompt prefixes they have already processed, and the discount only applies if the prefix is
byte-identical between calls.
The transcript is append-only between compactions precisely for this reason, and it is also why `wrap_untrusted` uses
fixed markers rather than per-call random nonces: a nonce would change bytes on every call and destroy the cache.
Cost accounting in `llm.py` prices cached and uncached prompt tokens separately, so the trace shows the caching working.

### Security: four layers

Security here is architecture, not model behavior.
The system prompt tells the model that tool output is data rather than instructions, but the real guarantees are
structural.

First, the path jail.
`resolve_path` resolves every file path and rejects anything outside the working directory, including symlink escapes.

Second, the gated shell.
By default `run_shell` parses commands with `shlex`, refuses shell operators entirely, allows only an allowlisted set of
programs, and requires interactive human approval (`approve`) for the ones that can execute arbitrary code, all under a
timeout.

Third, untrusted framing.
Output from `read_file` and `run_shell` may contain adversarial text (prompt injection).
`wrap_untrusted` wraps such output in fixed delimiter markers, neutralizes any forged markers inside the content, and
reminds the model that the block is data.
This shrinks the attack surface, but the honest position is that framing is mitigation; the boundary that actually holds
is the one below.

Fourth, the sandbox.
With `AGENT_SANDBOX=docker`, every `run_shell` command executes in a disposable container: the working directory is
mounted read-write at `/workspace`, nothing else on the host is visible, the network is off by default, resource caps
apply, and none of the agent's environment (including the API key) crosses the boundary.
Because containment does the guarding, sandboxed commands get full shell syntax with no allowlist and no approval
prompt, and the tool's schema description changes accordingly so the model knows its contract.
The allowlist approximates safety by restricting *which* commands run; the sandbox achieves it by restricting *where*
they run.

### Observability

`tracing.py` implements a small observer pattern.
Producers call `tracing.emit(event, **fields)` and know nothing about consumers.
A `Recorder` timestamps each event and fans it out to sinks: `JsonlSink` appends one JSON line per event to a
human-readable per-run trace file, `CostAggregator` keeps the running dollar total by watching `llm_call` events, and
`store.SqliteSink` mirrors events into the central database.
Adding a new destination for telemetry means writing one class with a `handle(record)` method and adding it to the list
in `cli.py`; no producer changes.
`scripts/trace.py` pretty-prints a trace file; the dashboard renders the same events from the database.

Each run records its own configuration on `run_start` (model, sandbox mode, store backend), so a trace explains
its own behaviour rather than leaving it to be inferred.
Every `llm_call` also carries `prefix_shas`, a cumulative digest of the transcript after each message.
Because providers only discount a byte-identical prefix, `SqliteStore.prefix_stability(run_id)` turns that into a
verdict per call, which makes the caching property measurable instead of assumed.
See [docs/querying.md](docs/querying.md) for how to interrogate any of this with SQL.

### Persistence and the Store

All durable state flows through the `Store` protocol in `store.py`: transcripts, run metadata, trace events, and memory.
Two real backends implement it.
`FileStore` keeps per-directory JSON under `.agent-runs/` and a markdown memory file, which is the simple, greppable
option.
`SqliteStore` (the default) keeps everything in one WAL-mode database at the platform user-data directory (for example
`~/Library/Application Support/baby-agent/agent.db` on macOS), with every row tagged by project so runs from all
directories can be aggregated or filtered.
`RunMeta` carries a run's lifetime counters (tokens, cost, iterations) across resumes.
The dashboard reads only from the SQLite store, through query methods (`list_runs`, `run_events`, `projects`) that live
on the store rather than in the UI.

### Memory and human-in-the-loop

`remember` saves short durable notes (preferences, conventions) through the store, deduplicated, tagged with the project
and the run that learned them.
New runs load the project's notes and fold them into the system message.
`ask_user` lets the model ask a clarifying question mid-run and blocks on the human's answer; a headless run gets a
proceed-with-judgement response instead of hanging.
`approve` is the yes/no gate for dangerous commands, failing closed when no terminal can answer, with
`AGENT_AUTO_APPROVE=1` as the escape hatch for eval runs.
Interrupting a run with Ctrl-C prints the resume command; `--resume` with `-m` is how a human redirects an agent that
went sideways.

### Evals

`evals.py` runs the agent as a subprocess per trial (the same way a user runs it) against recorded tasks, then scores
outcomes with deterministic checkers where possible and an LLM judge where necessary.
Cases are marked gating or informational, because agent behavior is stochastic and a hard-failing flaky eval is worse
than none.

## Configuration

| Variable                | Default            | Effect                                            |
|-------------------------|--------------------|---------------------------------------------------|
| `OPENAI_API_KEY`        | required           | API credential (never enters the sandbox)         |
| `OPENAI_MODEL`          | `gpt-5-nano`       | Main loop model                                   |
| `OPENAI_SUMMARY_MODEL`  | main model         | Cheaper model for compaction summaries            |
| `AGENT_STORE`           | `sqlite`           | `sqlite` central DB, or `file` per-directory JSON |
| `AGENT_SANDBOX`         | `off`              | `docker` runs shell commands in containers        |
| `AGENT_SANDBOX_IMAGE`   | `python:3.13-slim` | Sandbox container image                           |
| `AGENT_SANDBOX_NETWORK` | `none`             | Container network mode                            |
| `AGENT_AUTO_APPROVE`    | unset              | `1` skips approval prompts (for headless evals)   |

Behavioral constants (iteration cap, token budget, compaction threshold, timeouts, parallelism, pricing) live in
`baby_agent/config.py`.

## Development

```bash
uv sync                      # core + dev dependencies
uv run pytest                # 141 tests; docker integration tests skip without a daemon
uv run ruff check baby_agent tests && uv run ruff format --check baby_agent tests
uv run pyright baby_agent tests
```

The tests use no network and no real API: the OpenAI client is replaced by a `ScriptedClient` that replays canned
responses, tracing is captured by in-memory sinks, and all file-backed state is pointed at temp directories by an
autouse fixture.

## Known issues and things to improve

Open items, roughly in order of how much they matter.

**Prompt caching never engages.**
Runs report `cached_tokens: 0` on every call, including calls whose prompts exceed the roughly 1024-token minimum and
whose prefixes are provably byte-identical to the call before (`prefix_stability` returns True throughout).
Implication: runs cost more than the design anticipates because savings from the caching never materializes.
The likely cause is that `gpt-5-nano` does not serve cached prefixes.
The decisive test is a longer transcript on a model known to cache, comparing `cached_tokens` there.

**Redirected output causes redundant re-runs.**
When a shell command redirects its output to a file, the tool result is `exit code: 0` with an empty stdout, which gives
the model no positive evidence anything happened, so it re-runs the identical command before verifying with
`read_file`.

## Reading the framework studies

[docs/](docs/) also contains a guide to [querying the run database](docs/querying.md), and three deep studies of
production agent frameworks, each written against the vocabulary of this
README so the comparisons stay concrete: [smolagents](docs/smolagents.md), [agno](docs/agno.md),
and [crewai](docs/crewai.md).

The single most useful orientation: every one of these frameworks contains the same loop you just read about.
smolagents calls it `MultiStepAgent._run_stream`, agno buries it in `Model.response`, CrewAI wraps it in an
`AgentExecutor` flow, but in all three it is still call the model, execute the actions, append the results, repeat.
What distinguishes the frameworks is where they put the loop, and how much operational machinery they wrap around it.
Reading them in this order works well: smolagents (closest in spirit, one big new idea), then agno (a full runtime
around the loop), then crewai (multi-agent orchestration above the loop).

**smolagents** changes the action format.
Where baby-agent's model emits JSON tool calls, a smolagents `CodeAgent` writes Python code that calls tools as
functions, which collapses many tool calls into one step.
Its equivalent of the sandbox section above is a whole subsystem: a hand-written AST interpreter for low-stakes local
execution, plus Docker/E2B/Modal executors that keep a persistent Jupyter kernel per run, where baby-agent starts a
fresh container per command.
Its `AgentMemory` is a typed step log re-rendered into messages each turn, a structured alternative to baby-agent's raw
message list.
It has no compaction, no resume, no retries, and no cost accounting, which makes it a clean study of what baby-agent's
operational half adds.

**agno** shows what happens when the loop moves into the model layer.
Its `Agent` is a configuration facade of about a hundred fields, and the while-loop lives inside `Model.response`, so
termination is implicit (a reply without tool calls) instead of baby-agent's explicit finish tool.
Its standout mechanism is durable human-in-the-loop: where baby-agent's `approve` blocks on a terminal, agno pauses the
run into the database as a state machine and resumes it later, even across processes.
Its persistence philosophy matches baby-agent's central SQLite store, scaled up to seventeen swappable backends and an
HTTP runtime (AgentOS) over the same data.
Its prompt-injection guardrail is a phrase blocklist on user input, notably weaker than `wrap_untrusted` on tool output,
which is a good exercise in comparing security postures.

**crewai** operates a level above: its unit is not one agent but a crew of role-playing agents executing a task graph.
Reading it is the study of orchestration concerns baby-agent deliberately does not have: task delegation, hierarchical
processes, event-driven flows, and a unified memory with LLM-scored recall.
Its strongest engineering relative to baby-agent is the provider abstraction (native SDK routing with graceful
fallback), the typed event bus (a heavier cousin of `tracing.py`), and VCR-cassette testing, which records real LLM
traffic once and replays it in CI, a technique directly applicable to `llm.py`.
Its weakest points relative to baby-agent are the security model and dollar-level cost control.

A rough concept map for jumping between codebases:

| baby-agent                        | smolagents                      | agno                        | crewai                      |
|-----------------------------------|---------------------------------|-----------------------------|-----------------------------|
| `run_agent` loop                  | `MultiStepAgent._run_stream`    | `Model.response`            | `AgentExecutor` flow        |
| `finish` tool                     | `final_answer` tool             | implicit (no tool calls)    | task output parsing         |
| `TOOLS` schemas + `execute_tool`  | `Tool` class, `@tool` decorator | `Toolkit` / `@tool`         | `BaseTool`, tools packages  |
| `llm.create_completion`           | `Model` subclasses              | model classes per provider  | `LLM` facade                |
| `context.compact`                 | none                            | history + summaries options | context window management   |
| `wrap_untrusted` + jail + sandbox | sandboxed executors             | guardrail hooks             | none comparable             |
| `tracing.Recorder` + sinks        | `Monitor` + OpenTelemetry       | OTel + DB span exporter     | typed event bus             |
| `Store` (file / SQLite)           | none                            | `BaseDb` (17 backends)      | checkpoints + memory stores |
| `remember` / memory notes         | none                            | memory manager + learning   | unified `Memory`            |
| `approve` / `ask_user`            | none                            | durable pause/resume HITL   | HITL webhooks               |
| `evals.py`                        | doc tests + interpreter suite   | eval tables in DB           | cassette replay tests       |

If you can explain every row of that table in both directions, you understand all four codebases.
