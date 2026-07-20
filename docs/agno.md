# Agno: A Technical Deep Dive

This document is a study of the open-source agent framework agno (https://github.com/agno-agi/agno), written for readers who have already built a minimal agent loop by hand.
It is based on reading the source at version 2.7.4 (commit `24dfe73`, cloned July 2026), not on marketing material.
All paths are relative to the repository root unless stated otherwise.
The core library alone is 916 Python files and roughly 345,000 lines of code, so this document aims to give you a mental map first and file-level detail second.

## 1. What agno is and the problem it solves

Agno describes itself as "a framework and runtime for agent platforms".
That phrasing is deliberate and worth unpacking, because it explains most of the architectural decisions in the codebase.

The problem agno addresses is not "how do I call an LLM in a loop with tools".
That part, which is what a minimal agent like baby-agent implements directly, is a few hundred lines in any codebase.
The problem agno addresses is everything around that loop once agents become a product: persistent sessions across processes, per-user long-term memory, retrieval over private documents, human approval of dangerous tool calls, pausing and resuming runs, multi-agent coordination, streaming events to a frontend, serving agents behind an authenticated HTTP API, and observing all of it in a database you own.

The project splits into three deliverables:

- The SDK: the `agno` Python package under `libs/agno/`, which contains the `Agent`, `Team`, and `Workflow` abstractions and everything they depend on.
- The runtime: AgentOS, a FastAPI application generator in `libs/agno/agno/os/` that turns a set of agents into a production API with 50 plus endpoints, SSE and websocket streaming, JWT-based RBAC, scheduling, and chat interfaces for Slack, WhatsApp, Telegram, A2A, and AG-UI.
- The control plane: a hosted web UI (the AgentOS UI) that connects to your runtime; the UI itself is not in this repository.

A consistent theme is "own your stack".
Sessions, memories, knowledge, traces, and evals are all persisted to a database you configure (Postgres, SQLite, MongoDB, Redis, and 14 other backends), not to a vendor cloud.
The only phone-home behavior is an anonymous telemetry event per run (model provider and feature flags, never message content), disabled with `AGNO_TELEMETRY=false`.

Some scale numbers to calibrate expectations before diving in:

- 47 model provider packages under `libs/agno/agno/models/`.
- Roughly 141 toolkit modules under `libs/agno/agno/tools/`.
- 17 database backends under `libs/agno/agno/db/` and 19 vector database backends under `libs/agno/agno/vectordb/`.
- 844 test files under `libs/agno/tests/`.

The license is Apache-2.0.

## 2. Core mental model and key abstractions

The single most important thing to understand about agno is that it is configuration-driven, not inheritance-driven.
You almost never subclass `Agent`.
Instead, `Agent` is a huge dataclass (`libs/agno/agno/agent/agent.py`, about 1,800 lines, most of which are field declarations and delegate methods) with on the order of a hundred constructor knobs.
Every capability is a flag or an injected collaborator: `add_history_to_context=True`, `enable_agentic_memory=True`, `knowledge=Knowledge(...)`, `pre_hooks=[PromptInjectionGuardrail()]`, and so on.
The framework's value proposition is that each flag activates a well-tested implementation of a pattern you would otherwise hand-roll.

The key nouns, and where they live:

- `Agent` (`libs/agno/agno/agent/agent.py`): the declarative bundle of model, tools, storage, memory, and prompt settings, plus `run()` and `arun()` entry points.
- `Model` (`libs/agno/agno/models/base.py`): the abstract provider adapter. Crucially, the tool-calling loop lives here, in `Model.response()`, not in the Agent. More on this below.
- `Message` (`libs/agno/agno/models/message.py`): a Pydantic model representing one chat message, with both provider-facing fields (`role`, `content`, `tool_calls`) and agno-internal bookkeeping (`from_history`, `metrics`, `temporary`, `references`).
- `Function`, `FunctionCall`, and `Toolkit` (`libs/agno/agno/tools/function.py` and `libs/agno/agno/tools/toolkit.py`): the tool system.
- `RunOutput`, `RunContext`, `RunInput`, `RunEvent` (`libs/agno/agno/run/`): the per-run state, the per-run dependency container, and the streaming event vocabulary.
- `AgentSession` (`libs/agno/agno/session/agent.py`): the persisted conversation, stored as a list of complete `RunOutput` objects rather than a flat message list.
- `BaseDb` (`libs/agno/agno/db/base.py`): one very wide abstract interface covering sessions, memories, knowledge rows, evals, traces, spans, schedules, approvals, and component versioning.
- `Knowledge` and `VectorDb` (`libs/agno/agno/knowledge/knowledge.py`, `libs/agno/agno/vectordb/base.py`): the RAG stack.
- `MemoryManager` (`libs/agno/agno/memory/manager.py`): LLM-driven extraction and management of long-term user memories.
- `Team` (`libs/agno/agno/team/team.py`) and `Workflow` (`libs/agno/agno/workflow/workflow.py`): multi-agent coordination, autonomous and deterministic respectively.
- `AgentOS` (`libs/agno/agno/os/app.py`): the FastAPI application factory.

Three structural patterns repeat throughout the codebase and are worth internalizing before reading any file.

First, the facade pattern.
`Agent`, `Team`, and `Workflow` are thin facades whose methods delegate to private sibling modules.
`Agent.run()` is four lines that call `agno.agent._run.run_dispatch(...)`.
The real logic lives in `libs/agno/agno/agent/_run.py` (6,207 lines), `_messages.py` (1,936 lines), `_tools.py`, `_session.py`, `_storage.py`, `_managers.py`, `_hooks.py`, `_response.py`, and `_default_tools.py`.
When you search for behavior, search the underscore modules, not `agent.py`.

Second, sync and async duality.
Nearly every function has a sibling: `run` and `arun`, `get_system_message` and `aget_system_message`, `invoke` and `ainvoke`, `response` and `aresponse`.
These are parallel implementations, not wrappers, which doubles the code but avoids event-loop contortions.
Any behavioral change must usually be made twice.

Third, events as a first-class output.
A streaming run does not yield text chunks; it yields typed events (`RunStartedEvent`, `RunContentEvent`, `ToolCallStartedEvent`, `ReasoningStepEvent`, `RunCompletedEvent`, and about thirty more defined in `libs/agno/agno/run/agent.py`).
The non-streaming path is essentially the streaming path with events discarded, and AgentOS forwards the same events over SSE and websockets.

## 3. Repository structure walkthrough

The repository is a monorepo with three installable libraries plus a large examples tree.

At the top level:

- `libs/agno/`: the core SDK, the subject of most of this document. Contains `agno/` (source), `tests/`, `migrations/`, `scripts/`, and its own `pyproject.toml`.
- `libs/agno_infra/`: an infrastructure-as-code library and CLI for deploying agent stacks to Docker, AWS, and local environments. Separate dependency tree, tested in its own CI job.
- `libs/agnoctl/`: the `agno` CLI (`uvx agno create`) that scaffolds AgentOS starter templates for Railway, AWS, GCP, Azure, Fly, Render, Modal, Helm, or plain Docker.
- `cookbook/`: several hundred runnable examples organized as a numbered curriculum: `00_quickstart`, `02_agents`, `03_teams`, `04_workflows`, `05_agent_os`, `06_storage`, `07_knowledge`, `09_evals`, `10_reasoning`, `11_memory`, `12_context`, plus `90_models` and `91_tools` as per-provider and per-toolkit references. The cookbook doubles as the de facto acceptance test suite; maintainers keep `TEST_LOG.md` files per folder.
- `scripts/`: repo-wide dev scripts (`dev_setup.sh`, `format.sh`, `validate.sh`, `test.sh`).
- `CLAUDE.md`, `AGENTS.md`, `.cursorrules`: instructions for coding agents working on the repo, including usage conventions worth reading as design documentation (for example, "never create agents in loops, reuse them").

Inside the core package `libs/agno/agno/`, the notable subpackages and why they exist:

- `agent/`, `team/`, `workflow/`: the three execution abstractions, each with the facade-plus-underscore-modules layout.
- `models/`: `base.py` (the `Model` ABC and the tool-calling loop), `message.py`, `response.py`, `metrics.py`, `fallback.py`, `utils.py` (the provider registry), and one directory per provider.
- `tools/`: `function.py` (schema generation and execution), `toolkit.py`, `decorator.py` (`@tool`), `mcp/` (MCP client toolkits), and about 141 built-in toolkit modules from `github.py` to `duckdb.py`.
- `run/`: run-scoped types: `RunContext` (`base.py`), `RunOutput` and events (`agent.py`), team and workflow variants, `cancel.py` (a global run cancellation registry), `requirement.py` (HITL requirements), `approval.py`.
- `session/`: `AgentSession`, `TeamSession`, `WorkflowSession`, and `SessionSummaryManager`.
- `db/`: `base.py` (`BaseDb` and `AsyncBaseDb`) plus one directory per backend and `migrations/`.
- `knowledge/`: content ingestion (`reader/`, `chunking/`, `embedder/`, `reranker/`), the `Knowledge` orchestrator, and `protocol.py` (the minimal `KnowledgeProtocol` any custom knowledge base can satisfy).
- `vectordb/`: `base.py` (the `VectorDb` ABC) plus one directory per store.
- `memory/`: `MemoryManager` and memory optimization strategies.
- `os/`: AgentOS: `app.py`, `routers/` (one router per domain: agents, teams, workflows, sessions, memory, knowledge, evals, metrics, traces, approvals, schedules), `interfaces/` (slack, whatsapp, telegram, a2a, agui), `middleware/`, `auth.py`, `scopes.py`.
- `guardrails/`: `BaseGuardrail` and built-in PII, prompt injection, and OpenAI moderation checks.
- `hooks/`, `approval/`: decorator plumbing for run hooks and tool approval policies.
- `eval/`: accuracy (LLM as judge), performance, reliability, and agent-as-judge evaluation runners.
- `reasoning/`: `ReasoningManager` plus per-provider native reasoning adapters.
- `tracing/`: OpenTelemetry setup and a database span exporter.
- `compression/`: tool-result compression to control context growth.
- `culture/`, `learn/`, `skills/`: experimental shared knowledge ("cultural knowledge"), a learning loop (`LearningMachine`), and reusable instruction packages (`Skills`).
- `api/`: the client for agno's own telemetry API, not for model providers.
- `registry/`, `remote/`, `factory/`: component registry, remote agent/team/workflow proxies, and factories used by AgentOS to rebuild components from database configuration.

## 4. The anatomy of a run

This section traces `agent.run("...")` end to end through actual code paths.
Understanding this one path makes the rest of the codebase legible, because teams and workflows reuse the same machinery.

### 4.1 Dispatch

`Agent.run()` in `libs/agno/agno/agent/agent.py` forwards to `run_dispatch()` in `libs/agno/agno/agent/_run.py`.
`run_dispatch` does the pre-flight work that is common to streaming and non-streaming runs:

- Generates a `run_id` (UUID) and registers it in the global cancellation registry (`agno.run.cancel.register_run`), which allows `Agent.cancel_run(run_id)` to signal cancellation from another thread.
- Validates the input against `agent.input_schema` if one is set (`validate_input` in `agno/utils/agent.py`).
- Normalizes `pre_hooks` and `post_hooks`, wrapping `BaseGuardrail` instances into callables.
- Resolves `session_id` and `user_id`, then calls `agent.initialize_agent()` (`_init.initialize_agent`), which assigns IDs, instantiates the model from a string spec if needed, and wires managers.
- Wraps the raw input plus media into a `RunInput` and constructs the `RunContext`, the dataclass in `libs/agno/agno/run/base.py` that carries `run_id`, `session_id`, `user_id`, `session_state`, `dependencies`, `knowledge_filters`, `metadata`, `output_schema`, and a live reference to the message list for hooks.
- Reads or creates the `AgentSession` early so session-stored metadata can influence option resolution, then resolves all run options centrally via `resolve_run_options` (`_run_options.py`).
- Branches to `_run()` or `_run_stream()` depending on `stream`.

### 4.2 The `_run` pipeline

`_run()` in `agent/_run.py` is the synchronous non-streaming engine, and its docstring enumerates the pipeline explicitly.
The numbered steps, with the functions that implement them:

1. Read or create the session: `read_or_create_session` in `agent/_storage.py`, which loads the `AgentSession` from `agent.db` or builds a fresh one.
2. Update metadata and load session state: `update_metadata` and `load_session_state` merge the constructor `session_state`, the run's `session_state`, and the database copy (with `overwrite_db_session_state` controlling precedence).
3. Resolve dependencies: `resolve_run_dependencies` calls any callable values in `agent.dependencies` and stores results on the `RunContext`, so prompts and tools can consume them.
4. Execute pre-hooks: `execute_pre_hooks` in `agent/_hooks.py` runs guardrails and custom callables, with dependency-injected parameters (a hook declaring `run_input` or `session` in its signature receives them).
5. Determine tools: `agent.get_tools()` (`_tools.get_tools`) assembles user tools, toolkit expansions, knowledge search tools, memory tools, and default tools; `determine_tools_for_model` (`_tools.py`) then converts everything into `Function` objects and attaches run-scoped context (`func._run_context`, media references) to each.
6. Build messages: `get_run_messages` in `agent/_messages.py` produces a `RunMessages` object holding the system message, optional few-shot `additional_input`, history, and the user message (section 9 covers this in detail).
7. Kick off background work: `start_memory_future`, `start_learning_future`, and `start_cultural_knowledge_future` in `agent/_managers.py` submit memory extraction, learning extraction, and culture updates to a shared three-worker `ThreadPoolExecutor` (`agent.background_executor`), so they overlap with the main model call.
8. Reasoning: `handle_reasoning` in `agent/_response.py` delegates to `ReasoningManager` (`agno/reasoning/manager.py`), which either exploits a native reasoning model or runs a separate chain-of-thought agent for `reasoning_min_steps` to `reasoning_max_steps` steps, prepending the resulting analysis to the messages.
9. The model call: `call_model_with_fallback` (from `agno/models/fallback.py`) invokes `agent.model.response(...)`, falling through `fallback_models` on classified failures. This one call runs the entire tool-calling loop and returns only when the model produces a final answer, pauses for HITL, or hits a stop condition.
10. Post-processing: `generate_response_with_output_model` and `parse_response_with_parser_model` optionally run a second model to rewrite or parse the output; `update_run_response` merges the `ModelResponse` into the `RunOutput`.
11. HITL check: if any `ToolExecution` in `run_response.tools` `is_paused`, the run stops here via `handle_agent_run_paused`, which persists the session with `RunStatus.paused` and returns. The caller later resumes with `agent.continue_run(...)` (`continue_run_dispatch` in the same file), passing confirmed or externally executed tools.
12. Structured output conversion: `convert_response_to_structured_format` parses JSON into the `output_schema` Pydantic model when needed.
13. Post-hooks, then joining the background futures (`wait_for_open_threads`) and merging their token metrics into the run metrics.
14. Session summary: `SessionSummaryManager.create_session_summary` if `enable_session_summaries`.
15. Persistence: `cleanup_and_store` upserts the run into the session and the session into the database. The `checkpoint` field ("runs", "tool-batch", or the reserved "tools") controls whether persistence also happens mid-run: with "tool-batch", an `after_tool_results` callback built by `build_after_tool_results_callback` fires after every tool batch inside the model loop and checkpoints state.
16. Telemetry: `log_agent_telemetry` in `agent/_telemetry.py` posts the anonymous usage event.

Around all of this sits a retry loop (`agent.retries`, `delay_between_retries`, `exponential_backoff`) and a careful exception ladder: `RunCancelledException` and `KeyboardInterrupt` persist a cancelled run, `InputCheckError` and `OutputCheckError` persist an errored run with the guardrail message, and any other exception either triggers a retry or persists an errored run.
A `finally` block cancels still-pending background futures, disconnects connection-managed toolkits, and removes the run from the cancellation registry.
Note the granularity of `raise_if_cancelled(run_id)` calls sprinkled between steps; cancellation is cooperative and checked at every boundary.

### 4.3 The model loop

Step 9 above deserves its own trace, because agno's most consequential design choice is that the agentic loop lives in `Model.response()` in `libs/agno/agno/models/base.py`, not in the Agent.

`response()` is a `while True` loop.
Each iteration:

- Optionally compresses old tool-result messages via `CompressionManager.should_compress` and `compress` (`agno/compression/manager.py`).
- Calls `self._process_model_response`, which calls the provider-implemented `invoke()` (through `_invoke_with_retry`) and normalizes the raw SDK response into the `assistant_message` via `_parse_provider_response`.
- Appends the assistant message to `messages` and accumulates `MessageMetrics` into the run metrics.
- If the assistant message has no `tool_calls`, breaks: this is the termination condition. There is no finish tool; a plain assistant reply ends the run.
- Otherwise builds `FunctionCall` objects (`get_function_calls_to_run`), executes them through `run_function_calls`, appends the tool result messages (`format_function_call_results`), and loops.

Several break conditions interrupt the loop besides a plain answer: a tool with `stop_after_tool_call=True`, any tool execution flagged `requires_confirmation`, `requires_user_input`, or `external_execution_required` (the HITL pause path), and unresolved requirements propagated from member agents in a team.
A `tool_call_limit` is enforced not by refusing to call the model but by replacing over-limit calls with an error result message (`create_tool_call_limit_error_result`), letting the model see that it ran out of budget.

This placement means every provider automatically gets the full agentic behavior, and the Agent layer treats "one model response" as an atomic operation that may internally involve many API round trips.
The tradeoff is that `Model` is a heavyweight class (3,107 lines) with responsibilities beyond transport.

### 4.4 Streaming and resumption

`_run_stream()` is a parallel implementation of the same pipeline as a generator that yields `RunOutputEvent` objects at each stage, including intermediate content deltas from `response_stream()` on the model.
`arun` has four variants in `_run.py`: `_arun`, `_arun_stream`, `_arun_background` (returns immediately, runs in a task, pollable via the AgentOS API), and `_arun_background_stream`.
Paused runs resume through `continue_run_dispatch` / `acontinue_run_dispatch`, which rebuild messages via `get_continue_run_messages` (`_messages.py`), replay updated tools (confirmed, denied, or externally executed), and re-enter the model loop.
There is also checkpoint-based branching: `_truncate_run_to_checkpoint`, `_fork_run`, and `fork_session_dispatch` support regenerating from a checkpoint or forking an entire session into a new independent one.

## 5. The tool system

### 5.1 Why it looks the way it does

Agno wants three things from tools simultaneously: zero-ceremony registration (pass a plain function), rich policy per tool (confirmation, caching, stop conditions), and serializability (AgentOS must persist and rebuild agents from a database).
The result is a three-layer design: callables at the edge, `Function` as the canonical schema-plus-policy object, and `FunctionCall` as one bound invocation.

### 5.2 Definition and registration

The canonical object is `Function` in `libs/agno/agno/tools/function.py`, a Pydantic model holding `name`, `description`, `parameters` (a JSON Schema object), the `entrypoint` callable, and a policy surface: `requires_confirmation`, `requires_user_input` plus `user_input_fields`, `external_execution`, `approval_type`, `stop_after_tool_call`, `show_result`, `cache_results` with TTL, `pre_hook`, `post_hook`, and `tool_hooks`.

`Function.from_callable()` builds the JSON schema by reflection: type hints via `get_type_hints`, parameter descriptions parsed from the docstring with the `docstring-parser` library (`get_entrypoint_docstring`), and an optional `strict` mode that post-processes the schema for OpenAI strict function calling (`process_schema_for_strict`).
Certain parameter names are reserved and injected by the framework rather than exposed to the model: `agent`, `team`, `run_context`, `images`, `videos`, `audios`, `files`.
A tool that declares `run_context: RunContext` gets the live run context, which is how tools read and mutate `session_state`.

Users have three registration styles, all converging on `Function`:

- A bare function in `Agent(tools=[my_fn])`; conversion happens in `agent/_tools.py` during `determine_tools_for_model`.
- The `@tool` decorator (`libs/agno/agno/tools/decorator.py`), which accepts the full policy surface as keyword arguments and returns a `Function`.
- A `Toolkit` subclass (`libs/agno/agno/tools/toolkit.py`), the pattern used by all 141 built-ins. A toolkit registers a list of methods, supports `include_tools`/`exclude_tools` filtering, per-tool-name policy lists (`requires_confirmation_tools`, `stop_after_tool_call_tools`, `show_result_tools`), toolkit-level instructions injected into the system prompt, result caching, and a `_requires_connect` flag for connection-managed resources that the agent will `connect()` and `close()` around runs.

MCP servers are integrated as toolkits: `MCPTools` and `MultiMCPTools` in `libs/agno/agno/tools/mcp/` list a server's tools and wrap each as a `Function`, with transports for stdio, SSE, and streamable HTTP.

### 5.3 Execution

Execution is `FunctionCall.execute()` in `tools/function.py`.
The sequence: pre-hook, cache check, then either the plain entrypoint call or a nested middleware chain built from `tool_hooks` (`_build_nested_execution_chain`, an onion like Express middleware where each hook receives `name`, `func`, `args` and must call `func`), then post-hook in a `finally`.
Generators are handled specially so a tool can yield streaming content into the event stream.
The return value is a `FunctionExecutionResult` carrying status, result, and any `updated_session_state`.

Error philosophy: a tool exception does not crash the run.
`Model.run_function_call` catches it, marks the tool message with `tool_call_error=True`, and the error text goes back to the model as the tool result, giving the model a chance to self-correct.
Two control-flow exceptions escape on purpose (`libs/agno/agno/exceptions.py`): `RetryAgentRun` and `StopAgentRun`, both subclasses of `AgentRunException`, which a tool raises to force another model iteration with injected messages or to halt the run, respectively.

Concurrency differs by mode.
The sync path (`Model.run_function_calls`) executes tool calls sequentially.
The async path (`Model.arun_function_calls`) runs the batch concurrently with `asyncio.gather`, wrapping sync entrypoints appropriately.
If parallel tool execution matters to you, agno effectively requires the async API.

### 5.4 Human in the loop

HITL is a property of the tool, not an ad hoc prompt trick, and it is the most developed part of the tool system.
Four flavors exist, all short-circuiting in `run_function_calls` before execution:

- `requires_confirmation`: the run pauses; the caller shows the tool name and args to a human, sets `tool_execution.confirmed`, and calls `continue_run`.
- `requires_user_input` with `user_input_fields`: the model fills some arguments, the human fills the rest via a generated `UserInputField` schema.
- `external_execution`: the tool is executed by the caller's code outside the agent process (think: a client-side action), and the result is fed back on continuation.
- The `@approval` decorator (`libs/agno/agno/approval/decorator.py`) layers policy on top: `approval_type="required"` blocks, `"audit"` merely records an approval row in the database.

When any of these trigger, the model loop breaks, `RunRequirement` objects are attached to `run_response.requirements`, the run is persisted with `RunStatus.paused`, and the whole state round-trips through the database.
This is the biggest capability gap versus a single-process agent: pause and resume survive process restarts and can be driven over the AgentOS HTTP API.

Default tools deserve a mention: `agent/_default_tools.py` conditionally registers built-ins like `update_user_memory`, `get_chat_history`, `get_tool_call_history`, `search_knowledge` (agentic RAG), `update_session_state`, and `search_past_sessions`, each gated by an Agent flag.

## 6. The LLM provider abstraction

### 6.1 The contract

`Model` in `libs/agno/agno/models/base.py` is an ABC whose subclass contract is small relative to the class's size.
A provider implements:

- `invoke()` / `ainvoke()`: one non-streaming API call returning a `ModelResponse`.
- `invoke_stream()` / `ainvoke_stream()`: the streaming equivalents yielding `ModelResponse` deltas.
- `_parse_provider_response()` and `_parse_provider_response_delta()`: normalization from the provider SDK's types into agno's `ModelResponse`.

Everything else, the agentic loop, retry, tool schema formatting (`_format_tools`), metrics, response caching, and message role mapping, is inherited template-method machinery.
Capability flags such as `supports_native_structured_outputs` and `supports_json_schema_outputs` let the Agent decide between native structured output, JSON schema mode, and prompt-based JSON coercion.

`OpenAIChat` in `libs/agno/agno/models/openai/chat.py` is the reference implementation: dataclass fields mirror the Chat Completions request surface, `get_client()` lazily builds and caches an `openai.OpenAI` client, and `_get_client_params` resolves the API key from the environment with a typed `ModelAuthenticationError` on absence.
`OpenAILike` (`models/openai/like.py`, 31 lines) is the extension point for the long tail: any OpenAI-compatible vendor subclasses it and overrides `id`, `base_url`, and the API key source, which is how `together`, `fireworks`, `nvidia`, `openrouter`, and dozens of others are implemented in a file each.
Non-compatible providers (`anthropic/claude.py`, `google/`, `cohere/`) implement the full parse layer.

### 6.2 The registry

`libs/agno/agno/models/utils.py` holds a single `_PROVIDERS` table mapping a provider key to `(module, class_name, default_name, default_provider)`.
From this one table the code derives the construction registry used by the string syntax (`Agent(model="openai:gpt-5.4-mini")`) and the reverse indices used to rebuild a `Model` from its serialized `(provider, name)` pair when AgentOS loads an agent from the database.
A CI test, `test_every_model_subclass_is_registered`, statically discovers every concrete `Model` subclass and fails if one is missing from the table, which keeps the registry honest.

### 6.3 Failure handling

Retry logic is layered and classification-driven.
`_invoke_with_retry` retries `ModelProviderError` up to `model.retries` times with optional exponential backoff.
`ModelProviderError.classify()` re-types generic errors into `ModelRateLimitError` or `ContextWindowExceededError`, and `_is_retryable_error` refuses to retry client errors (400, 401, 403, 404, 413, 422) and context-window errors, including a defense-in-depth substring match against known context-window error patterns.
A separate mechanism, `retry_with_guidance`, retries certain known-fixable errors once with an extra instruction message appended.
Above all of that sits the fallback chain: `fallback_models` or a `FallbackConfig` (`models/fallback.py`) that can route specific error classes to specific alternate models, activated in `_run` via `call_model_with_fallback`.

One developer-experience touch worth stealing: `cache_response=True` on any model caches full responses (including streamed sequences) to disk keyed by a hash of messages and tools, which makes cookbook runs and tests fast and free during development.

## 7. Memory, knowledge, and state

Agno distinguishes three kinds of state with three different mechanisms, all ultimately persisted through `BaseDb`.

### 7.1 Session state and history

The conversation itself lives in `AgentSession` (`libs/agno/agno/session/agent.py`), which stores a list of complete `RunOutput` objects, not a flat message array.
History for a new run is reconstructed on demand: `session.get_messages(last_n_runs=...)` walks previous runs and re-extracts their messages, tagging each with `from_history=True`.
By default (`store_history_messages=False`) each run persists only its own messages, so storage grows linearly; the flag flips to quadratic storage in exchange for exact context inspection.
Context growth is managed by windowing (`num_history_runs`, `num_history_messages`, `max_tool_calls_from_history`), by optional session summaries (`SessionSummaryManager` in `session/summary.py`, which an agent can inject instead of raw history), and by `CompressionManager`, which summarizes old tool-result messages in place once a token threshold is hit.

Alongside messages, a session carries `session_state`, a plain dict that behaves like a scratchpad shared across runs.
It is merged from constructor defaults, per-run arguments, and the database copy in `load_session_state` (`agent/_storage.py`); tools mutate it through their `run_context` parameter; `enable_agentic_state` gives the model an `update_session_state` tool; and `resolve_in_context=True` lets prompts template against it with `{variable}` syntax through `SafeFormatter` (`agno/utils/safe_formatter.py`).

### 7.2 User memory

Long-term memory is `MemoryManager` in `libs/agno/agno/memory/manager.py`, and it is LLM-driven rather than heuristic.
`create_user_memories` runs a dedicated model invocation whose tools are `add_memory`, `update_memory`, and `delete_memory` closures over the database (`_get_db_tools`), so the model itself decides what is memorable and performs CRUD directly.
Memories are `UserMemory` rows keyed by `user_id`, with topics.
Two integration modes exist: `update_memory_on_run=True` extracts memories automatically after each run (in the background thread pool, overlapping the main model call), while `enable_agentic_memory=True` gives the agent an `update_user_memory` tool and defers to it.
Retrieval is either wholesale injection into the system prompt (`add_memories_to_context`, wrapped in `<memories_from_previous_interactions>` tags) or on-demand search (`search_user_memories` supports semantic, agentic, and recency strategies).

Two experimental layers extend the same idea: `CultureManager` (`agno/culture/manager.py`) maintains "cultural knowledge" shared across agents rather than per user, and `LearningMachine` (`agno/learn/machine.py`) runs a background learning loop that extracts reusable lessons from runs and folds them into future context.

### 7.3 Knowledge and RAG

The RAG stack has a clean separation of concerns under `libs/agno/agno/knowledge/`:

- `Reader` subclasses (`knowledge/reader/`) turn a source (PDF, URL, CSV, markdown, and many more, resolved by `ReaderFactory`) into `Document` objects.
- Chunking strategies (`knowledge/chunking/`) split documents.
- `Embedder` implementations (`knowledge/embedder/`) vectorize them.
- A `VectorDb` (`agno/vectordb/base.py`) stores and searches vectors, with 19 backends from `pgvector` to `lancedb`; `insert`, `upsert`, and `search` (with filters) are the core interface.
- Optional rerankers (`knowledge/reranker/`) reorder results.
- `Knowledge` (`knowledge/knowledge.py`) orchestrates the pipeline and tracks content metadata in a `contents_db`.

Retrieval reaches the agent in two modes, and the distinction matters.
Classic RAG: `add_knowledge_to_context=True` retrieves against the user message and stuffs references into the prompt.
Agentic RAG (the default when knowledge is present): `search_knowledge=True` registers a `search_knowledge` tool (built in `agent/_default_tools.py` by `create_knowledge_search_tool`), and the model decides when and what to search, optionally choosing metadata filters itself when `enable_agentic_knowledge_filters=True`.
The `KnowledgeProtocol` (`knowledge/protocol.py`) is worth noting for its minimalism: any object with `build_context()`, `get_tools()`, and `aget_tools()` can serve as an agent's knowledge base, so custom retrieval stacks plug in without inheriting anything.

## 8. Multi-agent: teams, workflows, and AgentOS

Agno offers two composition models with opposite control philosophies, plus a runtime that hosts both.

### 8.1 Teams

A `Team` (`libs/agno/agno/team/team.py`) is a leader model plus a list of members (agents or nested teams).
The structural insight is that delegation is just a tool call: the leader's model sees a `delegate_task_to_member(member_id, task)` function (defined in `team/_default_tools.py`), and calling it runs the member agent's full `run()` with the same `session_id`, a copied `session_state`, and the member's own tools and model.
Member events stream back through the leader's event stream with `parent_run_id` links, and cancellation cascades from leader to members through the run registry.

`TeamMode` (`team/mode.py`) selects the coordination pattern:

- `coordinate` (default): the leader picks members, crafts task descriptions, and synthesizes the responses.
- `route`: the leader routes to one specialist and returns that member's response directly, skipping synthesis.
- `broadcast`: the same task goes to all members simultaneously.
- `tasks`: the most autonomous mode; `team/_task_tools.py` gives the leader a shared task board (`create_task`, `update_task_status`, `execute_task`, `execute_tasks_parallel`, `mark_all_complete`) and it loops until all tasks are complete, delegating each to a member, including parallel fan-out.

Teams reuse the entire agent machinery: `team/` mirrors `agent/` module for module (`_run.py`, `_messages.py`, `_tools.py`, and so on), and `TeamRunOutput` mirrors `RunOutput`.
Member HITL requirements propagate upward, so a member pausing for confirmation pauses the team run.

### 8.2 Workflows

Where teams are model-driven, `Workflow` (`libs/agno/agno/workflow/workflow.py`) is programmer-driven.
A workflow is a list of steps executed deterministically, where each `Step` (`workflow/step.py`) wraps exactly one executor: an `Agent`, a `Team`, a plain Python function, or a nested `Workflow`.
Composition primitives cover control flow: `Steps` (sequence), `Parallel`, `Loop`, `Condition`, and `Router` (dynamic branching), all in `workflow/`; `workflow/cel.py` adds CEL expression evaluation for conditions.
Data flows through `StepInput` and `StepOutput` (`workflow/types.py`), with each step seeing prior outputs.

Workflow steps carry their own HITL and failure policy, richer than the agent-level one: `requires_confirmation` with `on_reject` (skip or cancel), `requires_user_input` with a field schema, `requires_output_review` (pause after execution for a human to approve the output, optionally conditional on the output), `on_error` (fail, skip, or pause for a human decision), `hitl_timeout` with `on_timeout`, and `max_retries` per step.
Workflow sessions persist to the same database via `WorkflowSession`.

The `.cursorrules` file states the intended decision rule: a single agent for most cases, a team when multiple specialists must autonomously coordinate, a workflow when you need programmatic control over execution order.

### 8.3 AgentOS

`AgentOS` (`libs/agno/agno/os/app.py`) turns declared components into a FastAPI application: you construct `AgentOS(agents=[...], teams=[...], workflows=[...], db=...)` and get an app exposing run endpoints with SSE streaming, websocket channels, and CRUD routers for sessions, memory, knowledge, evals, metrics, traces, schedules, and approvals (`os/routers/`).
Auth is JWT-based with scope checks (`os/auth.py`, `os/scopes.py`).
Interfaces under `os/interfaces/` adapt the same agents to Slack, WhatsApp, Telegram, A2A, and AG-UI protocols.
A cron scheduler (`agno/scheduler/`) persists schedules in the database and claims due jobs with worker locks.
AgentOS can also expose the platform itself as an MCP server (`os/mcp.py`), and it rebuilds components from database-stored configuration via the `Registry` and factory modules, which is why `to_dict`/`from_dict` serialization discipline appears throughout the codebase.

## 9. How prompts are constructed

Agno's system prompt is assembled, not written.
The assembly lives in `get_system_message()` in `libs/agno/agno/agent/_messages.py`, and reading its numbered branches is the fastest way to understand what an agno agent actually sees.

The precedence rules first: if `agent.system_message` is set (string, `Message`, or callable), it is used verbatim, skipping assembly entirely; if `build_context=False`, there is no system message at all.
Otherwise the default builder concatenates, in order:

1. `description`, as a plain leading paragraph.
2. `role`, wrapped in `<your_role>` tags (used mainly for team members).
3. `instructions` (string, list, or callable), bulleted if plural, optionally wrapped in `<instructions>` tags.
4. Model-contributed instructions (`model.get_instructions_for_model()`), which lets a provider inject model-specific guidance.
5. `<additional_information>`: markdown formatting instructions, the current datetime (with optional timezone), the agent's location, and the agent's name, each gated by a flag such as `add_datetime_to_context`.
6. Tool instructions collected from toolkits that set `add_instructions=True`.
7. `<expected_output>` and `additional_context`.
8. Skills snippets (`agent.skills.get_system_prompt_snippet()`).
9. User memories in `<memories_from_previous_interactions>` tags, followed by hedging text telling the model to prefer current conversation over stale memories, plus tool usage guidance when agentic memory is on.
10. Cultural knowledge in `<cultural_knowledge>` tags, with similar guidance.
11. The session summary in `<summary_of_previous_interactions>` tags.
12. Learnings from the `LearningMachine`.
13. Knowledge search instructions from `knowledge.build_context()`.
14. A model-contributed system message (`model.get_system_message_for_model()`).
15. A JSON output prompt describing the `output_schema`, only when the model cannot enforce the schema natively.
16. The raw `session_state` dict in `<session_state>` tags when requested.

Throughout, `resolve_in_context=True` runs the accumulating string through `format_message_with_state_variables`, substituting `{key}` references from session state, dependencies, and metadata using `SafeFormatter`, which tolerates missing keys instead of raising.

The full message list is then assembled by `get_run_messages()` (same file): system message, then `additional_input` few-shot messages, then deep-copied history messages tagged `from_history=True` (with an optional cap on how many historical tool-call pairs survive, via `filter_tool_calls`), then the user message.
`get_user_message()` handles input polymorphism: strings pass through, dicts and Pydantic models are serialized to JSON, `Message` lists are appended directly, and media attaches to the user message.
The observation for prompt debugging: nothing is hidden, and one breakpoint in `get_run_messages` shows the exact request.

## 10. Error handling and guardrails

The exception taxonomy in `libs/agno/agno/exceptions.py` encodes the error philosophy.
There are three distinct audiences for failures, each with its own types.

Failures the model should see: tool exceptions become `tool_call_error` messages fed back into the loop, and `RetryAgentRun` / `StopAgentRun` let tool authors steer the loop deliberately.

Failures the framework should route: `ModelProviderError` and its subclasses (`ModelRateLimitError`, `ContextWindowExceededError`, `ModelAuthenticationError`) drive the retry, no-retry, and fallback-model decisions described in section 6.3; agent-level retries wrap the whole pipeline for everything else.

Failures the caller should see: `InputCheckError` and `OutputCheckError`, raised by guardrails, carry a `CheckTrigger` enum value (`PROMPT_INJECTION`, `PII_DETECTED`, `OFF_TOPIC`, and so on) and terminate the run with `RunStatus.error` while still persisting it.

Guardrails are intentionally simple: `BaseGuardrail` (`guardrails/base.py`) defines `check(run_input)` and `async_check(run_input)`, and instances passed to `pre_hooks` run before anything reaches the model.
The built-ins are honest about their depth.
`PromptInjectionGuardrail` (`guardrails/prompt_injection.py`) is a lowercase substring match against a list of about seventeen phrases like "ignore previous instructions"; it will not stop a determined attacker and does not attempt to sanitize tool outputs, only user input.
`PIIDetectionGuardrail` (`guardrails/pii.py`) is regex-based (SSN, credit card, email, phone, plus custom patterns) and can mask matches in place instead of rejecting.
`OpenAIModerationGuardrail` calls the moderation API.
Output-side checks run in `post_hooks` and raise `OutputCheckError`.
Notably absent is any framing of tool results as untrusted content; agno's defense against tool-borne injection is human confirmation on dangerous tools, not prompt-level isolation.
There is one filesystem-specific protection: `PathSecurityError` and `safe_join_relative_path` (`agno/utils/path_safety.py`) give path-jail behavior to toolkits that opt in, such as the file toolkit.

Cancellation is a first-class error path: a global registry in `agno/run/cancel.py` maps run IDs to cancellation flags, `raise_if_cancelled` checks it at every pipeline boundary, teams cascade cancellation to member runs, and cancelled runs persist with partial output rather than vanishing.

## 11. Observability and telemetry

There are four distinct layers, and it helps to keep them separate.

Logging: `debug_mode=True` (or `AGNO_DEBUG`) switches on rich console logging of every message, tool call, and metric via `agno/utils/log.py`, with two verbosity levels.

Metrics: every assistant `Message` accumulates `MessageMetrics` (input, output, and total tokens, duration, time to first token, provider-specific details), which roll up into `RunMetrics` on the `RunOutput` and `SessionMetrics` on the session (`agno/models/metrics.py`, `agno/metrics.py`).
Background memory and learning model calls merge their token usage into the same run metrics, so accounting is complete.
Notably, there is no money cost calculation in the core library; you get tokens, not dollars.

Tracing: `setup_tracing(db=...)` in `libs/agno/agno/tracing/setup.py` installs an OpenTelemetry `TracerProvider` with the `openinference-instrumentation-agno` instrumentor, so agent runs, model calls, tool executions, team coordination, and workflow steps become spans automatically.
The interesting part is the exporter: `DatabaseSpanExporter` (`tracing/exporter.py`) writes spans into your own agno database as `Trace` and `Span` rows (`tracing/schemas.py`, tables defined on `BaseDb`), where the AgentOS traces router and UI query them.
Standard OTLP export to Langfuse, Arize Phoenix, Weave, or OpenLIT is supported through optional extras in `pyproject.toml`.

Product telemetry: one POST per run to agno's API (`agno/api/`), with the payload built by `get_telemetry_data` in `agent/_telemetry.py`: agent ID, model provider and ID, database class name, and boolean feature flags, never prompts or outputs.
`telemetry=False` on the component or `AGNO_TELEMETRY=false` disables it, and failures are swallowed with a debug log.

Related but distinct: `store_events=True` persists the full event stream onto the `RunOutput` itself, which gives replayable run histories without OTel.

## 12. Testing approach and dev setup

The test suite lives in `libs/agno/tests/` with three tiers.
`tests/unit/` (the bulk of the 844 test files) runs without network access and mirrors the source tree: `unit/agent/`, `unit/models/`, `unit/tools/`, `unit/db/`, `unit/workflow/`, and so on.
`tests/integration/` exercises real providers, databases, and vector stores, and needs API keys and services (a helper script `cookbook/scripts/run_pgvector.sh` starts Postgres with pgvector in Docker).
`tests/system/` covers end-to-end AgentOS behavior.

Tooling is uv-based.
`./scripts/dev_setup.sh` creates `.venv` with `agno` and `agnoctl` installed editable plus the dev extra (pytest 9, pytest-asyncio, pytest-cov, pytest-mock, mypy, ruff pinned to exact versions).
`./scripts/format.sh` runs ruff format and lint; `./scripts/validate.sh` runs mypy; `./scripts/test.sh` runs the suite with coverage.
A second environment, `.venvs/demo` from `./scripts/demo_setup.sh`, carries all optional dependencies for running cookbooks.

Two cultural points stand out.
First, the cookbook is treated as a test surface: maintainers (and their coding agents, per `CLAUDE.md`) are expected to run cookbook files against real models and record results in per-folder `TEST_LOG.md` files.
Second, CI enforces structural invariants with tests like `test_every_model_subclass_is_registered`, which keeps the provider registry complete by static discovery, a pattern worth copying for any plugin registry.
Supported Python is 3.9 through 3.13, which constrains the codebase to older typing idioms (`Optional[X]`, `Union`, no PEP 695).

## 13. Comparison: agno versus baby-agent

This section compares agno against Kit's baby-agent on philosophy and mechanics, and ends with concrete borrowing candidates in both directions.
The comparison is fair only if the goals are stated first: baby-agent is an educational minimal coding agent that optimizes for legibility of the whole system; agno is a commercial-backed platform that optimizes for breadth of production concerns.
One is a glass box, the other is a warehouse.

### 13.1 Where the loop lives

Baby-agent puts the driver loop in `agent.py`: the loop calls `create_completion` in `llm.py`, executes tools from `tools.py`, and decides termination itself via an explicit `finish` tool, with `tool_choice` forcing a final `finish` when the budget runs out.
Agno inverts this: `Agent` prepares context and hands the entire multi-turn tool loop to `Model.response()` in `models/base.py`, and termination is implicit (an assistant message without tool calls ends the run).
The explicit finish protocol is the better design for a coding agent, because it forces the model to commit to a structured final answer and gives the harness a place to demand a summary.
Agno compensates with `stop_after_tool_call` flags and `tool_call_limit`, but a model that keeps chatting never terminates cleanly; there is no forced-finish mechanism equivalent to baby-agent's `tool_choice` endgame.
The cost of baby-agent's design is that the loop is coupled to one provider's message shape; agno's placement buys provider generality at the price of a 3,100-line base class.

### 13.2 Tools and safety posture

Baby-agent hand-writes JSON schemas in `tools.py`; agno generates them by reflection in `Function.from_callable` from type hints and docstrings.
Reflection wins on ergonomics and consistency at 141 toolkits; hand-written schemas win on exactness for a small, security-sensitive set.
On execution policy the philosophies diverge sharply.
Baby-agent's security model is preventive and layered: a working-directory path jail on file tools, a shell allowlist with shell-operator rejection, a human approval gate for arbitrary code, timeouts, and `wrap_untrusted` framing of tool output to blunt prompt injection.
Agno's model is largely trust-plus-oversight: toolkits execute what the model asks, and safety comes from per-tool HITL confirmation, the approval audit trail, and optional input guardrails.
Agno has nothing like `wrap_untrusted`; tool results enter the context verbatim, and its `PromptInjectionGuardrail` only scans user input with a keyword list.
For a coding agent operating on a real machine, baby-agent's posture is stronger per tool; agno's is stronger per organization (approvals are persisted, auditable, and enforceable over an API).

### 13.3 Context, memory, and state

Baby-agent's `context.py` does LLM-summary compaction that preserves the tool-call protocol invariant, and folds `remember` memories into the system prompt.
Agno never compacts the live transcript that way; instead it reconstructs bounded history from stored runs (`num_history_runs`), optionally swaps history for an LLM-written session summary, and compresses old tool results in place via `CompressionManager`.
The tool-result compression idea composes well with baby-agent's compaction and targets the actual bulk in coding sessions.
Agno's memory subsystem is a superset of `remember`: memories are structured rows with CRUD performed by a model holding database tools, extracted concurrently with the main run in a thread pool.
The background-extraction trick is directly portable to baby-agent's architecture and would hide memory latency entirely.

### 13.4 Storage and observability

Both projects landed on the same instinct: own the data, put runs in SQLite, and build a dashboard on top.
Baby-agent's `store.py` (a `Store` protocol with JSON and WAL-mode SQLite backends, runs/events/memory tables tagged by project) is structurally a miniature of agno's `BaseDb` with its 17 backends, and the Streamlit dashboard is a miniature AgentOS UI.
For tracing, baby-agent's `tracing.py` observer (Recorder fanning out to JsonlSink and CostAggregator) is bespoke; agno standardized on OpenTelemetry spans exported to the database.
The OTel choice buys compatibility with Langfuse and friends for free, and is the direction to grow toward if baby-agent's traces ever need third-party tooling.
The reverse gap is notable: baby-agent computes dollar cost from per-model pricing in `config.py`; agno stops at token counts.

### 13.5 Errors, evals, and testing

Baby-agent's `ToolError` (model-correctable failures fed back as tool results) matches agno's `tool_call_error` message convention exactly; both frameworks independently converged on "let the model see its mistakes".
Agno adds two refinements worth noting: `RetryAgentRun`/`StopAgentRun` as deliberate control-flow exceptions available to tool authors, and, in the model layer, classification of provider errors into retryable versus non-retryable with a dedicated `ContextWindowExceededError` fast path.
Baby-agent's retry/backoff in `llm.py` retries transient API errors but does not classify; adopting the non-retryable set (400/401/403/404/413/422 plus context-window patterns) is a cheap robustness win.
On evals, the designs rhyme: baby-agent's harness (subprocess per trial, deterministic checkers plus LLM-as-judge) corresponds to agno's `AccuracyEval` (LLM judge scoring 1 to 10 with rubric), `ReliabilityEval` (asserting expected tool calls, a pattern baby-agent's deterministic checkers could adopt as a named concept), and `PerformanceEval` (latency and memory).
Agno persists eval runs in the database next to sessions, which closes the loop between production traces and eval sets.

### 13.6 What Kit could borrow, concretely

- Pause and resume as serialized state. Agno's `RunRequirement` plus `RunStatus.paused` plus `continue_run` turns baby-agent's blocking `ask_user`/approval gate into a durable state machine that survives process restarts. This is the single highest-value idea in the codebase for baby-agent, and it composes with the existing Store: persist the pending tool call, exit, resume with `--resume RUN_ID` supplying the decision.
- Non-retryable error classification in `llm.py`, per section 13.5.
- Disk-level response caching keyed by request hash (`Model.cache_response`) for cheap deterministic test and eval reruns.
- Background memory extraction overlapping the main model call.
- Tool-result compression as a complement to full-history compaction.
- The registry-completeness test pattern (`test_every_model_subclass_is_registered`) applied to baby-agent's tool definitions and checker registry.
- A typed event stream. Even without streaming output, emitting `RunEvent`-shaped records would unify the tracing sink format with a future UI.
- Session forking (`fork_session`) for exploring alternative continuations of a recorded run, which fits neatly on top of baby-agent's runs/events tables.

### 13.7 What baby-agent does better

- Security-by-construction on the shell and filesystem tools, and `wrap_untrusted` framing of tool output; agno has no equivalent and would benefit from one.
- Explicit termination via the finish tool with a forced `tool_choice` endgame and per-invocation token budgets; agno's budget controls are coarser.
- Cost accounting in dollars, aggregated per run by the tracing layer.
- Comprehensibility: one person can hold all of baby-agent in their head, which is the point, and no agno feature justifies giving that up wholesale.

## 14. Contributor's guide

This section condenses `CONTRIBUTING.md`, the repo's agent-instruction files, and gotchas visible from the source.

### 14.1 Environment setup

1. Fork and clone the repo; ensure `uv` is installed (`uv --version`).
2. Run `./scripts/dev_setup.sh` from the repo root. It creates `.venv`, installs `agnoctl` and `agno` editable with the dev extra, and wires up formatting and validation.
3. Activate with `source .venv/bin/activate`; from then on use `uv pip install` for anything extra.
4. For cookbook work, additionally run `./scripts/demo_setup.sh` to create `.venvs/demo`, and start service dependencies with helpers like `./cookbook/scripts/run_pgvector.sh`.
5. Before any PR: `./scripts/format.sh` (ruff) and `./scripts/validate.sh` (mypy) must pass, then `./scripts/test.sh` or targeted `pytest libs/agno/tests/unit/...` runs.

A fresh-clone gotcha: `CLAUDE.md` references `specs/` and `docs/` directories that are symlinks to private, non-public locations.
You cannot create them, and nothing in the public build needs them; ignore the missing symlinks.

### 14.2 PR mechanics

PR titles must start with a bracketed type tag: `[feat]`, `[fix]`, `[cookbook]`, `[test]`, `[refactor]`, `[chore]`, `[style]`, `[revert]`, or `[release]`; a lint workflow enforces this.
Reference the issue with `fixes #N`.
Do not open a PR for an issue assigned to someone else without maintainer confirmation, and search open PRs for duplicates first.
Entirely AI-generated PRs must be disclosed in the template and are held to the full quality bar (tests, CI, demonstrated understanding); low-effort ones are closed without review.

### 14.3 Where tests live and how to add them

Unit tests mirror the source layout under `libs/agno/tests/unit/`; find the directory matching your module (`unit/tools/` for a toolkit, `unit/models/` for a provider, `unit/vectordb/` for a vector store) and follow the neighboring style.
Integration tests under `libs/agno/tests/integration/` are organized the same way and gated on credentials.
Provider-SDK-heavy test dependencies are installed by `./scripts/test_setup.sh` rather than the base dev setup.

### 14.4 Realistic first contributions

The maintainers explicitly document three contribution recipes, which are the lowest-friction entry points:

- A new toolkit: subclass `Toolkit` in a new `libs/agno/agno/tools/<name>.py`, register methods via the constructor's `tools` list, follow `tools/youtube.py` (simple) or `tools/serpapi_tools.py` (API-key handling), and add a cookbook recipe under `cookbook/91_tools/`.
- A new model provider: if the vendor is OpenAI-compatible, subclass `OpenAILike` following `models/together/together.py`; otherwise study `models/anthropic/claude.py`. Then add exactly one row to the `_PROVIDERS` table in `libs/agno/agno/models/utils.py` (the CI registration test will fail if you forget), and add examples under `cookbook/90_models/<provider>/` showing both class and string syntax.
- A new vector database: implement the `VectorDb` interface from `libs/agno/agno/vectordb/base.py` in a new subdirectory, using `vectordb/pgvector/pgvector.py` as the reference, plus a cookbook recipe under `cookbook/07_knowledge/vector_db/`.

Beyond those, good first issues cluster around cookbook maintenance (running examples and fixing drift, updating `TEST_LOG.md`), docstring and type fixes surfaced by mypy, and adding unit tests to under-covered toolkit modules.

### 14.5 Gotchas a newcomer will hit

- The facade layout: behavior you are looking for is never in `agent.py`, `team.py`, or `workflow.py`; grep the sibling underscore modules, especially `_run.py` and `_messages.py`.
- Sync/async duplication: almost every change must be made in both the sync and async implementation, and in the streaming variant as well; a fix applied only to `_run` will silently miss `_arun`, `_run_stream`, and `_arun_stream`.
- Optional dependencies: provider and toolkit modules import their SDKs inside try/except or at call time; never add a hard top-level import of an optional package, or you will break `import agno` for everyone (the `os/app.py` fastmcp import pattern shows the accepted style).
- Reserved tool parameter names (`agent`, `run_context`, `images`, and friends) are injected by the framework; naming an ordinary tool argument one of these produces confusing behavior.
- Serialization discipline: AgentOS rebuilds components from the database, so new fields on `Agent`, `Model`, `Function`, or run types often need corresponding `to_dict`/`from_dict` handling and sometimes a migration under `libs/agno/migrations/`.
- Python 3.9 compatibility rules out modern typing syntax that mypy will otherwise accept locally on newer interpreters.
- Product telemetry defaults on; set `AGNO_TELEMETRY=false` in your dev shell if you do not want your local runs counted.
- Pinned tool versions: ruff and mypy are pinned exactly in the dev extra, so run them from `.venv` rather than global installs to match CI.

## 15. Closing assessment

Agno is best understood as three good ideas executed at industrial scale: put the agentic loop behind the model abstraction so every provider gets it, make every production concern a declarative flag backed by a database you own, and treat pause/resume as serialized state rather than a blocked thread.
The cost is sheer mass: a 6,000-line run module, hundred-field dataclasses, and sync/async/streaming triplication mean that reading agno is a project, not an afternoon.
For baby-agent, the highest-leverage imports are the durable HITL state machine, error classification, background memory extraction, and response caching; the things worth defending are the finish protocol, the security posture of the tools, and the fact that the whole system fits in one head.
