# CrewAI: A Deep Technical Tour

This document is a code-level study of the CrewAI framework (https://github.com/crewaiinc/crewai), written for an engineer who has already built a minimal coding agent from scratch.
It was produced against the repository at version 1.15.4 (HEAD commit `69c0308f`, July 2026).
All paths below are relative to the repository root unless stated otherwise.
The core library lives under `lib/crewai/src/crewai/`, so a path like `crewai/crew.py` means `lib/crewai/src/crewai/crew.py`.

## 1. What CrewAI is and the problem it solves

CrewAI is an open-source Python framework for building multi-agent LLM systems.
Its founding bet is that many real automations decompose naturally into a team metaphor: several specialized agents, each with a role, collaborating on a sequence of tasks.
Where your baby-agent is one loop around one model with one toolbox, CrewAI is a factory for many loops, plus the orchestration, memory, knowledge, provider abstraction, and observability layers that teams reach for once they run agents in production.

The problem it solves is not "call an LLM with tools", which any 300-line script can do.
The problem is everything around that call once you have five agents, twelve tasks, three model providers, retries, guardrails, token accounting, resumable state, and a support engineer who needs to see what happened.
CrewAI's answer is two complementary programming models:

- **Crews**: autonomous, role-playing agents executing a task list under a process (sequential or hierarchical), optimized for emergent collaboration.
- **Flows**: explicit, event-driven workflows written as decorated Python methods over typed state, optimized for deterministic control.

The README frames this as "autonomy through Crews, precision through Flows", and the two are literally composable: a Flow step can kick off a Crew, and, in the current architecture, the default agent execution engine is itself implemented as a Flow.
The company monetizes a control plane (CrewAI AMP) on top; the open-source repo contains hooks for that platform (tracing listeners, a `plus_api` client, enterprise no-op placeholders), which is useful to know when you hit a class that seems to do nothing.

## 2. The core mental model

The framework's ontology has five nouns, and it helps to fix their relationships before reading any code.

An **Agent** is a persona plus an LLM plus tools.
It is configured declaratively with three prompt-bearing strings: `role`, `goal`, and `backstory`.
It does not decide what work to do; it is handed work.

A **Task** is a unit of work: a `description`, an `expected_output`, an optional assigned `agent`, optional tools, optional structured output schema, and optional guardrails.
Tasks are the unit of orchestration, retry, and output capture.

A **Crew** is the container: a list of agents, a list of tasks, and a `Process` that dictates ordering and assignment.
`Crew.kickoff()` is the entry point that runs everything and returns a `CrewOutput`.

A **Process** (`crewai/process.py`) is a tiny enum with two live values, `sequential` and `hierarchical`, and a commented-out `consensual` that has been a TODO for years.
The enum is small but it selects genuinely different execution topologies inside `Crew`.

A **Flow** (`crewai/flow/`) is the second programming model: a class whose methods are wired into a dependency graph with `@start`, `@listen`, and `@router` decorators, executing over a shared, typed, persistable state object.

The key insight for reading the code is that Crews are the older, higher-level, "agentic" surface, while Flows are the newer, lower-level execution substrate.
The framework is visibly mid-migration: `Crew` inherits from `FlowTrackable`, memory recall is implemented as a Flow, and the default agent executor is a Flow subclass.
When you see two implementations of the same idea (for example `CrewAgentExecutor` and the experimental `AgentExecutor`), the Flow-based one is the strategic direction.

## 3. Repository structure walkthrough

The repo became a uv workspace monorepo.
The root `pyproject.toml` defines the workspace, dev dependencies, and an unusually strict ruff and mypy configuration.
`AGENTS.md` at the root gives instructions to AI coding agents (this repo expects LLM contributors and legislates for them).

The packages under `lib/` are:

- `lib/crewai/`: the core framework, importable as `crewai`.
  This is where nearly everything in this document lives.
- `lib/crewai-core/`: importable as `crewai_core`, a small shared-plumbing package: auth and token management (`token_manager.py`), settings, `plus_api.py` (client for the commercial platform), `printer.py`, paths, and version helpers.
  Both the framework and the CLI depend on it, which breaks what would otherwise be a dependency cycle.
- `lib/cli/`: the `crewai` command-line tool, importable as `crewai_cli`.
  The old `crewai.cli` import path still works via an import-hook shim in `lib/crewai/src/crewai/cli/__init__.py` that rewrites `crewai.cli.X` to `crewai_cli.X` with a deprecation warning.
  That shim is a nice trick to study if you ever split a package.
- `lib/crewai-tools/`: the tool ecosystem, importable as `crewai_tools`.
  It contains roughly 79 tool integration directories under `src/crewai_tools/tools/` (search APIs, scrapers, vector stores, sandboxes, RAG tools), plus adapters and a `tool.specs.json` generator.
- `lib/crewai-files/`: file input handling (`crewai_files`), with resolution, processing, caching, and per-provider uploaders for multimodal file support.
- `lib/devtools/`: internal release tooling (docs freezing, changelog automation).

Inside `lib/crewai/src/crewai/`, the modules you will actually read are:

- `crew.py` (2,436 lines): the `Crew` class and both process implementations.
- `task.py` (1,519 lines): the `Task` class, guardrail invocation, output export.
- `agent/core.py` (1,999 lines): the `Agent` class.
- `agents/`: agent execution machinery: `crew_agent_executor.py` (legacy executor), `parser.py` (ReAct parsing), `step_executor.py` and `planner_observer.py` (plan-and-execute machinery), `agent_builder/base_agent.py` (the `BaseAgent` ABC), `cache/` (tool result cache).
- `experimental/agent_executor.py`: the new default `AgentExecutor`, a Flow.
- `lite_agent.py`: `LiteAgent`, a deprecated lightweight agent kept for compatibility; `Agent.kickoff()` replaced it.
- `llm.py` and `llms/`: the provider layer; native SDK providers under `llms/providers/{openai,anthropic,azure,bedrock,gemini,openai_compatible,snowflake}/`.
- `tools/`: `base_tool.py`, `structured_tool.py`, `tool_usage.py`, delegation tools under `agent_tools/`.
- `memory/`: the unified memory system: `unified_memory.py`, `recall_flow.py`, `encoding_flow.py`, `analyze.py`, storage backends under `storage/` (LanceDB default, Qdrant edge).
- `knowledge/`: RAG-style knowledge: `knowledge.py`, `source/` (PDF, CSV, Excel, JSON, text, Docling), `storage/`.
- `rag/`: shared embedding and vector-store infrastructure (ChromaDB, Qdrant) used by knowledge.
- `flow/`: the Flow framework: `dsl/` (decorators), `runtime/__init__.py` (the 3,721-line engine), `flow_definition.py` (serializable graph contract), `persistence/` (SQLite state persistence), `visualization/` (HTML plots).
- `events/`: the typed event bus (`event_bus.py`), event type modules under `types/`, console listener (`event_listener.py`), and platform trace listeners under `listeners/tracing/`.
- `telemetry/`: anonymous OpenTelemetry-based product telemetry.
- `hooks/`: user-facing interception points (before and after LLM calls, tool calls, kickoff phases).
- `project/`: the `@CrewBase`, `@agent`, `@task`, `@crew` decorator layer that binds YAML config files to code.
- `utilities/`: the grab-bag that actually runs the show: `prompts.py`, `agent_utils.py`, `tool_utils.py`, `converter.py`, `planning_handler.py`, `reasoning_handler.py`, `rpm_controller.py`, `i18n.py`, `streaming.py`, and more.
- `translations/en.json`: every built-in prompt string in the framework.
- `security/`: deterministic `Fingerprint` identities for agents and crews.
- `state/`: checkpointing (`checkpoint_config.py`, runtime snapshot and restore).
- `a2a/`, `mcp/`, `skills/`, `knowledge/`, `experimental/evaluation/`: agent-to-agent delegation, MCP client support, SKILL.md-style skills, and eval harness.

Documentation lives in `docs/` as a Mintlify site.
`docs/edge/en/` is the living documentation; `docs/v1.x.y/` directories are frozen release snapshots managed by devtools, and contributors must not touch them.
The conceptual pages under `docs/edge/en/concepts/` (agents, tasks, crews, processes, flows, memory, knowledge, tools) are accurate against the code and worth reading alongside this document.

## 4. Key abstractions in code

### Agent

`crewai/agent/core.py` defines `class Agent(BaseAgent)`.
`BaseAgent` (`crewai/agents/agent_builder/base_agent.py`) is an abstract Pydantic model built by an `AgentMeta` metaclass; it owns identity (`id`, deterministic `Fingerprint`), the tools list, RPM control, cache wiring, and the `execute_task` contract.
`Agent` layers on the operational surface, and its field list is a map of the framework's feature set: `llm` and `function_calling_llm` (the latter deprecated), `max_iter`, `max_execution_time`, `max_retry_limit`, `respect_context_window`, `allow_delegation`, `multimodal` (deprecated), `inject_date`, `planning` and `planning_config`, `reasoning` (deprecated in favor of planning), `knowledge_sources` and `embedder`, `guardrail` and `guardrail_max_retries`, `a2a` (remote agent delegation config), `apps` (hosted platform tools), `mcps` (MCP server refs), and `executor_class`.

Two details are worth pausing on.
First, `post_init_setup` calls `create_llm(self.llm)` so a bare string like `"gpt-4o"` becomes a concrete LLM object at validation time; strings are legal everywhere an LLM is accepted.
Second, `executor_class` defaults to `AgentExecutor`, the Flow-based executor from `crewai/experimental/agent_executor.py`, not the legacy `CrewAgentExecutor`.
The "experimental" module name undersells its status: it is the default engine.

Agents are also directly runnable without a Crew.
`Agent.kickoff(messages)` (around line 1542 of `agent/core.py`) runs the executor in standalone mode, returning a `LiteAgentOutput`; this replaced the now-deprecated `LiteAgent` class in `crewai/lite_agent.py`.

### Task

`crewai/task.py` defines `Task(BaseModel)`.
The important fields: `description`, `expected_output`, `agent`, `context` (an explicit list of other Tasks whose outputs feed this one), `tools`, `async_execution`, `human_input`, `output_json` and `output_pydantic` (structured output classes), `output_file`, `guardrail` and `guardrails`, `markdown`, `max_retries`, and `input_files`.
`Task.prompt()` concatenates the description with the `expected_output` i18n slice.
`TaskOutput` (`crewai/tasks/task_output.py`) captures `raw`, `pydantic`, `json_dict`, the executing agent's role, the output format, and the full `messages` transcript of the agent run that produced it.
`ConditionalTask` (`crewai/tasks/conditional_task.py`) carries a `condition` callable evaluated against the previous output to decide whether to skip.

### Crew

`crewai/crew.py` defines `class Crew(FlowTrackable, BaseModel)`.
Beyond `agents`, `tasks`, and `process`, its fields form a checklist of orchestration concerns: `manager_llm` or `manager_agent` for the hierarchical process, `memory` (a bool or a `Memory` instance), `knowledge` and `knowledge_sources`, `cache` (tool-result caching, off by default), `max_rpm`, `stream`, `planning` and `planning_llm`, `before_kickoff_callbacks` and `after_kickoff_callbacks`, `step_callback` and `task_callback`, `checkpoint`, `tracing`, `security_config`, and `skills`.
A battery of `@model_validator` methods enforces structural invariants at construction: hierarchical crews must have a manager LLM or agent, sequential tasks must have agents, at most one trailing async task, conditional tasks cannot be first, and a task's `context` list cannot reference future tasks.
This validation-first posture is very Pydantic and very unlike a hand-rolled agent: illegal topologies fail before any tokens are spent.

### Process and orchestration surface

`Process` selects between `Crew._run_sequential_process` and `Crew._run_hierarchical_process`, both of which funnel into the same `_execute_tasks` loop (covered in section 5).
`Crew` also exposes `kickoff_for_each` (clones the crew per input), `kickoff_async` (thread wrapper), `akickoff` (a true async path with `_aexecute_tasks`), `replay(task_id)` (re-run from a stored task using `TaskOutputStorageHandler`), `train` (human-feedback training loop that pickles per-agent suggestions), and `test` (LLM-judged evaluation over repeated runs).

### Flow

The Flow DSL lives in `crewai/flow/dsl/` and the engine in `crewai/flow/runtime/__init__.py`.
You author a Flow as a class with a typed state (either a dict or a Pydantic model, generically `Flow[StateT]`), then decorate methods:

```python
class MyFlow(Flow[MyState]):
    @start()
    def fetch(self): ...

    @listen(fetch)
    def analyze(self): ...

    @router(analyze)
    def decide(self) -> str:
        return "ship" if self.state.ok else "retry"

    @listen("ship")
    def ship(self): ...
```

`FlowMeta` (a `ModelMetaclass` subclass) walks the class at definition time and compiles the decorated methods into a serializable `FlowMethodDefinition` graph (`crewai/flow/flow_definition.py`).
`or_()` and `and_()` combine triggers; routers return string labels that other methods listen to.
`kickoff()` runs all start methods, then schedules listeners as their triggers complete, using asyncio internally even for sync callers (see the `ThreadPoolExecutor` plus `asyncio.run` bridge in `Flow.kickoff`).
State is identified by a UUID, and the `@persist` decorator (`crewai/flow/persistence/decorators.py`) snapshots state after each method into `SQLiteFlowPersistence` (`crewai/flow/persistence/sqlite.py`), enabling resume by state id.
Flows also support streaming sessions, human feedback pauses (`flow/human_feedback.py`, `flow/async_feedback/`), conversational wrappers, an expression mini-language (`flow/expressions.py`), and HTML visualization (`flow/visualization/`).
`crewai/flow/flow.py` itself is now just a compatibility re-export that composes the runtime Flow with an experimental conversational mixin.
## 5. Anatomy of a run: tracing one crew kickoff

This section traces `crew.kickoff(inputs={...})` end to end through the actual code paths, because the call stack is the fastest way to internalize the architecture.

**Step 1: entry and environment.**
`Crew.kickoff` (`crewai/crew.py`, line 978) first calls `apply_checkpoint`; if a `from_checkpoint` config points at a stored run, a restored crew instance is built and kickoff recurses into it.
If `stream=True`, kickoff instead spawns the real run in a background thread and returns a `CrewStreamingOutput` iterator immediately; the chunk generator plumbing lives in `crewai/utilities/streaming.py` and `crews/utils.py::StreamingContext`.
Otherwise it attaches a `CrewContext` to OpenTelemetry baggage (so any nested code can discover which crew it runs under) and enters an event-bus runtime scope.

**Step 2: preparation.**
`prepare_kickoff` (`crewai/crews/utils.py`, line 249) does the bookkeeping: it dispatches the `EXECUTION_START` and `INPUT` hook interception points (`crewai/hooks/dispatch.py`), runs `before_kickoff_callbacks` (which may rewrite inputs), emits `CrewKickoffStartedEvent`, resets the task output handler, extracts file inputs into the file store (`crewai/utilities/file_store.py`), interpolates `{placeholders}` from inputs into every task and agent via `Crew._interpolate_inputs`, wires each agent to the crew (embedder, callbacks, cache handler, knowledge, skills) via `setup_agents`, and, if `planning=True`, runs `Crew._handle_crew_planning`, which asks a `CrewPlanner` (`crewai/utilities/planning_handler.py`) to generate a per-task plan and appends each plan to the task description.

**Step 3: process selection.**
`Process.sequential` goes straight to `_execute_tasks(self.tasks)`.
`Process.hierarchical` first calls `_create_manager_agent` (line 1496): either your custom `manager_agent` (validated to have no tools) or a synthesized `Agent` whose role, goal, and backstory come from the `hierarchical_manager_agent` entries in `translations/en.json`, equipped with `AgentTools(agents=self.agents).tools()`, the delegation toolset.

**Step 4: the task loop.**
`_execute_tasks` (line 1536) iterates tasks with indices.
For each task, `prepare_task_execution` (in `crews/utils.py`) resolves the executing agent (`_get_agent_to_use` returns the manager for hierarchical crews, `task.agent` otherwise), merges tool lists, and calls `Crew._prepare_tools`, which is where capability tools are injected: delegation tools when `allow_delegation` is set (or manager tools in hierarchical mode), memory search tools when memory is on, MCP and platform tools, and file-reading tools for input files the model cannot ingest natively.
Conditional tasks are evaluated by `_handle_conditional_task` and may yield a skipped placeholder output.
Tasks with `async_execution=True` are launched via `task.execute_async` into a `Future` list; the next synchronous task first drains those futures with `_process_async_tasks`.
Context is assembled by `Crew._get_context`, which either aggregates the outputs of the tasks named in `task.context` or, by default, all prior outputs, joined into a text block.

**Step 5: task execution.**
`Task.execute_sync` delegates to `Task._execute_core` (`crewai/task.py`, line 791).
That method emits `TaskStartedEvent`, dispatches the `PRE_STEP` hook, and calls `agent.execute_task(task, context, tools)`.
On return it wraps the raw result into a `TaskOutput`, runs guardrails (see section 10), dispatches `POST_STEP`, fires the task callback and crew-level `task_callback`, writes `output_file` if configured, and emits `TaskCompletedEvent` or `TaskFailedEvent`.

**Step 6: agent-side prompt assembly.**
`Agent.execute_task` (`crewai/agent/core.py`, line 760) builds the user-visible prompt in layers.
`_prepare_task_execution` starts from `task.prompt()` (description plus expected-output slice), appends a JSON schema block when structured output is requested (`build_task_prompt_with_schema`), merges the context block (`task_with_context` slice), then `_retrieve_memory_context` runs `Memory.recall(task.description, limit=5)` and appends formatted matches under the `memory` prompt slice.
`handle_knowledge_retrieval` then queries agent-level and crew-level knowledge stores, first rewriting the task into a search query with the LLM (`knowledge_search_query` slices).
Finally `_finalize_task_prompt` prepares tools and applies trained-agent suggestions from a `train()` session if `trained_agents_file` is set.
The system prompt half comes from `Prompts.task_execution()` (section 9) at executor construction time in `create_agent_executor`.

**Step 7: the executor loop.**
`Agent._execute_without_timeout` invokes `self.agent_executor.invoke({"input": task_prompt, "tools": ..., "tool_names": ..., "ask_for_human_input": task.human_input})`.
With the legacy `CrewAgentExecutor` (`crewai/agents/crew_agent_executor.py`), `invoke` resets messages, then `_invoke_loop` picks one of two strategies: `_invoke_loop_native_tools` when `llm.supports_function_calling()` is true and tools exist, else `_invoke_loop_react`.
The ReAct loop calls `get_llm_response` (`crewai/utilities/agent_utils.py`), parses the text through `process_llm_response` into either an `AgentAction` or `AgentFinish` (`crewai/agents/parser.py`, using regexes plus `json_repair` for malformed action JSON), executes tools through `execute_tool_and_check_finality` (`crewai/utilities/tool_utils.py`), appends the observation to the transcript, and repeats until `AgentFinish` or `max_iter`, at which point `handle_max_iterations_exceeded` forces a final answer.
The native-tools loop instead passes JSON schemas to the provider, receives structured `tool_calls`, executes each with the same tool machinery, appends proper `tool` role messages, and loops.

With the default `AgentExecutor` (`crewai/experimental/agent_executor.py`), the same loop is restated as a Flow over `AgentExecutorState` (messages, iterations, todos, observations, replan counters).
If agent planning is enabled, the `@start() generate_plan` method runs `AgentReasoning` (`crewai/utilities/reasoning_handler.py`) to produce a step plan, materializes it as a `TodoList`, and executes each todo through a `StepExecutor` (`crewai/agents/step_executor.py`) with isolated per-step message contexts; a `PlannerObserver` (`crewai/agents/planner_observer.py`) grades each step and routers (`observe_step_result`, `decide_next_action`, `handle_replan_now`) choose between continuing, refining, replanning, or declaring the goal achieved early.
If planning is disabled, routers fall through to `initialize_reasoning` and `call_llm_and_parse`, which is the classic ReAct iteration expressed as flow steps.
This is the most instructive part of the codebase: the agent loop your baby-agent writes as a `while` statement is here a state machine with named, observable, resumable transitions.

**Step 8: aggregation and teardown.**
Back in `_execute_tasks`, each `TaskOutput` is appended, `_process_task_result` stores execution logs, and after the loop `_create_crew_output` builds the `CrewOutput` (final raw output is the last task's output, `tasks_output` holds all of them), drains async memory writes, computes `usage_metrics` by summing token counters from every agent's LLM (`calculate_usage_metrics`), and emits `CrewKickoffCompletedEvent`.
`kickoff` then runs `after_kickoff_callbacks` and returns.
The `finally` block drains memory writes again, clears stored files, detaches baggage, and exits the event-bus scope, so failures do not leak state between runs.

## 6. The task orchestration model

The conceptual choice here is that orchestration lives in the Crew, not in the agents.
Agents never see the task list; they see one task at a time, pre-assembled with context.
This makes the orchestration modes swappable without touching agent logic.

**Sequential** is the degenerate case: tasks run in declaration order, each receiving prior outputs as context.
The interesting extras are `async_execution` (fan-out with `Future`s, joined before the next sync task or at the end), `ConditionalTask` (skip logic driven by the previous output), and `human_input` (a terminal review step where a human accepts or revises the agent's answer before the task completes).

**Hierarchical** delegates assignment to a manager agent.
Every task is executed by the manager (`_get_agent_to_use` returns `manager_agent` unconditionally), and the manager's real power is its toolset: `DelegateWorkTool` and `AskQuestionTool` (`crewai/tools/agent_tools/`).
Both tools take a coworker name, resolved case-insensitively against agent roles in `BaseAgentTool._execute` (`crewai/tools/agent_tools/base_agent_tools.py`), then construct a fresh `Task` from the delegated description and call `coworker.execute_task(task, context)` synchronously.
Delegation is therefore recursion through the same execution stack, with the manager's ReAct transcript recording the sub-agent's answer as a tool observation.
Note the pragmatic touches: quotes are stripped from coworker names because weaker models emit truncated JSON, and unmatched roles return an error listing valid coworkers so the model can self-correct.
In sequential crews, `allow_delegation=True` grants the same two tools scoped to the other agents, so peer delegation is possible without a manager.

The manager itself is validated to have no personal tools (a hard `Exception` in `_create_manager_agent`), which enforces the design that managers coordinate rather than execute.
Task-level `context` lists give you a DAG-lite: a task can consume specific earlier outputs instead of the running transcript, and validators reject forward references.

**Planning** is a third, softer coordination layer: `Crew(planning=True)` runs a single `CrewPlanner` pass before execution that writes step-by-step plans into each task description, and agent-level `planning_config` activates the todo-driven executor described above.
## 7. The tool system

The design goal is that a tool is a Pydantic-described capability that works identically across three calling conventions: ReAct text parsing, native function calling, and direct Python invocation.

**Definition.**
`crewai/tools/base_tool.py` defines `BaseTool(BaseModel, ABC)` with `name`, `description`, an `args_schema` Pydantic model, and an abstract `_run`.
If you do not supply `args_schema`, `_set_args_schema` derives one from the `_run` signature.
`_generate_description` renders name, arguments, and description into the text form embedded in ReAct prompts.
Fields you would not think to build on day one: `cache_function` (per-call veto over result caching), `max_usage_count` (a usage budget with `_claim_usage` doing atomic accounting), `result_as_answer` (the tool's output becomes the agent's final answer, short-circuiting the loop), and `env_vars` (declared `EnvVar` requirements).
The `@tool` decorator wraps a plain function into a `Tool`, and `from_langchain` adapts LangChain tools.

**Registration.**
There is no registry.
Tools are lists on agents (`agent.tools`), tasks (`task.tools`, which override the agent's for that task), and the crew injects more in `Crew._prepare_tools`: delegation, memory search (`crewai/tools/memory_tools.py`), MCP tools (`agent.mcps` resolved through `crewai/mcp/` and wrapped by `tools/mcp_native_tool.py`), hosted platform apps (`agent.apps`), and file readers.
Before execution everything is converted to `CrewStructuredTool` (`crewai/tools/structured_tool.py`), the runtime representation that carries the callable plus schema and renders to OpenAI function-call JSON via `to_openai_function`.

**Execution.**
The chokepoint is `execute_tool_and_check_finality` (`crewai/utilities/tool_utils.py`), called from every executor loop.
It runs before and after tool hooks (`crewai/hooks/tool_hooks.py`), selects the tool, and hands off to `ToolUsage.use` (`crewai/tools/tool_usage.py`).
`ToolUsage._use` is the 250-line heart: it detects repeated identical calls and returns a canned "you already used this exact tool input" nudge instead of re-executing, emits `ToolUsageStartedEvent`, consults the crew's `CacheHandler` (an in-memory dict behind a read-write lock, `crewai/agents/cache/cache_handler.py`, opt-in via `Crew(cache=True)`), enforces `max_usage_count`, filters hallucinated arguments against the schema's declared properties before invoking, writes back to cache subject to `cache_function`, and emits finished or error events with timing.
Argument parsing for text-mode calls tolerates broken JSON through `json_repair`, and `_validate_tool_input` runs progressively more permissive parsers (JSON, then ast.literal_eval, then regex extraction).
Errors never raise into the agent loop; they come back as observation strings (optionally augmented by the i18n error templates) so the model can retry, which is the same philosophy as your `ToolError`.

**The ecosystem package.**
`lib/crewai-tools` is where breadth lives: RAG search tools over every file type, web scrapers (Firecrawl, Jina, BrightData), search APIs (Brave, Exa, Serper), cloud sandboxes (E2B, Daytona), database query tools (Databricks, Couchbase, Snowflake), and adapters that wrap entire external agent frameworks as tools.
Each tool is a directory with the tool class and a README; the pattern is uniform enough that this is the classic first-contribution target.

## 8. The LLM provider layer

The design problem: support every provider without importing every SDK, keep native function calling and structured outputs where available, and fall back gracefully.

`crewai/llms/base_llm.py` defines `BaseLLM(BaseModel, ABC)`, the contract: `call(messages, tools, callbacks, available_functions, from_task, from_agent, response_model)`, `supports_function_calling()`, `supports_multimodal()`, `get_context_window_size()`, stop-word handling, token usage tracking (`_track_token_usage_internal`, `get_token_usage_summary`), and event emission for call lifecycle and streaming chunks.
Notably `BaseLLM.call` may execute tools itself: when the provider returns tool calls and `available_functions` is provided, `_handle_tool_execution` runs the function and can loop, which is how standalone `LLM.call` usage supports tools without an agent.

`crewai/llm.py` defines `class LLM(BaseLLM)` with a factory `__new__` (line 393) that is the routing brain.
Given `LLM(model="anthropic/claude-...")` it parses the prefix, validates the model name against per-provider constants and naming patterns (`_matches_provider_pattern`), and if a native provider matches, returns an instance of that provider class instead of `LLM` itself: `OpenAICompletion`, `AnthropicCompletion`, `AzureCompletion`, `BedrockCompletion`, `GeminiCompletion`, or the `openai_compatible` family (`crewai/llms/providers/*/completion.py`).
Native providers speak the vendor SDK directly (the OpenAI one supports both Chat Completions and the Responses API, including built-in tools like web search and code interpreter).
Anything unrecognized falls back to LiteLLM, which is now a lazy optional dependency: `_ensure_litellm()` imports it on first need and raises a helpful install message otherwise.
Model-name strings therefore behave like a tiny DSL: `"gpt-5.4-mini"` infers OpenAI, `"openrouter/x"` goes to LiteLLM, `provider="..."` forces a route, and `custom_openai=True` plus a base URL targets any OpenAI-compatible server natively.

Around the raw call sit the operational layers: `interceptor` hooks at the HTTP transport level (`crewai/llms/hooks/transport.py`), before and after LLM-call hooks at the message level (`crewai/hooks/llm_hooks.py`), streaming with accumulated tool-call deltas (`_handle_streaming_response` in `llm.py`), `response_format` structured outputs with Pydantic validation, stop sequences, and reasoning-effort passthrough.
Context-window management is proactive: `respect_context_window=True` triggers `handle_context_length` (`crewai/utilities/agent_utils.py`), which summarizes the transcript with the `summarizer_system_message` and `summarize_instruction` prompts and continues, rather than dying on a provider 400.

Compared to your `llm.py`, the equivalent of `create_completion` is smeared across `BaseLLM.call` implementations per provider, `get_llm_response` in `agent_utils.py`, and `LLM.__new__` routing; the cost-accounting role of your pricing table is played by `UsageMetrics` token counters, with dollar cost computed only in the commercial platform.

## 9. Memory and knowledge

CrewAI separates two retrieval systems that beginners conflate.
Memory is what the system learns from its own executions.
Knowledge is what you feed it from outside.
Both end in vector search, but their write paths differ completely.

### The unified Memory system

Historically CrewAI shipped four memory types: short-term (recent interactions, RAG-backed), long-term (task results in SQLite), entity memory (extracted people, places, concepts), and external memory.
Version 1.15 replaced all of them with a single `Memory` class in `crewai/memory/unified_memory.py`, and the old classes are gone from the codebase; the docs page `docs/edge/en/concepts/memory.mdx` describes the replacement explicitly.
If you read older CrewAI material referencing `ShortTermMemory`, `LongTermMemory`, or `EntityMemory`, know that it no longer matches the source.

The new model is "one intelligent store with LLM-driven librarianship".
`Memory.remember(content)` does not just embed and insert.
`_encode_batch` runs an LLM analysis pass (`crewai/memory/analyze.py`, plus an `encoding_flow.py` implemented as a Flow) that infers a hierarchical scope path (like `/project/database`), categories, and an importance score for the content, then checks for near-duplicates above a `consolidation_threshold` (0.85 cosine similarity) and consolidates instead of duplicating.
Writes are asynchronous: a single-worker `ThreadPoolExecutor` (`_save_pool`) queues encodings so agent latency is unaffected, and `drain_writes()` joins the queue; `Crew.kickoff` drains in its `finally` block via `_drain_memory_writes`.

`Memory.recall(query)` is likewise not a bare vector query.
`RecallFlow` (`crewai/memory/recall_flow.py`) implements adaptive-depth retrieval: it optionally distills the query into targeted sub-queries with temporal filters, searches in parallel across scopes, scores results with a composite of semantic similarity (weight 0.5), recency with a 30-day half-life exponential decay (weight 0.3), and importance (weight 0.2), then routes on confidence: high-confidence results return directly, low confidence triggers LLM-guided deeper exploration within an `exploration_budget`.
All weights and thresholds are `Memory` constructor fields, so this is tunable per deployment.

Storage is pluggable behind `StorageBackend` (`crewai/memory/storage/backend.py`) with LanceDB as the embedded default (`lancedb_storage.py`) and a Qdrant edge backend; embeddings default to OpenAI via the shared `crewai/rag/embeddings/factory.py`.
Scoping is the multi-tenancy story: `Memory.scope(path)` and `Memory.slice(...)` return views (`MemoryScope`, `MemorySlice` in `memory/memory_scope.py`) that confine reads and writes to a subtree, and a crew configured with a `Memory` gets a `root_scope` so its memories nest under a crew-specific prefix.
Inspection methods (`tree()`, `info()`, `list_records()`, `list_categories()`) make the store auditable, and `reset()` respects scope.

Integration with execution happens at two points you have already seen: `Agent._retrieve_memory_context` prepends the top five recalled memories to the task prompt, and agents with memory get explicit memory tools (`crewai/tools/memory_tools.py`) so the model can search on demand; the `memory` prompt slice explicitly warns the model that the automatic selection may be incomplete and instructs it to use the search tool for counting or listing questions.
Both the crew (`Crew.memory`) and individual agents (`BaseAgent.resolve_memory`) can hold memory, with agent-level memory taking precedence.

### Knowledge

`Knowledge` (`crewai/knowledge/knowledge.py`) is a thin orchestrator: a list of `BaseKnowledgeSource` objects plus a `KnowledgeStorage` (ChromaDB-backed by default, through the shared `crewai/rag/` layer), with `query()` doing scored chunk retrieval with a 0.6 relevance threshold.
Sources under `crewai/knowledge/source/` handle chunking per format: `StringKnowledgeSource`, `TextFileKnowledgeSource`, `PDFKnowledgeSource`, `CSVKnowledgeSource`, `ExcelKnowledgeSource`, `JSONKnowledgeSource`, and `CrewDoclingSource` for rich document parsing.
Both agents and crews can own knowledge (`knowledge_sources` on either), and retrieval at task time goes through `handle_knowledge_retrieval`, which first rewrites the task prompt into a retrieval-optimized query using the `knowledge_search_query_system_prompt` slice, then queries agent knowledge and crew knowledge separately and appends both context blocks.
The design rationale for keeping knowledge separate from memory: knowledge is provisioned, versioned, and resettable as a corpus (`crew.reset_memories("knowledge")`), while memory accretes from behavior; merging them would entangle those lifecycles.
## 10. How prompts are constructed

All built-in prose lives in `crewai/translations/en.json`, keyed as slices, and `I18N` (`crewai/utilities/i18n.py`) retrieves them; `prompt_file` on the crew lets you replace the whole file, which is also the localization mechanism.

`Prompts` (`crewai/utilities/prompts.py`) assembles the agent's standing prompt from slices: `role_playing` ("You are {role}. {backstory} Your personal goal is: {goal}"), then `tools` (the ReAct instruction block with `{tools}` and `{tool_names}` placeholders) or `no_tools`, then a `<skills>` XML block for loaded SKILL.md skills, kept in the system prompt deliberately so prompt-cache prefixes survive across calls.
When `use_system_prompt=True` (default) it returns a `SystemPromptResult` with separate system and user strings; otherwise everything collapses into one user prompt for models that behave better without system prompts.
Custom `system_template`, `prompt_template`, and `response_template` on the agent override the assembly with `{{ .System }}`-style substitution.

The per-invocation user prompt is layered by `Agent.execute_task` as traced in section 5: task description, expected-output criteria, context block, memory block, knowledge block, and date injection when `inject_date=True`.
The ReAct grammar itself ("Thought:", "Action:", "Action Input:", "Final Answer:") lives in the `tools`, `format`, and `final_answer_format` slices, and the parser's error messages (`format_without_tools`, the "I did it wrong" recovery template) are also slices, so model-visible strings are all in one file.
It is worth reading `en.json` once just to see the accumulated prompt-engineering folklore: "This is VERY important to you, use the tools available and give your best Final Answer, your job depends on it!" is load-bearing framework code.

Structured output adds a final layer: `formatted_task_instructions` embeds the OpenAPI schema of `output_pydantic` or `output_json` into the prompt, and `Converter` (`crewai/utilities/converter.py`) retries model output against the schema, preferring provider-native structured output when `supports_function_calling` is true.

## 11. Error handling and guardrails

The framework's stance is that model-correctable failures should loop back into the transcript, and only infrastructure failures should raise.

At the parsing layer, `OutputParserError` from `crewai/agents/parser.py` is caught in every executor loop by `handle_output_parser_exception`, which appends the corrective i18n slice to the messages and tries again, tracking `log_error_after` to start surfacing noise.
At the tool layer, failures become observation strings as described in section 7, with `task.increment_tools_errors()` counting them.
At the LLM layer, context-window overflow is detected by `is_context_length_exceeded` and handled by summarization; provider exceptions from LiteLLM are re-raised as-is (a deliberate passthrough so you see vendor errors).
At the agent layer, `Agent._handle_execution_error` retries the whole task up to `max_retry_limit` times, incrementing `_times_executed`, and `max_execution_time` runs the task in a `ThreadPoolExecutor` future with a timeout.
At the crew layer, `kickoff` wraps everything, emits `CrewKickoffFailedEvent`, and its `finally` block guarantees memory drain and file cleanup.
Rate limiting is cooperative: `RPMController` (`crewai/utilities/rpm_controller.py`) counts requests per minute under a lock and sleeps the loop when the budget is exhausted.

Guardrails are output validators with a retry contract.
A task guardrail is either a Python callable returning `(bool, Any)` or a string description; strings are compiled into an `LLMGuardrail` (`crewai/tasks/llm_guardrail.py`), which instantiates a throwaway "Guardrail Agent" to judge compliance and produce feedback.
`Task._invoke_guardrail_function` (`crewai/task.py`, line 1304) runs the guardrail against the `TaskOutput`; on failure it appends the feedback to the conversation and re-executes the agent, up to `max_retries` (or `guardrail_max_retries` at the agent level, default 3).
Multiple guardrails chain through the `guardrails` list.
`HallucinationGuardrail` (`crewai/tasks/hallucination_guardrail.py`) is an honest placeholder: a no-op in open source whose real implementation ships in the enterprise platform, wired through a `_validate_output_hook` module global.
Beyond guardrails, `crewai/hooks/` provides typed interception points (`InterceptionPoint.PRE_STEP`, `POST_STEP`, `EXECUTION_START`, `INPUT`) plus before and after hooks for LLM calls and tool calls, which is the sanctioned way to implement policy like "block this tool argument" without forking executors.

## 12. Observability and telemetry

There are three distinct systems, and conflating them causes confusion.

**The event bus** (`crewai/events/event_bus.py`) is the internal spine.
`CrewAIEventsBus` is a thread-safe singleton with a dedicated background thread and an executor for async handlers; `emit(source, event)` fans out typed Pydantic events to handlers registered with `@crewai_event_bus.on(EventType)`.
The taxonomy under `crewai/events/types/` is broad: crew, task, agent, LLM call and stream chunks, tool usage, memory, knowledge, flow methods, guardrails, MCP, A2A, checkpoints, and OS signals.
Events carry causality metadata (parent event ids, emission sequence) managed in `event_context.py`, so a consumer can reconstruct the execution tree.
Users subscribe by subclassing `BaseEventListener` and implementing `setup_listeners`; this is the supported integration surface for external observability vendors, and the docs list a dozen (Langfuse, AgentOps, Arize, and others) that consume these events.

**Console output** is itself just a listener: `crewai/events/event_listener.py` renders rich panels and trees from the same events that external tools consume, which keeps the executors free of print statements (the older `Printer` in `crewai_core/printer.py` still exists for legacy paths).

**Product telemetry** (`crewai/telemetry/telemetry.py`) is anonymous OpenTelemetry spans sent to CrewAI's endpoint: crew composition (agent counts, process type, tool names), versions, and platform, explicitly excluding prompts and outputs unless `share_crew=True` opts in.
`Telemetry` wraps every operation in `SafeOTLPSpanExporter` so network failures never break execution, and it honors `CREWAI_DISABLE_TELEMETRY` or the standard `OTEL_SDK_DISABLED`.

**Platform tracing** (`crewai/events/listeners/tracing/trace_listener.py`) is the fourth wall: `TraceCollectionListener` batches full execution traces via `TraceBatchManager` and ships them to the commercial control plane when the user is authenticated or sets `tracing=True`; `first_time_trace_handler.py` implements the "here is a link to your trace" onboarding flow.
Usage metrics are separate from all of this: token counts accumulate on each LLM instance and are summed into `crew.usage_metrics` at the end of kickoff.

## 13. Testing approach and dev setup

The repo tests the way you would hope a framework this size does: 248 test files under `lib/crewai/tests/` alone, mirroring the source layout (`tests/agents/`, `tests/memory/`, `tests/knowledge/`, `tests/llms/`, plus top-level integration files like `test_crew.py` and `test_flow.py`), with additional suites in each workspace package.

The distinctive choice is HTTP-level record and replay for LLM interactions.
The root `conftest.py` configures `pytest-recording` (vcrpy) with a per-test-directory cassette layout under `tests/cassettes/` (241 cassettes for the core package), header filtering for secrets, `record_mode="once"` locally, and `record_mode="none"` on GitHub Actions, so CI never touches a provider.
The conftest even monkey-patches vcrpy's aiohttp stubs for compatibility with newer aiohttp, with a long docstring explaining why; read it as a case study in owning your test infrastructure.
Tests use `pytest-xdist` and `pytest-split` for parallelism, `pytest-randomly` for order independence, `pytest-timeout` against hangs, and a `.env.test` for dummy keys.

Static analysis is strict: ruff with bandit (`S`), bugbear, performance, and import-hygiene rule sets, plus `mypy` in strict mode across Python 3.10 through 3.13 in CI, and pre-commit hooks enforcing all of it.
Supported Python is `>=3.10,<3.14`, and everything runs through uv; `pip` is explicitly forbidden by the contributing guide.
## 14. CrewAI versus baby-agent

This section compares the two systems honestly, because they occupy opposite ends of the same design space and each is good at what the other is not.

### Philosophy

baby-agent is a pedagogical instrument: one agent, one provider (OpenAI Chat Completions called directly), no framework, every line inspectable, roughly a dozen modules.
CrewAI is a product platform: multi-agent, multi-provider, YAML-configurable, event-instrumented, with a commercial control plane attached.
baby-agent optimizes for understanding and control; CrewAI optimizes for capability breadth and time-to-demo.
The most fundamental divergence is prompt philosophy: baby-agent's system prompt is engineering-specified in `config.py`, while CrewAI's core UX is persona composition (`role`, `goal`, `backstory`) with the operative instructions hidden in `translations/en.json` where most users never look.
A consequence: in CrewAI, understanding actual model inputs requires tracing five layers of prompt assembly (section 10 above); in baby-agent you read one file.

### Architecture, mapped module by module

- Your `agent.py` driver loop maps to `CrewAgentExecutor._invoke_loop` and the Flow-based `AgentExecutor`.
  Your explicit `finish` tool with forced `tool_choice` is cleaner than CrewAI's text-parsed "Final Answer:" convention, which needs regex parsing, repair, and a forced-answer fallback at max iterations.
  CrewAI's native tool-calling path is closer to yours, but the ReAct text protocol remains the compatibility floor.
- Your `tools.py` maps to `tools/base_tool.py` plus `tool_usage.py`.
  Both convert schemas to provider JSON and execute with error-as-observation semantics; your `ToolError` is their string observation.
  You run tools in parallel with a `ThreadPoolExecutor`; CrewAI's sync loop executes native tool calls sequentially per iteration (the parallel path exists only for plan-mode todos and async tasks).
- Your `tracing.py` (Recorder fanning out to Sinks) maps to `events/event_bus.py` fanning out to listeners.
  Same pattern, different scale: your events are dicts to JSONL and a cost aggregator; theirs are ~20 modules of typed Pydantic events with causality ids, a background dispatch thread, and scoped handler registration.
- Your `context.py` compaction maps to `handle_context_length` summarization; both preserve the conversation invariant while shrinking.
  Yours preserves the tool-call protocol invariant explicitly, which their summarize-everything approach sidesteps by replacing the transcript wholesale.
- Your `store.py` (JSON or WAL-mode SQLite, runs, events, memory) maps to a scattered equivalent: `TaskOutputStorageHandler` for replay, `SQLiteFlowPersistence` for flow state, checkpoint providers under `state/`, LanceDB for memory.
  You unified persistence behind one Store protocol; they grew four stores organically.
- Your `cli.py --resume RUN_ID` maps to `Crew.replay(task_id)` plus `from_checkpoint` and `Crew.fork`; their version also restores runtime state and event scope, and forking a checkpoint into a variant run is something you do not have.
- Your eval harness maps to `crew.test()` and `experimental/evaluation/`; your deterministic checkers plus LLM-judge design is the same shape.

### What CrewAI does better

Provider abstraction: the `LLM.__new__` routing over native SDKs with LiteLLM fallback is genuinely useful engineering, and structured outputs, streaming with tool-call delta accumulation, and proactive context-window management are all production niceties baby-agent lacks.
Guardrails as a first-class retry loop (validator output fed back into the transcript) is a pattern worth stealing outright.
The typed event taxonomy makes third-party observability integrations possible without forking.
HTTP-cassette testing (vcrpy) gives them deterministic tests over real recorded provider traffic; your 113 tests are good, but recorded-replay would let you test the full request encoding cheaply.
Flows are a legitimately strong abstraction: typed state machines with persistence and resumability, and the fact that they rebuilt their own agent executor on Flows is evidence the abstraction carries weight.
Checkpoint, fork, replay, and training loops are operational maturity features.
Memory scoring (semantic plus recency half-life plus importance, with consolidation) is more sophisticated than your `remember` tool.

### What baby-agent does better

Security posture, decisively.
Your path jail, shell allowlist, shell-operator rejection, human approval gate for arbitrary code, and especially `wrap_untrusted` framing of tool output against prompt injection have no counterpart in CrewAI.
CrewAI deprecated its code-execution tool entirely and points users at external sandboxes; delegation content flows between agents unframed, and nothing marks tool output as untrusted in the transcript.
Cost control: your per-invocation token budget, per-model pricing table, and lifetime counters that survive resumes have no open-source CrewAI equivalent; they track tokens but never dollars, and there is no budget abort.
Comprehensibility: one afternoon suffices to hold all of baby-agent in your head; CrewAI's `Crew` class alone is 2,436 lines with behavior distributed across validators, hooks, events, and i18n slices.
Human-in-the-loop: your `ask_user` tool lets the model ask questions mid-task; CrewAI's `human_input` is primarily end-of-task review (its richer feedback loops live in Flows).
Honest persistence: one SQLite schema you can query with a dashboard beats four disjoint stores.

### What Kit could borrow, concretely

1. A guardrail hook on the finish tool: validate output, and on failure append feedback and continue the loop with a retry cap.
2. VCR-style recorded HTTP tests for `llm.py`, with secret-filtering and CI in replay-only mode, mirroring their root `conftest.py`.
3. Tool niceties: `max_usage_count`, `result_as_answer`, and a repeated-identical-call detector that returns a canned nudge instead of re-executing.
4. Memory scoring: add recency decay and an importance field to your `remember` store, and consider LLM-side fact extraction on write (their `extract_memories`).
5. A typed event enum for your Recorder events, so sinks can register per event type instead of pattern-matching dicts.
6. Checkpoint forking: `--resume` that copies a run into a new run id before continuing would give you A/B exploration of a stuck session.
7. If you ever go multi-step-workflow, steal the Flow decorator model (start, listen, router over typed state) rather than inventing an orchestration DSL.

## 15. A contributor's guide

### Environment setup

The canonical instructions are in `.github/CONTRIBUTING.md` and are short: clone, `uv sync --all-groups --all-extras`, `uv run pre-commit install`.
Python 3.10 through 3.13 are supported and development targets 3.12; the workspace pins tool versions (ruff 0.15.1, mypy 1.19.1) in the root `pyproject.toml`.
Never use pip; dependency changes go through `uv add --package crewai <dep>` for runtime deps or `uv add --dev` for workspace dev deps.
One policy you must know: AI-assisted PRs and issues must carry the `llm-generated` label, and unlabeled AI contributions may be closed without review.
`AGENTS.md` at the root encodes repo expectations for agents: minimal diffs, behavior-focused tests, DRY and YAGNI.

### Running tests and checks

```bash
uv run pytest lib/crewai/tests/ -x -q
uv run pytest lib/crewai/tests/agents/test_agent.py::test_agent_creation -x -q
uv run ruff check lib/ && uv run ruff format lib/
uv run mypy lib/
```

Tests that hit LLM APIs use cassettes under `lib/crewai/tests/cassettes/`; set `PYTEST_VCR_RECORD_MODE=once` with real keys in `.env` to record new ones, and remember CI runs with recording disabled, so a test without a committed cassette will fail there.
`pytest-randomly` shuffles test order; if your test only passes in isolation, it has hidden state, usually the event-bus singleton or module-level caches.

### Where to make a first contribution

- New tool integrations in `lib/crewai-tools/src/crewai_tools/tools/`: self-contained directories with an established pattern, low blast radius, and the maintainers accept them steadily.
- Documentation: `docs/edge/en/` is the live tree, and parity translations under `docs/{ar,ko,pt-BR}` lag constantly; never touch `docs/v*/` snapshots.
- Typing and lint debt: strict mypy plus a fast-moving codebase means there are always `type: ignore` comments with linked issues to burn down.
- Knowledge sources (`crewai/knowledge/source/`) and memory storage backends (`crewai/memory/storage/`) have clean ABCs and room for new formats and stores.
- Test gaps around the newer subsystems (unified memory, checkpointing, the Flow-based executor) where the code moved faster than the suites.

### Gotchas a newcomer will hit

`LLM("model-name")` may not return an `LLM` instance; `__new__` routes to provider subclasses, which breaks naive isinstance assumptions and mocking.
Metaclass magic is everywhere: `FlowMeta` compiles decorated methods at class creation, `AgentMeta` and `@CrewBase` rewrite classes, so attributes appear that no `__init__` set.
The event bus is a process-wide singleton with a background thread; tests that assert on events need `crewai_event_bus.flush()`, and listeners registered in one test can leak into the next.
Deprecations are dense (`function_calling_llm`, `multimodal`, `allow_code_execution`, `reasoning`, `LiteAgent`, `crewai.cli`); check for the replacement before building on any field with a deprecation notice.
The `experimental` package name is misleading: `AgentExecutor` there is the default executor.
Heavy dependencies are optional and lazy (litellm, chromadb, lancedb, provider SDKs); import errors at runtime usually mean a missing extra, not a bug.
Branch names follow `type/short-description`, commits and PR titles follow Conventional Commits, and PRs over 500 changed lines get flagged `size/XL`, so slice work small.
Finally, remember that some classes are enterprise stubs (`HallucinationGuardrail`, parts of tracing): if a feature seems to do nothing, check whether its implementation lives behind the platform before filing a bug.

## 16. Closing assessment

CrewAI is what happens when the loop you wrote in `agent.py` grows a company around it.
The core ideas are the same ones you already implemented: a conversation loop, schema-described tools, error-as-feedback, compaction, persistence, tracing.
What the framework adds is combinatorial surface (agents times providers times processes times memory times flows) and the organizational machinery to survive it: Pydantic validation at every boundary, a typed event spine, recorded-traffic tests, and strict typing.
What it gives up is exactly what baby-agent keeps: a single trust boundary, visible prompts, dollar-denominated cost control, and the ability to read the whole system in a sitting.
Read `crewai/crew.py`, `crewai/agents/crew_agent_executor.py`, `crewai/experimental/agent_executor.py`, and `crewai/translations/en.json` in that order, and you will have seen the real machine.
