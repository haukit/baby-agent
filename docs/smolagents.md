# smolagents: a deep technical study

This document is a study of Hugging Face's smolagents framework (https://github.com/huggingface/smolagents), written for the author of baby-agent.
It is based on a direct reading of the source at version 1.27.0.dev0 (commit e3a5b89, July 2026).
All file paths below are relative to the smolagents repository root unless stated otherwise.

## 1. What smolagents is and the problem it solves

smolagents is Hugging Face's agent framework, and its pitch is deliberately contrarian for the framework category: keep the abstraction layer as thin as possible.
The core agent logic lives in a single file, `src/smolagents/agents.py`, and the README makes "the logic for agents fits in ~1,000 lines of code" a headline feature.
The project describes itself in `pyproject.toml` as "a barebones library for agents. Agents write python code to call tools or orchestrate other agents."

The problem it solves is the same one baby-agent solves: an LLM on its own can only emit text, so if you want it to act on the world you need a loop that feeds it context, parses its intended action, executes that action, and feeds back the observation.
That loop needs tight coupling between the system prompt (which teaches the output format), the parser (which extracts the action), and the executor (which runs it).
The conceptual guide at `docs/source/en/conceptual_guides/intro_agents.md` makes exactly this argument: once you want tool calling or a multi-step loop, you need a model wrapper, a tool list, a prompt that explains the protocol, a parser matching that prompt, and a memory, and these parts must stay consistent with each other.
A framework's job, in the smolagents view, is to own that consistency and nothing more.

What distinguishes smolagents from LangChain-style frameworks is a single opinion carried through the whole codebase: the best action format for an LLM is not JSON, it is executable Python code.
Everything else in the library (the AST interpreter, the sandbox executors, the prompt templates, the final answer plumbing) exists to make that opinion practical and safe.

Beyond the loop itself, smolagents bundles the things Hugging Face is institutionally good at: a model abstraction covering every major inference route (HF Inference Providers, OpenAI, Anthropic via LiteLLM, local transformers, vLLM, MLX, Bedrock, Azure), Hub integration so tools and whole agents can be pushed to and pulled from huggingface.co as Spaces, and an OpenTelemetry instrumentation story for production observability.

## 2. Code as action: the central idea

### 2.1 Why code instead of JSON

The industry-standard tool calling protocol, which baby-agent uses, has the model emit a structured object: a tool name plus a JSON dictionary of arguments.
The runtime executes exactly one batch of tool calls per model turn, appends the results, and asks the model again.
Every composite operation ("search for these three terms, then compare the results") costs multiple round trips through the LLM, because JSON has no loops, no variables, and no function composition.

smolagents' central idea is to replace the JSON action format with a Python snippet.
The model writes something like:

```python
requests_to_search = ["gulf of mexico america", "greenland denmark", "tariffs"]
for request in requests_to_search:
    print(f"Here are the search results for {request}:", web_search(request))
```

Tools become plain Python functions injected into the execution namespace.
One model turn can now express a loop over tool calls, intermediate computation, conditional logic, and storage of results in variables that persist to the next turn.

The documentation (`docs/source/en/conceptual_guides/intro_agents.md` and `docs/source/en/tutorials/secure_code_execution.md`) grounds this in three papers:

- "Executable Code Actions Elicit Better LLM Agents" (CodeAct, arXiv 2402.01030) is the primary citation. It showed that agents writing actions as executable Python use up to 30 percent fewer steps than JSON tool calling agents on the same tasks, which means 30 percent fewer LLM calls, and achieve higher success rates on complex benchmarks.
- arXiv 2411.01747 ("DynaSaur" line of work) is cited for higher performance on difficult benchmarks when agents can act through code, including defining new functions for themselves.
- arXiv 2401.00812 ("If LLM Is the Wizard, Then Code Is the Wand") is cited as a survey-style argument that code is the natural action medium.

The docs distill the advantage into four properties:

- Composability: code can nest calls, define reusable functions, and build on prior results; JSON actions cannot reference each other.
- Object management: the output of a tool call lands in a Python variable, so an image or DataFrame returned by one tool can be passed to another without serialization gymnastics.
- Generality: code can express anything a computer can do, while a JSON action vocabulary is closed.
- Training distribution: models have seen vastly more high-quality Python than tool-call JSON, so they are natively better at it.

There is a fifth, unstated advantage worth noticing when you read the code: error recovery is richer.
When a Python snippet fails, the interpreter error names the exact line and exception, and that whole diagnostic goes back into context, so the model can fix the code the way a developer would.

### 2.2 The costs of the paradigm

The paradigm has real costs, and the codebase is honest about them.

First, security: executing model-written Python is arbitrary code execution by design.
This is why roughly 2,800 lines of the library (out of about 13,600 total in `src/smolagents`) are execution infrastructure: `local_python_executor.py` (1,768 lines) and `remote_executors.py` (1,076 lines).
Section 8 covers this in depth.

Second, protocol fragility: the code block format must survive the round trip through prompt, generation, parsing, and history.
A meaningful amount of `agents.py` and `utils.py` is dedicated to keeping this consistent: configurable code block tags, fallback parsing of markdown fences, re-appending the closing tag to the stored assistant message so future generations imitate it, and rewriting snippets where the model assigned to `final_answer` instead of calling it (`fix_final_answer_code` in `local_python_executor.py`).

Third, the paradigm is Python-only in practice, and the state it accumulates (arbitrary Python objects in an interpreter namespace) is much harder to persist and resume than a JSON message transcript.
Notably, smolagents has no built-in run persistence or resume capability at all, which baby-agent does have.

### 2.3 Both paradigms in one framework

smolagents does not force the choice.
It ships two sibling agent classes with identical infrastructure around them: `CodeAgent` (code actions) and `ToolCallingAgent` (classic JSON tool calling through the provider's native tool-call API).
Reading these two classes side by side in `src/smolagents/agents.py` is the single most instructive thing in the repository, because everything they share sits in the base class `MultiStepAgent` and the delta between them is exactly the action format: how the action is elicited, parsed, and executed.

## 3. Core mental model and key abstractions

The mental model is a ReAct loop over a step-structured memory.
The pieces:

- `MultiStepAgent` (`src/smolagents/agents.py`): the abstract driver. Owns the while loop, the memory, planning, callbacks, final answer checks, and the managed-agent protocol. Subclasses implement one method, `_step_stream`, plus `initialize_system_prompt`.
- `CodeAgent` and `ToolCallingAgent` (`src/smolagents/agents.py`): the two concrete action formats.
- `AgentMemory` (`src/smolagents/memory.py`): a list of typed step objects (`TaskStep`, `ActionStep`, `PlanningStep`, `SystemPromptStep`, `FinalAnswerStep`), each knowing how to render itself into chat messages via `to_messages()`.
- `Model` and subclasses (`src/smolagents/models.py`): the provider abstraction. `generate(messages, stop_sequences, tools_to_call_from, ...) -> ChatMessage`.
- `Tool` and the `@tool` decorator (`src/smolagents/tools.py`): callables with name, description, typed inputs, and output type, renderable either as a Python stub (for code agents) or a JSON schema (for tool calling agents).
- `PythonExecutor` (`src/smolagents/local_python_executor.py`) and its implementations: `LocalPythonExecutor` plus the four remote sandboxes in `src/smolagents/remote_executors.py` (`DockerExecutor`, `E2BExecutor`, `ModalExecutor`, `BlaxelExecutor`).
- `AgentLogger` and `Monitor` (`src/smolagents/monitoring.py`): Rich-based console output and token/duration accounting.
- `PromptTemplates` (a `TypedDict` in `agents.py`) backed by YAML files in `src/smolagents/prompts/`.

Two design invariants are worth internalizing because they shape everything:

First, memory is not a message list.
It is a list of semantically typed steps, and the message list handed to the model is derived fresh on every iteration by `MultiStepAgent.write_memory_to_messages`, which concatenates `step.to_messages()` for every step.
This is a projection architecture: the source of truth is structured, and the LLM view is a render.
baby-agent does the opposite (the message list is the source of truth), and the trade-offs are discussed in section 14.

Second, termination is a tool.
The loop does not end when the model stops calling tools; it ends when the model calls the `final_answer` tool (a `FinalAnswerTool` from `src/smolagents/default_tools.py` that is force-added to every agent in `MultiStepAgent._setup_tools` via `self.tools.setdefault("final_answer", FinalAnswerTool())`).
In the code paradigm this requires a trick: inside the executor, `final_answer` is wrapped so that calling it raises `FinalAnswerException`, a class that deliberately inherits from `BaseException` rather than `Exception` "to prevent being caught by generic `except Exception` clauses in agent-generated code" (see `evaluate_python_code` in `local_python_executor.py`).
That detail, an exception designed to tunnel through the model's own error handling, is a good example of the kind of adversarial-robustness thinking the code paradigm demands.

## 4. Repository structure walkthrough

The repository is a conventional Hugging Face Python library layout.

Top level:

- `README.md`: positioning, quickstart, and the mermaid diagram of the ReAct loop.
- `CONTRIBUTING.md`, `AGENTS.md`, `CODE_OF_CONDUCT.md`, `SECURITY.md`: contribution and security policy. `AGENTS.md` is four lines of guidance for AI coding agents working on the repo.
- `pyproject.toml`: setuptools build, minimal core dependencies (huggingface-hub, requests, rich, jinja2, pillow, python-dotenv), and a long list of optional extras (`[openai]`, `[litellm]`, `[docker]`, `[e2b]`, `[modal]`, `[blaxel]`, `[mcp]`, `[telemetry]`, `[toolkit]`, `[vllm]`, `[mlx-lm]`, `[transformers]`, `[bedrock]`, `[gradio]`, `[vision]`, plus `[quality]`, `[test]`, `[dev]`).
- `Makefile`: three targets, `quality` (ruff check plus format check), `style` (ruff autofix), `test` (pytest over `./tests/`).
- `e2b.toml`: E2B sandbox template config.
- `docs/source/`: the documentation, per-language (`en`, `es`, `hi`, `ko`, `zh`), organized as `conceptual_guides/`, `tutorials/`, `examples/`, `reference/`.
- `examples/`: runnable programs, including `open_deep_research/` (a GAIA-benchmark research agent that is the flagship demo), `smolagents_benchmark/`, `sandboxed_execution.py`, `async_agent/`, `server/`, `plan_customization/`, and RAG/text-to-SQL examples.
- `tests/`: the pytest suite, discussed in section 13.

The package, `src/smolagents/`, is 18 modules plus a prompts directory:

- `agents.py` (1,814 lines): `MultiStepAgent`, `ToolCallingAgent`, `CodeAgent`, `RunResult`, the `PromptTemplates` TypedDicts, and the `AGENT_REGISTRY` allowlist used for safe deserialization.
- `memory.py` (317 lines): the step dataclasses, `AgentMemory`, and `CallbackRegistry`.
- `models.py` (2,102 lines): `ChatMessage` and friends, the `Model` base class, and roughly ten provider subclasses. The largest module in the package.
- `tools.py` (1,422 lines): `BaseTool`, `Tool`, the `@tool` decorator, `ToolCollection`, Hub push/pull, Space/Gradio/LangChain adapters, and `validate_tool_arguments`.
- `default_tools.py` (698 lines): `FinalAnswerTool`, `PythonInterpreterTool`, `UserInputTool`, `WebSearchTool`, `DuckDuckGoSearchTool`, `GoogleSearchTool`, `ApiWebSearchTool`, `VisitWebpageTool`, `WikipediaSearchTool`, `SpeechToTextTool`, and the `TOOL_MAPPING` registry behind `add_base_tools=True`.
- `local_python_executor.py` (1,768 lines): the AST-walking restricted interpreter and `LocalPythonExecutor`.
- `remote_executors.py` (1,076 lines): `RemotePythonExecutor` plus the four sandbox implementations.
- `serialization.py` (514 lines): `SafeSerializer`, the JSON-with-type-markers serializer used to move state into and out of sandboxes without pickle.
- `monitoring.py` (273 lines): `AgentLogger`, `Monitor`, `TokenUsage`, `Timing`, `LogLevel`.
- `mcp_client.py` (171 lines): `MCPClient`, wrapping the `mcpadapt` library to import MCP server tools as smolagents `Tool`s.
- `agent_types.py` (284 lines): `AgentText`, `AgentImage`, `AgentAudio` wrapper types so multimodal outputs behave both as native objects and as strings in the transcript.
- `_function_type_hints_utils.py` (431 lines): docstring and type-hint parsing that turns a Python function signature into a JSON schema (adapted from transformers), powering `@tool`.
- `tool_validation.py` (263 lines): `MethodChecker`, an AST visitor that validates tool source is self-contained (no undefined names, no local imports) before Hub export.
- `utils.py` (606 lines): the `AgentError` hierarchy, `parse_code_blobs`, `truncate_content`, `BASE_BUILTIN_MODULES`, and misc helpers.
- `cli.py` (294 lines): the `smolagent` console command, including an interactive wizard.
- `vision_web_browser.py` (247 lines): the `webagent` command, a selenium/helium browser agent.
- `gradio_ui.py` (464 lines): a chat UI that streams agent steps into Gradio.
- `prompts/`: `code_agent.yaml`, `structured_code_agent.yaml`, `toolcalling_agent.yaml`.

Why this layout: the package is flat because the dependency graph is a shallow tree with `agents.py` as the root consumer.
The prompts are packaged data files (`[tool.setuptools.package-data]` includes `smolagents.prompts = ["*.yaml"]`) loaded via `importlib.resources`, which keeps multi-hundred-line prompts out of Python source while shipping them in the wheel.

## 5. Anatomy of a run

This section traces `agent.run("...")` for a `CodeAgent` with the local executor, naming the real code paths.

Construction first.
`CodeAgent.__init__` (`agents.py`) resolves the authorized import list (`BASE_BUILTIN_MODULES` union `additional_authorized_imports`), loads `prompts/code_agent.yaml` through `importlib.resources` unless custom templates are passed, resolves the code block tags (default `("<code>", "</code>")`, or markdown fences if `code_block_tags="markdown"`), then calls `MultiStepAgent.__init__`.
The base init validates prompt template completeness, wires managed agents (`_setup_managed_agents`), builds the tool dict and force-adds `final_answer` (`_setup_tools`), checks name uniqueness across tools and managed agents (`_validate_tools_and_managed_agents`), creates `AgentMemory`, `AgentLogger`, and `Monitor`, and registers step callbacks in a `CallbackRegistry` (`_setup_step_callbacks`), always including `Monitor.update_metrics` for `ActionStep`.
Back in `CodeAgent.__init__`, `create_python_executor()` instantiates the executor for `executor_type` ("local" by default; otherwise one of the four remote classes, and notably managed agents are rejected for remote executors).

`MultiStepAgent.run(task, stream=False, reset=True, images=None, additional_args=None, max_steps=None)` then does the following:

1. Stores the task; if `additional_args` is given, merges it into `self.state` and appends a note to the task text telling the model these variables exist.
2. Rebuilds `self.memory.system_prompt` from `initialize_system_prompt()` (a Jinja2 render of the system prompt template with tools, managed agents, authorized imports, and custom instructions as variables; see `populate_template` at the top of `agents.py`).
3. If `reset=True`, clears memory steps and monitor counters. If `reset=False`, the previous run's steps remain, which is smolagents' version of a continued conversation.
4. Appends a `TaskStep(task, task_images)` to memory.
5. If a python executor exists, calls `python_executor.send_variables(self.state)` and `python_executor.send_tools({**self.tools, **self.managed_agents})`. This is the moment tools are injected into the interpreter namespace, and for remote executors the moment tool source code is shipped into the sandbox.
6. Delegates to `_run_stream(task, max_steps, images)`. In non-stream mode it drains the generator to a list and asserts the last event is a `FinalAnswerStep`.

`_run_stream` is the ReAct loop.
Each iteration:

- Checks `interrupt_switch` (settable from another thread via `agent.interrupt()`).
- If `planning_interval` is set and this is step 1 or a multiple of the interval, runs `_generate_planning_step`, which renders either the `initial_plan` template or the `update_plan_pre_messages`/`update_plan_post_messages` pair around a summary-mode view of memory, calls the model with stop sequence `<end_plan>`, and appends a `PlanningStep`.
- Creates an `ActionStep` with a step number and start time, then iterates `self._step_stream(action_step)`.
- If a yielded `ActionOutput` has `is_final_answer=True`, runs `final_answer_checks` (user-supplied validators receiving the answer, the memory, and the agent) via `_validate_final_answer`, and sets the exit flag.
- Error policy in the `except` clauses: `AgentGenerationError` (model call itself failed) is re-raised and kills the run because it is an infrastructure error; any other `AgentError` (parsing failed, code raised, tool failed) is stored on `action_step.error` and the loop continues, because those are model-correctable.
- The `finally` block calls `_finalize_step` (stamps end time, fires callbacks) and appends the step to memory.

If the loop exits with no final answer after `max_steps`, `_handle_max_steps_reached` calls `provide_final_answer`, which makes one more model call over the whole memory with the `final_answer` prompt templates ("An agent tried to answer a user query but it got stuck..."), records an `ActionStep` carrying an `AgentMaxStepsError`, and uses that as the answer.
This is a graceful degradation baby-agent's forced `finish` via `tool_choice` also implements, by different means.

Inside one step, `CodeAgent._step_stream` does the think-act-observe cycle:

1. `write_memory_to_messages()` renders the full memory into `ChatMessage` objects, stored on `memory_step.model_input_messages` (so every step records exactly what the model saw).
2. Calls `self.model.generate(...)` (or `generate_stream`) with stop sequences `["Observation:", "Calling tools:"]` plus the closing code tag. Stopping on "Observation:" prevents the model from hallucinating its own observations, a classic ReAct failure mode.
3. If the model did not end with the closing code tag, appends it to the stored assistant message, "to nudge subsequent LLM calls to finish with this end code sequence" (comment in source).
4. Parses the code with `parse_code_blobs` (`utils.py`), which tries the configured tags, falls back to markdown fences, and as a last resort checks whether the entire output parses as Python. Failures raise `AgentParsingError` with a corrective message.
5. Runs `fix_final_answer_code` to repair `final_answer = ...` assignments into calls.
6. Wraps the code as a synthetic `ToolCall(name="python_interpreter", arguments=code_action)` for the memory record, then invokes `self.python_executor(code_action)`, getting back a `CodeOutput(output, logs, is_final_answer)`.
7. Builds the observation string: "Execution logs:\n" plus captured prints, plus "Last output from code snippet:\n" plus the truncated repr of the last expression value. Stores it on `memory_step.observations`. On exception it raises `AgentExecutionError`, and any print output captured before the crash is still preserved into observations.
8. Yields `ActionOutput(output, is_final_answer)`.

The next iteration re-renders memory, and the model sees its own prior code as assistant messages and observations as messages with the tool-response role.
`ActionStep.to_messages` (`memory.py`) is the exact rendering: model output as assistant text, tool calls as a `MessageRole.TOOL_CALL` message, observations as `MessageRole.TOOL_RESPONSE` prefixed "Observation:", and errors as a tool-response message ending with "Now let's retry: take care not to repeat previous errors!".

Finally, back in `run`, if `return_full_result=True` the method sums `token_usage` across steps and returns a `RunResult(output, state, steps, token_usage, timing)`; otherwise it returns the bare output.

`ToolCallingAgent._step_stream` differs only in the middle: it passes `tools_to_call_from=self.tools_and_managed_agents` so the provider's native tool-call API is used, falls back to `model.parse_tool_calls` for providers that return tool calls as text, then executes via `process_tool_calls`, which runs multiple tool calls in parallel through a `ThreadPoolExecutor` (with `contextvars.copy_context()` propagation), validates arguments with `validate_tool_arguments`, and enforces that a `final_answer` call is not mixed with other calls.
It also has a small state-variable indirection (`_substitute_state_variables`): if an argument string names a key in `agent.state` (like "image.png" stored from a previous step), the actual object is substituted, which is how a JSON protocol passes non-string objects between tools.

## 6. The tool system

The concept: a tool is a typed, documented callable whose metadata must be good enough to serve as the model-facing API contract.
smolagents pushes this further than most frameworks because the same tool must be presentable in two forms: a JSON schema for `ToolCallingAgent`, and a Python function stub for `CodeAgent`'s system prompt.

`Tool` (`src/smolagents/tools.py`) is an abstract class with class attributes `name`, `description`, `inputs` (a dict of `{arg: {"type": ..., "description": ..., "nullable": ...}}`), `output_type`, and optional `output_schema`, plus a `forward()` method for the implementation.
Two mechanisms are notable:

- Validation at subclass definition time: `__init_subclass__` wraps `__init__` via `validate_after_init`, so every instantiation runs `validate_arguments`, which type-checks the metadata attributes, checks `name` is a valid Python identifier, checks every input type against `AUTHORIZED_TYPES` (string, boolean, integer, number, image, audio, array, object, any, null), and, crucially, introspects the `forward` signature to verify its parameters exactly match the declared `inputs`, including nullable consistency. Metadata drift between docs and implementation is a construction-time error, not a runtime surprise.
- Lazy setup: `setup()` is called on first invocation rather than at construction, for tools with expensive initialization such as loading a model (`PipelineTool` uses this).

`__call__` accepts either kwargs or a single dict of arguments (models produce both), optionally sanitizes inputs and outputs through the `agent_types.py` wrappers, and invokes `forward`.

The `@tool` decorator (function `tool` in `tools.py`) is the ergonomic path: it runs `get_json_schema` from `_function_type_hints_utils.py` over the function's type hints and Google-style docstring to derive name, description, input schema, and output type, then dynamically constructs a `SimpleTool` subclass whose `forward` is the function.
It also reconstructs the class source code as a string and stores it on `SimpleTool.__source__`, because serializing a tool for the Hub or for a remote sandbox means shipping its source.
This source-as-data theme runs through the whole tool system: `Tool.to_dict` produces `{name, code, requirements}` where requirements are inferred by scanning imports in the code, `Tool.from_code` reconstructs a tool by executing its source, and `get_tools_definition_code` concatenates tool sources for injection into a remote sandbox.

Prompt rendering: `Tool.to_code_prompt` renders the tool as a stubbed Python function with a docstring (signature, arg docs, and, if `output_schema` is present, the JSON schema of the return value plus an instruction that structured outputs can be chained without intermediate prints).
`Tool.to_tool_calling_prompt` renders the flat name/description/inputs form.
The system prompt templates iterate `tools.values()` and call the appropriate renderer.

Hub integration: `Tool.push_to_hub(repo_id)` creates a Gradio Space containing `tool.py`, `app.py`, and `requirements.txt`; `Tool.from_hub(repo_id, trust_remote_code=True)` downloads and executes that code.
The `trust_remote_code=True` requirement is mandatory and the docstrings repeatedly warn that loading a tool means executing its code.
`tool_validation.py`'s `MethodChecker` enforces exportability at `to_dict` time: a tool's source must be self-contained (no captured globals, no relative imports), which is exactly the property needed for both Hub sharing and sandbox shipping.

Interop adapters: `Tool.from_space` (call any HF Space via `gradio_client`), `Tool.from_gradio`, `Tool.from_langchain`, and `ToolCollection.from_mcp` (via `MCPClient` in `mcp_client.py`, built on the `mcpadapt` package), plus `ToolCollection.from_hub` for Hub-hosted tool collections.
MCP support includes optional structured output (`structured_output=True`), which maps an MCP tool's `outputSchema` onto the `Tool.output_schema` attribute, feeding rule 5 of the code agent prompt (chaining structured outputs in one block).

Default tools live in `default_tools.py`, gated behind the `[toolkit]` extra, and are registered in `TOOL_MAPPING` for `add_base_tools=True`.
Note `PythonInterpreterTool`, which exposes the restricted interpreter as an ordinary tool for `ToolCallingAgent`s (a JSON agent that can still run Python when needed); `_setup_tools` deliberately excludes it for `CodeAgent` since code execution is already the action channel.

## 7. The model abstraction layer

The concept: the agent needs exactly one operation from a model, "messages in, assistant message out," but providers differ in message shapes, role vocabularies, tool call APIs, stop-sequence support, and multimodal encodings.
`models.py` normalizes all of it behind `Model.generate(messages, stop_sequences=None, response_format=None, tools_to_call_from=None, **kwargs) -> ChatMessage`.

The message types are dataclasses, not provider objects: `ChatMessage(role, content, tool_calls, raw, token_usage)`, `ChatMessageToolCall`, `ChatMessageStreamDelta`, plus `MessageRole`, an enum that includes the internal roles `tool-call` and `tool-response` used by memory rendering.
`tool_role_conversions` maps those internal roles back to provider-acceptable ones at call time.
`get_clean_message_list` (module-level function) is the workhorse: role conversion, flattening structured content to plain text for providers that need it (`flatten_messages_as_text`), image-to-base64-URL conversion, and merging consecutive same-role messages (many APIs reject user-user sequences, which the memory projection can produce).

`Model` subclass inventory: `ApiModel` (adds client creation and optional client-side rate limiting via the `rate_limit` parameter backed by `ratelimit`) with children `InferenceClientModel` (HF Inference Providers), `LiteLLMModel` and `LiteLLMRouterModel` (hundred-plus providers through LiteLLM), `OpenAIModel` (formerly `OpenAIServerModel`, any OpenAI-compatible endpoint), `AzureOpenAIModel`, `AmazonBedrockModel`; and the local family `TransformersModel`, `VLLMModel`, `MLXModel`.
`MODEL_REGISTRY` maps class names for `from_dict` deserialization, mirroring `AGENT_REGISTRY`.

Details worth stealing:

- `_prepare_completion_kwargs` implements a clear precedence order (constructor kwargs override call kwargs override specific parameters) and a `REMOVE_PARAMETER` sentinel so a user can strip a default parameter entirely for providers that reject it.
- `supports_stop_parameter` (module function) special-cases model families that reject `stop` (OpenAI o-series, gpt-5 family, grok-4), keyed off the model id with a regex. Provider quirks are encoded once, centrally.
- `parse_tool_calls` recovers tool calls from plain text via `get_tool_call_from_text` and `parse_json_blob` for models without native tool call APIs; `ToolCallingAgent` calls it as a fallback, which is what lets JSON agents run on raw open models.
- `agglomerate_stream_deltas` folds a list of `ChatMessageStreamDelta` (including partial tool call deltas) back into one `ChatMessage`, so streaming and non-streaming paths converge on the same downstream types.
- `CODEAGENT_RESPONSE_FORMAT` is a strict JSON schema `{thought, code}` used when `use_structured_outputs_internally=True`: structured decoding guarantees parseable output while the prompt still gets a free-form thought field. This is an interesting middle path between free text and constrained generation.

There is no retry logic and no cost accounting in the model layer: a transient provider error surfaces as `AgentGenerationError` and kills the run.
baby-agent's `llm.py` (retry with backoff, per-model pricing, cost aggregation) is genuinely ahead here; smolagents delegates cost tracking to telemetry platforms and retries to LiteLLM configuration if you use it.

## 8. The Python execution stack

This is the part of smolagents most relevant to baby-agent's new Docker sandbox, and it is the deepest sustained engineering effort in the library.
The design question: if the model's actions are Python, what executes that Python, with what blast radius?
smolagents' answer is a two-tier system: a restricted local interpreter as the friction-free default, and real sandboxes for actual security, with the docs (README and `docs/source/en/tutorials/secure_code_execution.md`) stating flatly that the local executor "is not a security sandbox... and must not be used as a security boundary."

### 8.1 The executor contract

`PythonExecutor` (`local_python_executor.py`) is a three-method ABC:

```python
class PythonExecutor(ABC):
    def send_tools(self, tools: dict[str, Tool]) -> None: ...
    def send_variables(self, variables: dict[str, Any]) -> None: ...
    def __call__(self, code_action: str) -> CodeOutput: ...
```

`CodeOutput` is `(output, logs, is_final_answer)`.
The contract encodes the paradigm's needs: a persistent namespace that tools and state can be pushed into, snippet-at-a-time execution, print capture separated from the last expression value, and in-band final answer signaling.
Every executor, local or remote, satisfies exactly this interface, so `CodeAgent` is executor-agnostic.

### 8.2 LocalPythonExecutor: a hand-written AST interpreter

`LocalPythonExecutor` does not `exec()` the model's code.
It parses it with `ast.parse` and evaluates the tree node by node in `evaluate_ast`, a 150-line isinstance dispatch over AST node types, each handled by its own function (`evaluate_call`, `evaluate_assign`, `evaluate_for`, `evaluate_class_def`, `evaluate_try`, `evaluate_with`, and about thirty more).
Anything not explicitly implemented raises `InterpreterError("X is not supported")`: the interpreter is an allowlist of language semantics, not a denylist of dangerous ones.

The restriction mechanisms, all in `local_python_executor.py`:

- Namespace control: names resolve only against the user state dict, `static_tools` (the agent's tools plus `BASE_PYTHON_TOOLS`, a curated dict of about fifty safe builtins like `len`, `range`, `sorted`, plus math functions), `custom_tools` (functions the model defined itself), and the exception table. There are no ambient builtins. `print` is a fake that appends to `state["_print_outputs"]` (a `PrintContainer`).
- Import gating: `evaluate_import` checks every import against the authorized list with `check_import_authorized`, which supports dotted paths and wildcard patterns (`numpy.*`). The default list `BASE_BUILTIN_MODULES` (`utils.py`) is eleven innocuous stdlib modules (collections, datetime, itertools, math, queue, random, re, stat, statistics, time, unicodedata). `DANGEROUS_MODULES` (os, sys, subprocess, socket, shutil, pathlib, io, builtins, multiprocessing, pty) exists as a reference list, but the real protection is the allowlist.
- Module wrapping: `get_safe_module` recursively copies an imported module, wrapping submodules, so that authorized packages cannot leak unauthorized submodules (the docs' example: `random._os.system(...)` is blocked because attribute access to module `os` fails the authorization check).
- Dunder blocking: `evaluate_attribute` and `nodunder_getattr` refuse any `__x__` attribute access, and `evaluate_call` refuses calling dunder-named functions except `__init__`, `__str__`, `__repr__` (`ALLOWED_DUNDER_METHODS`). This closes the classic sandbox escape `().__class__.__mro__[1].__subclasses__()`.
- Return value auditing: the `safer_eval` / `safer_func` decorators run `check_safer_result` on values produced by evaluation, rejecting module objects that are not authorized and functions matching `DANGEROUS_FUNCTIONS` (eval, exec, compile, `__import__`, os.system, os.popen, globals, locals). This catches indirect acquisition, such as a tool returning `os` or `getattr(some_obj, "system")` producing a dangerous callable.
- Builtin call filtering: in `evaluate_call`, any function whose module is `builtins` and which is not explicitly in `static_tools` is refused, so even if a builtin object leaks into the namespace it cannot be invoked.
- Resource limits: an operation counter incremented on every `evaluate_ast` call, capped at `MAX_OPERATIONS = 10_000_000`; `MAX_WHILE_ITERATIONS = 1_000_000` per while loop; and a wall clock timeout, default `MAX_EXECUTION_TIME_SECONDS = 30`, implemented in the `timeout` decorator by running `_execute_code` in a single-worker `ThreadPoolExecutor` and abandoning it on `future.result(timeout=...)` expiry. The docstring honestly notes the abandoned thread keeps running to completion in the background because Python threads cannot be killed; baby-agent's subprocess-based `run_shell` timeout is strictly stronger here.
- Output capping: print output is truncated to `DEFAULT_MAX_LEN_OUTPUT = 50_000` chars via `truncate_content`.

Control flow inside the interpreter is modeled with exceptions: `BreakException`, `ContinueException`, `ReturnException`, and the aforementioned `FinalAnswerException(BaseException)`.
`evaluate_python_code` wraps `final_answer` in `static_tools` so it raises the latter, and translates any other exception into an `InterpreterError` naming the offending source line via `ast.get_source_segment`.

The quality-of-life details matter for agent success rates: `evaluate_subscript` catches KeyError and appends `difflib.get_close_matches` suggestions ("Maybe you meant one of these indexes instead"), and unauthorized-import errors list the authorized imports so the model can adapt.
Error messages here are prompts, and the interpreter is written with that awareness.

The honest assessment, stated in the README in bold: this is best-effort mitigation, bypassable by a determined attacker, useful as a first layer against accidental damage and casual prompt injection, not as a boundary.
It has 164 tests in `tests/test_local_python_executor.py`, the largest test file in the repo, much of it regression tests for specific escape attempts.

### 8.3 The remote executors

`remote_executors.py` defines `RemotePythonExecutor`, the shared base, with four subclasses: `E2BExecutor`, `DockerExecutor`, `ModalExecutor`, `BlaxelExecutor`.
The architecture is identical across them: the agent loop, the model calls, and the tools' metadata stay on the host; only code strings cross into the sandbox, and only outputs come back.

The shared base solves three problems that any code-sandbox integration hits, and each is directly relevant to baby-agent's Docker work:

1. Getting tools into the sandbox. `send_tools` collects each tool's pip requirements from `tool.to_dict()["requirements"]`, installs them in the sandbox (`install_packages` runs `!pip install ...` in the kernel), then generates the tools' full source with `get_tools_definition_code(tools)` and executes it remotely. Tools therefore run inside the sandbox, in the same process as the model's code. This is a real trade-off: a tool holding an API key would expose that key to sandboxed code, which is precisely why the docs say the snippet-sandbox approach "doesn't support multi-agents" (a managed agent is a tool that needs model credentials) and why `CodeAgent.create_python_executor` raises if you combine `managed_agents` with a remote executor.
2. Getting state in. `send_variables` serializes the variables dict with `SafeSerializer` (`serialization.py`), a JSON format with `__type__` markers for tuples, sets, bytes, datetimes, Decimals, Paths, numpy arrays, PIL images, and dataclasses. Pickle is refused by default (`allow_pickle=False`); enabling it is documented as a security risk since unpickling in either direction is code execution. The deserializer is itself shipped as source into the sandbox (`SafeSerializer.get_deserializer_code`), because the sandbox may not have smolagents installed.
3. Getting the final answer out. This is the most intricate piece: `_patch_final_answer_with_exception` dynamically subclasses the agent's `FinalAnswerTool` and replaces `forward` with a version that serializes its argument (safe JSON, with an inlined serializer because closures do not survive source extraction) and raises `FinalAnswerException` inside the sandbox. The executor then recognizes that exception name in the kernel's error channel and deserializes the value with `_deserialize_final_answer`, which enforces the `safe:` / `pickle:` prefix protocol. The final answer thus tunnels out through the error channel of the remote kernel, marked `is_final_answer=True` on the returned `CodeOutput`.

The transport layer: three of the four executors (Docker, Modal, Blaxel) do not invent a protocol; they run a Jupyter Kernel Gateway inside the sandbox and speak the standard Jupyter wire protocol over a websocket.
`_websocket_send_execute_request` builds an `execute_request` message; `_websocket_run_code_raise_errors` consumes the reply stream, accumulating `stream` messages as logs, taking `execute_result` text/plain as the output value, mapping `error` messages to either the final answer (if `ename == "FinalAnswerException"`) or an `AgentError` carrying the remote traceback, and terminating on kernel `status: idle`.
Choosing Jupyter buys them statefulness (the kernel holds the namespace between snippets), `!pip install` magics, rich output handling, and a battle-tested protocol, at the price of a heavier sandbox image.

`DockerExecutor` specifically, since Kit just built one of these:

- Default image: a generated Dockerfile `FROM python:3.12-bullseye` that pip-installs `jupyter_kernel_gateway jupyter_client ipykernel`, exposes 8888, and runs `jupyter kernelgateway` bound to 0.0.0.0. Overridable via `dockerfile_content`, and `build_new_image=False` reuses an existing image.
- Construction: connect to the daemon via `docker.from_env()`, build if needed, run detached with port 8888 mapped to a host-configurable `host:port`, generate a `secrets.token_urlsafe(16)` auth token passed as the `KG_AUTH_TOKEN` env var so the kernel gateway is not an open local RCE service, poll container status, `_wait_for_server` polls `/api/kernelspecs` until Jupyter answers, then create a kernel over HTTP (`_create_kernel_http` POSTs to `/api/kernels`) and derive the websocket URL.
- Execution: one websocket connection per snippet (`closing(create_connection(self.ws_url))`), delegating to the shared websocket runner.
- Lifecycle: `cleanup()` stops and removes the container; `CodeAgent` implements `__enter__`/`__exit__` so `with CodeAgent(..., executor_type="docker") as agent:` guarantees teardown. The docs' "best practices" section additionally recommends memory/CPU/pid limits, `cap_drop=["ALL"]`, `security_opt=["no-new-privileges"]`, and network restrictions, which the default `DockerExecutor` does not apply on its own but accepts through `container_run_kwargs`.

`E2BExecutor` is the thinnest because E2B's `e2b_code_interpreter.Sandbox.run_code` already provides a stateful cloud kernel with structured results; the executor mostly maps E2B's result object (which can carry png/jpeg/chart/html/markdown attributes) into `CodeOutput`, including decoding image results into PIL images.
`ModalExecutor` builds a `modal.Sandbox` from a `debian_slim` image with the kernel gateway installed, exposes the port through a Modal tunnel, and injects the auth token via a Modal secret.
`BlaxelExecutor` targets Blaxel's micro-VMs (marketed on sub-25ms resume from hibernation), creating a sandbox from a `blaxel/jupyter-notebook` image via their API and speaking the same Jupyter websocket protocol through their authenticated proxy.

The documentation (`secure_code_execution.md`) frames all of this as "approach 1: sandbox the snippets" and contrasts it with "approach 2: run the entire agentic system inside the sandbox," which supports multi-agents and keeps credentials out of the host-sandbox seam but requires shipping API keys into the sandbox; it provides recipes for both, including a hardened DIY Docker recipe (non-root `nobody` user, dropped capabilities, memory and pid limits) that is arguably closer to what baby-agent's sandbox should look like than the built-in `DockerExecutor`.

### 8.4 Lessons for a shell-based sandbox

Two structural differences from baby-agent's `run_shell`-in-Docker are worth noticing.
First, smolagents sandboxes a persistent interpreter session, not individual commands: state (variables, imports, defined functions) survives across steps because the kernel process survives.
Equivalent power in a shell paradigm requires either a persistent container with a persistent shell session or accepting statelessness.
Second, the trust seam is explicit: everything inside the sandbox, including tool code, is treated as untrusted output, and the only typed channel back is the serializer with its `safe:` prefix protocol.
That maps directly onto baby-agent's `wrap_untrusted` framing, but smolagents applies it to the value channel (deserialization) rather than only the text channel.

## 9. Memory and state

The conceptual choice: memory is an append-only log of typed steps, and the model's context window is a view over it.

`AgentMemory` (`memory.py`) holds `system_prompt` (a `SystemPromptStep`) and `steps`, a list of `TaskStep | ActionStep | PlanningStep`.
Each step class implements `to_messages(summary_mode)` and `dict()`.
The key renderings were described in section 5; two flags matter:

- `summary_mode=True` (used when generating an updated plan) omits the system prompt, prior model outputs, and prior plans, keeping only tasks and observations, so the planning model sees evidence rather than its own prior reasoning. The comment in `_generate_planning_step` explains the intent: "removing previous planning messages avoids influencing too much the new plan."
- `PlanningStep.to_messages` appends a synthetic user message "Now proceed and carry out this plan." purely to force a role change, with a comment noting it prevents models from simply continuing the plan text.

State beyond the transcript lives in two places.
`agent.state` is a plain dict for out-of-band objects: `additional_args` from `run()` land here, and `ToolCallingAgent` stores images/audio produced by tools here under names like "image.png" while putting only the name in the transcript.
For `CodeAgent`, the executor's namespace is a second, richer state store: every variable the model has assigned persists across steps in `python_executor.state` (local) or the remote kernel.

The memory tutorial (`docs/source/en/tutorials/memory.md`) shows the intended extension points: `agent.replay()` for pretty-printed post-mortems (implemented as `AgentMemory.replay`), direct mutation of `agent.memory.steps`, step callbacks that prune old screenshots from earlier `ActionStep.observations_images` (their answer to context bloat in vision agents), and running the loop one step at a time from outside by constructing `ActionStep`s manually.

What smolagents does not have: automatic context compaction.
`write_memory_to_messages` renders everything since the task began, so a long run grows linearly until the provider's context limit errors the run.
The mitigations are manual (callbacks that edit memory, `planning_interval` to periodically consolidate a plan, `truncate_content` capping individual observations at 20k chars).
baby-agent's LLM-summary compaction with the tool-call protocol invariant is a genuine capability smolagents lacks, and it lacks it partly because the step-projection architecture would make it easy to add (render old steps in a summary mode) and nobody has.
There is also no persistence: memory is in-process only, `RunResult.steps` gives you dicts to save yourself, and there is no equivalent of baby-agent's Store/SQLite/resume machinery.

## 10. Multi-agent support

The concept: a managed agent is just a tool with a mind.
`MultiStepAgent` accepts `managed_agents`, each of which must have `name` and `description`.
`_setup_managed_agents` grafts tool-like metadata onto them: `inputs = {task, additional_args}` and `output_type = "string"`, so they render in prompts exactly like tools (the code agent prompt renders them as `def {name}(task: str, additional_args: dict) -> str` stubs, charmingly telling the model "this team member is a real human").

Invocation goes through `MultiStepAgent.__call__`: the manager's chosen task string is wrapped in the `managed_agent.task` Jinja template (which instructs the sub-agent to return a three-part answer: short version, detailed version, additional context), a full `run()` executes on the sub-agent, and the result is wrapped in the `managed_agent.report` template.
With `provide_run_summary=True`, the sub-agent also appends a truncated transcript of its steps inside `<summary_of_work>` tags.
For a `CodeAgent` manager, calling a sub-agent is just a function call inside a snippet, so a manager can fan out to sub-agents inside a loop, pass computed arguments, and post-process reports, all in one action.
`_validate_tools_and_managed_agents` enforces global name uniqueness across tools, sub-agents, and the agent's own name.

Constraints: remote executors reject managed agents (section 8.3), and there is no parallelism at the framework level; sub-agent calls execute synchronously inside the manager's step (though a code action could in principle not parallelize them anyway, since the local interpreter exposes no threading).
`AgentLogger.visualize_agent_tree` renders the hierarchy with tools and descriptions as a Rich tree for debugging.

## 11. Prompt templates

The concept: prompts are data, not code.
All model-facing text lives in three YAML files under `src/smolagents/prompts/` (`code_agent.yaml`, `structured_code_agent.yaml`, `toolcalling_agent.yaml`), each a `PromptTemplates` structure: `system_prompt`, `planning.{initial_plan, update_plan_pre_messages, update_plan_post_messages}`, `managed_agent.{task, report}`, `final_answer.{pre_messages, post_messages}`.
They are Jinja2 templates rendered by `populate_template` (`agents.py`) with `StrictUndefined`, so a typo'd variable is a loud error.
Template variables include `tools`, `managed_agents`, `authorized_imports`, `custom_instructions` (the `instructions` constructor arg), and the code block tags.

The `code_agent.yaml` system prompt (313 lines) is worth reading in full as prompt engineering: it teaches the Thought/Code/Observation cycle, then provides six worked few-shot examples using notional tools (each a compressed lesson: chaining via print, one-shot computation, using injected state variables, recovering from a failed search by broadening the query, looping over tools, cross-checking sources), then renders the real tools as Python stubs, then lists eleven numbered rules.
The rules encode operational learnings: rule 4/5 distinguish chaining behavior based on whether a tool has an output schema, rule 6 bans repeating identical calls, rule 7 bans shadowing tool names, rule 10 states that state persists between executions.
The planning prompts implement a structured "facts survey then plan" format with an `<end_plan>` stop tag, and the update variant explicitly tells the model how many steps remain.

Customization is layered: `instructions` for appending guidance without touching the template, or a full `prompt_templates` dict to replace everything; `MultiStepAgent.__init__` validates that custom templates contain every required key.
Compare with baby-agent's prompts-in-`config.py`: same philosophy (prompts versioned with code), different mechanics (YAML plus Jinja versus Python constants), with the YAML approach paying off mainly because smolagents must ship prompt variants (structured versus free-form) and let users override them wholesale.

## 12. Error handling and observability

### 12.1 Errors

The taxonomy lives in `utils.py`: `AgentError` is the base, with `AgentParsingError`, `AgentExecutionError` (subclassed by `AgentToolCallError` for bad arguments and `AgentToolExecutionError` for tool crashes), `AgentMaxStepsError`, and `AgentGenerationError`.
The design principle, enforced in `_run_stream`'s except clauses, is the same one baby-agent's `ToolError` encodes: classify errors by who can fix them.
`AgentGenerationError` means the infrastructure failed (the model call itself), so it propagates and kills the run.
Every other `AgentError` means the model did something wrong, so it is recorded on the step, rendered into the next context ("Error:\n... Now let's retry: take care not to repeat previous errors! If you have retried several times, try a completely different approach."), and the loop continues.
A quirk worth noting: `AgentError.__init__` takes the logger and logs itself on construction, a side-effecting constructor that guarantees no error goes unlogged but would raise eyebrows in review.

Interpreter errors get the model-facing treatment described in section 8.2, and `ToolCallingAgent.execute_tool_call` wraps tool failures with "Please try again or use another tool."
Everywhere, the error message is written for an LLM reader first.

### 12.2 Observability

Three layers:

- Console: `AgentLogger` (`monitoring.py`) wraps a Rich `Console` with levels (OFF, ERROR, INFO, DEBUG) and structured renderers (`log_task` panel per run, `log_rule` per step, `log_code` for actions, `log_markdown` for model output). A defensive detail: `sanitize_for_rich` escapes control characters and stray markup from tool output before rendering, because arbitrary tool payloads crashed Rich's parser in the past (the comment in `log_task` documents this).
- Metrics: `Monitor` accumulates step durations and token counts from each `ActionStep.token_usage`, printed per step and retrievable via `get_total_token_counts`. `RunResult` carries aggregate token usage and `Timing` per run.
- Tracing: the real production story is OpenTelemetry. The `[telemetry]` extra pulls `openinference-instrumentation-smolagents`, an external instrumentor maintained in the OpenInference project; calling `SmolagentsInstrumentor().instrument()` wraps agent runs, steps, model calls, and tool calls in OTel spans, viewable in Phoenix, Langfuse, or any OTLP backend (`docs/source/en/tutorials/inspect_runs.md`). The hook surface that makes external instrumentation feasible is the `CallbackRegistry`: callbacks are registered per step type (`step_callbacks={ActionStep: cb}` or a plain list for backward compatibility), fired by `_finalize_step` with the step and the agent, and supported for planning and final answer steps too.

The contrast with baby-agent's tracing is architectural: baby-agent owns its trace format (Recorder events fanned out to JSONL sinks and a cost aggregator, persisted in SQLite and viewed in a Streamlit dashboard), whereas smolagents emits into the OTel ecosystem and owns nothing downstream.
The smolagents approach buys interoperability and zero storage code; the baby-agent approach buys full-fidelity local replay, resumability, and cost accounting without external services.

## 13. Testing and dev setup

The suite is pytest, in `tests/`, roughly 25 test modules; the biggest are `test_local_python_executor.py` (164 test functions), `test_agents.py` (69), `test_models.py` (47), `test_tools.py` (43), `test_remote_executors.py` (27).
That distribution is telling: the sandboxing interpreter gets more tests than the agents themselves, because it is the security-sensitive surface and accretes a regression test per discovered escape.

Structure and conventions:

- `tests/conftest.py` registers fixture modules (`tests/fixtures/agents.py`, `tests/fixtures/tools.py`) as pytest plugins and applies an autouse fixture that patches `MultiStepAgent.__init__` to default `verbosity_level=LogLevel.OFF`, silencing Rich output suite-wide.
- `tests/utils/markers.py` defines `require_run_all` (skip unless the `RUN_ALL` env var is set), used to gate tests needing real credentials or infrastructure, notably most of `test_remote_executors.py` (E2B and Docker end-to-end runs). Also `require_torch`, `require_soundfile` gating on installed extras.
- Model calls in agent tests are faked with lightweight `Model` subclasses returning canned `ChatMessage`s (see `tests/fixtures/agents.py`), so the agent loop, parsing, and memory logic are tested hermetically and fast.
- `test_all_docs.py` extracts and executes Python snippets from the documentation markdown (with `pytest-timeout` guards), so the docs are executable tests, a discipline worth copying.
- CI-relevant config in `pyproject.toml`: `addopts = "-sv --durations=0"`, ruff with line length 119 and isort configured for `known-first-party = ["smolagents"]`.

Dev setup, per `CONTRIBUTING.md`: `pip install -e ".[dev]"` (or `uv pip install -e "smolagents[dev] @ ."`), then `make quality` to lint, `make style` to autofix, `make test` to run the suite.
`.pre-commit-config.yaml` runs ruff check with autofix and ruff-format on commit.
The `[dev]` extra includes `[test]` which includes `[all]`, so a full dev install pulls every provider SDK and sandbox client; expect a heavy environment, and expect a handful of tests to fail or skip without the optional native pieces (mlx, vllm, docker daemon, API keys).

## 14. Comparison with baby-agent

### 14.1 Philosophy

Both projects share an unusual amount of philosophy for two codebases of such different scale: minimal abstraction, readable core loop in one file, errors written for the model, prompts versioned with code, tests as the safety net.
The fundamental divergence is the action paradigm and everything downstream of it.
baby-agent is a JSON tool calling agent whose power tools are filesystem verbs and a guarded shell; smolagents is a code-action agent whose single power tool is a Python interpreter, with everything else layered inside it.
A second divergence is audience: baby-agent optimizes for one user's workflows (persistence, resume, cost tracking, human approval), smolagents optimizes for a public ecosystem (provider matrix, Hub sharing, MCP, multi-language docs, backward-compatibility shims and `FutureWarning`s visible throughout the code).

### 14.2 Architecture, point by point

- Agent loop: same ReAct skeleton. smolagents' loop is generator-based (`_run_stream` yields typed events), which gives streaming UIs and step-level interception for free; baby-agent's driver loop returns at the end. smolagents adds periodic planning steps and final-answer validators; baby-agent adds per-invocation token budgets and lifetime counters that survive resume, which smolagents has no equivalent of.
- Termination: both use a tool (`final_answer` versus `finish`) and both have a forced path at the step cap (an extra summarization call versus `tool_choice` forcing). smolagents' `fix_final_answer_code` and `BaseException` tunneling show the extra cost of enforcing termination through a code channel.
- Memory: baby-agent's message list is the truth and is compacted by LLM summary under a protocol invariant; smolagents' typed step log is the truth and is re-rendered per step, with no compaction. smolagents' projection design is the better substrate (selective re-rendering, summary modes, replay come cheap); baby-agent's compaction is the better feature. Combining them (typed steps plus a compaction pass that swaps old steps for a summary step) is stronger than either.
- Model layer: baby-agent has retries, backoff, and cost accounting against one provider; smolagents has ten providers and no retries or costs. Different problems chosen.
- Tools: baby-agent defines JSON schemas by hand; smolagents derives them from type hints and docstrings and validates signature-versus-metadata consistency at class creation. smolagents' parallel tool execution mirrors baby-agent's `ThreadPoolExecutor` approach almost exactly (including `contextvars` propagation, which baby-agent should check it handles).
- Security posture: baby-agent trusts its own tools and jails their effects (path jail, shell allowlist, approval gate, `wrap_untrusted`); smolagents assumes the action channel itself is hostile and interposes an interpreter or a sandbox. baby-agent has human-in-the-loop approval, which smolagents entirely lacks (its `UserInputTool` is for questions, not approval gates); smolagents has real sandbox integrations, which baby-agent is only now building.
- Observability: OTel-and-ecosystem versus owned-JSONL-SQLite-Streamlit, discussed in section 12.2.
- Persistence and evals: baby-agent's Store, resume, and eval harness have no smolagents counterpart at all (the benchmark scripts in `examples/smolagents_benchmark/` are the nearest thing to evals). Conversely, smolagents' agent serialization (`save`, `push_to_hub`, `from_folder`) has no baby-agent counterpart.

### 14.3 What Kit could borrow

Concretely, in rough order of value:

1. Sandbox architecture for the Docker work: the persistent-kernel model (state survives across steps), an auth token on the in-container execution service even when bound to localhost, the typed serializer seam with an explicit safe/unsafe prefix protocol instead of ad-hoc string parsing, `with`-statement lifecycle guaranteeing container teardown, and the hardened-Dockerfile recipe from `secure_code_execution.md` (non-root user, `cap_drop=["ALL"]`, `no-new-privileges`, memory/cpu/pid limits) which exceeds smolagents' own default executor.
2. Deriving tool schemas from signatures: an `@tool`-style decorator over `_function_type_hints_utils.get_json_schema` would eliminate the hand-maintained schema dicts in `tools.py` (baby-agent's) and the drift risk they carry.
3. Step-typed memory as a substrate: even keeping the message list as the wire format, recording steps as typed objects with a `to_messages` projection would make baby-agent's compaction cleaner and enable `replay()` and summary modes.
4. Error messages with recovery affordances: the `difflib.get_close_matches` suggestions on bad dict keys and the "authorized imports are: [...]" listings are cheap, measurable win patterns for any model-facing error, including baby-agent's `ToolError` messages.
5. Final answer validators (`final_answer_checks`): programmatic acceptance criteria before a run is allowed to finish, a natural fit for baby-agent's eval-checker functions, promoted into the runtime loop.
6. Docs-as-tests (`test_all_docs.py`) and the `require_run_all` marker pattern for credentialed tests.
7. Considering a code-action mode: with the Docker sandbox in place, baby-agent could offer a `CodeAgent`-style mode nearly for free (persistent Python session in the container, tools exposed as functions), and the research the paradigm rests on (arXiv 2402.01030) suggests a 30 percent step reduction is available on multi-tool tasks.

What smolagents could learn from baby-agent, for symmetry: transient-error retries in the model layer, cost accounting, run persistence and resume, context compaction, and a human approval gate on dangerous actions.
None of these are exotic; they are the difference between a library optimized for demos and benchmarks and a tool optimized for daily driving.

## 15. Contributor's guide

How to get productive on the smolagents codebase, based on `CONTRIBUTING.md`, `AGENTS.md`, the Makefile, and the repository's observable conventions.

Setup:

1. Fork and clone, create a Python 3.10+ environment (the code uses modern syntax like `str | None`; 3.12 matches the default sandbox image).
2. `pip install -e ".[dev]"`, or with uv, `uv pip install -e "smolagents[dev] @ ."`. This installs `[all]` extras; if the full matrix fails to resolve on your platform (mlx on non-Mac, vllm without CUDA), install `[quality,test]` selectively minus the offenders and expect corresponding skips.
3. `pre-commit install` to get ruff check and ruff-format on commit (`.pre-commit-config.yaml`).
4. Verify with `make quality` and `make test` (or target a file: `pytest tests/test_agents.py -k something`). Note `addopts = "-sv"` makes output verbose by default.

Where tests live and how to write them: mirror module naming (`test_<module>.py`), put shared fixtures in `tests/fixtures/`, use fake `Model` subclasses rather than network calls, gate anything needing credentials or a Docker daemon behind `require_run_all` from `tests/utils/markers.py`, and remember the autouse fixture silences agent logging so do not assert on console output without opting out.
`AGENTS.md` states the house rules in full: follow OOP principles, be Pythonic, write unit tests for new functionality.

The PR flow is standard GitHub fork-and-PR; CONTRIBUTING emphasizes searching existing issues first, and that a good bug report includes OS and versions, a self-contained reproduction, and the full traceback.
Maintainership is Hugging Face-led (primary author Aymeric Roucher), with an open invitation for external maintainers.

Realistic first-contribution areas, judged from the codebase's own signals:

- The `LocalPythonExecutor`: unsupported AST nodes still surface regularly (the dispatch ends with "For now we refuse anything else. Let's add things as we need them."), and each new escape report needs a targeted fix plus regression test in `test_local_python_executor.py`. Small, well-scoped, high-review-attention changes.
- Default tools (`default_tools.py`): search providers rot; tools here are self-contained classes with clear test patterns in `test_default_tools.py` and `test_search.py`.
- Model subclasses (`models.py`): new providers and provider quirk fixes (stop-parameter support, tool-call parsing edge cases) follow a well-worn template.
- Documentation: five languages must be kept in sync under `docs/source/`, and `test_all_docs.py` means doc fixes are verifiable.
- Deprecation cleanups: the codebase carries dated shims (the `RunResult.messages` property scheduled for removal in 1.25, the `structured_output` FutureWarning in `mcp_client.py`) that are mechanical to retire when their windows lapse.

Gotchas a newcomer will hit:

- The wildcard-import `__init__.py`: `from .agents import *` etc., with an ordering comment about a circular dependency involving `cli.py`. Public API membership is controlled by each module's `__all__`; forgetting to update `__all__` silently hides your new class, and `test_import.py` checks importability.
- Prompt-parser coupling: the code block tags, the stop sequences in `_step_stream`, the parsing in `parse_code_blobs`, and the examples in `code_agent.yaml` must agree. Changing any one without the others breaks agents in ways only end-to-end tests catch.
- Tool source extraction: `@tool` and `Tool.to_dict` rely on `inspect.getsource` and AST surgery; tools defined in a REPL, with closures, or with extra decorators break serialization in non-obvious ways (see the warning about issue #1626 in `tools.py`).
- Everything is a `ChatMessage`, not a dict: passing raw dicts works at the public API boundary (there is coercion in `get_clean_message_list`) but internal code expects the dataclasses, and the internal roles `tool-call`/`tool-response` are not valid provider roles until converted.
- Backward compatibility is taken seriously: changed defaults go through `FutureWarning` cycles with version-numbered removal promises, and public signatures accumulate compatibility shims (`CallbackRegistry.callback` inspecting callback arity, `RunResult.__init__` accepting the deprecated parameter). PRs that break existing user code without a deprecation path will be pushed back on.
- The full `[dev]` install is heavy and some tests want live services; use `require_run_all` semantics rather than trying to make everything pass locally, and lean on CI for the credentialed matrix.

## 16. Closing assessment

smolagents earns its "smol" name where it counts: the loop in `agents.py` is genuinely readable end to end, and the two-agents-one-base design makes the code-versus-JSON comparison concrete rather than rhetorical.
The real intellectual contributions are the paradigm commitment backed by citations and benchmarks, the honest two-tier execution story (a best-effort AST interpreter that never claims to be a boundary, plus four interchangeable real sandboxes behind a three-method interface), and the discipline of treating every model-facing string, prompts and error messages alike, as part of the product.
Its gaps (no retries, no cost tracking, no persistence, no compaction, no approval gates) are exactly the operational muscles baby-agent has already built, which makes the two codebases unusually complementary study material: one teaches how to make the action channel maximally expressive and safe, the other how to make an agent dependable enough to use every day.
