"""Builtin tool definitions and shared execution for builtin and MCP tools."""

import concurrent.futures
import inspect
import json
import os
import time
from collections.abc import Callable, Mapping
from typing import Any

from openai.types.chat import ChatCompletionFunctionToolParam

from baby_agent import config, context, mcp, sandbox, tracing
from baby_agent.errors import ToolError
from baby_agent.store import Store

BUILTIN_TOOL_SCHEMAS: list[ChatCompletionFunctionToolParam] = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": f"Read a text file inside the working directory. Output longer than {config.MAX_TOOL_RESULT_CHARS} characters is truncated in the middle; use run_shell with grep or head to see specific parts of large files.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Path relative to the working directory.",
                    }
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Create or overwrite a file inside the working directory, creating parent directories as needed. For small changes to an existing file, prefer edit_file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Path relative to the working directory.",
                    },
                    "content": {"type": "string", "description": "Full file content."},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": "Replace text in an existing file. old_text must occur exactly once; include enough surrounding lines to make it unique. Prefer this over write_file when modifying existing files.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Path relative to the working directory.",
                    },
                    "old_text": {
                        "type": "string",
                        "description": "Exact text to replace, unique in the file.",
                    },
                    "new_text": {"type": "string", "description": "Replacement text."},
                },
                "required": ["path", "old_text", "new_text"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_shell",
            "description": sandbox.shell_description(),
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "Command to run."},
                },
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "remember",
            "description": "Save a durable note that should persist to future runs: a user preference, a project fact, or a convention. Keep each note short and self-contained. Do not save transient task state.",
            "parameters": {
                "type": "object",
                "properties": {
                    "note": {
                        "type": "string",
                        "description": "The fact to remember, as one self-contained sentence.",
                    },
                },
                "required": ["note"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "ask_user",
            "description": "Ask the user a clarifying question when the task is genuinely ambiguous or needs a decision only they can make. Returns their answer, which you should follow. Use sparingly: make a reasonable assumption for minor choices instead of asking.",
            "parameters": {
                "type": "object",
                "properties": {
                    "question": {
                        "type": "string",
                        "description": "The question to ask the user.",
                    },
                },
                "required": ["question"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "finish",
            "description": "Call this exactly once, when the task is complete or cannot be completed. This ends the run.",
            "parameters": {
                "type": "object",
                "properties": {
                    "summary": {
                        "type": "string",
                        "description": "What was accomplished, or why the task is impossible.",
                    },
                },
                "required": ["summary"],
            },
        },
    },
]


def read_file(path: str) -> str:
    """Return the contents of a text file inside the working directory."""
    target = sandbox.resolve_path(path)
    if not target.is_file():
        raise ToolError(
            f"{path!r} does not exist. Use run_shell with ls to see what does."
        )

    return target.read_text()


def write_file(path: str, content: str) -> str:
    """Create or overwrite a file inside the working directory."""
    target = sandbox.resolve_path(path)

    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content)

    return f"Wrote {len(content)} characters to {path}."


def edit_file(path: str, old_text: str, new_text: str) -> str:
    """Replace one exact, unique occurrence of old_text in a file."""
    target = sandbox.resolve_path(path)
    if not target.is_file():
        raise ToolError(
            f"{path!r} does not exist. Use run_shell with ls to see what does."
        )

    content = target.read_text()
    count = content.count(old_text)
    if count == 0:
        raise ToolError(
            f"old_text was not found in {path!r}. Read the file and copy the text exactly."
        )
    if count > 1:
        raise ToolError(
            f"old_text occurs {count} times in {path!r}. "
            f"Include more surrounding lines to make it unique."
        )

    target.write_text(content.replace(old_text, new_text))
    return f"Replaced {len(old_text)} characters with {len(new_text)} in {path}."


def request_approval(description: str) -> bool:
    """Ask the human to approve an action; fail closed if no terminal answers."""
    if os.environ.get("AGENT_AUTO_APPROVE") == "1":
        tracing.emit("approval", description=description, granted=True, auto=True)
        return True

    try:
        reply = input(f"[approval required] {description}\nAllow? [y/N]")
    except EOFError:
        reply = ""

    granted = reply.strip().lower() == "y"
    tracing.emit("approval", description=description, granted=granted)
    return granted


def run_shell(command: str) -> str:
    """Run one shell command under the configured sandbox policy."""
    result = sandbox.run(command, request_approval)

    return (
        f"exit code: {result.returncode}\n"
        f"stdout: {result.stdout}\n"
        f"stderr: {result.stderr}\n"
    )


def ask_user(question: str) -> str:
    """Ask the human a clarifying question and return their answer as trusted input."""
    try:
        answer = input(f"[question] {question}\n> ").strip()
    except EOFError:
        answer = ""

    tracing.emit("ask_user", question=question, answered=bool(answer))

    if not answer:
        return "No human is available to answer. Proceed using your best judgement and state any assumptions you make."

    return answer


ToolFunctionsByName = Mapping[str, Callable[..., str]]


def tool_functions_by_name(store: Store) -> ToolFunctionsByName:
    """Map builtin tool names to functions.

    The current run's Store is required because remember must persist through
    the Store attached to that run's Session."""
    return {
        "read_file": read_file,
        "write_file": write_file,
        "edit_file": edit_file,
        "run_shell": run_shell,
        "ask_user": ask_user,
        "remember": store.remember,
    }


def _invoke_tool(
    name: str,
    arguments: str,
    functions_by_name: ToolFunctionsByName,
) -> str:
    """Invoke one tool, returning successful output and raising expected failures."""
    try:
        args = json.loads(arguments)
    except json.JSONDecodeError as e:
        raise ToolError(f"tool arguments were not valid JSON: {e}") from None

    # Function tools always receive an object. Check this once before routing so
    # builtins and MCP tools reject malformed calls in the same way.
    if not isinstance(args, dict):
        raise ToolError(f"bad arguments for {name}: expected a JSON object.")

    if mcp.active_registry is not None and mcp.active_registry.has_tool(name):
        if mcp.active_registry.tool_requires_approval(name) and not request_approval(
            f"{name}: {arguments[:200]}"
        ):
            raise ToolError(
                "the user declined this tool call. "
                "Ask for guidance or try a different approach."
            )
        return mcp.active_registry.call_tool(name, args)

    fn = functions_by_name.get(name)
    if fn is None:
        raise ToolError(
            f"unknown tool {name!r}. Available: {', '.join(functions_by_name)}."
        )

    # Convert argument-binding TypeErrors into ToolErrors for the model, while
    # allowing TypeErrors raised inside the tool to surface as implementation bugs.
    try:
        inspect.signature(fn).bind(**args)
    except TypeError as e:
        raise ToolError(f"bad arguments for {name}: {e}") from None

    try:
        return fn(**args)
    except ToolError:
        raise
    except (OSError, UnicodeDecodeError) as e:
        raise ToolError(repr(e)) from None


def execute_tool_call(
    call: Any,
    functions_by_name: ToolFunctionsByName,
) -> tuple[str, str]:
    """Execute one function tool call and return (tool_call_id, framed_result)."""
    fn = call.function
    print(f"-> {fn.name} ({fn.arguments[:200]})")

    start = time.monotonic()
    try:
        result = _invoke_tool(fn.name, fn.arguments, functions_by_name)
        is_error = False
    except ToolError as e:
        result = f"Error: {e}"
        is_error = True

    result = context.limit_tool_output(result, config.MAX_TOOL_RESULT_CHARS)
    if _tool_output_is_untrusted(fn.name) and not is_error:
        result = context.frame_untrusted_tool_output(fn.name, result)

    tracing.emit(
        "tool_call",
        name=fn.name,
        arguments=fn.arguments[:1000],
        latency_ms=int((time.monotonic() - start) * 1000),
        result_chars=len(result),
        error=is_error,
        result=result[:1000],
    )

    preview = context.unwrap_untrusted_tool_output(result)
    print(f"    {preview[:200].rstrip()}\n" if preview else "")
    return call.id, result


def execute_tool_calls(
    calls: list[Any],
    functions_by_name: ToolFunctionsByName,
) -> list[tuple[str, str]]:
    """Run a turn's tool calls, in parallel when the model requested several"""
    if not calls:
        return []
    if len(calls) == 1:
        return [execute_tool_call(calls[0], functions_by_name)]

    workers = min(len(calls), config.MAX_PARALLEL_TOOLS)
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        # The run never mutates this mapping, so every worker can share it safely.
        # map preserves model call order even when execution finishes out of order.
        return list(
            pool.map(
                lambda call: execute_tool_call(call, functions_by_name),
                calls,
            )
        )


def _tool_output_is_untrusted(name: str) -> bool:
    """True when a tool returns external data requiring an untrusted frame."""
    return name in ("read_file", "run_shell") or name.startswith("mcp__")
