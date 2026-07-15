import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

from openai import OpenAI
from openai.types.chat import (
    ChatCompletionAssistantMessageParam,
    ChatCompletionFunctionToolParam,
    ChatCompletionMessage,
    ChatCompletionMessageParam,
)

MODEL = os.environ.get("OPENAI_MODEL", "gpt-5-nano")
MAX_TOOL_RESULT_CHARS = 8000
COMPACT_AT_PROMPT_TOKENS = 20000
KEEP_RECENT_MESSAGES = 8
WORKDIR = Path.cwd()
ALLOWED_COMMANDS = (
    "ls",
    "cat",
    "head",
    "tail",
    "wc",
    "grep",
    "diff",
    "echo",
    "python3",
    "uv",
)
COMMAND_TIMEOUT_SECONDS = 30

SYSTEM_PROMPT = """\
You are a coding agent working in {WORKDIR}.
File paths are relative to this directory, and you cannot touch files outside it.
Complete the user's task step by step using the available tools.
If a tool returns an error, read it and adjust your next call instead of retrying blindly.
When the task is done, reply with a short summary instead of calling a tool.\
"""

SUMMARY_PROMPT = """\
You summarize an agent's work-in-progress transcript so the agent can continue
with a smaller context. Cover: the current state of the task, files created or
modified, commands run and their key results, decisions made, and what remains
to be done. Be specific about paths and names; the agent will rely on this
summary instead of the original messages.\
"""

TOOLS: list[ChatCompletionFunctionToolParam] = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": f"Read a text file inside the working directory. Output longer than {MAX_TOOL_RESULT_CHARS} characters is truncated in the middle; use run_shell with grep or head to see specific parts of large files.",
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
            "description": f"Run a single command in the working directory. Shell features are not available: no pipes, redirection, globbing, or &&. Allowed commands: {', '.join(ALLOWED_COMMANDS)}. Times out after {COMMAND_TIMEOUT_SECONDS} seconds.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "Command to run."},
                },
                "required": ["command"],
            },
        },
    },
]


class ToolError(Exception):
    """Tool failure whose message goes back to the model for self-correction."""


def resolve_path(path: str) -> Path:
    """Resolve a path inside WORKDIR, rejecting anything that escapes it."""
    resolved = (WORKDIR / path).resolve()
    if not resolved.is_relative_to(WORKDIR):
        raise ToolError(
            f"{path!r} is outside the working directory."
            f"Use a path relative to {WORKDIR}."
        )
    return resolved


def read_file(path: str) -> str:
    """Return the contents of a text file inside the working directory."""
    target = resolve_path(path)
    if not target.is_file():
        raise ToolError(
            f"{path!r} does not exist. Use run_shell with ls to see what does."
        )

    return target.read_text()


def write_file(path: str, content: str) -> str:
    """Create or overwrite a file inside the working directory."""
    target = resolve_path(path)

    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content)

    return f"Wrote {len(content)} characters to {path}."


def edit_file(path: str, old_text: str, new_text: str) -> str:
    """Replace one exact, unique occurrence of old_text in a file."""
    target = resolve_path(path)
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
            f"old_text occurs {count} times in {path!r}."
            f"Include more surrounding lines to make it unique."
        )

    target.write_text(content.replace(old_text, new_text))
    return f"Replaced {len(old_text)} characters with {len(new_text)} in {path}."


def run_shell(command: str) -> str:
    """Run one allowlisted command (no shell features) in the working directory."""
    try:
        args = shlex.split(command)
    except ValueError as e:
        raise ToolError(f"Could not parse command: {e}") from None

    if not args:
        raise ToolError("Empty command.")
    if args[0] not in ALLOWED_COMMANDS:
        raise ToolError(
            f"{args[0]!r} is not an allowed command. "
            f"Allowed: {', '.join(ALLOWED_COMMANDS)}"
        )

    try:
        result = subprocess.run(
            args,
            cwd=WORKDIR,
            capture_output=True,
            text=True,
            timeout=COMMAND_TIMEOUT_SECONDS,
        )
    except subprocess.TimeoutExpired:
        raise ToolError(
            f"Command timed out after {COMMAND_TIMEOUT_SECONDS} seconds."
        ) from None

    return (
        f"exit code: {result.returncode}\n"
        f"stdout: {result.stdout}\n"
        f"stderr: {result.stderr}\n"
    )


TOOL_FUNCTIONS = {
    "read_file": read_file,
    "write_file": write_file,
    "run_shell": run_shell,
}


def execute_tool(name: str, arguments: str) -> str:
    """Run the named tool, converting expected failures into model-readable errors."""
    args = json.loads(arguments)
    try:
        return TOOL_FUNCTIONS[name](**args)
    except ToolError as e:
        return f"Error: {e}"
    except (OSError, UnicodeDecodeError) as e:
        return f"Error: {e!r}"


def truncate(text: str, limit: int) -> str:
    """Cap text at limit chars, keeping its head and tail."""
    if len(text) <= limit:
        return text
    half = limit // 2
    return (
        f"{text[:half]}\n"
        f"[... truncated {len(text) - limit} characters ...]\n"
        f"{text[-half:]}"
    )


def to_assistant_param(
    message: ChatCompletionMessage,
) -> ChatCompletionAssistantMessageParam:
    """Convert a response message to a plain request dict for the transcript."""
    param: ChatCompletionAssistantMessageParam = {"role": "assistant"}
    if message.content is not None:
        param["content"] = message.content
    if message.tool_calls:
        param["tool_calls"] = [
            {
                "id": tc.id,
                "type": "function",
                "function": {
                    "name": tc.function.name,
                    "arguments": tc.function.arguments,
                },
            }
            for tc in message.tool_calls
            if tc.type == "function"
        ]
    return param


def compact(
    client: OpenAI, messages: list[ChatCompletionMessageParam]
) -> list[ChatCompletionMessageParam]:
    """Shrink the transcript by replacing its middle with an LLM-written summary."""
    # Keep messages[0] (system prompt) and messages[1] (the task) verbatim,
    # summarize the middle, keep a recent tail verbatim. Never start
    # the tail on a tool message: its assistant tool_calls message must come with it.
    tail_start = max(2, len(messages) - KEEP_RECENT_MESSAGES)
    while tail_start > 2 and messages[tail_start]["role"] == "tool":
        tail_start -= 1

    dropped = messages[2:tail_start]
    if not dropped:
        return messages

    resp = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": SUMMARY_PROMPT},
            {"role": "user", "content": json.dumps(dropped)},
        ],
    )
    summary = resp.choices[0].message.content or ""
    return [
        *messages[:2],
        {
            "role": "user",
            "content": f"[Earlier steps were compacted. Summary:]\n{summary}",
        },
        *messages[tail_start:],
    ]


def run_agent(task: str) -> str:
    client = OpenAI()
    messages: list[ChatCompletionMessageParam] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": task},
    ]

    while True:
        resp = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            tools=TOOLS,
        )
        message = resp.choices[0].message
        messages.append(to_assistant_param(message))

        if not message.tool_calls:
            return message.content or ""

        for tool_call in message.tool_calls:
            if tool_call.type != "function":
                continue  # "custom" tool calls; we define none

            fn = tool_call.function
            print(f"-> {fn.name}({fn.arguments[:200]})")
            result = truncate(
                execute_tool(fn.name, fn.arguments), MAX_TOOL_RESULT_CHARS
            )
            print(f"    {result[:200].rstrip()}\n" if result else "")

            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": result,
                }
            )

        if resp.usage and resp.usage.prompt_tokens > COMPACT_AT_PROMPT_TOKENS:
            print(
                f"[compacting: transcript hit {resp.usage.prompt_tokens} prompt tokens]"
            )
            messages = compact(client, messages)


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit('usage: uv run agent.py "<task>"')
    if not os.environ.get("OPENAI_API_KEY"):
        sys.exit("OPENAI_API_KEY is not set.")
    print(f"\n{run_agent(sys.argv[1])}")


if __name__ == "__main__":
    main()
