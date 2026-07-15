import json
import os
import subprocess
import sys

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

SYSTEM_PROMPT = """\
You are a coding agent working in the user's current directory.
Complete the user's task step by step using the available tools.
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
            "description": "Read a file and return its full contents.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Path to the file."}
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Write content to a file, replacing it if it exists.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Path to the file."},
                    "content": {"type": "string", "description": "Content to write."},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_shell",
            "description": "Run a shell command and return its output.",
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


def read_file(path: str) -> str:
    with open(path, "r") as f:
        return f.read()


def write_file(path: str, content: str) -> str:
    with open(path, "w") as f:
        f.write(content)
    return f"Wrote {len(content)} characters to {path}."


def run_shell(command: str) -> str:
    result = subprocess.run(command, shell=True, capture_output=True, text=True)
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
    args = json.loads(arguments)
    return TOOL_FUNCTIONS[name](**args)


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
