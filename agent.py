import json
import os
import subprocess
import sys
from typing import cast

from openai import OpenAI
from openai.types.chat import (
    ChatCompletionFunctionToolParam,
    ChatCompletionMessageParam,
)

MODEL = os.environ.get("OPENAI_MODEL", "gpt-5-nano")

SYSTEM_PROMPT = """\
You are a coding agent working in the user's current directory.
Complete the user's task step by step using the available tools.
When the task is done, reply with a short summary instead of calling a tool.\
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
        messages.append(cast(ChatCompletionMessageParam, message))

        if not message.tool_calls:
            return message.content or ""

        for tool_call in message.tool_calls:
            if tool_call.type != "function":
                continue  # "custom" tool calls; we define none

            fn = tool_call.function
            print(f"-> {fn.name}({fn.arguments})")
            result = execute_tool(fn.name, fn.arguments)
            print(f"    {result[:200].rstrip()}\n" if result else "")

            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": result,
                }
            )


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit('usage: uv run agent.py "<task>"')
    if not os.environ.get("OPENAI_API_KEY"):
        sys.exit("OPENAI_API_KEY is not set.")
    print(f"\n{run_agent(sys.argv[1])}")


if __name__ == "__main__":
    main()
