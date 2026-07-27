"""A minimal stdio MCP server the tests launch as a real subprocess."""

import os

from mcp.server.fastmcp import FastMCP

server = FastMCP("echo", log_level="WARNING")


@server.tool()
def echo(text: str) -> str:
    """Echo the given text back."""
    return f"echo: {text}"


@server.tool()
def env_of(name: str) -> str:
    """Return the named environment variable as this server process sees it."""
    return os.environ.get(name, "unset")


if __name__ == "__main__":
    server.run()
