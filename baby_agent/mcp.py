"""MCP client adapter for the synchronous agent runtime.

MCP stdio sessions are asynchronous and long-lived, while baby-agent's tool
execution interface is synchronous. Registry isolates that mismatch behind one
dedicated asyncio loop running on a "bridge" thread."""

import asyncio
import concurrent.futures
import contextlib
import json
import re
import sys
import threading
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import get_default_environment, stdio_client
from mcp.types import CallToolResult, Tool
from openai.types.chat import ChatCompletionFunctionToolParam

from baby_agent import config, tracing
from baby_agent.errors import ToolError

# Server names exclude underscores so mcp__<server>__<tool> splits unambiguously.
_SERVER_NAME_RE = re.compile(r"^[a-zA-Z0-9-]+$")
# The full namespaced name must fit the OpenAI function-name contract.
_TOOL_NAME_RE = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")


@dataclass(frozen=True)
class ServerConfig:
    """One stdio MCP server as declared in the config file."""

    name: str
    command: str
    args: tuple[str, ...] = ()
    env: dict[str, str] = field(default_factory=dict)
    require_approval: bool = False


def load_server_configs(path: Path) -> list[ServerConfig]:
    """Parse the .mcp.json server list; empty when the file is absent."""
    if not path.is_file():
        return []

    try:
        data = json.loads(path.read_text())
    except json.JSONDecodeError as e:
        raise ValueError(f"{path} is not valid JSON: {e}") from None

    servers = data.get("mcpServers") if isinstance(data, dict) else None
    if not isinstance(servers, dict):
        raise ValueError(f'{path} must contain an "mcpServers" object.')

    return [_parse_server(path, name, spec) for name, spec in servers.items()]


def _parse_server(path: Path, name: str, spec: dict[Any]) -> ServerConfig:
    """Validate a server entry."""
    if not _SERVER_NAME_RE.match(name):
        raise ValueError(
            f"{path}: server name {name!r} must match [A-Za-z0-9-]+ "
            f"(no underscores, so namespaced tool names split unambiguously.)"
        )

    if not isinstance(spec, dict) or not isinstance(spec.get("command"), str):
        raise ValueError(f'{path}: server {name!r} must needs a string "command".')

    args = spec.get("args", [])
    env = spec.get("env", {})
    if not (isinstance(args, list) and all(isinstance(a, str) for a in args)):
        raise ValueError(f'{path}: server {name!r} "args" must be a list of strings.')
    if not (
        isinstance(env, dict)
        and all(isinstance(k, str) and isinstance(v, str) for k, v in env.items())
    ):
        raise ValueError(
            f'{path}: server {name!r} "env" must may string names to string values.'
        )

    return ServerConfig(
        name=name,
        command=spec["command"],
        args=tuple(args),
        env=dict(env),
        require_approval=bool(spec.get("require_approval", False)),
    )


@dataclass
class _Server:
    """Mutable state shared between the synchronous registry and one async runner."""

    config: ServerConfig
    ready: threading.Event = field(default_factory=threading.Event)
    stop: asyncio.Event = field(default_factory=asyncio.Event)
    session: ClientSession | None = None
    tools: list[Tool] = field(default_factory=list)
    error: str | None = None


async def _run_server(server: _Server) -> None:
    """Own one server transport and session for their complete async lifetime."""
    cfg = server.config
    try:
        # Do not inherit the agent process environment; configured variables are
        # the explicit opt-in path for credentials or server-specific settings.
        params = StdioServerParameters(
            command=cfg.command,
            args=list(cfg.args),
            env={**get_default_environment(), **cfg.env},
        )
        async with stdio_client(params) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                server.tools = (await session.list_tools()).tools
                server.session = session
                server.ready.set()
                # Keep both context managers open until shutdown so their enter
                # and exit remain inside this same runner task.
                await server.stop.wait()
    # Cancellation is part of runner teardown, so record all runner termination
    # here instead of letting one server escape into shared bridge infrastructure.
    except BaseException as e:
        server.error = repr(e)
        server.session = None
    finally:
        # `ready` means startup has resolved, successfully or otherwise.
        server.ready.set()


def _estimate_tokens(params: list[ChatCompletionFunctionToolParam]) -> int:
    """Estimate the recurring prompt cost of advertised MCP tool schemas."""
    return len(json.dumps(params, separators=(",", ":"))) // 4


def _result_text(result: CallToolResult) -> str:
    """Convert MCP content blocks to the text interface expected by baby-agent."""
    parts = [
        c.text if c.type == "text" else f"[non-text content: {c.type}]"
        for c in result.content
    ]
    return "\n".join(parts)


class Registry:
    """Synchronous facade over the asynchronous MCP server sessions."""

    def __init__(self) -> None:
        """Initialize disconnected registry state."""
        # Async execution domain and the thread that hosts it.
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None

        # Per-server runtime state and the cross-thread futures for runner tasks.
        self._servers: dict[str, _Server] = {}
        self._runners: dict[str, concurrent.futures.Future[None]] = {}

        # Model-facing schemas and routing from namespaced name to native MCP tool.
        self._tool_params: list[ChatCompletionFunctionToolParam] = []
        self._owners: dict[str, tuple[_Server, str]] = {}

    def connect(self, configs: list[ServerConfig]) -> None:
        """Start the bridge and retain only servers that complete startup successfully."""
        if not configs:
            return

        # All MCP async work is confined to one event loop. The daemon flag is
        # only a final process-exit backstop; shutdown() remains the normal path.
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(
            target=self._loop.run_forever, name="mcp-bridge", daemon=True
        )
        self._thread.start()

        # Submit every runner before waiting so independent server startups overlap.
        for cfg in configs:
            server = _Server(config=cfg)
            self._servers[cfg.name] = server
            self._runners[cfg.name] = asyncio.run_coroutine_threadsafe(
                _run_server(server), self._loop
            )

        for name, server in list(self._servers.items()):
            server.ready.wait(config.MCP_STARTUP_TIMEOUT_SECONDS)
            if server.session is None:
                # Server startup failure is isolated: keep the successfully
                # connected servers and the builtin tool set available.
                reason = (
                    server.error
                    or f"not ready after {config.MCP_STARTUP_TIMEOUT_SECONDS}s"
                )
                print(f"[mcp: server {name} failed to start: {reason}]")
                tracing.emit("mcp_server_failed", server=name, error=reason)
                self._stop_server(server)
                del self._servers[name]
            else:
                params = self._register_tools(server)
                count = len(params)
                print(
                    f"[mcp: {name} connected, {count} tool{'s' if count != 1 else ''}, "
                    f"~{_estimate_tokens(params)} tokens per call]"
                )
                tracing.emit("mcp_server_connected", server=name, tools=count)

    def _register_tools(self, server: _Server) -> list[ChatCompletionFunctionToolParam]:
        """Translate one server's MCP tools into namespaced OpenAI tool schemas."""
        registered: list[ChatCompletionFunctionToolParam] = []
        for tool in server.tools:
            name = f"mcp__{server.config.name}__{tool.name}"
            if not _TOOL_NAME_RE.match(name):
                print(f"[mcp: skipping tool {name!r}: name too long or invalid]")
                continue
            if (
                name in self._owners
            ):  # Preserve the first successfully registered owner.
                continue

            self._owners[name] = (server, tool.name)
            registered.append(
                {
                    "type": "function",
                    "function": {
                        "name": name,
                        "description": tool.description or "",
                        "parameters": tool.inputSchema,
                    },
                }
            )

        self._tool_params.extend(registered)
        return registered

    def tool_params(self) -> list[ChatCompletionFunctionToolParam]:
        """Return the MCP tool schemas exposed to the model."""
        return list(self._tool_params)

    def server_names(self) -> list[str]:
        """Return the successfully connected server names."""
        return sorted(self._servers)

    def owns(self, name: str) -> bool:
        """Return whether a model-facing tool name belongs to this registry."""
        return name in self._owners

    def requires_approval(self, name: str) -> bool:
        """Return whether this tool requires the existing human-approval gate."""
        owner = self._owners.get(name)
        return owner is not None and owner[0].config.require_approval

    def call(self, name: str, arguments: dict[str, Any]) -> str:
        """Synchronously invoke an MCP tool through the bridge loop."""
        owner = self._owners.get(name)
        if owner is None or owner[0].session is None or self._loop is None:
            raise ToolError(f"MCP tool {name!r} is not available.")

        server, tool_name = owner
        assert server.session is not None
        # Tool execution may originate on arbitrary worker threads; all session
        # access is therefore submitted onto the single loop that owns the sessions.
        future = asyncio.run_coroutine_threadsafe(
            server.session.call_tool(tool_name, arguments), self._loop
        )
        try:
            result = future.result(config.MCP_TOOL_TIMEOUT_SECONDS)
        except concurrent.futures.TimeoutError:
            future.cancel()
            raise ToolError(
                f"MCP call timed out after {config.MCP_TOOL_TIMEOUT_SECONDS} seconds."
            ) from None
        except Exception as e:
            # Convert transport/session failures into the agent's normal tool-error path.
            raise ToolError(f"MCP call failed: {e!r}") from None

        text = _result_text(result)
        if result.isError:
            raise ToolError(text or "The MCP tool reported an error.")
        return text

    def _stop_server(self, server: _Server) -> None:
        """Stop a connected runner cooperatively, or cancel an unresolved startup."""
        assert self._loop is not None
        if server.session is not None:
            # Connected runners leave through their normal context-manager cleanup.
            self._loop.call_soon_threadsafe(server.stop.set)
        else:
            # An unresolved startup has not reached the stop wait, so cancel it.
            self._runners[server.config.name].cancel()

    def shutdown(self) -> None:
        """Best-effort bounded teardown of servers, runners, loop, and bridge thread."""
        loop = self._loop
        if loop is None:
            return

        # Prefer normal runner cleanup, then cancel and stop remaining bridge work
        # so MCP teardown cannot indefinitely delay process exit.
        try:
            for server in self._servers.values():
                self._stop_server(server)
            concurrent.futures.wait(list(self._runners.values()), timeout=5)
            for runner in self._runners.values():
                runner.cancel()  # Harmless for runners that have already completed.
            loop.call_soon_threadsafe(loop.stop)
            if self._thread is not None:
                self._thread.join(timeout=5)
            loop.close()
        except Exception:
            pass  # MCP cleanup failures must not replace the agent run's outcome.


# Process-scoped binding used by stateless agent/tool call sites while MCP is active.
registry: Registry | None = None


def tool_params() -> list[ChatCompletionFunctionToolParam]:
    """Return active MCP tool schemas, or an empty list when MCP is inactive."""
    return registry.tool_params() if registry is not None else []


def server_names() -> list[str]:
    """Return active server names for run metadata."""
    return registry.server_names() if registry is not None else []


@contextlib.contextmanager
def connected() -> Iterator[None]:
    """Bind an MCP registry for one CLI/REPL lifetime and always tear it down."""
    global registry

    # Invalid configuration is fatal because silently omitting explicitly
    # requested servers would make the run's capabilities misleading.
    try:
        configs = load_server_configs(config.MCP_CONFIG_PATH)
    except ValueError as e:
        sys.exit(str(e))

    if not configs:
        yield
        return

    reg = Registry()
    try:
        reg.connect(configs)
        registry = reg
        yield
    finally:
        registry = None
        reg.shutdown()
