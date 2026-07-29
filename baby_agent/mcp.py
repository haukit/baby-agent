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

# Server names exclude underscores because "__" is our namespace separator.
_SERVER_NAME_RE = re.compile(r"^[a-zA-Z0-9-]+$")
# Model-facing names must satisfy OpenAI's function-name contract.
_TOOL_NAME_RE = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")


@dataclass(frozen=True)
class ServerConfig:
    """Validated .mcp.json entry; config only, not a live server."""

    # Local name used to namespace this server's tools.
    name: str

    # Executable used to launch the server process, with args and extra env variables.
    command: str
    args: tuple[str, ...] = ()
    env: dict[str, str] = field(default_factory=dict)

    # Whether tool calls from this server need approval.
    require_approval: bool = False


def load_server_configs(path: Path) -> list[ServerConfig]:
    """Load .mcp.json; an absent file means MCP is disabled."""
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


def _parse_server(path: Path, name: str, spec: Any) -> ServerConfig:
    """Validate one config."""
    if not _SERVER_NAME_RE.match(name):
        raise ValueError(
            f"{path}: server name {name!r} must match [A-Za-z0-9-]+ "
            "(no underscores, so namespaced tool names split unambiguously.)"
        )

    if not isinstance(spec, dict) or not isinstance(spec.get("command"), str):
        raise ValueError(f'{path}: server {name!r} needs a string "command".')

    args = spec.get("args", [])
    env = spec.get("env", {})
    if not (isinstance(args, list) and all(isinstance(a, str) for a in args)):
        raise ValueError(f'{path}: server {name!r} "args" must be a list of strings.')
    if not (
        isinstance(env, dict)
        and all(isinstance(k, str) and isinstance(v, str) for k, v in env.items())
    ):
        raise ValueError(
            f'{path}: server {name!r} "env" must map string names to string values.'
        )

    return ServerConfig(
        name=name,
        command=spec["command"],
        args=tuple(args),
        env=dict(env),
        require_approval=bool(spec.get("require_approval", False)),
    )


@dataclass
class _ServerState:
    """Baby-agent's runtime state for one MCP server."""

    # Static config used to launch and identify this server.
    config: ServerConfig

    # Signals the sync side when startup has succeeded/failed.
    startup_complete: threading.Event = field(default_factory=threading.Event)
    # Signals the server's runner task to shut down cleanly.
    shutdown_requested: asyncio.Event = field(default_factory=asyncio.Event)

    # Active MCP client session used to list and call this server's tools.
    client_session: ClientSession | None = None
    # Tools discovered from the server during startup.
    discovered_tools: list[Tool] = field(default_factory=list)
    # Startup/runtime failure recorded for reporting and fallback.
    error: str | None = None


async def _run_server_connection(server_state: _ServerState) -> None:
    """Own one MCP subprocess + session until shutdown."""
    server_config = server_state.config
    try:
        # Describe the process that stdio_client() should spawn; env is specified
        # explicitly to avoid inheriting baby-agent's full environment/credentials.
        params = StdioServerParameters(
            command=server_config.command,
            args=list(server_config.args),
            env={**get_default_environment(), **server_config.env},
        )
        # stdio_client handles the transport: spawn the server process and
        # expose its stdin/stdout pipes as `read`/`write` streams. Leaving this
        # context closes the transport and reaps the subprocess.
        async with stdio_client(params) as (read, write):
            # ClientSession is the protocol layer over the streams:
            # Python methods -> MCP/JSON-RPC requests; replies -> Python results.
            async with ClientSession(read, write) as client_session:
                await client_session.initialize()  # send required MCP handshake
                server_state.discovered_tools = (
                    await client_session.list_tools()
                ).tools
                server_state.client_session = client_session

                # Release Registry.connect(), which is waiting synchronously.
                server_state.startup_complete.set()

                # Keep both async contexts open for the connection's lifetime.
                # This await suspends only this task, not the bridge event loop.
                await server_state.shutdown_requested.wait()

    # Cancellation during shutdown is also a BaseException; contain every runner
    # failure here so one server cannot tear down the shared bridge loop.
    except BaseException as e:
        server_state.error = repr(e)
        server_state.client_session = None
    finally:
        # Resume the sync side whether startup connected or failed.
        server_state.startup_complete.set()


def _estimate_schema_tokens(schemas: list[ChatCompletionFunctionToolParam]) -> int:
    """Approximate recurring prompt cost of the advertised MCP schemas."""
    return len(json.dumps(schemas, separators=(",", ":"))) // 4


def _tool_result_text(result: CallToolResult) -> str:
    """Flatten a CallToolResult into baby-agent's tool result interface."""
    parts = [
        c.text if c.type == "text" else f"[non-text content: {c.type}]"
        for c in result.content
    ]
    return "\n".join(parts)


class Registry:
    """Sync facade that owns the bridge thread and connected MCP server state."""

    def __init__(self) -> None:
        """Create disconnected state; connect() creates the bridge."""
        # Event loop dedicated to all MCP async work.
        self._bridge_loop: asyncio.AbstractEventLoop | None = None

        # Thread whose target is self._bridge_loop.run_forever().
        self._bridge_thread: threading.Thread | None = None

        # Runtime state for each server that survived startup.
        self._server_states_by_name: dict[str, _ServerState] = {}

        # Futures let sync code observe/cancel bridge-loop runner tasks.
        self._server_tasks_by_name: dict[str, concurrent.futures.Future[None]] = {}

        # Schemas sent to the LLM and routing back to (server, native tool name).
        self._tool_schemas: list[ChatCompletionFunctionToolParam] = []
        self._tool_routes: dict[str, tuple[_ServerState, str]] = {}

    def connect(self, configs: list[ServerConfig]) -> None:
        """Start the bridge and retain only servers that complete startup successfully."""
        if not configs:
            return

        # Create a persistent event loop for MCP async work.
        self._bridge_loop = asyncio.new_event_loop()

        # Create a second thread so the long-lived async MCP event loop can run
        # concurrently with baby-agent's synchronous main thread instead of blocking it.
        self._bridge_thread = threading.Thread(
            target=self._bridge_loop.run_forever,
            name="mcp-bridge",
            daemon=True,  # prevents a stuck MCP bridge from blocking process exit
        )
        self._bridge_thread.start()

        # Start every server before waiting so their independent startups overlap.
        for server_config in configs:
            server_state = _ServerState(config=server_config)
            self._server_states_by_name[server_config.name] = server_state

            # Schedule the connection coroutine on the bridge loop. The returned
            # Future is the synchronous side's handle to that task.
            self._server_tasks_by_name[server_config.name] = (
                asyncio.run_coroutine_threadsafe(
                    _run_server_connection(server_state), self._bridge_loop
                )
            )

        for name, server_state in list(self._server_states_by_name.items()):
            # Block this thread until the bridge task reports that startup has resolved.
            server_state.startup_complete.wait(config.MCP_STARTUP_TIMEOUT_SECONDS)

            if server_state.client_session is None:
                # Isolate server startup failure.
                reason = (
                    server_state.error
                    or f"not ready after {config.MCP_STARTUP_TIMEOUT_SECONDS}s"
                )
                print(f"[mcp: server {name} failed to start: {reason}]")
                tracing.emit("mcp_server_failed", server=name, error=reason)
                self._stop_server(server_state)
                del self._server_states_by_name[name]
            else:
                schemas = self._register_tools(server_state)
                count = len(schemas)
                print(
                    f"[mcp: {name} connected, {count} tool{'s' if count != 1 else ''}, "
                    f"~{_estimate_schema_tokens(schemas)} tokens per call]"
                )
                tracing.emit("mcp_server_connected", server=name, tools=count)

    def _register_tools(
        self, server_state: _ServerState
    ) -> list[ChatCompletionFunctionToolParam]:
        """Convert discovered MCP Tool objects into OpenAI tool schemas."""
        registered: list[ChatCompletionFunctionToolParam] = []
        for tool in server_state.discovered_tools:
            name = f"mcp__{server_state.config.name}__{tool.name}"
            if not _TOOL_NAME_RE.match(name):
                print(f"[mcp: skipping tool {name!r}: name too long or invalid]")
                continue

            # Preserve the first successfully registered route.
            if name in self._tool_routes:
                continue

            self._tool_routes[name] = (server_state, tool.name)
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

        self._tool_schemas.extend(registered)
        return registered

    def tool_schemas(self) -> list[ChatCompletionFunctionToolParam]:
        """Return MCP schemas to append to baby-agent's builtin tools."""
        return list(self._tool_schemas)

    def server_names(self) -> list[str]:
        """Return names of servers that survived startup."""
        return sorted(self._server_states_by_name)

    def has_tool(self, name: str) -> bool:
        """Return whether a model-facing tool name routes to MCP."""
        return name in self._tool_routes

    def tool_requires_approval(self, name: str) -> bool:
        """Return whether this tool requires the existing human-approval gate."""
        route = self._tool_routes.get(name)
        return route is not None and route[0].config.require_approval

    def call_tool(self, name: str, arguments: dict[str, Any]) -> str:
        """Block the caller while the bridge performs one async MCP call."""
        route = self._tool_routes.get(name)
        if (
            route is None
            or route[0].client_session is None
            or self._bridge_loop is None
        ):
            raise ToolError(f"MCP tool {name!r} is not available.")

        server_state, native_tool_name = route
        assert server_state.client_session is not None

        # Schedule the async MCP call on the bridge loop.
        future = asyncio.run_coroutine_threadsafe(
            server_state.client_session.call_tool(native_tool_name, arguments),
            self._bridge_loop,
        )

        try:
            # Block this (synchronous) thread until the async tool call resolves.
            result = future.result(config.MCP_TOOL_TIMEOUT_SECONDS)
        except concurrent.futures.TimeoutError:
            future.cancel()
            raise ToolError(
                f"MCP call timed out after {config.MCP_TOOL_TIMEOUT_SECONDS} seconds."
            ) from None
        except Exception as e:
            # Convert transport/session failures into the agent's normal tool-error path.
            raise ToolError(f"MCP call failed: {e!r}") from None

        text = _tool_result_text(result)
        if result.isError:
            raise ToolError(text or "The MCP tool reported an error.")
        return text

    def _stop_server(self, server_state: _ServerState) -> None:
        """Ask one connection task to exit normally, or cancel stuck startup."""
        assert self._bridge_loop is not None
        if server_state.client_session is not None:
            # Set the event on its owning loop. The connection task wakes, then
            # exits ClientSession and stdio_client in the correct task.
            self._bridge_loop.call_soon_threadsafe(server_state.shutdown_requested.set)
        else:
            # Startup never reached shutdown_requested.wait(), so cancel it.
            self._server_tasks_by_name[server_state.config.name].cancel()

    def shutdown(self) -> None:
        """Bounded best-effort teardown of servers and bridge resources."""
        bridge_loop = self._bridge_loop
        if bridge_loop is None:
            return

        try:
            # Request normal connection-task exits, which close sessions and
            # stdio transports.
            for server_state in self._server_states_by_name.values():
                self._stop_server(server_state)

            # Wait briefly for the connection tasks to finish.
            concurrent.futures.wait(
                list(self._server_tasks_by_name.values()), timeout=5
            )

            # Force-cancel anything that ignored normal shutdown.
            for task in self._server_tasks_by_name.values():
                task.cancel()  # No-op for an already-finished task.

            # Ask run_forever() on the bridge thread to return.
            bridge_loop.call_soon_threadsafe(bridge_loop.stop)

            if self._bridge_thread is not None:
                # Wait briefly for the bridge thread itself to exit.
                self._bridge_thread.join(timeout=5)

            bridge_loop.close()

        except Exception:
            pass  # Cleanup failure must not replace the agent run's real outcome.


# Process-global reference used while connect_configured_servers() owns a Registry.
active_registry: Registry | None = None


def tool_schemas() -> list[ChatCompletionFunctionToolParam]:
    """Return active MCP schemas, or none when no Registry is bound."""
    return active_registry.tool_schemas() if active_registry is not None else []


def server_names() -> list[str]:
    """Return active server names for tracing metadata."""
    return active_registry.server_names() if active_registry is not None else []


@contextlib.contextmanager
def connect_configured_servers() -> Iterator[None]:
    """Own the Registry for one CLI/REPL lifetime."""
    global active_registry

    # Bad config is fatal; a configured server that fails to launch is not.
    try:
        configs = load_server_configs(config.MCP_CONFIG_PATH)
    except ValueError as e:
        sys.exit(str(e))

    if not configs:
        yield
        return

    registry_instance = Registry()
    try:
        # Creates bridge thread, launches servers and discovers tools.
        registry_instance.connect(configs)
        active_registry = registry_instance

        # Caller (CLI/REPL) runs here while MCP connections stay alive.
        yield
    finally:
        # Clear routing before tearing down the bridge and server processes.
        active_registry = None
        registry_instance.shutdown()
