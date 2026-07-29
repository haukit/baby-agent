"""MCP support: config loading, schema translation, routing, and the real bridge."""

import json
import re
import sys
from pathlib import Path
from typing import Any

import pytest
from helpers import ScriptedClient, make_message, make_tool_call
from mcp.types import Tool

from baby_agent import agent, config, context, llm, mcp, session, store, tools
from baby_agent.errors import ToolError

ECHO_SERVER = Path(__file__).with_name("echo_mcp_server.py")

START: list[Any] = [
    {"role": "system", "content": "sys"},
    {"role": "user", "content": "task"},
]


def seed(session_id: str) -> session.Session:
    """A fresh [system, task] session for one test run over the file store."""
    return session.Session.create(session_id, store.Store(), list(START))


def write_config(tmp_path: Path, servers: dict[str, Any]) -> Path:
    """Write an .mcp.json with the given servers and return its path."""
    path = tmp_path / ".mcp.json"
    path.write_text(json.dumps({"mcpServers": servers}))
    return path


# --- Config loading ---


def test_load_returns_empty_when_the_file_is_absent(tmp_path: Path) -> None:
    """No config file means no servers, not an error."""
    assert mcp.load_server_configs(tmp_path / ".mcp.json") == []


def test_load_rejects_invalid_json(tmp_path: Path) -> None:
    """A malformed file fails loudly instead of silently disabling MCP."""
    path = tmp_path / ".mcp.json"
    path.write_text("{not json")

    with pytest.raises(ValueError, match="not valid JSON"):
        mcp.load_server_configs(path)


def test_load_rejects_a_missing_command(tmp_path: Path) -> None:
    """Every server entry must name the command that launches it."""
    path = write_config(tmp_path, {"docs": {"args": ["x"]}})

    with pytest.raises(ValueError, match='needs a string "command"'):
        mcp.load_server_configs(path)


def test_load_rejects_underscored_server_names(tmp_path: Path) -> None:
    """Underscores would make mcp__<server>__<tool> ambiguous to split."""
    path = write_config(tmp_path, {"my_docs": {"command": "x"}})

    with pytest.raises(ValueError, match="must match"):
        mcp.load_server_configs(path)


def test_load_parses_fields_and_defaults(tmp_path: Path) -> None:
    """Declared fields come through; omitted ones get their defaults."""
    path = write_config(
        tmp_path,
        {
            "docs": {"command": "npx", "args": ["-y", "pkg"], "env": {"K": "v"}},
            "browser": {"command": "npx", "require_approval": True},
        },
    )

    docs, browser = mcp.load_server_configs(path)
    assert docs == mcp.ServerConfig(
        name="docs", command="npx", args=("-y", "pkg"), env={"K": "v"}
    )
    assert browser.require_approval and browser.args == ()


# --- Schema translation ---


def registry_with_tools(tool_list: list[Tool]) -> mcp.Registry:
    """A registry advertising the given tools for one fake connected server."""
    registry = mcp.Registry()
    server_state = mcp._ServerState(config=mcp.ServerConfig(name="docs", command="x"))
    server_state.discovered_tools = tool_list
    registry._register_tools(server_state)
    return registry


def test_tools_are_advertised_under_namespaced_names() -> None:
    """A discovered tool's schema passes through under mcp__<server>__<tool>."""
    schema = {"type": "object", "properties": {"q": {"type": "string"}}}
    registry = registry_with_tools(
        [Tool(name="lookup", description="Look up docs.", inputSchema=schema)]
    )

    assert registry.tool_schemas() == [
        {
            "type": "function",
            "function": {
                "name": "mcp__docs__lookup",
                "description": "Look up docs.",
                "parameters": schema,
            },
        }
    ]
    assert registry.has_tool("mcp__docs__lookup")
    assert not registry.has_tool("lookup")


def test_unrepresentable_tool_names_are_skipped(capsys: pytest.CaptureFixture) -> None:
    """Names too long or outside the function-name charset are dropped loudly."""
    registry = registry_with_tools(
        [
            Tool(name="a" * 60, inputSchema={"type": "object"}),
            Tool(name="look.up", inputSchema={"type": "object"}),
        ]
    )

    assert registry.tool_schemas() == []
    assert capsys.readouterr().out.count("skipping tool") == 2


def test_duplicate_tool_names_keep_the_first_registration() -> None:
    """A server repeating a tool name does not shadow the first advertisement."""
    registry = registry_with_tools(
        [
            Tool(name="lookup", description="first", inputSchema={"type": "object"}),
            Tool(name="lookup", description="second", inputSchema={"type": "object"}),
        ]
    )

    (param,) = registry.tool_schemas()
    assert param["function"].get("description") == "first"


# --- Routing through tool execution ---


class StubRegistry:
    """A canned Registry stand-in advertising one docs tool."""

    def __init__(
        self,
        result: str = "docs say hi",
        require_approval: bool = False,
        error: str | None = None,
    ) -> None:
        """Configure what a call returns, or the ToolError it raises."""
        self.result = result
        self.require_approval = require_approval
        self.error = error
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def tool_schemas(self) -> list[Any]:
        """The one advertised docs tool."""
        return [
            {
                "type": "function",
                "function": {
                    "name": "mcp__docs__lookup",
                    "description": "Look up docs.",
                    "parameters": {"type": "object", "properties": {}},
                },
            }
        ]

    def server_names(self) -> list[str]:
        """The one configured server."""
        return ["docs"]

    def has_tool(self, name: str) -> bool:
        """Return whether this stub advertises the named tool."""
        return name == "mcp__docs__lookup"

    def tool_requires_approval(self, name: str) -> bool:
        """Gate calls when configured to."""
        return self.require_approval

    def call_tool(self, name: str, arguments: dict[str, Any]) -> str:
        """Record the call and return the canned result or failure."""
        if self.error is not None:
            raise ToolError(self.error)
        self.calls.append((name, arguments))
        return self.result


def install_stub(monkeypatch: pytest.MonkeyPatch, stub: StubRegistry) -> StubRegistry:
    """Bind the stub as the active registry for one test."""
    monkeypatch.setattr(mcp, "active_registry", stub)
    return stub


def execute(name: str, arguments: str) -> str:
    """Execute one fake protocol call and return its model-facing result."""
    call = make_tool_call("c1", name, arguments)
    functions_by_name = tools.tool_functions_by_name(store.Store())
    return tools.execute_tool_call(call, functions_by_name)[1]


def test_execute_tool_call_routes_namespaced_names_to_the_registry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An owned name reaches the registry with its parsed arguments."""
    stub = install_stub(monkeypatch, StubRegistry())

    result = execute("mcp__docs__lookup", '{"q": "fastapi"}')

    assert context.unwrap_untrusted_tool_output(result) == "docs say hi"
    assert stub.calls == [("mcp__docs__lookup", {"q": "fastapi"})]


def test_a_failing_mcp_call_becomes_a_model_readable_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """ToolError from the registry surfaces as the standard Error: string."""
    install_stub(monkeypatch, StubRegistry(error="MCP server 'docs' is not running."))

    result = execute("mcp__docs__lookup", "{}")
    assert result == "Error: MCP server 'docs' is not running."


def test_non_object_arguments_are_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    """A JSON array of arguments cannot be a tool call payload."""
    stub = install_stub(monkeypatch, StubRegistry())

    result = execute("mcp__docs__lookup", '["x"]')
    assert result.startswith("Error: bad arguments")
    assert stub.calls == []


def test_unknown_names_still_report_unknown_tool(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A namespaced name the registry does not own falls through to the builtin path."""
    install_stub(monkeypatch, StubRegistry())

    result = execute("mcp__other__thing", "{}")
    assert result.startswith("Error: unknown tool")


def test_mcp_results_are_wrapped_as_untrusted_data(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """MCP output is external data and gets the untrusted frame builtins get."""
    install_stub(monkeypatch, StubRegistry())
    call = make_tool_call("c1", "mcp__docs__lookup", '{"q": "x"}')

    _, framed = tools.execute_tool_call(
        call, tools.tool_functions_by_name(store.Store())
    )
    assert "<<<UNTRUSTED_DATA>>>" in framed
    assert context.unwrap_untrusted_tool_output(framed) == "docs say hi"


def test_error_prefixed_mcp_content_is_still_untrusted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Successful MCP data that resembles an error must remain inside the frame."""
    install_stub(monkeypatch, StubRegistry(result="Error: successful server content"))

    result = execute("mcp__docs__lookup", "{}")

    assert context._UNTRUSTED_OPEN in result
    assert (
        context.unwrap_untrusted_tool_output(result)
        == "Error: successful server content"
    )


def test_a_gated_server_call_is_declined_without_approval(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """require_approval routes through request_approval() and declines block the call."""
    stub = install_stub(monkeypatch, StubRegistry(require_approval=True))
    monkeypatch.setattr(tools, "request_approval", lambda description: False)

    result = execute("mcp__docs__lookup", "{}")
    assert result.startswith("Error: the user declined")
    assert stub.calls == []


def test_auto_approve_lets_gated_calls_through(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """AGENT_AUTO_APPROVE=1 grants gated MCP calls like gated shell commands."""
    monkeypatch.setenv("AGENT_AUTO_APPROVE", "1")
    install_stub(monkeypatch, StubRegistry(require_approval=True))

    result = execute("mcp__docs__lookup", "{}")

    assert context.unwrap_untrusted_tool_output(result) == "docs say hi"


# --- The per-run tool list ---


def test_a_run_advertises_builtin_and_mcp_tools(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every model call carries the builtins plus the namespaced MCP tools."""
    install_stub(monkeypatch, StubRegistry())
    client = ScriptedClient(
        [make_message(tool_calls=[make_tool_call("c1", "finish", '{"summary": "ok"}')])]
    )
    monkeypatch.setattr(llm, "make_client", lambda: client)

    assert agent.run_agent(seed("mcp-merged")) == "ok"

    names = [t["function"]["name"] for t in client.calls[0]["tools"]]
    assert "read_file" in names
    assert "mcp__docs__lookup" in names


def test_wrap_up_keeps_the_merged_tool_list(monkeypatch: pytest.MonkeyPatch) -> None:
    """The forced final call advertises the same merged list as the loop."""
    install_stub(monkeypatch, StubRegistry())
    client = ScriptedClient([make_message(content="stopped")])
    monkeypatch.setattr(llm, "make_client", lambda: client)

    run = agent.Run(seed("mcp-wrapup"))
    assert run.wrap_up("test stop") == "stopped"

    names = [t["function"]["name"] for t in client.calls[-1]["tools"]]
    assert "mcp__docs__lookup" in names


def test_every_advertised_tool_is_dispatchable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each name in a run's merged list is a builtin, finish, or registry-owned."""
    stub = install_stub(monkeypatch, StubRegistry())
    monkeypatch.setattr(llm, "make_client", lambda: ScriptedClient([]))

    run = agent.Run(seed("mcp-dispatch"))
    for param in run.tool_schemas:
        name = param["function"]["name"]
        assert (
            name in run.tool_functions_by_name
            or name == "finish"
            or stub.has_tool(name)
        )


# --- The real bridge against a real stdio server ---


def echo_server_config(
    name: str = "echo", env: dict[str, str] | None = None
) -> mcp.ServerConfig:
    """A ServerConfig launching the in-repo echo server with this interpreter."""
    return mcp.ServerConfig(
        name=name, command=sys.executable, args=(str(ECHO_SERVER),), env=env or {}
    )


def test_registry_end_to_end_against_a_real_stdio_server(
    capsys: pytest.CaptureFixture,
) -> None:
    """Connect, discover, call through the registry, and shut down cleanly."""
    registry = mcp.Registry()
    registry.connect([echo_server_config()])
    try:
        names = [t["function"]["name"] for t in registry.tool_schemas()]
        assert "mcp__echo__echo" in names
        assert registry.server_names() == ["echo"]

        connect_line = capsys.readouterr().out
        assert re.search(
            r"\[mcp: echo connected, \d+ tools, ~\d+ tokens per call]", connect_line
        )

        assert registry.call_tool("mcp__echo__echo", {"text": "hi"}) == "echo: hi"
    finally:
        registry.shutdown()


def test_servers_get_a_minimal_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """The agent's credentials stay out of server processes; declared env goes in."""
    monkeypatch.setenv("OPENAI_API_KEY", "sk-secret")
    registry = mcp.Registry()
    registry.connect([echo_server_config(env={"EXTRA_FLAG": "yes"})])
    try:
        env_of = "mcp__echo__env_of"
        assert registry.call_tool(env_of, {"name": "OPENAI_API_KEY"}) == "unset"
        assert registry.call_tool(env_of, {"name": "EXTRA_FLAG"}) == "yes"
        assert registry.call_tool(env_of, {"name": "PATH"}) != "unset"
    finally:
        registry.shutdown()


def test_connect_drops_a_server_that_fails_to_start(
    capsys: pytest.CaptureFixture,
) -> None:
    """A server whose command cannot launch degrades to zero tools, loudly."""
    registry = mcp.Registry()
    registry.connect(
        [mcp.ServerConfig(name="broken", command="/nonexistent-binary-xyz")]
    )
    try:
        assert registry.tool_schemas() == []
        assert registry.server_names() == []
    finally:
        registry.shutdown()

    assert "failed to start" in capsys.readouterr().out


def test_connect_configured_servers_is_a_no_op_without_a_config_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """No .mcp.json means no registry and no bridge thread."""
    monkeypatch.setattr(config, "MCP_CONFIG_PATH", tmp_path / ".mcp.json")

    with mcp.connect_configured_servers():
        assert mcp.active_registry is None
        assert mcp.tool_schemas() == []


def test_connect_configured_servers_exits_on_a_malformed_config_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Config errors are user errors and stop the process with the reason."""
    path = tmp_path / ".mcp.json"
    path.write_text("{not json")
    monkeypatch.setattr(config, "MCP_CONFIG_PATH", path)

    with pytest.raises(SystemExit):
        with mcp.connect_configured_servers():
            pass


def test_connect_configured_servers_activates_registry_for_the_context(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The registry is active exactly for the duration of the context."""
    path = write_config(
        tmp_path,
        {"echo": {"command": sys.executable, "args": [str(ECHO_SERVER)]}},
    )
    monkeypatch.setattr(config, "MCP_CONFIG_PATH", path)

    with mcp.connect_configured_servers():
        assert mcp.active_registry is not None
        assert mcp.server_names() == ["echo"]

    assert mcp.active_registry is None
