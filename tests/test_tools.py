"""Tools: the path jail, file ops, the shell allowlist, dispatch, and parallelism."""

import threading
from typing import Any, cast

import pytest
from helpers import make_tool_call

from baby_agent import config, tools


def test_every_advertised_tool_is_dispatchable() -> None:
    """Each schema in TOOLS resolves to a function with matching parameters."""
    protocol_only = {"finish"}  # handled in the loop, not via TOOL_FUNCTIONS
    for schema in tools.TOOLS:
        fn = cast(dict[str, Any], schema["function"])
        name = fn["name"]
        if name in protocol_only:
            continue

        assert name in tools.TOOL_FUNCTIONS, f"{name} advertised but not dispatchable"

        params = set(fn["parameters"]["properties"])
        accepted = set(tools.TOOL_FUNCTIONS[name].__code__.co_varnames)

        assert params <= accepted, f"{name} schema params {params} not all accepted"


def test_resolve_path_accepts_paths_inside_the_workdir() -> None:
    """A relative path resolves to a location under WORKDIR."""
    assert tools.resolve_path("sub/file.txt") == config.WORKDIR / "sub/file.txt"


@pytest.mark.parametrize("escape", ["../outside.txt", "/etc/passwd", "a/../../b"])
def test_resolve_path_rejects_escapes(escape: str) -> None:
    """Paths that resolve outside WORKDIR are refused."""
    with pytest.raises(tools.ToolError, match="outside the working directory"):
        tools.resolve_path(escape)


def test_resolve_path_rejects_symlink_escape(tmp_path: Any, monkeypatch: Any) -> None:
    """A symlink inside the jail that points outside it is still refused."""
    monkeypatch.setattr(config, "WORKDIR", tmp_path)

    (tmp_path / "link").symlink_to(tmp_path.parent)

    with pytest.raises(tools.ToolError, match="outside the working directory"):
        tools.resolve_path("link/secret.txt")


def test_read_file_reports_a_missing_file(monkeypatch: Any, tmp_path: Any) -> None:
    """Reading a nonexistent file is a corrective ToolError, not a crash."""
    monkeypatch.setattr(config, "WORKDIR", tmp_path)

    with pytest.raises(tools.ToolError, match="does not exist"):
        tools.read_file("nope.txt")


def test_edit_file_requires_a_unique_match(monkeypatch: Any, tmp_path: Any) -> None:
    """edit_file replaces a single occurrence and refuses zero or many."""
    monkeypatch.setattr(config, "WORKDIR", tmp_path)

    tools.write_file("x.txt", "alpha\nbeta\nalpha\n")

    with pytest.raises(tools.ToolError, match="not found"):
        tools.edit_file("x.txt", "gamma", "z")
    with pytest.raises(tools.ToolError, match="2 times"):
        tools.edit_file("x.txt", "alpha", "z")

    tools.edit_file("x.txt", "beta", "BETA")

    assert tools.read_file("x.txt") == "alpha\nBETA\nalpha\n"


def test_run_shell_runs_an_allowlisted_command(monkeypatch: Any, tmp_path: Any) -> None:
    """A plain allowlisted command runs and reports its exit code and stdout."""
    monkeypatch.setattr(config, "WORKDIR", tmp_path)

    result = tools.run_shell("echo hello")

    assert "exit code: 0" in result and "hello" in result


@pytest.mark.parametrize(
    ("command", "fragment"),
    [
        ("rm -rf /tmp/x", "not an allowed command"),
        ("ls; rm -rf /tmp/x", "Shell operators"),
        ("echo a && rm b", "Shell operators"),
        ("cat a | wc -l", "Shell operators"),
        ("python3 x.py > out.txt", "Shell operators"),
        ("", "Empty command"),
        ('echo "unterminated', "Could not parse"),
    ],
)
def test_run_shell_rejects_unsafe_commands(command: str, fragment: str) -> None:
    """Disallowed programs and shell syntax are refused with a corrective error."""
    with pytest.raises(tools.ToolError, match=fragment):
        tools.run_shell(command)


def test_run_shell_times_out(monkeypatch: Any, tmp_path: Any) -> None:
    """A command that runs too long is killed and reported, not left hanging."""
    monkeypatch.setattr(config, "WORKDIR", tmp_path)
    monkeypatch.setattr(config, "COMMAND_TIMEOUT_SECONDS", 1)
    monkeypatch.setattr(tools, "approve", lambda description: True)

    with pytest.raises(tools.ToolError, match="timed out"):
        tools.run_shell('python3 -c "import time; time.sleep(5)"')


def test_run_shell_gates_arbitrary_code_on_approval(
    monkeypatch: Any, tmp_path: Any
) -> None:
    """python3 needs approval; a denial comes back as a corrective error."""
    monkeypatch.setattr(config, "WORKDIR", tmp_path)
    monkeypatch.setattr(tools, "approve", lambda description: False)

    with pytest.raises(tools.ToolError, match="declined"):
        tools.run_shell('python3 -c "print(1)"')


@pytest.mark.parametrize(
    ("name", "arguments", "fragment"),
    [
        ("read_file", '{"path": ', "not valid JSON"),
        ("teleport", '{"x": 1}', "unknown tool"),
        ("read_file", '{"paht": "x"}', "bad arguments"),
        ("read_file", '["x"]', "expected a JSON object"),
    ],
)
def test_execute_tool_call_returns_errors_as_strings(
    name: str, arguments: str, fragment: str
) -> None:
    """Malformed calls become "Error: ..." results the model can self-correct on."""
    _, result = tools.execute_tool_call(make_tool_call("c1", name, arguments))

    assert result.startswith("Error:") and fragment in result


def test_successful_error_prefixed_file_content_is_still_untrusted(
    monkeypatch: Any,
) -> None:
    """File data that resembles an error must not escape the untrusted-data frame."""
    monkeypatch.setattr(
        tools,
        "TOOL_FUNCTIONS",
        {"read_file": lambda path: "Error: this is successful file content"},
    )

    call = make_tool_call("c1", "read_file", '{"path": "message.txt"}')
    _, result = tools.execute_tool_call(call)

    assert tools._UNTRUSTED_OPEN in result
    assert tools.unwrap_untrusted(result) == "Error: this is successful file content"


def test_internal_type_errors_are_not_reported_as_bad_model_arguments(
    monkeypatch: Any,
) -> None:
    """A bug inside a correctly called tool must remain visible to the developer."""

    def broken() -> str:
        raise TypeError("implementation bug")

    monkeypatch.setattr(tools, "TOOL_FUNCTIONS", {"broken": broken})

    with pytest.raises(TypeError, match="implementation bug"):
        tools.execute_tool_call(make_tool_call("c1", "broken", "{}"))


def test_execute_tool_calls_preserves_order(monkeypatch: Any) -> None:
    """Results come back aligned with the calls, regardless of finish order."""
    monkeypatch.setattr(tools, "TOOL_FUNCTIONS", {"echo": lambda text: text})
    calls = [make_tool_call(f"c{i}", "echo", f'{{"text": "{i}"}}') for i in range(4)]

    assert tools.execute_tool_calls(calls) == [(f"c{i}", str(i)) for i in range(4)]


def test_execute_tool_calls_run_concurrently(monkeypatch: Any) -> None:
    """A barrier only clears if all four tools run at once (else it times out)."""
    barrier = threading.Barrier(4, timeout=5)

    def wait(text: str) -> str:
        barrier.wait()
        return text

    monkeypatch.setattr(tools, "TOOL_FUNCTIONS", {"wait": wait})

    calls = [make_tool_call(f"c{i}", "wait", f'{{"text": "{i}"}}') for i in range(4)]

    assert len(tools.execute_tool_calls(calls)) == 4  # no BrokenBarrierError


def test_execute_tool_calls_handles_empty_batch() -> None:
    """A turn with no non-finish calls yields no results."""
    assert tools.execute_tool_calls([]) == []
