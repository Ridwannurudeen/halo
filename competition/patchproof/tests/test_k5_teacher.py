"""K5 #21 / #23: the teacher smoke test runs model tool calls in the bubblewrap jail, never on the host."""

import ast
import inspect
import json
import shutil
import sys
from pathlib import Path

import pytest

from competition.patchproof import teacher_smoke as ts
from competition.patchproof.generator import build_templates, to_task
from halo.environments.sandbox.results import SandboxInfraError

pytestmark = pytest.mark.cpu

needs_bwrap = pytest.mark.skipif(
    sys.platform != "linux" or shutil.which("bwrap") is None, reason="bubblewrap is Linux-only"
)
TASK = {"visible_tests": [], "vulnerable_source": "def f():\n    return 1\n", "allowed_imports": []}


def test_file_tools_never_leave_the_workspace(tmp_path):
    workspace = tmp_path / "ws"
    workspace.mkdir()
    secret = tmp_path / "sealed.jsonl"
    secret.write_text("row", encoding="utf-8")
    assert "unsafe session file path" in ts.call_tool("read_file", {"path": str(secret)}, workspace, TASK)
    assert "unsafe session file path" in ts.call_tool("read_file", {"path": "../sealed.jsonl"}, workspace, TASK)
    assert "unsafe session file path" in ts.call_tool(
        "write_file", {"path": "../marker.txt", "content": "x"}, workspace, TASK
    )
    assert not (tmp_path / "marker.txt").exists()
    assert "unsafe session file path" in ts.call_tool("submit_patch", {"path": str(secret)}, workspace, TASK)


def test_a_link_planted_in_the_workspace_does_not_open_the_host(tmp_path):
    workspace = tmp_path / "ws"
    workspace.mkdir()
    secret = tmp_path / ".env"
    secret.write_text("KEY=hidden", encoding="utf-8")
    try:
        (workspace / "link.txt").symlink_to(secret)
    except OSError:
        pytest.skip("symlinks are not available here")
    assert ts.call_tool("read_file", {"path": "link.txt"}, workspace, TASK) == "Error: File not found: link.txt"
    assert "link.txt" in ts.call_tool("list_files", {}, workspace, TASK)
    assert "is a link or resolves outside the working directory" in ts.call_tool(
        "write_file", {"path": "link.txt", "content": "x"}, workspace, TASK
    )
    assert secret.read_text(encoding="utf-8") == "KEY=hidden"


def test_without_a_jail_model_code_does_not_run_on_the_host(tmp_path, monkeypatch):
    """A missing bubblewrap is an error. The old code fell straight through to ``python -I -c`` on the host."""

    def no_jail(*args, **kwargs):
        raise RuntimeError("no bubblewrap here")

    monkeypatch.setattr(ts, "bubblewrap_command", no_jail)
    ran = []
    monkeypatch.setattr(ts.subprocess, "run", lambda *a, **k: ran.append(a))
    marker = tmp_path / "ran-on-host"
    with pytest.raises(SandboxInfraError, match="no bubblewrap"):
        ts.call_tool("run_code", {"code": f"open({str(marker)!r}, 'w').write('x')"}, tmp_path, TASK)
    with pytest.raises(SandboxInfraError, match="no bubblewrap"):
        ts.call_tool("run_tests", {}, tmp_path, to_task(build_templates(["idor_authz"], 1, 3)[0], 0, "train"))
    assert not ran and not marker.exists()


def test_the_default_backend_is_bubblewrap_everywhere():
    assert inspect.signature(ts.play_task).parameters["backend"].default == "bubblewrap"
    assert inspect.signature(ts.call_tool).parameters["jail"].default is True
    parser_source = inspect.getsource(ts.main)
    assert '"unsafe-local" if args.unsafe_local else "bubblewrap"' in parser_source


def test_main_stops_without_a_jail_before_it_reads_a_key(monkeypatch):
    monkeypatch.setattr(ts, "bubblewrap_command", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("no jail")))
    monkeypatch.setattr(ts, "_load_dotenv", lambda: pytest.fail("the key file was read before the jail check"))
    monkeypatch.setattr(sys, "argv", ["teacher_smoke.py"])
    with pytest.raises(RuntimeError, match="no jail"):
        ts.main()


def test_patches_are_graded_on_the_chosen_backend_not_unsafe_local(tmp_path, monkeypatch):
    task = to_task(build_templates(["sql_injection"], 1, 20261205)[0], 0, "train")
    replies = iter(
        [
            {
                "choices": [
                    {
                        "message": {
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "1",
                                    "function": {
                                        "name": "write_file",
                                        "arguments": json.dumps(
                                            {"path": "service.py", "content": task["reference_fix"]}
                                        ),
                                    },
                                }
                            ],
                        }
                    }
                ]
            },
            {
                "choices": [
                    {
                        "message": {
                            "content": "",
                            "tool_calls": [{"id": "2", "function": {"name": "submit_patch", "arguments": "{}"}}],
                        }
                    }
                ]
            },
            {"choices": [{"message": {"content": "done"}}]},
        ]
    )
    monkeypatch.setattr(ts, "chat", lambda *a, **k: next(replies))
    seen = []
    monkeypatch.setattr(ts, "grade", lambda task, submission, backend: seen.append(backend) or {"passed": True})
    record, _usage = ts.play_task("u", "k", "m", task)
    assert seen == ["bubblewrap"] and record["total_reward"] == 1.0


def test_the_system_prompt_states_the_same_rules_as_the_environment():
    source = Path(ts.__file__).with_name("environment.py").read_text(encoding="utf-8")
    prompt = next(
        node.value.value
        for node in ast.parse(source).body
        if isinstance(node, ast.Assign) and node.targets[0].id == "PATCHPROOF_SYSTEM_PROMPT"
    )
    assert prompt == ts.SYSTEM_PROMPT
    for rule in ("no class definitions", "raise ValueError (or a subclass of it)", "no str.format field"):
        assert rule in prompt


@needs_bwrap
def test_run_code_sees_neither_the_host_files_nor_its_environment(tmp_path, monkeypatch):
    workspace = tmp_path / "ws"
    workspace.mkdir()
    secret = tmp_path / "secret.txt"
    secret.write_text("sealed", encoding="utf-8")
    monkeypatch.setenv("NEBIUS_API_KEY", "should-not-leak")
    code = (
        "import os, pathlib\n"
        f"print('secret-visible', pathlib.Path({str(secret)!r}).exists())\n"
        "print('key-visible', any('KEY' in name for name in os.environ))\n"
        "pathlib.Path('inside.txt').write_text('ok')\n"
    )
    output = ts.call_tool("run_code", {"code": code}, workspace, TASK)
    assert "secret-visible False" in output and "key-visible False" in output, output
    assert (workspace / "inside.txt").read_text(encoding="utf-8") == "ok"


@pytest.mark.parametrize("jail", [False, pytest.param(True, marks=needs_bwrap)], ids=["host", "jail"])
def test_run_code_imports_the_workspace_service_as_the_environment_does(tmp_path, jail):
    """The environment runs model code as ``python -s -E main.py`` in the workspace, so ``import service`` loads the
    patched file. Under ``python -I`` the working directory is off sys.path and the import fails."""
    (tmp_path / "service.py").write_text("def f():\n    return 41 + 1\n", encoding="utf-8")
    output = ts.call_tool("run_code", {"code": "import service\nprint(service.f())"}, tmp_path, TASK, jail)
    assert output.strip() == "42", output


@needs_bwrap
def test_run_tests_runs_in_the_jail_against_the_grading_worker(tmp_path):
    task = to_task(build_templates(["sql_injection"], 1, 20261205)[0], 0, "train")
    (tmp_path / "service.py").write_text(task["reference_fix"], encoding="utf-8")
    output = ts.call_tool("run_tests", {}, tmp_path, task)
    assert "RESULT: ALL PASSED" in output, output


def _environment_registry():
    from competition.patchproof.environment import PatchProofEnvironment

    env = PatchProofEnvironment(sandbox_backend="local", allow_unsafe_for_tests=True)
    return env, env.registry


def _environment_says(registry, name, arguments):
    """What the environment answers a refused call: ``Error: <reason>``, as halo books it (None: it runs)."""
    from halo.environments.tools.definitions import NativeToolCall

    call = NativeToolCall.from_openai_format(
        {"id": "c", "function": {"name": name, "arguments": json.dumps(arguments)}}
    )
    tool = registry.get(call.name)
    if tool is None:
        return registry.unknown_tool_message(call.name)
    try:
        tool.bind(call.arguments)
    except TypeError as error:
        return f"Error: {error}"
    return None


def test_a_missing_code_argument_is_a_tool_error_not_a_crash(tmp_path):
    for arguments in ({}, {"code": None}):
        result = ts.call_tool("run_code", arguments, tmp_path, TASK, jail=False)
        assert result == "Error: run_code: missing a required argument: 'code'"
    assert ts.call_tool("write_file", {"path": "a.py"}, tmp_path, TASK) == (
        "Error: write_file: missing a required argument: 'content'"
    )
    assert ts.call_tool("read_file", {}, tmp_path, TASK) == "Error: read_file: missing a required argument: 'path'"
    assert not list(tmp_path.iterdir())


def test_a_wrong_typed_argument_is_a_tool_error(tmp_path):
    assert ts.call_tool("run_code", {"code": ["print(1)"]}, tmp_path, TASK, jail=False) == (
        "Error: run_code: code must be a string, got list"
    )
    assert ts.call_tool("read_file", {"path": {"a": 1}}, tmp_path, TASK) == (
        "Error: read_file: path must be a string, got dict"
    )
    # a JSON scalar reads as its str(), as the environment reads it
    (tmp_path / "7").write_text("seven", encoding="utf-8")
    assert ts.call_tool("read_file", {"path": 7}, tmp_path, TASK) == "seven"


def test_unparseable_json_arguments_read_as_no_arguments(tmp_path):
    for raw in ("{not json", '{"code": "print(1)"', "[1, 2]", '"text"', "", None):
        assert ts.parse_arguments(raw) == {}
    assert ts.parse_arguments("{'code': 'print(1)',}") == {"code": "print(1)"}  # a Python literal is repaired
    assert ts.call_tool("run_code", ts.parse_arguments("{not json"), tmp_path, TASK, jail=False) == (
        "Error: run_code: missing a required argument: 'code'"
    )


def test_an_unknown_tool_is_a_tool_error_naming_the_real_tools(tmp_path):
    assert ts.call_tool("delete_everything", {}, tmp_path, TASK) == (
        "Error: Unknown tool 'delete_everything'. Available tools: "
        "list_files, read_file, run_code, run_tests, submit_patch, write_file"
    )
    assert "Unknown tool ''" in ts.call_tool("", {}, tmp_path, TASK)


def test_tool_errors_use_the_environments_wording():
    env, registry = _environment_registry()
    try:
        assert sorted(ts.TOOL_PARAMETERS) == sorted(registry.names())
        calls = [
            ("run_code", {}),
            ("run_code", {"code": None}),
            ("run_code", {"code": ["x"]}),
            ("run_code", {"code": "x", "extra": 1}),
            ("read_file", {}),
            ("read_file", {"path": {"a": 1}}),
            ("write_file", {"path": "a"}),
            ("write_file", {"content": "a"}),
            ("write_file", {"path": 1, "content": []}),
            ("list_files", {"directory": []}),
            ("list_files", {"nope": 1}),
            ("run_tests", {"x": 1}),
            ("submit_patch", {"path": []}),
            ("submit_patch", {"file": "a"}),
            ("bogus", {}),
            ("", {}),
            ("run_code", {"code": "print(1)"}),
            ("submit_patch", {}),
            ("run_tests", {}),
        ]
        for name, arguments in calls:
            expected = _environment_says(registry, name, arguments)
            _, ours = ts.bind_tool_call(name, arguments)
            assert ours == expected, (name, arguments)
    finally:
        env.close()
