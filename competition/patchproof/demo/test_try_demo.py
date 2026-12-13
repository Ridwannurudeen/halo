import json
import subprocess
import sys
from pathlib import Path

import httpx
import pytest
from openai import OpenAI

from competition.patchproof.demo import try_demo
from competition.patchproof.grader import bubblewrap_command
from competition.patchproof.tasks import PATCHPROOF_CANARY

GOOD = "def load_note(name):\n    return 'Welcome'\n"
BAD = "def load_note(name):\n    return ''\n"


@pytest.fixture
def public_fixture():
    return {
        "task_id": "demo-test-note",
        "family": "path_traversal",
        "vulnerability_class": "Path handling",
        "metric": "exploitfix",
        "split": "sealed",
        "canary": PATCHPROOF_CANARY,
        "vulnerable_source": GOOD,
        "interface_spec": {"load_note": "load_note(name)"},
        "visible_tests": [],
        "allowed_imports": [],
        "reference_fix": GOOD,
        "functional_tests": ["assert service.load_note('welcome') == 'Welcome'"],
        "exploit_tests": ["raise AssertionError('not part of this demo')"] * 2,
        "case_timeout": 5.0,
    }


def test_loads_wrapped_task_from_pinned_reference(monkeypatch, tmp_path, public_fixture):
    task_path = tmp_path / "sealed.jsonl"
    row = {"family": "path_traversal", "task_id": public_fixture["task_id"], "task": json.dumps(public_fixture)}
    task_path.write_text(json.dumps(row) + "\n", encoding="utf-8")

    def resolve(path, *, local_files_only):
        assert path.is_absolute()
        assert path == try_demo.DATASET
        assert local_files_only
        return task_path

    monkeypatch.setattr(try_demo, "resolve_dataset_path", resolve)
    assert try_demo.load_demo_task(offline=True) == public_fixture


def test_proposal_uses_only_public_context(monkeypatch, tmp_path, public_fixture, capsys):
    def respond(request):
        assert request.url.path == "/v1/chat/completions"
        data = json.loads(request.content)
        assert data["model"] == "demo-model"
        assert GOOD in data["messages"][1]["content"]
        assert "reference_fix" not in request.content.decode()
        assert public_fixture["functional_tests"][0] not in request.content.decode()
        assert public_fixture["exploit_tests"][0] not in request.content.decode()
        assert "tools" not in data
        return httpx.Response(
            200,
            json={
                "id": "test-proposal",
                "object": "chat.completion",
                "created": 0,
                "model": "demo-model",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "```python\n" + GOOD.rstrip() + "\n```"},
                        "finish_reason": "stop",
                    }
                ],
            },
        )

    monkeypatch.setattr(
        try_demo,
        "OpenAI",
        lambda **kw: OpenAI(http_client=httpx.Client(transport=httpx.MockTransport(respond)), **kw),
    )
    monkeypatch.setattr(try_demo, "load_demo_task", lambda **kw: public_fixture)
    monkeypatch.setenv("OPENAI_BASE_URL", "http://127.0.0.1:8000/v1")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    output = tmp_path / "service.py"
    assert try_demo.main(["propose", "--model", "demo-model", "--output", str(output)]) == 0
    assert output.read_text(encoding="utf-8") == GOOD
    assert capsys.readouterr().out.splitlines() == [
        "Saved the proposed service.py for review.",
        "Patch security: unassessed.",
    ]
    with pytest.raises(SystemExit) as failure:
        try_demo.main(["propose", "--output", str(output)])
    assert failure.value.code == 2
    assert output.read_text(encoding="utf-8") == GOOD


def test_functional_only(monkeypatch, public_fixture):
    def run_cases(task, source, cases, *, timeout, backend):
        assert task is public_fixture
        assert source == GOOD
        assert cases == [{"kind": "functional", "index": 0, "code": task["functional_tests"][0]}]
        assert backend == "bubblewrap"
        assert timeout == task["case_timeout"]
        return [{"status": "passed"}]

    monkeypatch.setattr(try_demo, "run_cases", run_cases)
    assert try_demo.check_legitimate_use(public_fixture, GOOD) == ["passed"]


def test_known_good_and_bad_in_bubblewrap(public_fixture, monkeypatch, tmp_path, capsys):
    try:
        jail = bubblewrap_command([sys.executable, "-c", ""])
    except RuntimeError as error:
        pytest.skip(str(error))
    if subprocess.run(jail, capture_output=True, timeout=10).returncode:
        pytest.skip("This Linux runtime cannot start the bubblewrap jail.")
    monkeypatch.setattr(try_demo, "load_demo_task", lambda **kw: public_fixture)
    assert try_demo.main(["check", "--reference"]) == 0
    assert capsys.readouterr().out.splitlines() == [
        "Legitimate-user checks: 1/1 passed.",
        "Patch security: unassessed.",
    ]

    patch = tmp_path / "service.py"
    patch.write_text(BAD, encoding="utf-8")
    assert try_demo.main(["check", "--patch", str(patch)]) == 1
    assert capsys.readouterr().out.splitlines() == [
        "Legitimate-user checks: 0/1 passed.",
        "Patch security: unassessed.",
    ]


def test_recorded_result_matches_receipt():
    assert try_demo.recorded_result() == "Recorded benchmark v2 ExploitFix@1: base 139/420, merged 168/420"


def test_notebook_is_valid_and_exports_as_python():
    nbformat = pytest.importorskip("nbformat")
    pytest.importorskip("nbconvert")
    path = Path(__file__).with_name("patchproof_demo.ipynb")
    notebook = nbformat.read(path, as_version=4)
    nbformat.validate(notebook)
    exported = subprocess.run(
        [sys.executable, "-m", "nbconvert", "--to", "python", "--stdout", str(path)],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    compile(exported.stdout, str(path), "exec")
    for cell in notebook.cells:
        if cell.cell_type == "code":
            assert cell.execution_count is None
            assert not cell.outputs
            compile(cell.source, str(path), "exec")
