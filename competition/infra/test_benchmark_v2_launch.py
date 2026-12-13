"""The fixed benchmark v2 launch profile (competition/BENCHMARK-V2-DECLARATION.md), without Modal or a GPU."""

import json
import subprocess
import urllib.error
import urllib.request
from unittest.mock import Mock

import pytest

from competition.infra import h200_session as session
from competition.infra.test_h200_session import mock_modal

PROFILE = ["--steps", "eval_sweep", "--timeout-seconds", "7200", "--max-usd", "18"]


@pytest.mark.parametrize("arm", ["base", "merged"])
def test_each_arm_serves_its_pinned_full_model_on_the_declared_seeds(arm):
    args = session.parse_args([*PROFILE, "--benchmark-arm", arm])
    model, revision = session.FRESH_MODELS[0 if arm == "base" else 1][1:]
    assert (args.base_model, args.base_revision) == (model, revision)
    assert args.steps == ["serve", "eval_sweep", "teardown"]
    assert args.eval_seeds == [20270211, 20270212, 20270213]
    assert args.eval_args == ["--benchmark", "2", "--require_contract_sha256", session.FRESH_CONTRACT_SHA256]
    assert not session.sweep_adapters(args)
    assert session.hub_secret_needed(args)
    assert session.expected_seconds(args) == session.SETUP_SECONDS + 3 * session.BENCHMARK_V2_SECONDS_PER_SEED
    line = session.server_arguments(131072, (), args.base_model, args.base_revision, args.base_revision)
    assert line[line.index("--revision") + 1] == revision and line[line.index("--tokenizer-revision") + 1] == revision


@pytest.mark.parametrize(
    "extra",
    [
        ["--max-usd", "19"],
        ["--timeout-seconds", "9000"],
        ["--steps", "eval_sweep,bench"],
        ["--eval-args", "--benchmark 1"],
        ["--eval-seeds", "20270101"],
        ["--base-model", "owner/other"],
        ["--seed", "20270211"],
        ["--volume-adapter", "x=halo-sft-runs:runs/x"],
    ],
)
def test_the_profile_refuses_overrides(extra):
    with pytest.raises(SystemExit):
        session.parse_args([*PROFILE, *extra, "--benchmark-arm", "merged"])


def test_the_workload_stages_the_sealed_reference_then_goes_offline():
    args = session.parse_args([*PROFILE, "--benchmark-arm", "base"])
    code = session.gpu_workload_code(args, "/outputs/run")
    staged = code.index("resolve_dataset_path('competition/patchproof/data/sealed.jsonl')")
    offline = code.index("os.environ['HF_HUB_OFFLINE'] = '1'")
    assert staged < offline < code.rindex("run_workload(")
    assert "contract-model.json" in code
    plain = session.gpu_workload_code(session.parse_args(["--hf-repo", "owner/zero"]), "/outputs/run")
    assert "resolve_dataset_path" not in plain


def test_only_the_benchmark_profile_may_launch_from_final(monkeypatch):
    calls = []

    def run(argv, cwd, check):
        calls.append(argv[-1])
        if argv[-1] == "patchproof-env":
            raise subprocess.CalledProcessError(1, argv)
        return Mock(returncode=0)

    monkeypatch.setattr(session.subprocess, "run", run)
    monkeypatch.setattr(session, "read_ref_file", lambda sha, path: "")
    session.preflight("sha", ["serve", "teardown"], benchmark_v2=True)
    assert calls == ["patchproof-env", "final"]
    calls.clear()
    with pytest.raises(subprocess.CalledProcessError):
        session.preflight("sha", ["serve", "teardown"])
    assert calls == ["patchproof-env"]

    def never(argv, cwd, check):
        raise subprocess.CalledProcessError(1, argv)

    monkeypatch.setattr(session.subprocess, "run", never)
    with pytest.raises(subprocess.CalledProcessError):
        session.preflight("sha", ["serve", "teardown"], benchmark_v2=True)


def test_no_hf_secret_is_only_the_benchmark_profile():
    with pytest.raises(SystemExit):
        session.parse_args(["--hf-repo", "owner/zero", "--no-hf-secret"])
    with pytest.raises(SystemExit):
        session.parse_args(["--steps", "eval_sweep", "--no-hf-secret"])
    args = session.parse_args([*PROFILE, "--benchmark-arm", "merged", "--no-hf-secret"])
    assert args.no_hf_secret and not session.hub_secret_needed(args)
    assert session.hub_secret_needed(session.parse_args([*PROFILE, "--benchmark-arm", "merged"]))


@pytest.mark.parametrize("tokenless", [False, True])
def test_tokenless_launch_attaches_no_secret_and_proves_it_first(tmp_path, monkeypatch, tokenless):
    _, _, app, _ = mock_modal(monkeypatch)
    args = session.parse_args([*PROFILE, "--benchmark-arm", "merged", *(["--no-hf-secret"] if tokenless else [])])
    session.run_modal(args, b"archive", tmp_path, {"hourly_compute_usd": 6.832})
    cpu_spec, gpu_spec = (call.kwargs for call in app.function.call_args_list)
    cpu_code = app.workers[0].spawn.call_args.args[0]
    preflight_code, _, gpu_code = app.workers[1].spawn.call_args.args[:3]
    assert not cpu_spec["secrets"]
    if not tokenless:
        session.modal.Secret.from_name.assert_called_once_with("halo-hf", required_keys=["HF_TOKEN"])
        assert gpu_spec["secrets"] and "H200_TOKENLESS_PROOF" not in preflight_code + cpu_code
        assert "H200_CACHE_REVISIONS" not in gpu_code
        return
    session.modal.Secret.from_name.assert_not_called()
    assert gpu_spec["secrets"] == []
    assert gpu_spec["env"]["HF_HOME"] == "/tmp/hf"
    for code, container in ((cpu_code, "cpu-evaluator"), (preflight_code, "gpu-server")):
        assert code.startswith(session.tokenless_proof_code(f"/outputs/{tmp_path.name}", container))
        assert code.index("H200_TOKENLESS_PROOF") < code.index("tarfile.open")
        compile(code, container, "exec")
    assert gpu_code.index("run_workload(") < gpu_code.index("H200_CACHE_REVISIONS")
    assert (
        "models--gudman1--patchproof-gptoss20b-sft600-merged': ['3efb2bd29265f4ad6fa6a1e0579c102397f5aa20']"
        in gpu_code
    )
    assert "models--unsloth--gpt-oss-20b-BF16': ['5a6fe4c0c1a86147cb9dc1bb99486e61d12a3c9e']" in gpu_code


@pytest.fixture
def logged_out_hub(tmp_path, monkeypatch):
    from huggingface_hub import constants

    home = tmp_path / "hf"
    for name in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HF_HUB_TOKEN", "HF_API_TOKEN"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("USERPROFILE", str(tmp_path / "home"))
    monkeypatch.setattr(constants, "HF_HOME", str(home))
    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(home / "hub"))
    monkeypatch.setattr(constants, "HF_TOKEN_PATH", str(home / "token"))
    monkeypatch.setattr(constants, "HF_STORED_TOKENS_PATH", str(home / "stored_tokens"))

    def anonymous(url, timeout):
        raise urllib.error.HTTPError(url, 401, "Unauthorized", {}, None)

    monkeypatch.setattr(urllib.request, "urlopen", anonymous)
    return home


def run_proof(output):
    exec(session.tokenless_proof_code(str(output), "gpu-server"), {})
    return json.loads((output / "tokenless-gpu-server.json").read_text())


def test_the_proof_passes_logged_out_with_an_empty_cache(tmp_path, logged_out_hub):
    proof = run_proof(tmp_path / "out")
    assert proof["tokenless"] and proof["token_variables_set"] == [] and proof["get_token_is_none"]
    assert proof["hf_home_entries"] is None and proof["hub_cache_entries"] is None and proof["token_files"] == []
    assert proof["whoami"] == "failed: LocalTokenNotFoundError" and proof["anonymous_whoami_http"] == 401


@pytest.mark.parametrize("leak", ["token_variable", "token_file", "cached_model", "authorized_http"])
def test_the_proof_refuses_any_token_or_cached_file(tmp_path, logged_out_hub, monkeypatch, leak):
    if leak == "token_variable":
        monkeypatch.setenv("HUGGING_FACE_HUB_TOKEN", "hf_example")
    elif leak == "token_file":
        logged_out_hub.mkdir()
        (logged_out_hub / "token").write_text("hf_example")
    elif leak == "cached_model":
        (logged_out_hub / "hub" / "models--owner--model").mkdir(parents=True)
    else:
        monkeypatch.setattr(urllib.request, "urlopen", lambda url, timeout: None)
    with pytest.raises(RuntimeError, match="not tokenless"):
        run_proof(tmp_path / "out")
    proof = json.loads((tmp_path / "out" / "tokenless-gpu-server.json").read_text())
    assert proof["tokenless"] is False
    assert "hf_example" not in json.dumps(proof)


def test_the_cache_receipt_accepts_only_the_pinned_snapshots(tmp_path, logged_out_hub):
    args = session.parse_args([*PROFILE, "--benchmark-arm", "merged", "--no-hf-secret"])
    expected = session.pinned_cache_models(args)
    hub = logged_out_hub / "hub"
    for folder, (revision,) in expected.items():
        (hub / folder / "snapshots" / revision).mkdir(parents=True)
    (hub / "datasets--owner--data" / "snapshots" / "abc").mkdir(parents=True)
    exec(session.cache_revisions_code(str(tmp_path), expected), {})
    receipt = json.loads((tmp_path / "cache-revisions.json").read_text())
    assert receipt["pinned"] and receipt["snapshots"]["datasets--owner--data"] == ["abc"]
    (hub / "models--unsloth--gpt-oss-20b-BF16" / "snapshots" / "main-moved").mkdir()
    with pytest.raises(RuntimeError, match="pinned revisions"):
        exec(session.cache_revisions_code(str(tmp_path), expected), {})
    assert json.loads((tmp_path / "cache-revisions.json").read_text())["pinned"] is False


def test_the_tokenless_plan_names_no_secret(monkeypatch, capsys):
    monkeypatch.setattr(session, "load_ref", lambda ref: ("a" * 40, b"archive"))
    monkeypatch.setattr(session, "preflight", lambda *args, **kwargs: [])
    monkeypatch.setattr(session, "command_plan", lambda args, sha: {})
    session.main([*PROFILE, "--benchmark-arm", "base", "--no-hf-secret", "--dry-run"])
    plan = json.loads(capsys.readouterr().out)
    assert plan["secret_name"] is None and plan["tokenless"] is True
    assert plan["pinned_cache_models"] == {
        "models--unsloth--gpt-oss-20b-BF16": ["5a6fe4c0c1a86147cb9dc1bb99486e61d12a3c9e"]
    }
