"""Validate the CPU merge plan and checkpoint gates without cloud calls or model downloads."""

import io
import json
import sys
from contextlib import redirect_stderr, redirect_stdout
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from safetensors.torch import save_file

from competition.infra import modal_merge

BASE_ARGS = ["--ref", "work", "--adapter-path", "runs/sft/adapter", "--hf-repo", "owner/merged", "--max-usd", "2"]


@pytest.mark.parametrize(
    "extra",
    [
        ["--timeout-seconds", "0"],
        ["--max-usd", "nan"],
        ["--hf-repo", "https://example.com/model"],
        ["--adapter-path", "../adapter"],
        ["--adapter-path", "/mnt/adapter"],
    ],
)
def test_invalid_arguments(extra):
    with pytest.raises(SystemExit):
        modal_merge.parse_args(BASE_ARGS + extra)


def test_budget_refuses_before_snapshot_and_cloud(monkeypatch):
    snapshot = Mock()
    create = Mock()
    monkeypatch.setattr(modal_merge, "load_ref", snapshot)
    monkeypatch.setattr(modal_merge.modal.Sandbox, "create", create)
    with pytest.raises(ValueError, match="exceeds --max-usd"):
        modal_merge.main(BASE_ARGS + ["--max-usd", "0.01"])
    snapshot.assert_not_called()
    create.assert_not_called()


def test_dry_run_is_cpu_only_and_never_resolves_secrets_or_cloud(monkeypatch, tmp_path):
    monkeypatch.setattr(modal_merge, "new_run", lambda *args: (tmp_path, {}))
    monkeypatch.setattr(modal_merge, "load_ref", lambda ref: ("a" * 40, b"archive"))
    monkeypatch.setattr(modal_merge, "read_ref_file", lambda ref, path: 'parser.add_argument("--streaming")')
    secret = Mock(side_effect=AssertionError("dry run must not resolve secrets"))
    create = Mock(side_effect=AssertionError("dry run must not allocate"))
    monkeypatch.setattr(modal_merge.modal.Secret, "from_name", secret)
    monkeypatch.setattr(modal_merge.modal.Sandbox, "create", create)
    record = modal_merge.main(BASE_ARGS + ["--dry-run", "--run-dir", str(tmp_path)])
    assert record["status"] == "dry-run"
    assert record["gpu"] is None
    assert record["estimated_max_compute_usd"] == pytest.approx((4 * 0.0473 + 80 * 0.008) / 2)
    command = (tmp_path / "merge-command.txt").read_text()
    assert "'--streaming'" in command
    assert "'--base_revision'" in command
    assert "reset_sinks" in command
    assert "AutoConfig.from_pretrained(output" in command
    assert "AutoTokenizer.from_pretrained(output" in command
    assert "merged_headers != base_headers" in command
    compile(command, "merge-plan", "exec")
    secret.assert_not_called()
    create.assert_not_called()


@pytest.mark.parametrize(
    "failure",
    [
        None,
        "public-output",
        "public-adapter",
        "wrong-base",
        "wrong-weights",
        "reset-sinks",
        "missing-revision",
        "revision-conflict",
        "neutralized-provenance",
        "missing-policy",
        "missing-index",
        "wrong-index",
        "extra-shard",
        "empty-shard",
        "changed-sinks",
        "nonfinite-sinks",
        "nonfinite-target",
        "unchanged-target",
        "hub-error",
        "upload-error",
    ],
)
def test_remote_merge_validation_and_private_upload(monkeypatch, tmp_path, failure):
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    (adapter / "adapter_config.json").write_text(
        json.dumps(
            {
                "base_model_name_or_path": "wrong/model" if failure == "wrong-base" else modal_merge.BASE_MODEL,
                "revision": "d" * 40 if failure == "revision-conflict" else None,
                "target_modules": ["q_proj"],
            }
        )
    )
    (adapter / "training_provenance.json").write_text(
        json.dumps(
            {
                **({"reset_sinks": True} if failure == "reset-sinks" else {}),
                "gpt_oss_attention_sinks": (
                    None
                    if failure == "missing-policy"
                    else "neutralized"
                    if failure == "neutralized-provenance"
                    else "live"
                ),
                "model_revision": None if failure == "missing-revision" else "b" * 40,
            }
        )
    )
    base, output = tmp_path / "base", tmp_path / "output"
    for folder in (base, output):
        folder.mkdir()
        merged = folder == output
        weight = torch.tensor(
            [1.0, 2.0] if not merged or failure == "unchanged-target" else [1.5, 2.5], dtype=torch.bfloat16
        )
        if merged and failure == "wrong-weights":
            weight = torch.ones(3, dtype=torch.bfloat16)
        if merged and failure == "nonfinite-target":
            weight[0] = float("nan")
        sinks = torch.tensor([0.25], dtype=torch.bfloat16)
        if merged and failure in {"changed-sinks", "nonfinite-sinks"}:
            sinks[0] = float("inf") if failure == "nonfinite-sinks" else -100
        weights = {"model.layers.0.self_attn.q_proj.weight": weight, "model.layers.0.self_attn.sinks": sinks}
        save_file(weights, str(folder / "model.safetensors"))
        index = {key: "model.safetensors" for key in weights}
        if merged and failure == "wrong-index":
            index[next(iter(index))] = "missing.safetensors"
        if not (merged and failure == "missing-index"):
            (folder / "model.safetensors.index.json").write_text(json.dumps({"weight_map": index}))
        if merged and failure in {"extra-shard", "empty-shard"}:
            save_file(
                {"extra": torch.ones(1)} if failure == "extra-shard" else {}, str(folder / "model-extra.safetensors")
            )
    args = modal_merge.parse_args(
        ["--ref", "work", "--adapter-repo", "owner/adapter", "--hf-repo", "owner/merged", "--max-usd", "2"]
    )
    monkeypatch.setattr(modal_merge, "remote_setup", lambda: "import os, sys\nfrom pathlib import Path\n")
    command = modal_merge.build_remote_command(args, str(output))
    api = Mock()

    def info(repo, **kwargs):
        if failure == "hub-error":
            sys.stderr.write("Hub test-secret modal-secret whitecircle-secret\n")
            raise RuntimeError("Hub failure test-secret modal-secret whitecircle-secret")
        private = not (failure == "public-output" and repo == "owner/merged")
        private = private and not (failure == "public-adapter" and repo == "owner/adapter")
        return SimpleNamespace(private=private, sha="b" * 40)

    api.repo_info.side_effect = info
    api.upload_folder.return_value = SimpleNamespace(oid="c" * 40)
    if failure == "upload-error":
        api.upload_folder.side_effect = RuntimeError("Upload failure test-secret modal-secret whitecircle-secret")
    monkeypatch.setattr("huggingface_hub.HfApi", Mock(return_value=api))
    monkeypatch.setattr(
        "huggingface_hub.snapshot_download", lambda repo, **kwargs: str(adapter if repo == "owner/adapter" else base)
    )
    monkeypatch.setitem(
        sys.modules,
        "transformers",
        SimpleNamespace(
            AutoConfig=SimpleNamespace(
                from_pretrained=lambda *a, **kw: SimpleNamespace(model_type="gpt_oss", vocab_size=3)
            ),
            AutoTokenizer=SimpleNamespace(from_pretrained=lambda *a, **kw: [1, 2]),
        ),
    )
    monkeypatch.setenv("HF_TOKEN", "test-secret")
    monkeypatch.setenv("MODAL_TOKEN_SECRET", "modal-secret")
    monkeypatch.setenv("WHITECIRCLE_API_KEY", "whitecircle-secret")
    monkeypatch.setattr("shutil.disk_usage", lambda path: SimpleNamespace(free=200 * 1024**3))
    merge = Mock(return_value=SimpleNamespace(stdout="token=test-secret\n", stderr="", returncode=0))
    monkeypatch.setattr("subprocess.run", merge)
    stdout, stderr = io.StringIO(), io.StringIO()
    with redirect_stdout(stdout), redirect_stderr(stderr), pytest.raises(SystemExit) as result:
        exec(command, {})
    assert result.value.code == (1 if failure else 0)
    for secret in ("test-secret", "modal-secret", "whitecircle-secret"):
        assert secret not in stdout.getvalue() + stderr.getvalue()
    if failure:
        if failure != "upload-error":
            api.upload_folder.assert_not_called()
        assert "HALO_MERGE_RESULT=" not in stdout.getvalue()
        expected = {
            "public-output": "destination must be PRIVATE",
            "public-adapter": "Adapter repository must be PRIVATE",
            "wrong-base": "Adapter must name",
            "wrong-weights": "keys, shapes or stored dtypes",
            "reset-sinks": "requires recorded live frozen sinks",
            "missing-revision": "immutable training base revision",
            "revision-conflict": "disagree on the training base revision",
            "neutralized-provenance": "requires recorded live frozen sinks",
            "missing-policy": "requires recorded live frozen sinks",
            "missing-index": "missing model.safetensors.index.json",
            "wrong-index": "index does not match",
            "extra-shard": "index does not match",
            "empty-shard": "index does not match",
            "changed-sinks": "bit-exact, live base tensors",
            "nonfinite-sinks": "Non-finite sink or LoRA target",
            "nonfinite-target": "Non-finite sink or LoRA target",
            "unchanged-target": "LoRA target did not change",
            "hub-error": "Hub failure [REDACTED]",
            "upload-error": "Upload failure [REDACTED]",
        }
        assert expected[failure] in stderr.getvalue()
    else:
        api.upload_folder.assert_called_once()
        result = json.loads((output / "merge_validation.json").read_text())
        assert result["weight_elements"] == 3
        assert result["tensor_count"] == 2
        assert "--streaming" in merge.call_args.args[0]
        assert merge.call_args.args[0][-1] == "b" * 40
        assert any(call.kwargs.get("revision") == "b" * 40 for call in api.repo_info.call_args_list)
        assert "adapter_config.json" in api.upload_folder.call_args.kwargs["delete_patterns"]


def test_launch_passes_named_secret_and_reuses_sft_cleanup(monkeypatch, tmp_path):
    monkeypatch.setattr(modal_merge, "new_run", lambda *args: (tmp_path, {}))
    monkeypatch.setattr(modal_merge, "load_ref", lambda ref: ("a" * 40, b"archive"))
    monkeypatch.setattr(modal_merge, "read_ref_file", lambda ref, path: 'parser.add_argument("--streaming")')
    secret = Mock()
    monkeypatch.setattr(modal_merge.modal.Secret, "from_name", Mock(return_value=secret))
    monkeypatch.setattr(modal_merge.modal.Image, "from_registry", Mock())
    monkeypatch.setattr(modal_merge.modal.Volume, "from_name", Mock())

    def run(image, volume, command, args, run_dir, record, secrets, *, modal_secrets, stage):
        assert stage == "merge"
        assert modal_secrets == [secret]
        assert secrets == {}
        assert args.gpu is None
        record["status"] = "completed"
        (run_dir / "trainer.txt").write_text('HALO_MERGE_RESULT={"revision":"validated-revision"}\n')

    monkeypatch.setattr(modal_merge.modal_sft, "run_sandbox", run)
    record = modal_merge.main(BASE_ARGS + ["--run-dir", str(tmp_path)])
    assert record["status"] == "completed"
    assert record["revision"] == "validated-revision"
