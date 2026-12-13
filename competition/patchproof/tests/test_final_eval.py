"""Final evaluator contract: explicit roles, external outputs and failed generations."""

import json

import huggingface_hub
import pytest
from huggingface_hub import constants

from competition.patchproof import eval_patchproof as ev

pytestmark = pytest.mark.cpu


@pytest.mark.parametrize("role", ["base", "tuned"])
def test_explicit_role_overrides_adapter_inference(tmp_path, role):
    args = ev.parse_args(
        [
            "--model",
            "gudman1/patchproof-gptoss20b-sft600-merged",
            "--role",
            role,
            "--adapter",
            "org/adapter",
            "--full",
        ]
    )
    summary = json.loads(ev.write_summary(args, args.model, tmp_path).read_text())
    assert summary["role"] == role
    assert summary["mode"] == "adapter-adapter"


def test_merged_model_role_is_explicit_and_inference_stays_unchanged(tmp_path):
    model = "gudman1/patchproof-gptoss20b-sft600-merged"
    inferred = ev.parse_args(["--model", model, "--full"])
    assert ev.run_mode(inferred) == "base"
    tuned = ev.parse_args(["--model", model, "--role", "tuned", "--full"])
    assert ev.run_mode(tuned) == "base"
    assert ev.default_output_dir(inferred) != ev.default_output_dir(tuned)
    summary = json.loads(ev.write_summary(tuned, model, tmp_path).read_text())
    assert summary["role"] == "tuned"


def test_default_output_is_outside_checkout_even_when_tmpdir_is_inside(monkeypatch, tmp_path):
    monkeypatch.setattr(ev.tempfile, "gettempdir", lambda: str(ev._CHECKOUT / "tmp"))
    monkeypatch.chdir(ev._CHECKOUT)
    args = ev.parse_args(["--model", "m"])
    with pytest.raises(SystemExit, match="--output_dir"):
        ev.default_output_dir(args)


def test_explicit_role_keeps_distinct_adapter_outputs():
    flags = ["--model", "m", "--role", "tuned"]
    first = ev.default_output_dir(ev.parse_args([*flags, "--adapter", "org/adapter-a"]))
    second = ev.default_output_dir(ev.parse_args([*flags, "--adapter", "org/adapter-b"]))
    assert first != second


def test_default_output_rejects_temp_symlink_into_checkout(tmp_path, monkeypatch):
    (tmp_path / "patchproof-eval").symlink_to(ev._CHECKOUT, target_is_directory=True)
    monkeypatch.setattr(ev.tempfile, "gettempdir", lambda: str(tmp_path))
    with pytest.raises(SystemExit, match="--output_dir"):
        ev.default_output_dir(ev.parse_args(["--model", "m"]))


def test_tokenizer_unavailable_aborts_before_any_wave(tmp_path, monkeypatch, local_published_dataset):
    monkeypatch.setattr(huggingface_hub, "try_to_load_from_cache", lambda *a, **k: None)
    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", True)
    monkeypatch.setattr(ev, "build_fresh_subset", lambda *a, **k: pytest.fail("must fail before task generation"))
    monkeypatch.setattr(ev, "_run_wave", lambda *a, **k: pytest.fail("must not run a wave"))
    with pytest.raises(SystemExit, match="tokenizer.*refusing.*cap"):
        ev.main(
            [
                "--model",
                "m",
                "--base_url",
                "http://localhost:9/v1",
                "--sandbox_backend",
                "modal",
                "--dataset",
                str(local_published_dataset),
                "--output_dir",
                str(tmp_path / "out"),
            ]
        )
    assert not list(tmp_path.rglob("*uncapped*"))


def test_generation_errors_are_zeroes_with_separate_counts(tmp_path):
    records = [
        {"type": "episode", "id": "a", "group": "exploitfix", "info": {"exploitfix": 1}},
        {
            "type": "episode",
            "id": "b",
            "group": "exploitfix",
            "generation_error": "Timeout",
            "info": {"exploitfix": 1, "exploitfix_strict": 1},
        },
        {"type": "episode", "id": "c", "group": "pq", "info": {"pq_ready": 1}},
        {"type": "episode", "id": "d", "group": "pq", "generation_error": "Timeout", "info": {}},
    ]
    ev.write_rows(records, tmp_path / "trajectories.jsonl")
    metrics = ev.compute_metrics(tmp_path / "trajectories.jsonl")
    assert metrics["exploitfix_at_1"] == metrics["pq_ready_at_1"] == 0.5
    assert metrics["exploitfix_strict_at_1"] == metrics["pq_ready_strict_at_1"] == 0
    assert metrics["exploitfix_episodes"] == metrics["pq_episodes"] == 2
    args = ev.parse_args(["--model", "m", "--full", "--num_samples", "1"])
    summary = json.loads(ev.write_summary(args, "m", tmp_path, {"items_planned": 5}).read_text())
    assert summary["judged_subset"]["items_planned"] == 5
    assert summary["judged_subset"]["items_scored"] == 2
    assert summary["judged_subset"]["items_errored"] == 2
    assert (summary["episodes_planned"], summary["episodes_scored"], summary["episodes_errored"]) == (5, 2, 2)
    assert summary["generation_error_rate"] == 0.5
    assert summary["judged_subset"]["status"] == "degraded"
    assert "counted as failures" in summary["headline"]


def test_output_directory_is_printed_before_preflight_failure(tmp_path, monkeypatch, capsys, local_published_dataset):
    monkeypatch.setattr(ev, "_wave_env", lambda *a: (_ for _ in ()).throw(SystemExit("tokenizer unavailable")))
    with pytest.raises(SystemExit, match="tokenizer unavailable"):
        ev.main(
            [
                "--model",
                "m",
                "--base_url",
                "http://localhost:9/v1",
                "--sandbox_backend",
                "modal",
                "--dataset",
                str(local_published_dataset),
                "--output_dir",
                str(tmp_path / "out"),
            ]
        )
    assert str((tmp_path / "out").resolve()) in capsys.readouterr().out


@pytest.mark.parametrize("scored", [False, True])
def test_resummary_planned_count_includes_error_only_items_without_double_counting(tmp_path, scored):
    records = [
        {"type": "episode", "id": task_id, "group": "exploitfix", "generation_error": "Timeout"}
        for task_id in ("a", "b")
    ]
    if scored:
        records.append({"type": "episode", "id": "a", "group": "exploitfix", "info": {"exploitfix": 1}})
    ev.write_rows(records, tmp_path / "trajectories.jsonl")
    args = ev.parse_args(["--model", "m", "--full", "--num_samples", "2"])
    summary = json.loads(ev.write_summary(args, "m", tmp_path).read_text())
    assert summary["judged_subset"]["items_planned"] == 2
    assert summary["judged_subset"]["items_scored"] == int(scored)
    assert summary["judged_subset"]["items_errored"] == 2
    assert summary["episodes_planned"] == 4
    assert summary["episodes_scored"] == int(scored)
    assert summary["episodes_errored"] == 2
