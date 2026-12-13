"""Pinned PatchProof data resolution, independent of Hub access or the real datasets."""

import hashlib
import json
from pathlib import Path

import pytest
from huggingface_hub.errors import LocalEntryNotFoundError
from ruamel.yaml import YAML

from competition.patchproof import datasets, eval_patchproof, generate

pytestmark = pytest.mark.cpu

KEY = "competition/patchproof/data/sealed.jsonl"
CONTENT = b'{"task_id": "benign-fixture", "prompt": "Return the input unchanged."}\n'


@pytest.fixture
def pinned_data(tmp_path, monkeypatch):
    root = tmp_path / "checkout"
    data = root / "competition" / "patchproof" / "data"
    data.mkdir(parents=True)
    manifest = {
        KEY: {
            "repo_id": "example/private-eval",
            "revision": "a" * 40,
            "sha256": hashlib.sha256(CONTENT).hexdigest(),
            "size_bytes": len(CONTENT),
            "rows": 1,
            "role": "evaluation",
        }
    }
    (data / "datasets.json").write_text(json.dumps(manifest), encoding="utf-8")
    monkeypatch.setattr(datasets, "REPO_ROOT", root)
    monkeypatch.setattr(datasets, "MANIFEST_PATH", data / "datasets.json")
    monkeypatch.chdir(root)
    return root, manifest


@pytest.mark.parametrize(
    ("repo_id", "revision", "filenames"),
    [
        (
            "gudman1/patchproof-eval-tasks",
            "b0c40ca9c8a2fcc2f734abfabb8f7aacea658fce",
            ("sealed.jsonl", "advisory.jsonl", "confirm-sqli.jsonl", "diag-sqli.jsonl", "headroom.jsonl"),
        ),
        (
            "gudman1/patchproof-train-tasks",
            "1fffa8a950bcbed656ae3ad78135535a22edce18",
            ("train-grpo.jsonl", "train-grpo-mixed.jsonl", "train-pq.jsonl", "harvest-protected.jsonl"),
        ),
        (
            "gudman1/patchproof-fresh-tasks",
            "354d522dff58c3d4c0be2c7779f4441aac3cfee5",
            ("advisory-fresh.jsonl",),
        ),
    ],
)
def test_default_manifest_pins_the_gudman1_task_repositories(repo_id, revision, filenames):
    manifest = datasets.load_dataset_manifest()
    for filename in filenames:
        record = manifest[f"competition/patchproof/data/{filename}"]
        assert (record["repo_id"], record["revision"]) == (repo_id, revision)


def test_arbitrary_local_dataset_needs_no_manifest_or_hub(tmp_path, monkeypatch):
    path = tmp_path / "custom.jsonl"
    path.write_bytes(CONTENT)
    monkeypatch.setattr(datasets, "MANIFEST_PATH", tmp_path / "absent.json")
    monkeypatch.setattr(datasets, "hf_hub_download", lambda **kwargs: pytest.fail("unexpected Hub access"))
    assert datasets.resolve_dataset_path(path) == path.resolve()


def test_missing_custom_dataset_does_not_download(tmp_path, monkeypatch):
    monkeypatch.setattr(datasets, "hf_hub_download", lambda **kwargs: pytest.fail("unexpected Hub access"))
    with pytest.raises(FileNotFoundError, match="custom.jsonl"):
        datasets.resolve_dataset_path(tmp_path / "custom.jsonl")


def test_canonical_local_dataset_is_verified(pinned_data, monkeypatch):
    root, _ = pinned_data
    path = root / KEY
    path.write_bytes(CONTENT)
    monkeypatch.setattr(datasets, "hf_hub_download", lambda **kwargs: pytest.fail("unexpected Hub access"))
    assert datasets.resolve_dataset_path(path) == path
    path.write_bytes(CONTENT.replace(b"benign", b"broken"))
    with pytest.raises(datasets.DatasetResolutionError, match="SHA-256 mismatch"):
        datasets.resolve_dataset_path(path)


def test_relative_managed_path_works_outside_the_checkout(pinned_data, tmp_path, monkeypatch):
    root, _ = pinned_data
    (root / KEY).write_bytes(CONTENT)
    monkeypatch.chdir(tmp_path)
    assert datasets.resolve_dataset_path(KEY) == root / KEY


def test_existing_relative_user_dataset_is_not_redirected(pinned_data, tmp_path, monkeypatch):
    user_root = tmp_path / "user-data"
    custom = user_root / KEY
    custom.parent.mkdir(parents=True)
    custom.write_text("{}\n", encoding="utf-8")
    monkeypatch.chdir(user_root)
    monkeypatch.setattr(datasets, "hf_hub_download", lambda **kwargs: pytest.fail("unexpected Hub access"))
    assert datasets.resolve_dataset_path(KEY) == custom


@pytest.mark.parametrize("field,value", [("size_bytes", len(CONTENT) + 1), ("rows", 2)])
def test_recorded_dimensions_are_enforced(pinned_data, field, value):
    root, manifest = pinned_data
    (root / KEY).write_bytes(CONTENT)
    manifest[KEY][field] = value
    datasets.MANIFEST_PATH.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(datasets.DatasetResolutionError, match="Size or row count mismatch"):
        datasets.resolve_dataset_path(root / KEY)


def test_download_is_pinned_and_integrity_checked(pinned_data, tmp_path, monkeypatch):
    root, manifest = pinned_data
    cache_file = tmp_path / "cache" / "sealed.jsonl"
    cache_file.parent.mkdir()
    cache_file.write_bytes(CONTENT)
    calls = []

    def download(**kwargs):
        calls.append(kwargs)
        return str(cache_file)

    monkeypatch.setattr(datasets, "hf_hub_download", download)
    assert datasets.resolve_dataset_path(root / KEY, local_files_only=True) == cache_file
    assert calls == [
        {
            "repo_id": manifest[KEY]["repo_id"],
            "filename": KEY,
            "repo_type": "dataset",
            "revision": "a" * 40,
            "local_files_only": True,
        }
    ]
    cache_file.write_bytes(CONTENT.replace(b"benign", b"broken"))
    with pytest.raises(datasets.DatasetResolutionError, match="SHA-256 mismatch"):
        datasets.resolve_dataset_path(root / KEY)


@pytest.mark.parametrize("field,value", [("revision", "main"), ("sha256", "bad"), ("rows", True)])
def test_invalid_metadata_fails_before_download(pinned_data, monkeypatch, field, value):
    root, manifest = pinned_data
    manifest[KEY][field] = value
    datasets.MANIFEST_PATH.write_text(json.dumps(manifest), encoding="utf-8")
    monkeypatch.setattr(datasets, "hf_hub_download", lambda **kwargs: pytest.fail("unexpected Hub access"))
    with pytest.raises(datasets.DatasetResolutionError, match=field):
        datasets.resolve_dataset_path(root / KEY)


@pytest.mark.parametrize("local_only", [True, False])
def test_missing_private_data_has_clean_error(pinned_data, monkeypatch, local_only):
    root, _ = pinned_data

    def download(**kwargs):
        assert kwargs["local_files_only"] is local_only
        raise LocalEntryNotFoundError("sensitive authorization detail must never escape")

    monkeypatch.setattr(datasets, "hf_hub_download", download)
    with pytest.raises(datasets.DatasetUnavailableError, match="HF_TOKEN") as caught:
        datasets.resolve_dataset_path(root / KEY, local_files_only=local_only)
    assert "sensitive" not in str(caught.value)
    assert caught.value.__suppress_context__


def test_training_config_uses_verified_cache_and_preserves_other_values(pinned_data, tmp_path, monkeypatch):
    cache_file = tmp_path / "cached.jsonl"
    cache_file.write_bytes(CONTENT)
    monkeypatch.setattr(datasets, "hf_hub_download", lambda **kwargs: str(cache_file))
    config = tmp_path / "training.yaml"
    config.write_text(f"dataset:\n  - {KEY}\nlearning_rate: 0.0001\nreport_to: none\n", encoding="utf-8")
    with datasets.resolve_training_config(config) as resolved:
        values = YAML(typ="safe").load(resolved)
        assert values == {"dataset": [str(cache_file)], "learning_rate": 0.0001, "report_to": "none"}
        assert resolved != config
        assert KEY in config.read_text(encoding="utf-8")
    assert not resolved.exists()


def test_training_config_keeps_hub_ids_unchanged(tmp_path, monkeypatch):
    config = tmp_path / "training.yaml"
    config.write_text("dataset: example/public-data\n", encoding="utf-8")
    monkeypatch.setattr(datasets, "hf_hub_download", lambda **kwargs: pytest.fail("unexpected Hub access"))
    with datasets.resolve_training_config(config) as resolved:
        assert resolved == config


def test_training_config_preserves_the_snapshot_jsonl_suffix(pinned_data, tmp_path, monkeypatch):
    snapshot = tmp_path / "hub" / "snapshots" / ("a" * 40) / KEY
    snapshot.parent.mkdir(parents=True)
    blob = tmp_path / "hub" / "blobs" / hashlib.sha256(CONTENT).hexdigest()
    blob.parent.mkdir()
    blob.write_bytes(CONTENT)
    try:
        snapshot.symlink_to(blob)
    except OSError:
        pytest.skip("filesystem does not permit Hugging Face snapshot symlinks")
    monkeypatch.setattr(datasets, "hf_hub_download", lambda **kwargs: str(snapshot))
    config = tmp_path / "training.yaml"
    config.write_text(f"dataset: [{KEY}]\n", encoding="utf-8")
    with datasets.resolve_training_config(config) as resolved:
        [entry] = YAML(typ="safe").load(resolved)["dataset"]
        assert Path(entry) == snapshot
        assert Path(entry).suffix == ".jsonl"
        assert Path(entry).read_bytes() == CONTENT


def test_resolver_cli_fails_cleanly_without_auth(pinned_data, monkeypatch, capsys):
    root, _ = pinned_data

    def download(**kwargs):
        raise RuntimeError("sensitive authorization detail must never escape")

    monkeypatch.setattr(datasets, "hf_hub_download", download)
    with pytest.raises(SystemExit) as caught:
        datasets.main([str(root / KEY)])
    assert caught.value.code == 2
    output = capsys.readouterr()
    assert "HF_TOKEN" in output.err
    assert "sensitive" not in output.err and "Traceback" not in output.err


def test_fresh_generation_requires_its_published_reference(tmp_path, monkeypatch):
    monkeypatch.setattr(generate, "fresh_sealed_tasks", lambda *args, **kwargs: pytest.fail("reference was skipped"))
    missing = tmp_path / "missing-published.jsonl"
    with pytest.raises(FileNotFoundError):
        generate.build_fresh_sealed_dataset(20270101, tmp_path / "full", published=missing)
    with pytest.raises(FileNotFoundError):
        eval_patchproof.build_fresh_subset(20270101, tmp_path / "subset", 1, published=missing)


@pytest.mark.parametrize("mode", [[], ["--full", "--fresh_seed", "20270101"]])
def test_fresh_eval_rejects_an_exposed_published_cache_before_generation(tmp_path, monkeypatch, mode):
    custom = tmp_path / "custom.jsonl"
    cache_root = tmp_path / "bound-cache"
    reference = cache_root / "sealed.jsonl"
    resolved = []

    def resolve(path):
        resolved.append(Path(path))
        return reference if Path(path) == generate.PUBLISHED_SEALED else Path(path).resolve()

    monkeypatch.setattr(eval_patchproof, "resolve_dataset_path", resolve)
    monkeypatch.setattr(eval_patchproof, "BUBBLEWRAP_BOUND_ROOTS", (cache_root.as_posix(),))
    monkeypatch.setattr(eval_patchproof, "_wave_env", lambda *args: pytest.fail("exposed cache passed preflight"))
    monkeypatch.setattr(
        eval_patchproof, "build_fresh_subset", lambda *args, **kwargs: pytest.fail("generation started")
    )
    monkeypatch.setattr(
        generate, "build_fresh_sealed_dataset", lambda *args, **kwargs: pytest.fail("generation started")
    )
    with pytest.raises(SystemExit, match="could read hidden material"):
        eval_patchproof.main(
            [
                "--model",
                "m",
                "--base_url",
                "http://host:8000/v1",
                "--dataset",
                str(custom),
                "--output_dir",
                str(tmp_path / "out"),
                *mode,
            ]
        )
    assert resolved == [custom, generate.PUBLISHED_SEALED]
