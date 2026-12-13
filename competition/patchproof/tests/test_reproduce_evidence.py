import hashlib
import json
import os
import shutil
import subprocess
import sys

import pytest
import yaml

from competition.patchproof import benchmark_v2_analysis as analysis
from competition.patchproof import contamination_audit as audit
from competition.patchproof import eval_patchproof as ev
from competition.patchproof import reproduce_evidence as reproduce
from competition.patchproof.generator import build_templates, to_task
from competition.patchproof.tasks import dataset_row

pytestmark = pytest.mark.cpu


def test_public_receipts_recompute_all_declared_tests():
    output = reproduce.verify_results(reproduce.RECEIPTS)
    assert len(output) == 10
    assert "139/420 -> 168/420" in output[1]
    assert "p=0.0060160815152493306" in output[1]
    assert "p=0.000244140625" in output[2]
    assert "p=0.015432364507309008" in output[3]
    assert "skeleton p=0.0625" in output[7]
    assert output[9] == "ECB: +4 net passes, 6 merged passes on 1 skeleton"


@pytest.mark.parametrize(
    ("name", "keys", "replacement", "label"),
    [
        ("benchmark-v2-result.json", ("primary", "p_value"), 0.5, "primary"),
        ("benchmark-v2-result.json", ("primary", "metric"), "Other", "primary metric"),
        ("benchmark-v2-result.json", ("skeleton_clustered", "ssrf", "skeleton_sign_p"), 0.5, "ssrf skeleton p"),
        (
            "benchmark-v2-result.json",
            ("skeleton_clustered", "ssrf", "rows", 0, "skeleton"),
            None,
            "ssrf skeleton digest",
        ),
        ("benchmark-v2-result.json", ("per_seed", "20270211", "exploitfix", "wins"), 0, "20270211 exploitfix"),
        ("benchmark-v2-runs/seed20270211-base-c32.json", ("dataset_sha256",), "bad", "seed20270211-base"),
        ("benchmark-v2-runs/seed20270211-base-c32.json", ("tokenizer_source",), "uncapped", "seed20270211-base"),
        ("benchmark-v2-runs/seed20270211-base-c32.json", ("max_turns",), 1, "seed20270211-base"),
        ("benchmark-v2-runs/seed20270211-base-c32.json", ("exploitfix@1",), 0.0, "20270211 exploitfix summary"),
        (
            "benchmark-v2-runs/seed20270211-base-c32.json",
            ("by_metric", "exploitfix", "rate"),
            0.0,
            "20270211 exploitfix rate",
        ),
        (
            "benchmark-v2-runs/seed20270211-base-c32.json",
            ("by_metric", "exploitfix", "solved"),
            0,
            "20270211 exploitfix",
        ),
    ],
)
def test_verification_rejects_mismatched_receipts(tmp_path, name, keys, replacement, label):
    root = tmp_path / "receipts"
    root.mkdir()
    shutil.copyfile(reproduce.RECEIPTS / "benchmark-v2-result.json", root / "benchmark-v2-result.json")
    shutil.copytree(reproduce.RECEIPTS / "benchmark-v2-runs", root / "benchmark-v2-runs")
    path = root / name
    data = json.loads(path.read_text(encoding="utf-8"))
    row = data
    for key in keys[:-1]:
        row = row[key]
    row[keys[-1]] = replacement
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match=label):
        reproduce.verify_results(root)


def test_public_download_uses_pin_and_rejects_tampering(tmp_path, monkeypatch):
    target = tmp_path / "snapshot.jsonl"
    payload = b'{"ok": true}\n'
    target.write_bytes(payload)
    repo = "example/tasks"
    revision = "a" * 40
    digest = hashlib.sha256(payload).hexdigest()

    def download(actual_repo, name, *, repo_type, revision, token):
        assert (actual_repo, name, repo_type, revision, token) == (repo, target.name, "dataset", "a" * 40, False)
        return str(target)

    monkeypatch.setattr(reproduce, "hf_hub_download", download)
    assert reproduce.download_checked(repo, target.name, revision, digest, size=len(payload), rows=1) == target
    with pytest.raises(ValueError, match="row count"):
        reproduce.download_checked(repo, target.name, revision, digest, rows=2)
    target.write_bytes(payload + b"\n")
    with pytest.raises(ValueError, match="SHA-256"):
        reproduce.download_checked(repo, target.name, revision, digest)


def test_refuses_changed_manifest_before_selecting_public_files(tmp_path, monkeypatch):
    changed = tmp_path / "datasets.json"
    changed.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(reproduce, "MANIFEST_PATH", changed)
    with pytest.raises(ValueError, match="checkout dataset manifest"):
        reproduce.verify_datasets()


def test_refuses_changed_contract_in_checkout(tmp_path, monkeypatch):
    changed = tmp_path / "contract.yaml"
    changed.write_text("max_turns: 1", encoding="utf-8")
    monkeypatch.setattr(reproduce, "EVAL_CONTRACT", changed)
    with pytest.raises(ValueError, match="checkout evaluation contract"):
        reproduce.verify_results(reproduce.RECEIPTS)


def test_training_checks_distinguish_original_and_public_control(tmp_path, monkeypatch):
    sft = b'{"example": true}\n'
    original = b'{"messages": [{"role": "user", "content": "first"}]}\n'
    control = b'{"messages":[{"content":"second","role":"user"}]}\n'
    monkeypatch.setitem(reproduce.SFT_HASHES, "sft.jsonl", hashlib.sha256(sft).hexdigest())
    monkeypatch.setattr(reproduce, "ORIGINAL_REPLAY_SHA256", hashlib.sha256(original).hexdigest())
    monkeypatch.setattr(reproduce, "CONTROL_REPLAY_SHA256", hashlib.sha256(control).hexdigest())
    (tmp_path / "train_v2.jsonl").write_bytes(sft)
    replay = tmp_path / "replay_v2.jsonl"
    replay.write_bytes(original)
    reproduce.verify_training_inputs(tmp_path, "original")
    with pytest.raises(ValueError, match="control replay"):
        reproduce.verify_training_inputs(tmp_path, "control")
    replay.write_bytes(b'{"messages": [{"role": "user", "content": "second"}]}\r\n')
    reproduce.verify_training_inputs(tmp_path, "control")
    with pytest.raises(ValueError, match="original replay"):
        reproduce.verify_training_inputs(tmp_path, "original")


def judge_cell(root, arm, seed, deadline_cut=False):
    task = to_task(build_templates(["path_traversal"], 1, seed)[0], 0, "sealed")
    record = {
        "type": "episode",
        "id": task["task_id"],
        "sample_index": 0,
        "group": "exploitfix",
        "info": {
            "metric": "exploitfix",
            "exploitfix": int(arm == "merged"),
            "exploitfix_strict": int(arm == "merged"),
            "patch_submitted": True,
            "completed": True,
            "context": {"task": task},
        },
        "messages": [],
        "stats": {"deadline_cut": deadline_cut},
    }
    folder = root / f"{arm}-{seed}"
    folder.mkdir()
    (folder / "trajectories.jsonl").write_text(json.dumps(record) + "\n", encoding="utf-8")
    model, role = reproduce.ARMS[arm]
    flags = ["--model", model, "--role", role, "--seed", str(seed), "--benchmark", "2", "--subset_per_family", "1"]
    ev.write_summary(
        ev.parse_args(flags),
        model,
        folder,
        {"items_planned": 1, "public_rows": [dataset_row(task)], "tokenizer_source": "cache"},
    )
    return folder


@pytest.fixture
def one_item_cells(tmp_path, monkeypatch):
    """Six one-item cells; the declared digests and counts are swapped for the fixture's own."""
    cells = [judge_cell(tmp_path, arm, seed) for seed in reproduce.SEEDS for arm in reproduce.ARMS]
    digests = {}
    for folder in cells:
        summary = json.loads(next(folder.glob("summary-seed*.json")).read_text(encoding="utf-8"))
        digests[summary["seed"]] = summary["dataset_sha256"]
    monkeypatch.setattr(analysis, "DATASET_SHA256", digests)
    monkeypatch.setattr(reproduce, "JUDGED_ITEMS", 1)
    monkeypatch.setattr(reproduce, "POOLED_ITEMS", {"exploitfix": 3, "pq": 0})
    return cells


def test_cell_check_rejects_a_complete_but_deadline_cut_cell(tmp_path, one_item_cells):
    assert reproduce.check_cells(one_item_cells)[1] == []
    (tmp_path / "cut").mkdir()
    cut = judge_cell(tmp_path / "cut", "merged", reproduce.SEEDS[0], deadline_cut=True)
    summary = json.loads(next(cut.glob("summary-seed*.json")).read_text(encoding="utf-8"))
    assert summary["judged_subset"]["status"] == "complete"
    problems = reproduce.check_cells([cut])[1]
    assert problems == [f"{cut}: deadline_cut_rate is 1.0, expected 0"]


def test_cell_check_rejects_public_summaries_and_undeclared_or_repeated_cells(one_item_cells):
    public = one_item_cells[0] / "public" / "runs" / one_item_cells[0].name
    problems = reproduce.check_cells([public, one_item_cells[0], one_item_cells[0]])[1]
    assert any("deadline_cut_rate is None" in problem for problem in problems)
    assert problems[-1].endswith(f"second base run for seed {reproduce.SEEDS[0]}")
    reproduce.main(["--check", *map(str, one_item_cells)])


def test_aggregate_pools_only_six_valid_cells(tmp_path, one_item_cells):
    with pytest.raises(ValueError, match="missing merged seed 20270213"):
        reproduce.aggregate_cells(one_item_cells[:-1], tmp_path / "short")
    assert not (tmp_path / "short").exists()
    output = reproduce.aggregate_cells(one_item_cells, tmp_path / "bundle")
    assert output[0] == "ExploitFix@1: 0/3 -> 3/3, 3/0/0 wins/losses/ties, p=0.25"
    assert (tmp_path / "bundle" / "paired_comparison.json").is_file()
    reproduce.POOLED_ITEMS["exploitfix"] = 420
    with pytest.raises(ValueError, match="pooled ExploitFix@1"):
        reproduce.aggregate_cells(one_item_cells, tmp_path / "full")


def test_audit_distinguishes_source_ast_and_skeleton_matches():
    text = "def identity(a):\n    return a\n"
    reference = [{"vulnerable_source": text}]
    candidates = [
        {"vulnerable_source": text},
        {"vulnerable_source": text + "# ignored by the AST\n"},
        {"vulnerable_source": "def same_shape(b):\n    return b\n"},
        {"vulnerable_source": "answer = 42\n"},
    ]
    assert audit.source_overlaps(reference, candidates) == {
        "source SHA-256": 1,
        "normalized AST SHA-256": 2,
        "skeleton SHA-256": 3,
    }


def test_audit_checks_distinct_text_and_near_duplicate_matches():
    phrase = "the first example here has more than eight working words"
    assert audit.text_overlaps([phrase], [phrase, phrase.upper(), "unrelated text"]) == (1, 2, 1.0)


def test_audit_uses_only_task_records_with_teacher_turns():
    training = [{"task_id": "selected"}, {"task_id": "selected"}]
    catalog = [{"task_id": "unused"}, {"task_id": "selected"}]
    assert audit.select_train(training, catalog) == [catalog[1]]
    with pytest.raises(ValueError, match="SFT task coverage"):
        audit.select_train(training, catalog[:1])


@pytest.mark.skipif(sys.platform != "linux", reason="Linux Docker wrapper")
@pytest.mark.parametrize(("arm", "exit_code"), [("base", 0), ("merged", 7)])
def test_eval_wrapper_passes_declared_command_and_stops_its_server(tmp_path, arm, exit_code):
    root = reproduce.RECEIPTS.parents[2]
    script = root / "competition/patchproof/reproduce.sh"
    manifest = yaml.safe_load((root / "competition/submission.yaml").read_text(encoding="utf-8"))
    log = tmp_path / "docker.jsonl"
    for name, body in (
        (
            "docker",
            """import json, os, sys
args = sys.argv[1:]
with open(os.environ["DOCKER_CALLS"], "a") as log:
    log.write(json.dumps(args) + "\\n")
if "-i" in args:
    sys.stdin.read()
elif "-d" in args:
    print("owned-engine")
elif "--network" in args:
    sys.exit(int(os.environ["EVAL_EXIT"]))
""",
        ),
        ("curl", ""),
        ("mktemp", f"print({str(tmp_path)!r})\n"),
    ):
        fake = tmp_path / name
        fake.write_text(f"#!{sys.executable}\n{body}", encoding="utf-8")
        fake.chmod(0o755)
    model, _ = reproduce.ARMS[arm]
    seed = str(reproduce.SEEDS[0])
    completed = subprocess.run(
        ["sh", str(script), "eval"],
        cwd=tmp_path,
        env=dict(
            os.environ,
            PATH=f"{tmp_path}:{os.environ['PATH']}",
            DOCKER_CALLS=str(log),
            EVAL_EXIT=str(exit_code),
            PP_EVAL_HF_HOME=str(tmp_path / "hf"),
            MODEL=model,
            SEED=seed,
        ),
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert completed.returncode == exit_code, completed.stderr
    stage, serve, evaluate, cleanup = reproduce.release_rows(log)
    assert "HF_HUB_DISABLE_IMPLICIT_TOKEN=1" in stage
    assert serve[serve.index("serve") + 1] == model
    assert serve[serve.index("--revision") + 1] == serve[serve.index("--tokenizer-revision") + 1]
    assert serve[serve.index("-p") + 1] == "127.0.0.1:8000:8000"
    assert f"MODEL={model}" in evaluate and f"SEED={seed}" in evaluate
    assert "HF_HOME=/tmp/patchproof-hf" in evaluate and "HF_HUB_CACHE=/hf/hub" in evaluate
    assert f"{tmp_path / 'hf'}:/hf:ro" in evaluate
    assert f"exec {manifest['finetune']['eval_command']}\n" in evaluate[-1]
    assert cleanup == ["stop", "owned-engine"]
