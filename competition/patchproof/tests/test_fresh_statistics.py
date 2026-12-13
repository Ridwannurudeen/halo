"""The predeclared four-draw analysis retains every planned attempt."""

import hashlib
import json

import pytest

from competition.patchproof import fresh_statistics as statistics

pytestmark = pytest.mark.cpu

CONTRACT_SHA256 = "a" * 64


def _write_jsonl(path, records):
    path.write_text("".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")


def _fixture(root, base, sft, classes=None):
    tasks = [
        {"task_id": f"task-{index:03}", "metric": "exploitfix", "vulnerability_class": category}
        for index, category in enumerate(classes or ["class-a"] * len(base))
    ]
    task_file = root / "tasks.jsonl"
    _write_jsonl(task_file, tasks)
    digest = hashlib.sha256(task_file.read_bytes()).hexdigest()
    runs = {"base": [], "sft": []}
    for role, scores, model in (("base", base, statistics.BASE_MODEL), ("sft", sft, statistics.SFT_MODEL)):
        for draw, seed in enumerate(statistics.MASTER_SEEDS):
            run = root / f"{role}-{seed}"
            run.mkdir()
            summary = {
                "seed": seed,
                "seed_namespace": model,
                "seed_stream": "patchproof-task-model-v1",
                "model": model,
                "adapter": None,
                "env_type": "patchproof",
                "num_examples": len(tasks),
                "num_samples": 1,
                "subset_per_family": None,
                "fresh_seed": None,
                "max_turns": 20,
                "contract_sha256": CONTRACT_SHA256,
                "task_file_sha256": digest,
                "tokenizer_source": "cache",
                "judged_subset": {"status": "complete"},
            }
            (run / f"summary-seed{seed}.json").write_text(json.dumps(summary), encoding="utf-8")
            _write_jsonl(
                run / "trajectories.jsonl",
                [
                    {"type": "meta", "seed": seed},
                    *[
                        {
                            "type": "episode",
                            "id": task["task_id"],
                            "sample_index": 0,
                            "group": "exploitfix",
                            "generation_error": None,
                            "truncated": False,
                            "info": {"metric": "exploitfix", "exploitfix": scores[index][draw]},
                            "stats": {},
                        }
                        for index, task in enumerate(tasks)
                    ],
                ],
            )
            runs[role].append(run)
    return task_file, runs


def _analyze(fixture):
    task_file, runs = fixture
    return statistics.analyze_runs(task_file, runs["base"], runs["sft"], CONTRACT_SHA256)


def _change_episode(run, change, task=0):
    path = run / "trajectories.jsonl"
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    change(records[task + 1])
    _write_jsonl(path, records)


def _change_summary(run, **changes):
    path = next(run.glob("summary-seed*.json"))
    summary = json.loads(path.read_text(encoding="utf-8"))
    summary.update(changes)
    path.write_text(json.dumps(summary), encoding="utf-8")


def _recovery(episode, original_source, outputs, outcomes, final_score=1):
    model = statistics.SFT_MODEL
    task_id = episode["id"]
    payload = json.dumps([11, model, task_id, 0, 0], ensure_ascii=True, separators=(",", ":"))
    request_seed = int.from_bytes(hashlib.sha256(payload.encode("ascii")).digest()[:4], "big") >> 1
    original = {
        "id": task_id,
        "sample_index": 0,
        "failure_origin": "infrastructure",
        "generation_error": None if original_source is not None else "APIConnectionError",
        "error": None if original_source is not None else {"type": "APIConnectionError"},
        "truncated": False,
        "stats": {},
        "info": {
            "grader_fault": 1,
            "graded_patch_source": original_source,
            "grader_infrastructure_faults": ["worker startup failed"],
        }
        if original_source is not None
        else {},
    }
    fault_class = "host" if original_source is not None else "api"
    saved = original_source
    retries = []
    for index, (source, outcome) in enumerate(zip(outputs, outcomes, strict=True), 1):
        retries.append(
            {
                "schema": "patchproof-infrastructure-retry-v2",
                "attempt_id": json.dumps([11, model, task_id, 0], ensure_ascii=True, separators=(",", ":")),
                "model": model,
                "task_id": task_id,
                "sample_index": 0,
                "master_seed": 11,
                "request_seed": request_seed,
                "retry": index,
                "fault_class": fault_class,
                "reuse": "saved_output" if saved is not None else "same_seed",
                "input_output_sha256": hashlib.sha256(saved.encode("utf-8")).hexdigest()
                if saved is not None
                else None,
                "output_sha256": hashlib.sha256(source.encode("utf-8")).hexdigest() if source is not None else None,
                "outcome": outcome,
                "final_score": final_score if outcome == "resolved" else None,
            }
        )
        saved = source
        fault_class = "host" if source is not None else "api"
    episode.update(
        failure_origin="infrastructure",
        initial_failure_origin="infrastructure",
        initial_failure_kind=retries[0]["fault_class"],
        final_failure_origin=None,
        original_graded_patch_source=original_source,
        infrastructure_original=original,
        infrastructure_retries=retries,
    )
    episode["info"]["exploitfix"] = final_score
    if saved is not None:
        episode["info"]["graded_patch_source"] = saved


@pytest.mark.parametrize("original_source", [None, "def fixed():\n    return True\n"])
def test_v2_resolved_receipt_counts_final_grade_and_preserves_census(tmp_path, original_source):
    fixture = _fixture(tmp_path, [[0, 0, 0, 0]], [[1, 1, 1, 1]])
    source = "def fixed():\n    return True\n"
    _change_episode(
        fixture[1]["sft"][0],
        lambda episode: _recovery(episode, original_source, [source], ["resolved"], final_score=0),
    )
    report = _analyze(fixture)
    assert report["status"] == "COMPLETE"
    assert len(report["attempts"]) == 8
    assert report["models"]["sft"]["successes"] == 3
    assert report["models"]["sft"]["planned_attempts"] == 4
    assert report["models"]["sft"]["infrastructure_retries"] == 1


@pytest.mark.parametrize("first_output", [None, "def fixed():\n    return True\n"])
def test_v2_regeneration_then_second_retry_tracks_the_saved_output(tmp_path, first_output):
    fixture = _fixture(tmp_path, [[0, 0, 0, 0]], [[1, 1, 1, 1]])
    source = "def fixed():\n    return True\n"
    _change_episode(
        fixture[1]["sft"][0],
        lambda episode: _recovery(episode, None, [first_output, source], ["infrastructure", "resolved"]),
    )
    report = _analyze(fixture)
    assert report["status"] == "COMPLETE"
    assert len(report["attempts"]) == 8
    assert report["models"]["sft"]["infrastructure_retries"] == 2
    assert report["models"]["sft"]["successes"] == 4


@pytest.mark.parametrize(
    "field,value",
    [
        ("schema", "patchproof-infrastructure-retry-v1"),
        ("attempt_id", '[22,"wrong-model","task-000",0]'),
        ("model", statistics.BASE_MODEL),
        ("task_id", "task-999"),
        ("sample_index", 1),
        ("master_seed", 22),
        ("request_seed", 11),
        ("retry", 2),
        ("fault_class", "candidate"),
        ("input_output_sha256", "b" * 64),
        ("output_sha256", "b" * 64),
        ("final_score", 0),
    ],
)
def test_v2_retry_receipt_binding_is_verified(tmp_path, field, value):
    fixture = _fixture(tmp_path, [[0, 0, 0, 0]], [[1, 1, 1, 1]])
    source = "def fixed():\n    return True\n"

    def wrong_receipt(episode):
        _recovery(episode, source, [source], ["resolved"])
        episode["infrastructure_retries"][0][field] = value

    _change_episode(fixture[1]["sft"][0], wrong_receipt)
    with pytest.raises(ValueError):
        _analyze(fixture)


@pytest.mark.parametrize("field", ["schema", "attempt_id", "request_seed", "input_output_sha256", "final_score"])
def test_v2_retry_receipt_requires_complete_evidence(tmp_path, field):
    fixture = _fixture(tmp_path, [[0, 0, 0, 0]], [[1, 1, 1, 1]])
    source = "def fixed():\n    return True\n"

    def missing_evidence(episode):
        _recovery(episode, source, [source], ["resolved"])
        episode["infrastructure_retries"][0].pop(field)

    _change_episode(fixture[1]["sft"][0], missing_evidence)
    with pytest.raises(ValueError):
        _analyze(fixture)


@pytest.mark.parametrize("proof", [None, [], ["grade time budget exhausted"], "worker startup failed"])
def test_host_grader_retry_requires_positive_infrastructure_cause(tmp_path, proof):
    fixture = _fixture(tmp_path, [[0, 0, 0, 0]], [[1, 1, 1, 1]])
    source = "def fixed():\n    return True\n"

    def unproven_host_fault(episode):
        _recovery(episode, source, [source], ["resolved"])
        episode["infrastructure_original"]["info"]["grader_infrastructure_faults"] = proof

    _change_episode(fixture[1]["sft"][0], unproven_host_fault)
    with pytest.raises(ValueError, match="positive.*host|host.*positive"):
        _analyze(fixture)


def test_host_retry_without_grader_umbrella_still_requires_positive_cause(tmp_path):
    fixture = _fixture(tmp_path, [[0, 0, 0, 0]], [[1, 1, 1, 1]])
    source = "def fixed():\n    return True\n"

    def unproven_host_fault(episode):
        _recovery(episode, source, [source], ["resolved"])
        info = episode["infrastructure_original"]["info"]
        info.pop("grader_fault")
        info.pop("grader_infrastructure_faults")

    _change_episode(fixture[1]["sft"][0], unproven_host_fault)
    with pytest.raises(ValueError, match="positive.*host|host.*positive"):
        _analyze(fixture)


@pytest.mark.parametrize("number", [23, 24, 28])
@pytest.mark.parametrize("grader_fault", [True, False])
def test_typed_host_errno_proves_a_host_grader_retry(tmp_path, number, grader_fault):
    fixture = _fixture(tmp_path, [[0, 0, 0, 0]], [[1, 1, 1, 1]])
    source = "def fixed():\n    return True\n"

    def typed_host_fault(episode):
        _recovery(episode, source, [source], ["resolved"])
        info = episode["infrastructure_original"]["info"]
        info.pop("grader_infrastructure_faults")
        info["host_infrastructure_errno"] = number
        if not grader_fault:
            info.pop("grader_fault")

    _change_episode(fixture[1]["sft"][0], typed_host_fault)
    report = _analyze(fixture)
    assert report["status"] == "COMPLETE"
    assert report["models"]["sft"]["successes"] == 4


@pytest.mark.parametrize(
    "change",
    [
        lambda original: original.update(failure_origin="model"),
        lambda original: original.update(failure_origin="candidate"),
        lambda original: original["info"].update(candidate_timeout=1),
        lambda original: original["info"].update(policy_oversize=1),
        lambda original: original["info"].update(sandbox_fault="agent"),
        lambda original: original["info"].update(context_overflow=True),
        lambda original: original["info"].update(output_budget_exhausted=True),
        lambda original: original["stats"].update(deadline_cut=True),
        lambda original: original.update(refusal=True),
        lambda original: original.update(format_error=True),
    ],
)
def test_v2_retries_cannot_rescue_an_original_model_or_candidate_zero(tmp_path, change):
    fixture = _fixture(tmp_path, [[0, 0, 0, 0]], [[1, 1, 1, 1]])
    source = "def fixed():\n    return True\n"

    def rescued_zero(episode):
        _recovery(episode, None, [source], ["resolved"])
        change(episode["infrastructure_original"])
        episode["infrastructure_original"]["info"]["grader_fault"] = 1

    _change_episode(fixture[1]["sft"][0], rescued_zero)
    with pytest.raises(ValueError, match="model|candidate"):
        _analyze(fixture)


def test_unrecovered_turn_cannot_be_erased_by_an_infrastructure_retry(tmp_path):
    fixture = _fixture(tmp_path, [[0, 0, 0, 0]], [[1, 1, 1, 1]])
    source = "def fixed():\n    return True\n"

    def rescued_cutoff(episode):
        _recovery(episode, source, [source], ["resolved"])
        original = episode["infrastructure_original"]
        original["truncated"] = True
        original["info"].update(unrecovered_turn=True, length_cutoff=True, length_cutoff_turns=3)

    _change_episode(fixture[1]["sft"][0], rescued_cutoff)
    with pytest.raises(ValueError, match="model|candidate"):
        _analyze(fixture)


@pytest.mark.parametrize("origin", [None, "model"])
def test_unrecovered_turn_remains_a_terminal_zero_with_a_grader_fault(tmp_path, origin):
    fixture = _fixture(tmp_path, [[0, 0, 0, 0]], [[1, 1, 1, 1]])

    def exhausted_cutoff(episode):
        episode.update(failure_origin=origin, truncated=True)
        episode["info"].update(unrecovered_turn=True, length_cutoff=True, length_cutoff_turns=3, grader_fault=1)

    _change_episode(fixture[1]["sft"][0], exhausted_cutoff)
    report = _analyze(fixture)
    assert report["status"] == "COMPLETE"
    assert report["models"]["sft"]["successes"] == 3
    assert report["models"]["sft"]["model_failures"] == 1
    assert report["models"]["sft"]["infrastructure_retries"] == 0


def test_unrecovered_turn_cannot_use_a_resolved_pass_receipt(tmp_path):
    fixture = _fixture(tmp_path, [[0, 0, 0, 0]], [[1, 1, 1, 1]])
    source = "def fixed():\n    return True\n"

    def exhausted_regeneration(episode):
        _recovery(episode, None, [source], ["resolved"])
        episode["info"].update(unrecovered_turn=True)

    _change_episode(fixture[1]["sft"][0], exhausted_regeneration)
    with pytest.raises(ValueError, match="final_score"):
        _analyze(fixture)


def test_v2_no_regeneration_is_allowed_after_a_saved_output_appears(tmp_path):
    fixture = _fixture(tmp_path, [[0, 0, 0, 0]], [[1, 1, 1, 1]])
    source = "def fixed():\n    return True\n"

    def regenerated_saved_output(episode):
        _recovery(episode, None, [source, source], ["infrastructure", "resolved"])
        episode["infrastructure_retries"][1].update(reuse="same_seed", input_output_sha256=None)

    _change_episode(fixture[1]["sft"][0], regenerated_saved_output)
    with pytest.raises(ValueError, match="saved output"):
        _analyze(fixture)


def test_v2_infrastructure_truncation_with_a_saved_output_uses_the_final_grade(tmp_path):
    fixture = _fixture(tmp_path, [[0, 0, 0, 0]], [[1, 1, 1, 1]])
    source = "def fixed():\n    return True\n"

    def recovered_infrastructure_truncation(episode):
        _recovery(episode, source, [source], ["resolved"])
        episode["infrastructure_original"]["truncated"] = True

    _change_episode(fixture[1]["sft"][0], recovered_infrastructure_truncation)
    report = _analyze(fixture)
    assert report["status"] == "COMPLETE"
    assert report["models"]["sft"]["successes"] == 4


@pytest.mark.parametrize("origin", ["model", "candidate"])
def test_v2_regeneration_resolved_by_terminal_failure_counts_one_zero(tmp_path, origin):
    fixture = _fixture(tmp_path, [[0, 0, 0, 0]], [[1, 1, 1, 1]])

    def terminal_regeneration(episode):
        _recovery(episode, None, [None], ["resolved"], final_score=0)
        episode["final_failure_origin"] = origin
        episode["info"]["exploitfix"] = 1

    _change_episode(fixture[1]["sft"][0], terminal_regeneration)
    report = _analyze(fixture)
    assert report["status"] == "COMPLETE"
    assert report["models"]["sft"]["successes"] == 3
    assert report["models"]["sft"][f"{origin}_failures"] == 1
    assert report["models"]["sft"]["infrastructure_faults"] == 1
    assert report["models"]["sft"]["infrastructure_retries"] == 1


@pytest.mark.parametrize(
    "change",
    [
        lambda original: original.update(sample_index=False),
        lambda original: original.update(info=[]),
        lambda original: original.update(stats=[]),
        lambda original: original.update(truncated="false"),
        lambda original: original.pop("generation_error"),
        lambda original: original.pop("truncated"),
    ],
)
def test_v2_original_evidence_must_preserve_its_types_and_failure_fields(tmp_path, change):
    fixture = _fixture(tmp_path, [[0, 0, 0, 0]], [[1, 1, 1, 1]])
    source = "def fixed():\n    return True\n"

    def malformed_original(episode):
        _recovery(episode, None, [source], ["resolved"])
        change(episode["infrastructure_original"])

    _change_episode(fixture[1]["sft"][0], malformed_original)
    with pytest.raises(ValueError, match="original"):
        _analyze(fixture)


def test_v2_unresolved_after_two_retries_keeps_cli_incomplete(tmp_path):
    fixture = _fixture(tmp_path, [[0, 0, 0, 0]], [[1, 1, 1, 1]])
    _change_episode(
        fixture[1]["sft"][0],
        lambda episode: _recovery(episode, None, [None, None], ["infrastructure", "infrastructure"]),
    )
    task_file, runs = fixture
    output = tmp_path / "incomplete.json"
    assert (
        statistics.main(
            [
                "--task_file",
                str(task_file),
                "--base_runs",
                *map(str, runs["base"]),
                "--sft_runs",
                *map(str, runs["sft"]),
                "--contract_sha256",
                CONTRACT_SHA256,
                "--output",
                str(output),
            ]
        )
        == 2
    )
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["status"] == "INCOMPLETE"
    assert "unresolved after two retries" in report["incomplete_reasons"][0]
    assert len(report["attempts"]) == 8
    assert report["models"]["sft"]["planned_attempts"] == 4
    assert report["models"]["sft"]["unresolved_attempts"] == 1
    assert report["models"]["sft"]["rate"] is None
    assert report["primary"]["p_value"] is None


def _journal_recovery(run, original_source, outputs, outcomes, finished, remove_episode=True):
    path = run / "trajectories.jsonl"
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    episode = records[1]
    _recovery(episode, original_source, outputs, outcomes)
    binding = {
        key: episode["infrastructure_retries"][0][key]
        for key in ("schema", "attempt_id", "model", "task_id", "sample_index", "master_seed", "request_seed")
    }
    original = {
        **binding,
        "event": "original",
        **{
            key: episode[key]
            for key in (
                "failure_origin",
                "initial_failure_origin",
                "initial_failure_kind",
                "original_graded_patch_source",
                "infrastructure_original",
            )
        },
    }
    events = []
    for receipt in episode["infrastructure_retries"]:
        events.append(
            {
                **receipt,
                "event": "started",
                "output_sha256": receipt["input_output_sha256"],
                "outcome": None,
                "final_score": None,
            }
        )
        if receipt["retry"] <= finished:
            events.append({**receipt, "event": "finished"})
    wave = run / "waves" / "wave-00"
    wave.mkdir(parents=True)
    _write_jsonl(wave / "infrastructure-originals.jsonl", [original])
    _write_jsonl(wave / "infrastructure-retries.jsonl", events)
    _write_jsonl(path, [records[0]] if remove_episode else records)
    return wave, original, events


@pytest.mark.parametrize("finished", [0, 1, 2])
def test_journaled_recovery_without_final_episode_retains_unresolved_attempt(tmp_path, finished):
    fixture = _fixture(tmp_path, [[0, 0, 0, 0]], [[1, 1, 1, 1]])
    source = "def fixed():\n    return True\n"
    outputs = [None] if finished == 0 else [source, source]
    outcomes = ["infrastructure"] if finished == 0 else ["infrastructure", "resolved"]
    _journal_recovery(fixture[1]["sft"][0], None, outputs, outcomes, finished)
    report = _analyze(fixture)
    assert report["status"] == "INCOMPLETE"
    assert len(report["attempts"]) == 8
    assert report["models"]["sft"]["unresolved_attempts"] == 1
    assert report["models"]["sft"]["infrastructure_retries"] == len(outputs)
    assert report["primary"]["p_value"] is None
    assert "interrupted" in report["incomplete_reasons"][0]
    retained = next(attempt for attempt in report["attempts"] if attempt["role"] == "sft" and attempt["seed"] == 11)
    assert len(retained["infrastructure_pending_retries"]) == len(outputs) - finished


def test_completed_episode_and_recovery_journals_must_agree(tmp_path):
    fixture = _fixture(tmp_path, [[0, 0, 0, 0]], [[1, 1, 1, 1]])
    source = "def fixed():\n    return True\n"
    wave, _, events = _journal_recovery(fixture[1]["sft"][0], source, [source], ["resolved"], 1, remove_episode=False)
    assert _analyze(fixture)["status"] == "COMPLETE"
    events[-1]["final_score"] = 0
    _write_jsonl(wave / "infrastructure-retries.jsonl", events)
    with pytest.raises(ValueError, match="journal"):
        _analyze(fixture)


def test_final_unresolved_episode_with_pending_regrade_is_incomplete(tmp_path):
    fixture = _fixture(tmp_path, [[0, 0, 0, 0]], [[1, 1, 1, 1]])
    source = "def fixed():\n    return True\n"
    _journal_recovery(fixture[1]["sft"][0], source, [source], ["infrastructure"], 0, remove_episode=False)

    def pending_regrade(episode):
        episode.update(
            infrastructure_retries=[],
            infrastructure_unresolved=True,
            infrastructure_recovery_blocked="time budget",
        )
        episode["info"]["grader_fault"] = 1

    _change_episode(fixture[1]["sft"][0], pending_regrade)
    report = _analyze(fixture)
    assert report["status"] == "INCOMPLETE"
    assert len(report["attempts"]) == 8
    assert report["models"]["sft"]["infrastructure_retries"] == 1
    assert report["models"]["sft"]["unresolved_attempts"] == 1
    assert report["primary"]["p_value"] is None


@pytest.mark.parametrize(
    "field,value",
    [("attempt_id", "wrong-attempt"), ("master_seed", 22), ("model", statistics.BASE_MODEL), ("task_id", "task-999")],
)
def test_interrupted_original_journal_cannot_supply_another_attempt(tmp_path, field, value):
    fixture = _fixture(tmp_path, [[0, 0, 0, 0]], [[1, 1, 1, 1]])
    wave, original, _ = _journal_recovery(fixture[1]["sft"][0], None, [None], ["infrastructure"], 0)
    original[field] = value
    _write_jsonl(wave / "infrastructure-originals.jsonl", [original])
    with pytest.raises(ValueError, match="binding|Unexpected task"):
        _analyze(fixture)


@pytest.mark.parametrize(
    "change",
    [
        lambda events: events.append(events[0]),
        lambda events: events[0].update(retry=3),
        lambda events: events[0].update(request_seed=11),
        lambda events: events[0].update(input_output_sha256="b" * 64),
        lambda events: events[0].update(output_sha256="b" * 64),
        lambda events: events[0].update(outcome="resolved", final_score=1),
    ],
)
def test_interrupted_retry_journal_requires_a_valid_started_receipt(tmp_path, change):
    fixture = _fixture(tmp_path, [[0, 0, 0, 0]], [[1, 1, 1, 1]])
    wave, _, events = _journal_recovery(fixture[1]["sft"][0], None, [None], ["infrastructure"], 0)
    change(events)
    _write_jsonl(wave / "infrastructure-retries.jsonl", events)
    with pytest.raises(ValueError, match="journal|binding|consecutive"):
        _analyze(fixture)


@pytest.mark.parametrize("missing", ["summary", "trajectories", "journal_tail"])
def test_cli_interrupted_collection_without_required_files_is_incomplete(tmp_path, missing):
    fixture = _fixture(tmp_path, [[0, 0, 0, 0]], [[1, 1, 1, 1]])
    run = fixture[1]["sft"][0]
    wave, _, _ = _journal_recovery(run, None, [None], ["infrastructure"], 0)
    if missing == "journal_tail":
        with (wave / "infrastructure-retries.jsonl").open("a", encoding="utf-8") as handle:
            handle.write('{"event":"started"')
    else:
        path = next(run.glob("summary-seed*.json")) if missing == "summary" else run / "trajectories.jsonl"
        path.unlink()
    task_file, runs = fixture
    output = tmp_path / "interrupted.json"
    assert (
        statistics.main(
            [
                "--task_file",
                str(task_file),
                "--base_runs",
                *map(str, runs["base"]),
                "--sft_runs",
                *map(str, runs["sft"]),
                "--contract_sha256",
                CONTRACT_SHA256,
                "--output",
                str(output),
            ]
        )
        == 2
    )
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["status"] == "INCOMPLETE"
    assert report["census_verified"] is False
    assert ("final record" if missing == "journal_tail" else "missing") in report["incomplete_reasons"][0]
    assert "primary" not in report
    assert "models" not in report


@pytest.mark.parametrize("status", ["partial", "incomplete", "empty", "degraded"])
def test_cli_partial_collection_with_an_ordinary_missing_task_is_incomplete(tmp_path, status):
    fixture = _fixture(tmp_path, [[0, 0, 0, 0], [0, 0, 0, 0]], [[1, 1, 1, 1], [1, 1, 1, 1]])
    run = fixture[1]["sft"][0]
    path = run / "trajectories.jsonl"
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    _write_jsonl(path, records[:-1])
    _change_summary(run, judged_subset={"status": status})
    task_file, runs = fixture
    output = tmp_path / "partial.json"
    argv = [
        "--task_file",
        str(task_file),
        "--base_runs",
        *map(str, runs["base"]),
        "--sft_runs",
        *map(str, runs["sft"]),
        "--contract_sha256",
        CONTRACT_SHA256,
        "--output",
        str(output),
    ]
    assert statistics.main(argv) == 2
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["status"] == "INCOMPLETE"
    assert report["census_verified"] is False
    assert "Missing attempt" in report["incomplete_reasons"][0]
    assert "primary" not in report
    assert "models" not in report


@pytest.mark.parametrize("invalid", ["duplicate", "binding"])
def test_partial_collection_still_refuses_duplicate_or_mismatched_tasks(tmp_path, invalid):
    fixture = _fixture(tmp_path, [[0, 0, 0, 0], [0, 0, 0, 0]], [[1, 1, 1, 1], [1, 1, 1, 1]])
    run = fixture[1]["sft"][0]
    _change_summary(run, judged_subset={"status": "partial"})
    path = run / "trajectories.jsonl"
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    records.pop()
    if invalid == "duplicate":
        records.append(records[-1])
    else:
        records[-1]["id"] = "wrong-task"
    _write_jsonl(path, records)
    with pytest.raises(ValueError, match="Duplicate attempt|Unexpected task"):
        _analyze(fixture)


@pytest.mark.parametrize("source", ['{"bad": }\n', '{"bad": }\n{"valid":true}\n', '{"bad": }'])
def test_complete_malformed_journal_records_are_refused(tmp_path, source):
    path = tmp_path / "journal.jsonl"
    path.write_text(source, encoding="utf-8")
    with pytest.raises(json.JSONDecodeError):
        statistics._read_jsonl(path, journal=True)


def test_unterminated_final_journal_string_is_incomplete(tmp_path):
    path = tmp_path / "journal.jsonl"
    path.write_text('{"payload":"unfinished}', encoding="utf-8")
    with pytest.raises(statistics.IncompleteEvaluation):
        statistics._read_jsonl(path, journal=True)


@pytest.mark.parametrize(
    "origin,change",
    [
        ("candidate", lambda episode: episode["info"].update(candidate_timeout=1)),
        ("candidate", lambda episode: episode["info"].update(policy_oversize=1)),
        ("model", lambda episode: episode["info"].update(refusal=True)),
        ("model", lambda episode: episode["info"].update(format_error=True)),
        ("model", lambda episode: episode["info"].update(request_timeout=True)),
        ("model", lambda episode: episode["stats"].update(deadline_cut=True)),
    ],
)
def test_explicit_terminal_failures_remain_zero_despite_a_stale_infrastructure_fault(tmp_path, origin, change):
    fixture = _fixture(tmp_path, [[0, 0, 0, 0]], [[1, 1, 1, 1]])

    def terminal_failure(episode):
        episode.update(failure_origin=origin)
        episode["info"]["grader_fault"] = 1
        change(episode)

    _change_episode(fixture[1]["sft"][0], terminal_failure)
    report = _analyze(fixture)
    assert report["status"] == "COMPLETE"
    assert report["models"]["sft"]["successes"] == 3
    assert report["models"]["sft"][f"{origin}_failures"] == 1
    assert report["models"]["sft"]["infrastructure_retries"] == 0


def test_four_draws_aggregate_tasks_before_sign_test_and_keep_rates(tmp_path):
    fixture = _fixture(
        tmp_path,
        [[0, 0, 0, 0], [1, 0, 0, 0], [1, 0, 0, 0]],
        [[1, 1, 1, 1], [0, 0, 0, 0], [0, 1, 0, 0]],
        ["class-a", "class-b", "class-b"],
    )
    report = _analyze(fixture)
    assert report["status"] == "COMPLETE"
    assert report["models"]["base"]["successes"] == 2
    assert report["models"]["base"]["planned_attempts"] == 12
    assert report["models"]["base"]["rate"] == 2 / 12
    assert report["models"]["sft"]["successes"] == 5
    assert report["models"]["sft"]["rate"] == 5 / 12
    assert report["primary"] == {
        "test": "exact_two_sided_sign",
        "alpha": 0.05,
        "wins": 1,
        "losses": 1,
        "ties": 1,
        "non_ties": 2,
        "p_value": 1.0,
    }
    assert [task["delta"] for task in report["per_task"]] == [1, -0.25, 0]
    assert report["delta"] == 0.25
    assert report["delta_ci"]["resamples"] == 10000
    assert report["delta_ci"]["seed"] == 0
    assert report["delta_ci"]["low"] == -0.25
    assert report["delta_ci"]["high"] == 1
    assert report["exploratory"]["label"] == "descriptive/exploratory"
    assert report["exploratory"]["by_class"]["class-a"]["delta"] == 1
    assert report["exploratory"]["by_class"]["class-b"]["delta"] == -0.125
    assert report["exploratory"]["class_macro_delta"] == 0.4375
    assert len(report["attempts"]) == 24


def test_75_tasks_report_successes_over_300(tmp_path):
    report = _analyze(_fixture(tmp_path, [[0, 0, 0, 0]] * 75, [[1, 1, 1, 1]] * 75))
    assert report["models"]["base"]["planned_attempts"] == 300
    assert report["models"]["sft"]["planned_attempts"] == 300
    assert report["models"]["sft"]["successes"] == 300
    assert report["primary"]["wins"] == 75
    assert report["primary"]["p_value"] == 2 / 2**75
    assert report["delta_ci"]["low"] == report["delta_ci"]["high"] == 1


@pytest.mark.parametrize("origin,kind", [("model", "generation"), ("candidate", "sandbox_crash")])
def test_attributed_failures_are_kept_as_zero_even_with_stale_pass(tmp_path, origin, kind):
    fixture = _fixture(tmp_path, [[1, 1, 1, 1]], [[1, 1, 1, 1]])
    _change_episode(
        fixture[1]["sft"][0],
        lambda episode: episode.update(generation_error="failure", failure_origin=origin, failure_kind=kind),
    )
    report = _analyze(fixture)
    assert report["status"] == "COMPLETE"
    assert report["models"]["sft"]["successes"] == 3
    assert report["models"]["sft"]["planned_attempts"] == 4
    assert report["models"]["sft"]["rate"] == 0.75
    assert report["models"]["sft"][f"{origin}_failures"] == 1
    assert report["primary"]["losses"] == 1
    assert report["delta"] == -0.25


@pytest.mark.parametrize(
    "change",
    [
        lambda episode: episode.update(truncated=True),
        lambda episode: episode["stats"].update(deadline_cut=True),
        lambda episode: episode.update(refusal=True),
        lambda episode: episode.update(format_error=True),
        lambda episode: episode.update(budget_exhausted=True),
        lambda episode: episode["info"].update(candidate_timeout=1),
        lambda episode: episode["info"].update(policy_oversize=1),
    ],
)
def test_model_budget_format_refusal_and_candidate_failures_override_pass(tmp_path, change):
    fixture = _fixture(tmp_path, [[0, 0, 0, 0]], [[1, 1, 1, 1]])
    _change_episode(fixture[1]["sft"][0], change)
    report = _analyze(fixture)
    assert report["status"] == "COMPLETE"
    assert report["models"]["sft"]["successes"] == 3
    assert len(report["attempts"]) == 8


def test_recovered_length_cap_does_not_zero_a_finished_grade(tmp_path):
    fixture = _fixture(tmp_path, [[0, 0, 0, 0]], [[1, 1, 1, 1]])
    _change_episode(fixture[1]["sft"][0], lambda episode: episode["stats"].update(length_capped=True))
    assert _analyze(fixture)["models"]["sft"]["successes"] == 4


@pytest.mark.parametrize(
    "change",
    [
        lambda episode: episode.update(generation_error="unknown cause"),
        lambda episode: episode["info"].update(grader_fault=1),
        lambda episode: episode["info"].update(sandbox_fault="unknown cause"),
        lambda episode: episode.pop("info"),
    ],
)
def test_infrastructure_and_unclassified_faults_make_confirmatory_result_incomplete(tmp_path, change):
    fixture = _fixture(tmp_path, [[0, 0, 0, 0]], [[1, 1, 1, 1]])
    _change_episode(fixture[1]["sft"][0], change)
    report = _analyze(fixture)
    assert report["status"] == "INCOMPLETE"
    assert report["incomplete_reasons"]
    assert len(report["attempts"]) == 8
    assert report["models"]["sft"]["unresolved_attempts"] == 1
    assert report["models"]["sft"]["observed_successes"] == 3
    assert report["models"]["sft"]["planned_attempts"] == 4
    assert report["models"]["sft"]["rate"] is None
    assert report["primary"]["p_value"] is None
    assert report["primary"]["wins"] is None
    assert report["delta"] is report["delta_ci"]["low"] is report["delta_ci"]["high"] is None


def test_logged_infrastructure_recovery_reuses_saved_output_without_dropping_attempt(tmp_path):
    fixture = _fixture(tmp_path, [[0, 0, 0, 0]], [[1, 1, 1, 1]])
    source = "def fixed():\n    return True\n"
    _change_episode(
        fixture[1]["sft"][0],
        lambda episode: _recovery(episode, source, [source, source], ["infrastructure", "resolved"]),
    )
    report = _analyze(fixture)
    assert report["status"] == "COMPLETE"
    assert report["models"]["sft"]["infrastructure_faults"] == 1
    assert report["models"]["sft"]["infrastructure_retries"] == 2
    assert report["models"]["sft"]["successes"] == 4
    assert len(report["attempts"]) == 8


def test_two_unresolved_retries_report_incomplete_and_preserve_counts(tmp_path):
    fixture = _fixture(tmp_path, [[0, 0, 0, 0]], [[1, 1, 1, 1]])
    _change_episode(
        fixture[1]["sft"][0],
        lambda episode: _recovery(episode, None, [None, None], ["infrastructure", "infrastructure"]),
    )
    report = _analyze(fixture)
    assert report["status"] == "INCOMPLETE"
    assert report["models"]["sft"]["infrastructure_retries"] == 2
    assert report["models"]["sft"]["unresolved_attempts"] == 1


def test_all_ties_have_p_one_and_deterministic_paired_task_percentile_interval(tmp_path):
    fixture = _fixture(tmp_path, [[1, 0, 1, 0], [0, 1, 0, 1]], [[0, 1, 0, 1], [1, 0, 1, 0]])
    first = _analyze(fixture)
    fixture[1]["base"].reverse()
    fixture[1]["sft"].reverse()
    second = _analyze(fixture)
    assert first == second
    assert first["primary"]["ties"] == 2
    assert first["primary"]["p_value"] == 1
    assert first["delta"] == first["delta_ci"]["low"] == first["delta_ci"]["high"] == 0


@pytest.mark.parametrize("wins,losses,expected", [(0, 0, 1), (6, 0, 0.03125), (0, 6, 0.03125), (5, 1, 0.21875)])
def test_exact_two_sided_sign_probability(wins, losses, expected):
    assert statistics.sign_test(wins, losses) == expected


@pytest.mark.parametrize(
    "mutation,match",
    [
        (lambda fixture: fixture[1]["base"].pop(), "four runs"),
        (lambda fixture: fixture[1]["base"].__setitem__(1, fixture[1]["base"][0]), "Duplicate run"),
        (lambda fixture: _change_summary(fixture[1]["sft"][0], seed=55), "seeds"),
        (lambda fixture: _change_summary(fixture[1]["sft"][0], max_turns=12), "max_turns"),
        (lambda fixture: _change_summary(fixture[1]["sft"][0], contract_sha256="b" * 64), "contract_sha256"),
        (lambda fixture: _change_summary(fixture[1]["sft"][0], task_file_sha256="b" * 64), "task_file_sha256"),
        (lambda fixture: _change_summary(fixture[1]["sft"][0], num_samples=4), "num_samples"),
        (lambda fixture: _change_summary(fixture[1]["sft"][0], seed_namespace="different-model"), "seed_namespace"),
        (lambda fixture: _change_summary(fixture[1]["sft"][0], model="different-model"), "model"),
        (lambda fixture: _change_summary(fixture[1]["sft"][0], tokenizer_source="uncapped"), "tokenizer_source"),
    ],
)
def test_missing_duplicate_and_mismatched_runs_are_refused(tmp_path, mutation, match):
    fixture = _fixture(tmp_path, [[0, 0, 0, 0]], [[1, 1, 1, 1]])
    mutation(fixture)
    with pytest.raises(ValueError, match=match):
        _analyze(fixture)


@pytest.mark.parametrize(
    "change,match",
    [
        (lambda records: records.pop(), "Missing attempt"),
        (lambda records: records.append(records[-1]), "Duplicate attempt"),
        (lambda records: records[-1].update(id="unexpected"), "Unexpected task"),
        (lambda records: records[-1].update(sample_index=1), "sample_index"),
        (lambda records: records[-1]["info"].update(exploitfix=0.5), "binary"),
    ],
)
def test_invalid_attempt_census_is_refused(tmp_path, change, match):
    fixture = _fixture(tmp_path, [[0, 0, 0, 0]], [[1, 1, 1, 1]])
    path = fixture[1]["sft"][0] / "trajectories.jsonl"
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    change(records)
    _write_jsonl(path, records)
    with pytest.raises(ValueError, match=match):
        _analyze(fixture)


def test_cli_writes_separate_report_and_signals_incomplete(tmp_path):
    fixture = _fixture(tmp_path, [[0, 0, 0, 0]], [[1, 1, 1, 1]])
    output = tmp_path / "analysis.json"
    task_file, runs = fixture
    argv = [
        "--task_file",
        str(task_file),
        "--base_runs",
        *map(str, runs["base"]),
        "--sft_runs",
        *map(str, runs["sft"]),
        "--contract_sha256",
        CONTRACT_SHA256,
        "--output",
        str(output),
    ]
    assert statistics.main(argv) == 0
    assert json.loads(output.read_text(encoding="utf-8"))["status"] == "COMPLETE"
    _change_episode(runs["sft"][0], lambda episode: episode.update(generation_error="unknown"))
    assert statistics.main(argv) == 2
    assert json.loads(output.read_text(encoding="utf-8"))["status"] == "INCOMPLETE"


def test_entire_role_with_consistent_wrong_model_is_refused(tmp_path):
    fixture = _fixture(tmp_path, [[0, 0, 0, 0]], [[1, 1, 1, 1]])
    for run in fixture[1]["sft"]:
        _change_summary(run, model="wrong-model")
    with pytest.raises(ValueError, match="model"):
        _analyze(fixture)


def test_missing_info_with_budget_flag_remains_unclassified(tmp_path):
    fixture = _fixture(tmp_path, [[0, 0, 0, 0]], [[1, 1, 1, 1]])

    def remove_grade(episode):
        episode.pop("info")
        episode["truncated"] = True

    _change_episode(fixture[1]["sft"][0], remove_grade)
    report = _analyze(fixture)
    assert report["status"] == "INCOMPLETE"
    assert report["models"]["sft"]["unclassified_faults"] == 1


def test_resolved_retry_log_cannot_override_a_current_infrastructure_fault(tmp_path):
    fixture = _fixture(tmp_path, [[0, 0, 0, 0]], [[1, 1, 1, 1]])

    def unresolved_grade(episode):
        _recovery(episode, None, ["def fixed():\n    return True\n"], ["resolved"])
        episode["info"]["grader_fault"] = 1

    _change_episode(fixture[1]["sft"][0], unresolved_grade)
    assert _analyze(fixture)["status"] == "INCOMPLETE"


@pytest.mark.parametrize(
    "retry_change",
    [
        {"reuse": "same_seed", "seed": 11},
        {"output_sha256": "b" * 64},
    ],
)
def test_retry_must_reuse_the_actual_original_saved_output(tmp_path, retry_change):
    fixture = _fixture(tmp_path, [[0, 0, 0, 0]], [[1, 1, 1, 1]])
    source = "def fixed():\n    return True\n"

    def mismatched_retry(episode):
        _recovery(episode, source, [source], ["resolved"])
        episode["infrastructure_retries"][0].update(retry_change)

    _change_episode(fixture[1]["sft"][0], mismatched_retry)
    with pytest.raises(ValueError, match="saved output"):
        _analyze(fixture)


def test_halo_agent_sandbox_fault_is_candidate_failure_zero(tmp_path):
    fixture = _fixture(tmp_path, [[0, 0, 0, 0]], [[1, 1, 1, 1]])
    _change_episode(fixture[1]["sft"][0], lambda episode: episode["info"].update(sandbox_fault="agent"))
    report = _analyze(fixture)
    assert report["status"] == "COMPLETE"
    assert report["models"]["sft"]["candidate_failures"] == 1
    assert report["models"]["sft"]["successes"] == 3


@pytest.mark.parametrize("info", [{"sandbox_fault": "infra"}, {"episode_invalid": True}])
def test_halo_infrastructure_and_invalid_grade_dominate_manual_model_attribution(tmp_path, info):
    fixture = _fixture(tmp_path, [[0, 0, 0, 0]], [[1, 1, 1, 1]])

    def invalid_grade(episode):
        episode["info"].update(info)
        episode["failure_origin"] = "model"

    _change_episode(fixture[1]["sft"][0], invalid_grade)
    report = _analyze(fixture)
    assert report["status"] == "INCOMPLETE"
    assert report["models"]["sft"]["infrastructure_faults"] == 1
    assert report["models"]["sft"]["model_failures"] == 0


def test_all_runs_must_use_declared_turn_budget(tmp_path):
    fixture = _fixture(tmp_path, [[0, 0, 0, 0]], [[1, 1, 1, 1]])
    for role_runs in fixture[1].values():
        for run in role_runs:
            _change_summary(run, max_turns=12)
    with pytest.raises(ValueError, match="max_turns"):
        _analyze(fixture)


@pytest.mark.parametrize("flag", ["context_overflow", "output_budget_exhausted"])
def test_halo_model_budget_flags_override_success(tmp_path, flag):
    fixture = _fixture(tmp_path, [[0, 0, 0, 0]], [[1, 1, 1, 1]])
    _change_episode(fixture[1]["sft"][0], lambda episode: episode["info"].update({flag: True}))
    report = _analyze(fixture)
    assert report["status"] == "COMPLETE"
    assert report["models"]["sft"]["successes"] == 3


def test_legacy_retry_logs_lacking_per_retry_output_evidence_are_refused(tmp_path):
    fixture = _fixture(tmp_path, [[0, 0, 0, 0]], [[1, 1, 1, 1]])
    retries = [
        {"retry": 1, "reuse": "same_seed", "seed": 11, "outcome": "infrastructure"},
        {"retry": 2, "reuse": "same_seed", "seed": 11, "outcome": "resolved"},
    ]

    def legacy_receipts(episode):
        _recovery(episode, None, [None, None], ["infrastructure", "resolved"])
        episode["infrastructure_retries"] = retries

    _change_episode(fixture[1]["sft"][0], legacy_receipts)
    with pytest.raises(ValueError, match="schema"):
        _analyze(fixture)
