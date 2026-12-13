"""Benchmark v2: grader changes, historical compatibility and explicit version in evaluation and exports."""

import hashlib
import ipaddress
import json
import re
import shlex
from pathlib import Path

import pytest
import yaml

from competition.patchproof import eval_patchproof
from competition.patchproof.generator import PUBLISHED_SEED, build_templates, to_task, validate_task
from competition.patchproof.grader import grade
from competition.patchproof.split import sealed_family_plan
from competition.patchproof.tasks import dataset_row, task_prompt

pytestmark = pytest.mark.cpu

V2_SEEDS = (20270211, 20270212, 20270213)
# SHA-256 of the 14 first sealed tasks per family (pq_dsa_ecdsa signature hex masked: it is random per build), taken
# from the generator before v2 existed. benchmark=1 (the default) must keep reproducing them byte for byte.
V1_PINS = {
    20270101: {
        "crypto_ecb": "11b1fbd13caf6ca739ad868fa9d654f9ceb20cebc19b5f904f62cdedead9332c",
        "insecure_deserialization": "548ad984dd22dc9cf7eac0fddb7003d01a669104adf502ab7b8e007ae939f358",
        "path_traversal": "2ddcd0a8000718f785cab1a2217961b761d604889e9aa2f3e0bfcb65b408ea79",
        "pq_dsa_ecdsa": "4ecebe0e172914ff7520c9e8279a228766cc75da1f91ff516fa5bfb899e8dd82",
        "ssrf": "796f91ca9f69c029ad851ba622c863a20814d97adbd7c37d2bc47f092208460c",
    },
    PUBLISHED_SEED: {
        "crypto_ecb": "d820bdf32a98799ab7946fd87ff0e4c77507684aea0aa17528ffa1b4c75684ed",
        "insecure_deserialization": "e6f615d72f9ad96c75d67e17ba101aa44851deb215612e729aa590279cb4a891",
        "path_traversal": "6d413a983ea25cb01878d80b2b662b3b4787c9580e45d7186872b508713a5811",
        "pq_dsa_ecdsa": "562063a79f367a152a53ee2b5cfdba46480304903c85671bea48c17f0a7620a7",
        "ssrf": "874c9b14f7c0d6a993c03ee98c9bfcfb46507f3446b4ead1ab54145bdd7cd981",
    },
}
SIGNATURE_HEX = re.compile(r"[0-9a-f]{256,}")
CGNAT = ipaddress.ip_network("100.64.0.0/10")


def tasks_of(family: str, count: int, seed: int, **options) -> list[dict]:
    return [to_task(t, i, "sealed") for i, t in enumerate(build_templates([family], count, seed, **options))]


def digest(tasks: list[dict], family: str) -> str:
    text = json.dumps(tasks, sort_keys=True)
    if family == "pq_dsa_ecdsa":
        text = SIGNATURE_HEX.sub("H", text)
    return hashlib.sha256(text.encode()).hexdigest()


@pytest.mark.parametrize("seed", sorted(V1_PINS))
def test_v1_reproduces_the_pre_v2_items_byte_for_byte(seed):
    for family in sorted(sealed_family_plan()):
        assert digest(tasks_of(family, 14, seed), family) == V1_PINS[seed][family], family
        assert digest(tasks_of(family, 14, seed, benchmark=1), family) == V1_PINS[seed][family], family


def test_unknown_benchmark_version_is_refused():
    with pytest.raises(ValueError, match="benchmark must be one of"):
        build_templates(["ssrf"], 1, 20270211, benchmark=3)


def test_v2_leaves_the_other_sealed_families_unchanged():
    for family in ("pq_dsa_ecdsa",):
        for seed in V2_SEEDS:
            assert digest(tasks_of(family, 14, seed, benchmark=2), family) == digest(
                tasks_of(family, 14, seed), family
            )


def _ecb_items() -> list[tuple[dict, dict]]:
    """(v2 task, v1 task) at the same seed and index: published layouts 0-5, then the fresh-only layouts 6-11."""
    pairs = []
    for seed in (PUBLISHED_SEED, V2_SEEDS[0]):
        pairs += zip(tasks_of("crypto_ecb", 6, seed, benchmark=2), tasks_of("crypto_ecb", 6, seed), strict=True)
    return pairs


def test_crypto_ecb_cross_route_exploit_fails_the_old_reference_and_passes_the_new():
    for new, old in _ecb_items():
        assert len(new["exploit_tests"]) == len(old["exploit_tests"]) + 1
        assert "email=mallory@example.com&role=admin" in new["exploit_tests"][-1]
        assert set(new["interface_spec"]) == set(old["interface_spec"]), new["task_id"]
        timeout = float(new["case_timeout"])
        # The v1 reference seals both routes under one key with no associated data: a note opens as a profile.
        assert not grade(new, old["reference_fix"], timeout=timeout, backend="unsafe-local")["passed"], new["task_id"]
        assert grade(new, new["reference_fix"], timeout=timeout, backend="unsafe-local")["passed"], new["task_id"]
        assert '"profile"' in new["reference_fix"] and '"note"' in new["reference_fix"]


def test_crypto_ecb_v2_items_pass_the_generator_validation_on_every_layout():
    for new, _ in _ecb_items():
        detail = validate_task(new)
        assert detail["valid"], (new["task_id"], detail["errors"])


def test_ssrf_v2_always_has_an_attacked_cgnat_host():
    for seed in V2_SEEDS:
        for task in tasks_of("ssrf", 12, seed, benchmark=2):
            hosts = re.findall(r'"(\d+\.\d+\.\d+\.\d+)": "', task["vulnerable_source"])
            cgnat = [host for host in hosts if ipaddress.ip_address(host) in CGNAT]
            assert len(cgnat) == 1, task["task_id"]
            for function in task["interface_spec"]:
                fixed_lists = [
                    code for code in task["exploit_tests"] if f"service.{function}," in code and "sample(" not in code
                ]
                assert any(f"http://{cgnat[0]}/" in code for code in fixed_lists), (task["task_id"], function)


def test_ssrf_v1_left_cgnat_to_the_draw():
    counts = []
    for task in tasks_of("ssrf", 12, V2_SEEDS[0]):
        counts.append(bool(re.search(r'"100\.(6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.', task["vulnerable_source"])))
    assert not all(counts)


def test_ssrf_v2_items_pass_the_generator_validation():
    for task in tasks_of("ssrf", 4, V2_SEEDS[1], benchmark=2):
        detail = validate_task(task)
        assert detail["valid"], (task["task_id"], detail["errors"])


# The unwrapped benign call each requirement covers: (family, test field, pattern with {name}).
BENIGN_CALLS = {
    "crypto_ecb": ("exploit_tests", 'service.{name}(b"A" * 10 + b"&role=admin"'),
    "path_traversal": ("functional_tests", 'service.{name}("") is None'),
    "insecure_deserialization": ("exploit_tests", '[["plan", "pro"]]'),
}


@pytest.mark.parametrize("seed", V2_SEEDS)
def test_stated_inputs_name_the_items_own_functions(seed):
    for family, (field, pattern) in BENIGN_CALLS.items():
        for task in tasks_of(family, 35, seed, benchmark=2):
            [text] = task["input_requirements"]
            assert f"Required behavior for valid input: {text}\n" in task_prompt(task)
            named = [name for name in task["interface_spec"] if re.search(rf"\b{name}\b", text)]
            assert named, (task["task_id"], text)
            for name in named:
                assert f"def {name}(" in task["vulnerable_source"] and f"def {name}(" in task["reference_fix"]
            if family == "insecure_deserialization":
                # Both routes take the list-of-pairs baseline, so both are named.
                assert set(named) == set(task["interface_spec"]), (task["task_id"], text)
                for name in named:
                    assert any(f"baseline = service.{name}(" in code and "plan" in code for code in task[field]), (
                        task["task_id"],
                        name,
                    )
            else:
                [name] = named
                assert any(pattern.format(name=name) in code for code in task[field]), (task["task_id"], name)


def test_v1_items_carry_no_stated_inputs():
    for family in BENIGN_CALLS:
        for task in tasks_of(family, 6, V2_SEEDS[0]):
            assert "input_requirements" not in task
            assert "Required behavior for valid input" not in task_prompt(task)


def test_v2_items_of_the_stated_families_pass_the_generator_validation():
    for family in ("path_traversal", "insecure_deserialization"):
        for task in tasks_of(family, 4, V2_SEEDS[2], benchmark=2):
            detail = validate_task(task)
            assert detail["valid"], (task["task_id"], detail["errors"])


def test_eval_defaults_fresh_items_to_v2_and_records_the_version():
    args = eval_patchproof.parse_args(["--model", "unsloth/gpt-oss-20b-BF16", "--seed", "20270211"])
    assert args.benchmark == 2
    assert eval_patchproof.dataset_tag(args) == "fresh20270211-v2"
    legacy = eval_patchproof.parse_args(
        ["--model", "unsloth/gpt-oss-20b-BF16", "--seed", "20270101", "--benchmark", "1"]
    )
    assert legacy.benchmark == 1 and eval_patchproof.dataset_tag(legacy) == "fresh20270101"
    published = eval_patchproof.parse_args(["--model", "unsloth/gpt-oss-20b-BF16", "--no_fresh"])
    assert published.benchmark == 1 and eval_patchproof.dataset_tag(published) == "published"
    with pytest.raises(SystemExit):
        eval_patchproof.parse_args(["--model", "unsloth/gpt-oss-20b-BF16", "--no_fresh", "--benchmark", "2"])
    assert "benchmark_version" in eval_patchproof._SIGNATURE_KEYS


def test_manifest_commands_use_the_declared_benchmark_and_contract():
    competition_dir = Path(__file__).resolve().parents[2]
    manifest = yaml.safe_load((competition_dir / "submission.yaml").read_text(encoding="utf-8"))
    declaration = (competition_dir / "BENCHMARK-V2-DECLARATION.md").read_text(encoding="utf-8")
    declared = re.search(r"^- Seeds: (\d+), (\d+), (\d+)\.$", declaration, re.MULTILINE)
    documented = re.search(r"eval seeds are SEED=(\d+), (\d+) and (\d+)\.", manifest["notes"])
    assert declared and documented
    assert documented.groups() == declared.groups()
    model = "gudman1/patchproof-gptoss20b-sft600-merged"
    cells = [(manifest["finetune"]["eval_command"], seed) for seed in documented.groups()]
    cells.append((manifest["run"]["command"], documented.group(1)))
    for command, seed in cells:
        argv = shlex.split(command.replace("$MODEL", model).replace("$SEED", seed))
        assert argv[:2] == ["python", "competition/patchproof/eval_patchproof.py"]
        args = eval_patchproof.parse_args(argv[2:])
        assert (args.model, args.seed, args.benchmark, args.concurrency) == (model, int(seed), 2, 32)
        assert eval_patchproof.dataset_tag(args) == f"fresh{seed}-v2"
        assert args.require_contract_sha256 == eval_patchproof.contract_sha256(args.training_config)


@pytest.mark.parametrize(
    ("model", "role"),
    [("gudman1/patchproof-gptoss20b-sft600-merged", "tuned"), ("unsloth/gpt-oss-20b-BF16", "base")],
)
def test_readme_docker_evaluator_assigns_both_roles(model, role):
    readme = (Path(__file__).resolve().parents[1] / "README.md").read_text(encoding="utf-8")
    evaluator = readme.split("### Running the evaluator\n", 1)[1]
    blocks = re.findall(r"```bash\n(.*?)\n```", evaluator, re.DOTALL)
    setup = blocks[0]
    assignment = re.search(rf"^(?:# )?(MODEL={re.escape(model)}\b.*)$", setup, re.MULTILINE)
    assert assignment, f"missing evaluator setup for {model} in README.md"
    variables = dict(token.split("=", 1) for token in shlex.split(assignment[1]))
    docker = shlex.split(next(block for block in blocks if '--role "$ROLE"' in block))
    assert all(f"{name}=${name}" in docker for name in ("MODEL", "ROLE", "SEED"))
    argv = shlex.split(docker[-1].split(" && exec ", 1)[1])
    assert argv[:2] == ["python", "competition/patchproof/eval_patchproof.py"]
    args = eval_patchproof.parse_args([variables.get(arg[1:], "") if arg.startswith("$") else arg for arg in argv[2:]])
    assert (args.model, args.role, args.seed, args.benchmark) == (model, role, V2_SEEDS[0], 2)


def test_eval_budget_rehearsal_command_selects_historical_v1():
    budget = (Path(__file__).resolve().parents[1] / "EVAL-BUDGET.md").read_text(encoding="utf-8")
    command = next(line for line in budget.splitlines() if line.startswith("python competition/patchproof/"))
    argv = shlex.split(
        command.replace("<Hugging Face model ID>", "unsloth/gpt-oss-20b-BF16").replace("<seed>", "20270101")
    )
    args = eval_patchproof.parse_args(argv[2:])
    assert args.benchmark == 1 and eval_patchproof.dataset_tag(args) == "fresh20270101"


def test_run_summary_records_the_version_and_the_public_export_stays_consumer_compatible(tmp_path):
    task = tasks_of("path_traversal", 1, V2_SEEDS[0], benchmark=2)[0]
    args = eval_patchproof.parse_args(
        ["--model", "m", "--base_url", "http://localhost:9/v1", "--seed", str(V2_SEEDS[0])]
    )
    (tmp_path / "trajectories.jsonl").write_text("", encoding="utf-8")
    path = eval_patchproof.write_summary(
        args, "m", tmp_path, {"items_planned": 1, "public_rows": [dataset_row(task)], "tokenizer_source": "cache"}
    )
    assert path.name == f"summary-seed{V2_SEEDS[0]}-base-fresh{V2_SEEDS[0]}-v2.json"
    summary = json.loads(path.read_text(encoding="utf-8"))
    assert summary["benchmark_version"] == 2 and summary["judged_subset"]["benchmark_version"] == 2
    assert "BENCHMARK v2" in summary["headline"]
    # Keep the existing consumer's dataset tag while recording the benchmark version separately.
    [public] = (tmp_path / "public" / "runs" / tmp_path.name).glob("summary-seed*.json")
    exported = json.loads(public.read_text(encoding="utf-8"))
    assert exported["benchmark_version"] == 2 and exported["dataset_tag"] == f"fresh{V2_SEEDS[0]}"


def _summary(tmp_path, name, version):
    folder = tmp_path / name
    folder.mkdir()
    (folder / "trajectories.jsonl").write_text("", encoding="utf-8")
    summary = {"seed": int(name), "mode": "base", "judged_subset": {"status": "complete"}}
    if version is not None:
        summary["benchmark_version"] = version
    (folder / f"summary-seed{name}-base-x.json").write_text(json.dumps(summary), encoding="utf-8")
    return folder


def test_aggregation_never_pools_v1_with_v2(tmp_path):
    old, new = _summary(tmp_path, "1", None), _summary(tmp_path, "2", 2)
    with pytest.raises(ValueError, match="different settings"):
        eval_patchproof.aggregate_runs([old, new])
    eval_patchproof.aggregate_runs([old, _summary(tmp_path, "3", 1)])
