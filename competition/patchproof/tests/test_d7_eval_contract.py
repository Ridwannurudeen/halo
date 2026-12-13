"""D7 item 3 (review finding C4): the frozen eval contract, its parity with the hero GRPO run, the score pinned to the
environment's grade, the contract opt-out, the model-family refusal, the tokenizer ladder and the aggregate signature.
"""

import dataclasses
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest
import yaml

from competition.patchproof import eval_patchproof as ev

pytestmark = pytest.mark.cpu

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
HERO = CONFIGS / "grpo-environmental-gptoss-20b-patchproof-lora-h200.yaml"
CHECKOUT = Path(__file__).resolve().parents[3]
ENDPOINT = ["--base_url", "http://h:1/v1"]

# The wrapper sets these itself in --env_kwargs; every other environment option of the contract is the hero run's.
_WRAPPER_ENV_KWARGS = {"sandbox_backend", "sandbox_options", "grader_backend", "grade_budget"}
# What the contract copies from the hero run verbatim: the model, the environment, the turn budget, the reward, and the
# rollout's sampling, stop token and reasoning/answer caps. The per-turn and per-episode output caps are not copied: the
# hero run trains under smaller ones for speed, and eval keeps the final-eval budget in the contract (see
# ``_EVAL_OWNED_CAPS`` and ``test_training_caps_never_shrink_the_eval_budget``).
_EVAL_OWNED_CAPS = ("rollout_max_tokens", "rollout_max_episode_tokens")
_PARITY_KEYS = (
    "model_name_or_path",
    "environment_type",
    "max_turns",
    "rewards",
    "max_retries",
    "rollout_temperature",
    "rollout_top_p",
    "rollout_stop_tokens",
    "rollout_max_answer_tokens",
    "rollout_reasoning_end_token",
)


def _yaml(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


# --- the contract and its parity with the hero GRPO run -------------------------------------------------------------


def test_the_frozen_contract_is_the_default_and_carries_the_hero_runs_limits():
    assert ev.EVAL_CONTRACT.parent == CONFIGS and ev.EVAL_CONTRACT.is_file()
    contract, hero = _yaml(ev.EVAL_CONTRACT), _yaml(HERO)
    for key in _PARITY_KEYS:
        assert contract[key] == hero[key], key
    assert (contract["max_turns"], contract["rollout_max_tokens"], contract["rollout_max_answer_tokens"]) == (
        20,
        12288,
        4096,
    )
    for key, value in contract["environment_kwargs"].items():
        assert key in _WRAPPER_ENV_KWARGS or hero["environment_kwargs"][key] == value, key
    assert contract["rewards"] == [{"source": "environment"}]
    # Nothing else rides along: only the request timeout differs from the hero run (training waits 1200 s).
    assert set(contract) == {*_PARITY_KEYS, *_EVAL_OWNED_CAPS, "environment_kwargs", "request_timeout"}
    assert contract["request_timeout"] == 600 == ev.REQUEST_TIMEOUT_S


def test_training_caps_never_shrink_the_eval_budget():
    """The hero run caps a turn at 12288 tokens and an episode at 40960 to train faster. Eval forwards the contract, not
    the hero yaml, so the final eval keeps its 12288 and 128000: the contract's caps must stay the larger ones."""
    contract, hero = _yaml(ev.EVAL_CONTRACT), _yaml(HERO)
    assert (hero["rollout_max_tokens"], hero["rollout_max_episode_tokens"]) == (12288, 40960)
    assert (contract["rollout_max_tokens"], contract["rollout_max_episode_tokens"]) == (12288, 128000)
    for key in _EVAL_OWNED_CAPS:
        assert contract[key] >= hero[key], key


def test_the_loaded_contract_equals_the_hero_runs_on_every_limit_eval_uses():
    """Read as Halo reads both yamls, so a limit the hero run gains (a new environment option, a new rollout key) fails
    here until the contract carries it. What may differ: the backends and grade budget the wrapper sets, the request
    timeout, the per-turn and per-episode output caps (eval-owned), and two settings eval never uses (``episode_timeout`` is enforced by training only, and
    ``capture_routed_experts`` is forced off by ``TrainingContract.rollout_config``)."""
    from halo.entrypoints.eval_contract import TrainingContract

    contract, hero = TrainingContract.load(str(ev.EVAL_CONTRACT)), TrainingContract.load(str(HERO))
    hero_env = {key: value for key, value in hero.env_config.to_env_config().items() if key not in _WRAPPER_ENV_KWARGS}
    assert {
        key: value for key, value in contract.env_config.to_env_config().items() if key not in _WRAPPER_ENV_KWARGS
    } == hero_env

    def rollout(loaded) -> dict:
        config = loaded.async_config.get_rollout_config(
            stop_token_ids=None, reasoning_end_token_id=None, in_process_group=False
        )
        dropped = ("request_timeout", "episode_timeout", "capture_routed_experts", "max_tokens", "max_episode_tokens")
        return {key: value for key, value in dataclasses.asdict(config).items() if key not in dropped}

    assert rollout(contract) == rollout(hero)


def test_the_contract_loads_the_way_halos_eval_reads_it():
    from halo.entrypoints.eval_contract import TrainingContract

    contract = TrainingContract.load(str(ev.EVAL_CONTRACT))
    env = contract.env_config.to_env_config()
    assert env["max_turns"] == 20 and env["reward_terms"] == [{"source": "environment"}]
    assert contract.async_config.request_timeout == ev.REQUEST_TIMEOUT_S
    assert contract.model_config.model_name_or_path == "unsloth/gpt-oss-20b-BF16"


def test_the_contract_is_forwarded_and_none_runs_without_one(tmp_path):
    default = ev.parse_args(["--model", "m", *ENDPOINT])
    cmd = ev.build_eval_command(default, "d.jsonl", "http://h:1/v1", "m", "bubblewrap", "modal", tmp_path)
    assert cmd[cmd.index("--training_config") + 1] == str(ev.EVAL_CONTRACT)
    for off in ("none", "", "None"):
        args = ev.parse_args(["--model", "m", *ENDPOINT, "--training_config", off])
        assert args.training_config is None
        cmd = ev.build_eval_command(args, "d.jsonl", "http://h:1/v1", "m", "bubblewrap", "modal", tmp_path)
        assert "--training_config" not in cmd
        # The request timeout and the environment-only score hold without a contract too.
        assert cmd[cmd.index("--request_timeout") + 1] == "600"
        assert json.loads(cmd[cmd.index("--env_kwargs") + 1])["reward_terms"] == [{"source": "environment"}]


def test_reward_terms_in_env_kwargs_replace_any_term_the_contract_lists():
    """``generic_env_eval`` builds the environment from the contract's env config with ``--env_kwargs`` laid over it,
    so a judge or White Circle term a contract lists never reaches the score."""
    from competition.patchproof.environment import PatchProofEnvironment

    trained = {"reward_terms": [{"source": "environment"}, {"source": "whitecircle", "weight": 0.15}], "max_turns": 20}
    args = ev.parse_args(["--model", "m", *ENDPOINT])
    cmd = ev.build_eval_command(args, "d.jsonl", "http://h:1/v1", "m", "bubblewrap", "modal", Path("out"))
    wrapper = json.loads(cmd[cmd.index("--env_kwargs") + 1])
    local = {"grader_backend": "unsafe-local", "sandbox_backend": "local", "allow_unsafe_for_tests": True}
    env = PatchProofEnvironment(**{**trained, **wrapper, **local})  # what the registry builds for "patchproof"
    try:
        assert [term.source for term in env.reward_terms] == ["environment"]
    finally:
        env.close()


@pytest.mark.parametrize(
    ("flag", "value"),
    [
        ("--episode_deadline_s", "900"),
        ("--max_turns", "12"),
        ("--temperature", "0.2"),
        ("--top_p", "0.9"),
        ("--max_tokens", "512"),
    ],
)
def test_the_deadline_the_turn_budget_and_the_sampling_cannot_be_overridden_through_extra(flag, value, capsys):
    """Through ``--extra`` they would change the episodes while the summary's max_turns and contract hash did not."""
    for extra in ([flag, value], [f"{flag}={value}"]):
        with pytest.raises(SystemExit):
            ev.parse_args(["--model", "m", *ENDPOINT, "--extra", *extra])
        assert f"--extra may not carry {flag}" in capsys.readouterr().err


@pytest.mark.parametrize(
    "extra",
    [
        ["--temp", "0.2"],
        ["--max_tu", "3"],
        ["--top=0.9"],
        ["--request_timeout", "600"],
        ["--request_t=600"],
        ["--id_field", "x"],
    ],
)
def test_the_request_timeout_the_id_field_and_any_prefix_of_a_reserved_flag_are_refused(extra, capsys):
    """eval_env's argparse resolves an unambiguous prefix, so ``--temp`` would set the temperature all the same."""
    with pytest.raises(SystemExit):
        ev.parse_args(["--model", "m", *ENDPOINT, "--extra", *extra])
    assert f"--extra may not carry {extra[0].split('=')[0]}" in capsys.readouterr().err


def test_a_flag_the_wrapper_does_not_set_still_passes_through_extra():
    args = ev.parse_args(["--model", "m", *ENDPOINT, "--extra", "--max_workers", "8", "--split", "test"])
    assert args.extra == ["--max_workers", "8", "--split", "test"]


@pytest.mark.parametrize("flag", ["--trajectory_dir", "--prompt_field", "--answer_field", "--api_key"])
def test_the_trajectory_dir_and_field_names_cannot_be_overridden_through_extra(flag, capsys):
    """These are reserved too: --trajectory_dir is mutually exclusive with --save_trajectories, and the field names
    and api key would change where the wrapper reads the episodes it grades."""
    with pytest.raises(SystemExit):
        ev.parse_args(["--model", "m", *ENDPOINT, "--extra", flag, "x"])
    assert f"--extra may not carry {flag}" in capsys.readouterr().err


def test_a_contract_that_is_not_a_file_is_refused_before_any_work(capsys):
    with pytest.raises(SystemExit):
        ev.parse_args(["--model", "m", *ENDPOINT, "--training_config", "configs/no-such-contract.yaml"])
    assert "--training_config configs/no-such-contract.yaml is not a file" in capsys.readouterr().err


# --- the model-family refusal ---------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "model",
    [
        "m",
        "patchproof-base",
        "openai/gpt-oss-20b",
        "unsloth/gpt-oss-20b-BF16",
        "/models/gpt-oss-20b",
        "org/patchproof-merged-sft",
        "sophia-7b",
        # A path may name another family before the model's own.
        "/home/llama-user/models/gpt-oss-20b",
        "/models/qwen-vs-gptoss/unsloth/gpt-oss-20b-BF16",
    ],
)
def test_a_model_of_the_contracts_family_or_of_no_known_family_passes(model):
    assert ev.parse_args(["--model", model, *ENDPOINT]).training_config == str(ev.EVAL_CONTRACT)


@pytest.mark.parametrize("model", ["Qwen/Qwen3-8B", "meta-llama/Llama-3.1-8B-Instruct", "/ckpt/mistral-7b"])
def test_a_model_of_another_family_is_refused_under_the_default_contract(model, capsys):
    with pytest.raises(SystemExit):
        ev.parse_args(["--model", model, *ENDPOINT])
    assert "default eval contract samples unsloth/gpt-oss-20b-BF16" in capsys.readouterr().err
    # Naming a contract, or none, is the operator's own choice.
    assert ev.parse_args(["--model", model, *ENDPOINT, "--training_config", "none"]).training_config is None
    named = ev.parse_args(["--model", model, *ENDPOINT, "--training_config", str(ev.EVAL_CONTRACT)])
    assert named.training_config == str(ev.EVAL_CONTRACT) and not named.default_contract


# --- the tokenizer ladder -------------------------------------------------------------------------------------------


def _ladder(monkeypatch, cached: set[str], offline: bool = False, fetch=None):
    """``cached`` files read as cached; ``fetch(filename)`` stands in for the Hub download (a refusal by default)."""
    import huggingface_hub
    from huggingface_hub import constants

    asked, fetched = [], []

    def lookup(repo_id, filename, revision=None):
        asked.append((repo_id, filename, revision))
        return f"/cache/{filename}" if filename in cached else None

    def download(repo_id, filename, revision=None):
        fetched.append((repo_id, filename, revision))
        if fetch is None:
            raise ConnectionError("the Hub is unreachable")
        fetch(filename)

    monkeypatch.setattr(huggingface_hub, "try_to_load_from_cache", lookup)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", offline)
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    return asked, fetched


@pytest.mark.parametrize("offline", [False, True])
def test_a_fully_cached_contract_model_switches_the_hub_off_whether_or_not_it_was(monkeypatch, offline):
    asked, fetched = _ladder(monkeypatch, set(ev.CONTRACT_MODEL_FILES), offline=offline)
    env, source = ev._wave_env(CHECKOUT, ev.read_contract(ev.EVAL_CONTRACT))
    assert source == "cache" and env["HF_HUB_OFFLINE"] == "1" and not fetched
    assert {repo for repo, _, _ in asked} == {"unsloth/gpt-oss-20b-BF16"}


def test_a_model_missing_from_the_cache_is_fetched_once_and_the_waves_run_with_the_hub_off(monkeypatch):
    cached = {"config.json"}
    _, fetched = _ladder(monkeypatch, cached, fetch=cached.add)
    env, source = ev._wave_env(CHECKOUT, ev.read_contract(ev.EVAL_CONTRACT))
    assert source == "hub" and env["HF_HUB_OFFLINE"] == "1"
    assert [name for _, name, _ in fetched] == list(ev.CONTRACT_MODEL_FILES)


def test_with_no_cache_and_no_hub_the_run_fails_closed(monkeypatch, capsys):
    _, fetched = _ladder(monkeypatch, set())
    with pytest.raises(SystemExit, match="refusing to change cap enforcement"):
        ev._wave_env(CHECKOUT, ev.read_contract(ev.EVAL_CONTRACT))
    assert len(fetched) == 1
    assert "could not fetch the config and tokenizer of unsloth/gpt-oss-20b-BF16" in capsys.readouterr().err
    _, fetched = _ladder(monkeypatch, set(), offline=True)
    with pytest.raises(SystemExit, match="refusing to change cap enforcement"):
        ev._wave_env(CHECKOUT, ev.read_contract(ev.EVAL_CONTRACT))
    assert not fetched


def test_a_fetch_that_hangs_is_given_up_at_its_bound(monkeypatch):
    release = threading.Event()
    _ladder(monkeypatch, set(), fetch=lambda filename: release.wait())
    monkeypatch.setattr(ev, "HUB_FETCH_TIMEOUT_S", 0.5)
    began = time.monotonic()
    try:
        with pytest.raises(SystemExit, match="refusing to change cap enforcement"):
            ev._wave_env(CHECKOUT, ev.read_contract(ev.EVAL_CONTRACT))
    finally:
        release.set()
    assert time.monotonic() - began < 5


def test_the_ladder_takes_a_local_model_and_no_contract_as_they_are(monkeypatch, tmp_path):
    asked, fetched = _ladder(monkeypatch, set())
    assert ev._wave_env(CHECKOUT, {"model_name_or_path": str(tmp_path)})[1] == "local"
    env, source = ev._wave_env(CHECKOUT, None)
    assert source == "none" and "HF_HUB_OFFLINE" not in env and not asked and not fetched
    assert env["PYTHONPATH"].split(os.pathsep)[0] == str(CHECKOUT)


def test_the_tokenizer_source_reaches_the_summary(tmp_path, monkeypatch):
    args = ev.parse_args(["--model", "m", *ENDPOINT, "--full"])
    summary = json.loads(ev.write_summary(args, "m", tmp_path, {"tokenizer_source": "cache"}).read_text("utf-8"))
    assert summary["tokenizer_source"] == "cache"
    assert "UNCAPPED" not in summary["headline"]


def test_a_cached_contract_resolves_its_stop_token_and_reasoning_cap_with_the_hub_off(tmp_path):
    """The real ladder rung: with the files cached, HF_HUB_OFFLINE=1 and an unreachable Hub, the eval reads the
    contract's rollout as the wave process does."""
    from huggingface_hub import try_to_load_from_cache

    if not all(
        isinstance(try_to_load_from_cache("unsloth/gpt-oss-20b-BF16", name), str) for name in ev.CONTRACT_MODEL_FILES
    ):
        pytest.skip("the contract's model is not in this host's HF cache")
    env, source = ev._wave_env(CHECKOUT, ev.read_contract(ev.EVAL_CONTRACT))
    assert source == "cache"
    code = (
        "import competition.patchproof.environment\n"
        "from halo.entrypoints.eval_contract import TrainingContract\n"
        "from halo.environments.registry import build_environment\n"
        f"contract = TrainingContract.load({str(ev.EVAL_CONTRACT)!r})\n"
        "env = build_environment('patchproof', {**contract.env_config.to_env_config(), 'grader_backend': "
        "'unsafe-local', 'sandbox_backend': 'local', 'allow_unsafe_for_tests': True})\n"
        "rollout = contract.rollout_config(env)\n"
        "print(rollout.stop_token_ids, rollout.max_tokens, rollout.request_timeout)\n"
    )
    done = subprocess.run(
        [sys.executable, "-c", code],
        cwd=CHECKOUT,
        env={**env, "HF_ENDPOINT": "http://127.0.0.1:9"},
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert done.returncode == 0, done.stderr[-3000:]
    assert done.stdout.strip().splitlines()[-1] == "[200012] 12288 600.0"


_HF_CACHE_VARS = ("HF_HOME", "HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE", "TRANSFORMERS_CACHE", "HF_HUB_OFFLINE")


def _hub_env(root: Path) -> dict[str, str]:
    """This process's environment with the HF cache moved under ``root`` and the Hub pointed at a closed port."""
    env = {key: value for key, value in os.environ.items() if key not in _HF_CACHE_VARS}
    return {**env, "HF_HOME": str(root), "HF_ENDPOINT": "http://127.0.0.1:9"}


def _load_rollout(contract: Path, env: dict[str, str]) -> subprocess.CompletedProcess:
    """Read ``contract``'s rollout in a fresh process under ``env``, as a wave process does."""
    code = (
        "import competition.patchproof.environment\n"
        "from halo.entrypoints.eval_contract import TrainingContract\n"
        "from halo.environments.registry import build_environment\n"
        f"contract = TrainingContract.load({str(contract)!r})\n"
        "env = build_environment('patchproof', {**contract.env_config.to_env_config(), 'grader_backend': "
        "'unsafe-local', 'sandbox_backend': 'local', 'allow_unsafe_for_tests': True})\n"
        "rollout = contract.rollout_config(env)\n"
        "print(rollout.stop_token_ids, rollout.max_tokens, rollout.max_episode_tokens, rollout.temperature, "
        "rollout.top_p, rollout.request_timeout, env.max_turns)\n"
    )
    return subprocess.run(
        [sys.executable, "-c", code], cwd=CHECKOUT, env=env, capture_output=True, text=True, timeout=300
    )


def test_the_three_contract_files_alone_resolve_the_capped_contract_with_the_hub_off(tmp_path):
    """What the ``hub`` rung fetches is enough: a cache holding only ``CONTRACT_MODEL_FILES`` loads the contract."""
    from huggingface_hub import try_to_load_from_cache

    found = {name: try_to_load_from_cache("unsloth/gpt-oss-20b-BF16", name) for name in ev.CONTRACT_MODEL_FILES}
    if not all(isinstance(path, str) for path in found.values()):
        pytest.skip("the contract's model is not in this host's HF cache")
    revision = Path(found["config.json"]).parent.name
    repo = tmp_path / "hub" / "models--unsloth--gpt-oss-20b-BF16"
    (repo / "refs").mkdir(parents=True)
    (repo / "refs" / "main").write_text(revision, encoding="utf-8")
    (repo / "snapshots" / revision).mkdir(parents=True)
    for name, path in found.items():
        shutil.copyfile(path, repo / "snapshots" / revision / name)
    done = _load_rollout(ev.EVAL_CONTRACT, {**_hub_env(tmp_path), "HF_HUB_OFFLINE": "1"})
    assert done.returncode == 0, done.stderr[-3000:]
    assert done.stdout.strip().splitlines()[-1] == "[200012] 12288 128000 1.0 1.0 600.0 20"


@pytest.mark.parametrize("offline", [False, True], ids=["hub-unreachable", "hub-off"])
def test_with_an_empty_cache_and_no_hub_the_process_exits_nonzero(tmp_path, offline):
    env = {**_hub_env(tmp_path / "hf"), **({"HF_HUB_OFFLINE": "1"} if offline else {})}
    code = (
        "from pathlib import Path\n"
        "from competition.patchproof import eval_patchproof as ev\n"
        "contract = ev.read_contract(ev.EVAL_CONTRACT)\n"
        f"env, source = ev._wave_env(Path({str(CHECKOUT)!r}), contract)\n"
    )
    began = time.monotonic()
    done = subprocess.run(
        [sys.executable, "-c", code], cwd=CHECKOUT, env=env, capture_output=True, text=True, timeout=300
    )
    assert done.returncode != 0
    assert "cannot load the config and tokenizer" in done.stderr
    assert "refusing to change cap enforcement" in done.stderr
    assert time.monotonic() - began < ev.HUB_FETCH_TIMEOUT_S + 5
    if offline:
        assert time.monotonic() - began < 5, "with the Hub off nothing is fetched"


# --- the summary signature ------------------------------------------------------------------------------------------


def test_the_summary_records_the_effective_turn_budget_and_the_contracts_hash(tmp_path):
    default = ev.parse_args(["--model", "m", *ENDPOINT, "--full"])
    summary = json.loads(ev.write_summary(default, "m", tmp_path).read_text("utf-8"))
    assert summary["max_turns"] == 20 and summary["training_config"] == str(ev.EVAL_CONTRACT)
    assert summary["contract_sha256"] == ev.contract_sha256(ev.EVAL_CONTRACT)
    flagged = ev.parse_args(["--model", "m", *ENDPOINT, "--full", "--max_turns", "12"])
    assert json.loads(ev.write_summary(flagged, "m", tmp_path).read_text("utf-8"))["max_turns"] == 12
    bare = ev.parse_args(["--model", "m", *ENDPOINT, "--full", "--training_config", "none"])
    summary = json.loads(ev.write_summary(bare, "m", tmp_path).read_text("utf-8"))
    assert summary["max_turns"] == 20 and summary["contract_sha256"] is None


def test_the_contract_hash_ignores_line_endings(tmp_path):
    lf, crlf = tmp_path / "lf.yaml", tmp_path / "crlf.yaml"
    lf.write_bytes(b"max_turns: 20\nrollout_max_tokens: 12288\n")
    crlf.write_bytes(b"max_turns: 20\r\nrollout_max_tokens: 12288\r\n")
    assert ev.contract_sha256(lf) == ev.contract_sha256(crlf)
    crlf.write_bytes(b"max_turns: 12\r\nrollout_max_tokens: 12288\r\n")
    assert ev.contract_sha256(lf) != ev.contract_sha256(crlf)


def _run_dir(root: Path, seed: int, **settings) -> Path:
    directory = root / f"seed{seed}"
    directory.mkdir()
    (directory / "trajectories.jsonl").write_text(
        json.dumps({"type": "episode", "id": "t", "group": "exploitfix", "info": {"exploitfix": 1.0}}) + "\n",
        encoding="utf-8",
    )
    summary = {
        "seed": seed,
        "env_type": "patchproof",
        "model": "m",
        "adapter": None,
        "num_examples": 30,
        "num_samples": 1,
        "subset_per_family": 6,
        "max_turns": 20,
        "contract_sha256": "a" * 64,
        "judged_subset": {"status": "complete"},
        **settings,
    }
    (directory / f"summary-seed{seed}-base-fresh.json").write_text(json.dumps(summary), encoding="utf-8")
    return directory


@pytest.mark.parametrize("setting", [{"max_turns": 12}, {"contract_sha256": "b" * 64}])
def test_aggregate_refuses_runs_under_different_turn_budgets_or_contracts(tmp_path, setting):
    with pytest.raises(ValueError, match="different settings"):
        ev.aggregate_runs([_run_dir(tmp_path, 1), _run_dir(tmp_path, 2, **setting)])
    pooled = ev.aggregate_runs([_run_dir(tmp_path, 3), _run_dir(tmp_path, 4)])
    assert pooled["exploitfix_episodes"] == 2
