"""One real ``prepare_sft`` row through the path ``scripts/training/sft.py`` runs for each SFT warm-start config: its
config dataclasses, Halo's loader, the gpt-oss harmony template the config forces, the row map, packing where it packs,
and the collator the config selects. The script itself is not imported: its callbacks need wandb and clearml, which
only the image ships. Every assistant turn trains (its analysis, each call through ``<|call|>``, the answer through
``<|return|>``) and every system, user and tool-reply token stays masked."""

import json

import pytest
import transformers.training_args
from datasets import Dataset
from transformers import AutoConfig, AutoTokenizer, GenerationConfig
from trl import SFTConfig

from competition.patchproof.environment import PatchProofEnvironment
from competition.patchproof.generator import build_templates, to_task
from competition.patchproof.prepare_sft import prepare
from competition.patchproof.tasks import task_prompt, write_tasks
from halo.configs.parallelism_arguments import ParallelismArguments
from halo.configs.parser import HaloArgumentParser
from halo.configs.script_arguments import ModelArguments
from halo.configs.sft import SFTScriptArguments
from halo.data.collators.collator_rules import evaluation_batch_size
from halo.data.collators.factory import select_data_collator
from halo.data.conversation import template_column_kwargs
from halo.data.pipeline.coordinated_map import coordinated_pack
from halo.data.pipeline.text_rows import build_chat_row_processor, text_render_kwargs
from halo.data.sources.loading import load_datasets
from halo.data.turn_markers import resolve_eos_token_ids
from halo.model_loading.tokenizer_setup import load_chat_template, set_run_chat_template
from tests.common.repo import REPO_ROOT
from tests.common.trained_spans import trained_pieces

pytestmark = pytest.mark.cpu

CONFIGS = sorted((REPO_ROOT / "competition" / "patchproof" / "configs").glob("sft-warmstart-*.yaml"))
MODEL = "unsloth/gpt-oss-20b-BF16"


def _call(call_id: str, name: str, arguments: dict) -> dict:
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": json.dumps(arguments)}}


def _episode(task: dict, last_reasoning: str) -> tuple[dict, list[tuple[str, dict]]]:
    """A six-turn teacher pass (read, write, self-attack, visible tests, submit, answer) and its (reasoning, call)
    turns, as ``eval_env.py --save_reasoning`` records them: the reasoning under both keys, and none on the answer
    when ``last_reasoning`` is empty."""
    checks = "import service\n# attack and benign checks against every route\nprint('attack blocked, benign kept')\n"
    turns = [
        (
            "The lookup trusts the caller's id. Read the service first.",
            _call("c1", "read_file", {"path": "service.py"}),
        ),
        (
            "Both routes reach the record without an owner check; patch both.",
            _call("c2", "write_file", {"path": "service.py", "content": task["reference_fix"]}),
        ),
        ("Check attacks and benign boundaries on every route.", _call("c3", "run_code", {"code": checks})),
        ("Self-checks pass. Run the visible tests.", _call("c4", "run_tests", {})),
        ("Visible tests pass. Submit.", _call("c5", "submit_patch", {"path": "service.py"})),
    ]
    replies = [
        task["vulnerable_source"],
        "wrote service.py",
        "attack blocked, benign kept\n",
        "RESULT: ALL PASSED",
        "Submission recorded.",
    ]
    messages = [{"role": "user", "content": task_prompt(task)}]
    for (reasoning, call), reply in zip(turns, replies, strict=True):
        messages += [
            {
                "role": "assistant",
                "content": "",
                "thinking": reasoning,
                "reasoning_content": reasoning,
                "tool_calls": [call],
            },
            {"role": "tool", "tool_call_id": call["id"], "name": call["function"]["name"], "content": reply},
        ]
    answer = {"role": "assistant", "content": "Patched both routes; every attack now raises ValueError."}
    if last_reasoning:
        answer.update(thinking=last_reasoning, reasoning_content=last_reasoning)
    messages.append(answer)
    return {"type": "episode", "messages": messages, "info": {"patch_submission": task["reference_fix"]}}, turns


def _hub(loader):
    """From the local HF cache, else downloaded; a skip only when neither works."""
    for local_files_only in (True, False):
        try:
            return loader.from_pretrained(MODEL, local_files_only=local_files_only)
        except OSError as error:
            failure = error
    pytest.skip(f"{MODEL} {loader.__name__} is neither cached nor downloadable here: {failure}")


@pytest.fixture(scope="module")
def row_file(tmp_path_factory):
    """``prepare_sft``'s row for a real train task, graded by the hidden grader in the jail. The last answer carries
    reasoning: a final turn without any is dropped (``final_turn_no_reasoning``)."""
    tmp_path = tmp_path_factory.mktemp("sft")
    task = to_task(build_templates(["idor_authz"], 1, seed=3)[0], 0, "train")
    episode, turns = _episode(task, "Submitted and verified.")
    (tmp_path / "tasks").mkdir()
    write_tasks([task], tmp_path / "tasks" / "train.jsonl")
    trajectories = tmp_path / "traj.jsonl"
    trajectories.write_text(json.dumps({"type": "meta"}) + "\n" + json.dumps(episode) + "\n", encoding="utf-8")
    summary = prepare(trajectories, tmp_path / "tasks", tmp_path / "train.jsonl")
    assert summary["kept"] == 6, summary  # D1: one row per assistant turn (5 tool turns + the final answer)
    return tmp_path / "train.jsonl", turns, "Submitted and verified.", task


@pytest.mark.parametrize("config", CONFIGS, ids=[config.name for config in CONFIGS])
def test_a_prepared_row_trains_only_its_target_turn_and_masks_the_rest(config, row_file, monkeypatch):
    # TrainingArguments checks bf16 against a GPU; validate the config as on a training host.
    monkeypatch.setattr(transformers.training_args, "is_torch_bf16_gpu_available", lambda: True)
    monkeypatch.chdir(REPO_ROOT)
    # The dataclasses sft.py's main hands parse_script_args, in its order.
    parser = HaloArgumentParser((SFTScriptArguments, SFTConfig, ModelArguments, ParallelismArguments))
    args, sft_config, model_config, _ = parser.parse_yaml_file(str(config))
    # (learning rate, epochs, checkpoints kept, datasets, max_length): the H200 recipe is the 2-epoch v2 one (kiro task
    # 18), capped at 8192 tokens since eager attention on a ~14k-token row ran an H200 out of memory.
    recipe = (5.0e-5, 2.0, 8, ["patchproof-sft/train_v2.jsonl", "patchproof-sft/replay_v2.jsonl"], 8192)
    if config.name != "sft-warmstart-gptoss-20b-patchproof-lora-h200.yaml":
        recipe = (1.0e-4, 1.0, 2, ["patchproof-sft/train.jsonl", "patchproof-sft/replay.jsonl"], 16384)
    assert model_config.model_name_or_path == MODEL
    assert args.assistant_message_template == "<|start|>assistant"
    assert (sft_config.max_length, sft_config.learning_rate) == (recipe[4], recipe[0])
    assert (model_config.lora_r, model_config.lora_alpha) == (32, 64)
    assert args.train_on_completions_only and args.force_chat_template
    assert args.train_on_last_assistant_only  # D1: one row per turn trains only that turn
    assert args.reset_sinks is False and args.test_size == 0.05  # issue 7: live sinks and a real eval split
    assert args.moe_balancing == "none" or (
        (sft_config.model_init_kwargs or {}).get("router_aux_loss_coef", 0.9) <= 0.001
    )
    assert (sft_config.num_train_epochs, sft_config.save_total_limit) == recipe[1:3]
    assert args.dataset == recipe[3]

    tokenizer, hf_config, generation_config = _hub(AutoTokenizer), _hub(AutoConfig), _hub(GenerationConfig)
    set_run_chat_template(tokenizer, load_chat_template(args.chat_template))
    # The collator reads the loaded model's backend: the config's label (unset, the strictest case: not a flash one).
    hf_config._attn_implementation = model_config.attn_implementation
    eos_token_ids = resolve_eos_token_ids(tokenizer, hf_config, generation_config)
    assert tokenizer.convert_tokens_to_ids("<|call|>") in eos_token_ids

    path, turns, last_reasoning, task = row_file
    dataset = load_datasets(
        str(path),
        None,
        None,
        conversation_field=args.conversation_field,
        template_columns=template_column_kwargs(args),
    )["train"]
    process = build_chat_row_processor(
        tokenizer=tokenizer, max_length=sft_config.max_length, eos_token_ids=eos_token_ids, **text_render_kwargs(args)
    )
    # As sft.py's _flat_text_collator selects it for raw (not pre-processed) rows, outside CP and PP.
    collator = select_data_collator(
        tokenizer=tokenizer,
        padding_free=sft_config.padding_free,
        packing=sft_config.packing,
        train_on_completions_only=args.train_on_completions_only,
        assistant_message_template=args.assistant_message_template,
        pad_to_multiple_of=sft_config.pad_to_multiple_of,
        use_context_parallel=False,
        train_on_last_assistant_only=args.train_on_last_assistant_only,
        model_config=hf_config,
        generation_config=generation_config,
        per_device_train_batch_size=sft_config.per_device_train_batch_size,
        per_device_eval_batch_size=evaluation_batch_size(sft_config),
        keeps_packed_rows=False,
        allow_cross_document_linear_attention=args.allow_cross_document_linear_attention,
        emit_varlen_one_document=True,
    )

    def trained(row):
        tokenized = process(row)
        # Over max_length the map would emit its one-token rejection row and the filter drop the row whole.
        assert 1000 < len(tokenized["input_ids"]) <= sft_config.max_length
        if sft_config.packing:
            tokenized = coordinated_pack(
                Dataset.from_list([tokenized]),
                seq_length=sft_config.max_length,
                strategy=sft_config.packing_strategy,
                num_proc=1,
            )[0]
        batch = collator([tokenized])
        input_ids, labels = batch["input_ids"][0].tolist(), batch["labels"][0].tolist()
        return tokenizer.decode(input_ids), trained_pieces(tokenizer, input_ids, labels)

    env = PatchProofEnvironment(sandbox_backend="local", allow_unsafe_for_tests=True)
    try:
        first_prompt = tokenizer.apply_chat_template(
            [{"role": "system", "content": env.system_prompt}, {"role": "user", "content": task_prompt(task)}],
            tools=env.get_tools_schema(),
            add_generation_prompt=True,
            tokenize=False,
        )
    finally:
        env.close()

    analysis = "<|start|>assistant<|channel|>analysis<|message|>{}<|end|>"
    # D1: each row trains exactly its last (target) turn as one merged span. A tool-call row (the first read) trains
    # its analysis through the <|call|>.
    rendered, pieces = trained(dataset[0])
    assert rendered.startswith(first_prompt)
    assert pieces == [
        analysis.format(turns[0][0])
        + (
            f"<|start|>assistant to=functions.{turns[0][1]['function']['name']}"
            f"<|channel|>commentary json<|message|>{turns[0][1]['function']['arguments']}<|call|>"
        )
    ]
    # The final-answer row (the last) trains only the final turn; every earlier bare call renders but stays masked.
    rendered, pieces = trained(dataset[-1])
    assert rendered.startswith(first_prompt)
    for _, call in turns:
        assert f"<|start|>functions.{call['function']['name']} to=assistant" in rendered  # each tool reply is there
    expected = [
        analysis.format(last_reasoning)
        + (
            "<|start|>assistant<|channel|>final<|message|>Patched both routes; every attack now raises ValueError.<|return|>"
        )
    ]
    assert pieces == expected
