#!/bin/sh
set -eu

fail() {
    printf '%s\n' "$*" >&2
    exit 1
}

CDPATH='' cd "$(dirname "$0")/../.."

case "${1-}" in
    verify)
        shift
        exec "${PYTHON:-python3}" -m competition.patchproof.reproduce_evidence "$@"
        ;;
    eval)
        [ "$#" -eq 1 ] || fail "Set MODEL and SEED in the environment."
        base_revision=5a6fe4c0c1a86147cb9dc1bb99486e61d12a3c9e
        case "${MODEL-}" in
            unsloth/gpt-oss-20b-BF16) revision=$base_revision ;;
            gudman1/patchproof-gptoss20b-sft600-merged) revision=3efb2bd29265f4ad6fa6a1e0579c102397f5aa20 ;;
            *) fail "MODEL must be one of the two published benchmark v2 models." ;;
        esac
        case "${SEED-}" in
            20270211|20270212|20270213) ;;
            *) fail "SEED must be 20270211, 20270212 or 20270213." ;;
        esac
        evaluator=public.ecr.aws/whitecircle/halo:hopper-1.3.0
        engine=public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0
        endpoint=http://127.0.0.1:8000
        cache=${PP_EVAL_HF_HOME:-"${HOME:?Set HOME or PP_EVAL_HF_HOME}/.cache/patchproof-eval-hf"}
        case "$cache" in
            /*) ;;
            *) fail "PP_EVAL_HF_HOME must be an absolute path." ;;
        esac
        mkdir -p "$cache"
        docker run --rm -i -e HF_HOME=/hf -e HF_HUB_CACHE=/hf/hub -e HF_HUB_DISABLE_IMPLICIT_TOKEN=1 \
            -e "BASE_REVISION=$base_revision" -v "$cache:/hf" -v "$PWD:/checkout:ro" -w /checkout \
            --entrypoint sh "$evaluator" -es <<'CACHE'
python - <<'PY'
import hashlib
import os
from pathlib import Path

from huggingface_hub import constants, hf_hub_download, try_to_load_from_cache

repo, revision = "unsloth/gpt-oss-20b-BF16", os.environ["BASE_REVISION"]
files = {}
for name in ("config.json", "tokenizer_config.json", "tokenizer.json"):
    path = hf_hub_download(repo, name, revision=revision, token=False)
    files[name] = hashlib.sha256(Path(path).read_bytes()).hexdigest()
reference = Path(constants.HF_HUB_CACHE, "models--unsloth--gpt-oss-20b-BF16", "refs", "main")
reference.parent.mkdir(parents=True, exist_ok=True)
reference.write_text(revision, encoding="utf-8")
for name, digest in files.items():
    cached = try_to_load_from_cache(repo, name)
    if not isinstance(cached, str) or hashlib.sha256(Path(cached).read_bytes()).hexdigest() != digest:
        raise SystemExit(f"{name}: cached main must resolve to the measured snapshot")
PY
python -m competition.patchproof.datasets competition/patchproof/data/sealed.jsonl
CACHE
        output=$(mktemp -d /tmp/patchproof-eval.XXXXXXXX)
        printf 'Evaluation output directory: %s\n' "$output"
        container=$(docker run --rm -d --gpus all -p 127.0.0.1:8000:8000 \
            -v "$PWD/jinja-templates:/jinja-templates:ro" \
            -v "$cache:/hf" -e HF_HOME=/hf -e HF_HUB_CACHE=/hf/hub \
            -e VLLM_SERVER_DEV_MODE=0 -e VLLM_ALLOW_RUNTIME_LORA_UPDATING=False \
            -e HF_HUB_DISABLE_IMPLICIT_TOKEN=1 --entrypoint vllm "$engine" serve "$MODEL" \
            --host 0.0.0.0 --port 8000 --tensor-parallel-size 1 --dtype bfloat16 --max-model-len 131072 \
            --gpu-memory-utilization 0.85 --enable-auto-tool-choice --tool-call-parser gpt_oss_text \
            --served-model-name "$MODEL" --tool-parser-plugin /opt/gpt_oss_text_tool_parser.py \
            --reasoning-parser-plugin /opt/gpt_oss_reasoning_parser.py --reasoning-parser openai_gptoss \
            --chat-template /jinja-templates/gpt-oss/gpt-oss-harmony.jinja --max-num-seqs 64 \
            --enable-prefix-caching --enable-lora --max-lora-rank 64 \
            --revision "$revision" --tokenizer-revision "$revision")
        trap 'docker stop "$container" >/dev/null' 0
        trap 'exit 130' INT
        trap 'exit 143' TERM
        deadline=$(($(date +%s) + 3600))
        until curl -fsS --noproxy '*' --max-time 2 "$endpoint/health" >/dev/null 2>&1; do
            [ "$(docker inspect -f '{{.State.Running}}' "$container")" = true ] || fail "vLLM exited during startup."
            if [ "$(date +%s)" -ge "$deadline" ]; then
                fail "vLLM did not become ready within one hour."
            fi
            sleep 2
        done

        docker run --rm --init --network host --cap-add SYS_ADMIN \
            --security-opt seccomp=unconfined --security-opt apparmor=unconfined \
            -e "VLLM_SERVER_URL=$endpoint" -e "MODEL=$MODEL" -e "SEED=$SEED" \
            -e HF_HOME=/tmp/patchproof-hf -e HF_HUB_CACHE=/hf/hub -e HF_HUB_OFFLINE=1 \
            -v "$cache:/hf:ro" -v "$PWD:/checkout:ro" -w /checkout \
            -v "$output:/tmp/patchproof-eval" --entrypoint sh "$evaluator" -ec '
mkdir -p /run/fullproc
mount -t proc proc /run/fullproc
exec python competition/patchproof/eval_patchproof.py --model "$MODEL" --seed "$SEED" --benchmark 2 --concurrency 32 --require_contract_sha256 9ac183acd7ba1d6e58e9835602eb6f3f9607d57cb8f12e5855626449c062199b
'
        ;;
    check)
        shift
        [ "$#" -ge 1 ] || fail "Usage: sh competition/patchproof/reproduce.sh check RUN_DIR..."
        exec "${PYTHON:-python3}" -m competition.patchproof.reproduce_evidence --check "$@"
        ;;
    aggregate)
        shift
        [ "$#" -eq 7 ] || fail "Usage: sh competition/patchproof/reproduce.sh aggregate OUTPUT_DIR RUN_DIR (six run directories)"
        output=$1
        shift
        exec "${PYTHON:-python3}" -m competition.patchproof.reproduce_evidence --aggregate "$@" --output-dir "$output"
        ;;
    train)
        shift
        timeout=4400
        budget=7.2
        variant=original
        if [ "${1-}" = --control ]; then
            shift
            timeout=5400
            budget=9
            variant=control
        fi
        case "$#:${1-}" in
            0:|1:--dry-run) ;;
            *) fail "Usage: sh competition/patchproof/reproduce.sh train [--control] [--dry-run]" ;;
        esac
        exec uv run --python 3.12 --isolated --no-project --with huggingface_hub==2.6.0 \
            --with modal==1.7.0 --with ruamel.yaml==0.19.1 --with PyYAML==6.0.3 \
            sh -ec '
python -m competition.patchproof.reproduce_evidence --training-inputs "$1"
shift
exec python -m competition.infra.modal_sft "$@"
' sh "$variant" --ref HEAD \
            --config competition/patchproof/configs/sft-warmstart-gptoss-20b-patchproof-lora-h200.yaml \
            --dataset-jsonl patchproof-sft/train_v2.jsonl --replay-jsonl patchproof-sft/replay_v2.jsonl \
            --gpu H200 --save-steps 100 --timeout-seconds "$timeout" --max-usd "$budget" "$@"
        ;;
    *)
        fail "Usage: sh competition/patchproof/reproduce.sh {verify|eval|check|aggregate|train}"
        ;;
esac
