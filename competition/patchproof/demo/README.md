# Try a PatchProof repair

Ask SFT600 to repair an in-memory note service. Review its proposed `service.py`, then use PatchProof's grader to check that legitimate requests still work.

The demo loads one fixture from the sealed reference used for benchmark v2 overlap screening. The v2 evaluation scored separately generated tasks. Its stored ExploitFix@1 result covers both security and legitimate-user behavior. [Pinned public eval dataset](../data/README.md) · [v2 evaluation declaration](../../BENCHMARK-V2-DECLARATION.md)

## Colab

Open [patchproof_demo.ipynb](patchproof_demo.ipynb) in Colab. Put a checkout containing this demo at `/content/halo` or set `CHECKOUT` to its location.

- **Endpoint mode (Recommended)** uses a CPU runtime and an OpenAI-compatible Chat Completions endpoint. Set the API base, including `/v1`, in the notebook. Use Colab Secrets for credentials.
- **Colab GPU mode** installs vLLM and serves the pinned SFT600 merge on loopback. Use an 80 GB-class NVIDIA GPU. The BF16 weights alone occupy about 42 GB before vLLM and its cache. GPU types vary with availability. [Pinned weight index](https://huggingface.co/gudman1/patchproof-gptoss20b-sft600-merged/blob/3efb2bd29265f4ad6fa6a1e0579c102397f5aa20/model.safetensors.index.json) · [Colab resource limits](https://research.google.com/colaboratory/faq.html#resource-limits)
- **Recorded mode** prints the stored comparison and loads the public fixture without an inference request.

The full Colab GPU run was not performed. Live proposals may vary and need review before use.

For endpoint mode in Colab or the CLI, have the server operator confirm that both the model and tokenizer use the pinned revision. The demo sends the served model name. Local verification used a loopback mock that returned the published reference fix. [Pinned SFT600 merge](https://huggingface.co/gudman1/patchproof-gptoss20b-sft600-merged/tree/3efb2bd29265f4ad6fa6a1e0579c102397f5aa20)

## CLI

Run from the checkout root in a Python environment with the demo dependencies.

```bash
python -m pip install huggingface-hub==1.33.0 ruamel.yaml==0.19.1 openai==1.109.1
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1
python -m competition.patchproof.demo.try_demo recorded
python -m competition.patchproof.demo.try_demo task
```

```text
Recorded benchmark v2 ExploitFix@1: base 139/420, merged 168/420
Loaded the pinned public sealed reference fixture: in-memory note service.
```

[Stored benchmark v2 receipt](../receipts/benchmark-v2-result.json)

Set `OPENAI_BASE_URL` to your server's API base. Supply `OPENAI_API_KEY` through your environment if your server requires it. Pass `--model` if the server advertises a name other than the Hub model ID.

```bash
export OPENAI_BASE_URL=http://127.0.0.1:8000/v1
python -m competition.patchproof.demo.try_demo propose --output /tmp/patchproof-service.py
```

```text
Saved the proposed service.py for review.
Patch security: unassessed.
```

### Check a patch on Linux

Install `bubblewrap` on a Linux host that supports user namespaces. Review the saved source before running the check. If Colab cannot start bubblewrap, download the proposal and run this step on that Linux host.

```bash
python -m competition.patchproof.demo.try_demo check --reference
python -m competition.patchproof.demo.try_demo check --patch /tmp/patchproof-service.py
```

The published reference patch prints `Legitimate-user checks: 1/1 passed.` A proposal has its own verdict and the command exits nonzero if a check fails. Both checks print `Patch security: unassessed.` The demo sends one repair request and runs only the legitimate-user cases live. The `recorded` command reports the historical benchmark result.

Team lead @Ridwannurudeen
