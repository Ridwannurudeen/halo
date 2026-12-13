"""Wrapper that registers the PatchProof environment, then runs the stock
environmental GRPO training script.

    torchrun --nproc_per_node=N competition/patchproof/train_patchproof.py <config.yaml>

The stock script resolves ``environment_type`` against the factories registered
in this process and ships the factory to each Ray actor, so importing the
environment module here is the only registration needed (custom.md).
"""

import sys

import torch

import competition.patchproof.environment  # noqa: F401 — registers patchproof and patchproof_naive
from competition.patchproof.datasets import resolve_training_config
from halo.entrypoints.script import with_distributed_teardown
from scripts.training.grpo.environmental import main

# Past the default 8 recompiles, compiled flex_attention falls back to the unfused path, whose full score matrix
# OOMs on long rollouts; varying lengths, grad and no-grad, and full and sliding layers each add a graph.
torch._dynamo.config.recompile_limit = 64

if len(sys.argv) > 1 and sys.argv[1].endswith((".yaml", ".yml")):
    with resolve_training_config(sys.argv[1]) as config:
        sys.argv[1] = str(config)
        with_distributed_teardown(main)()
else:
    with_distributed_teardown(main)()
