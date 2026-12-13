"""Write a strength-s copy of a LoRA adapter: every lora_B tensor times s, every other byte unchanged.

The safetensors header and every non-lora_B byte are kept, so strength 1.0 reproduces the input file exactly.
Usage: python -m competition.infra.scale_adapter SOURCE_DIR TARGET_DIR STRENGTH
"""

import hashlib
import json
import math
import shutil
import struct
import sys
from pathlib import Path

import numpy as np

# The adapter files a served copy needs; README, tokenizer and optimizer files are not part of the adapter.
ADAPTER_FILES = ("adapter_model.safetensors", "adapter_config.json", "training_provenance.json")


def scale_lora_b(data: bytes, strength: float) -> bytes:
    """Multiply the BF16 lora_B tensors of a safetensors file in place, as torch does: fp32 product, rounded to BF16."""
    if not math.isfinite(strength) or strength <= 0:
        raise ValueError("Strength must be finite and positive")
    length = struct.unpack("<Q", data[:8])[0]
    header = json.loads(data[8 : 8 + length])
    start = 8 + length
    output = bytearray(data)
    scaled = 0
    for name, entry in header.items():
        if name == "__metadata__" or ".lora_B." not in name:
            continue
        if entry["dtype"] != "BF16":
            raise ValueError("Only BF16 lora_B tensors are supported: " + name)
        first, last = (start + offset for offset in entry["data_offsets"])
        halves = np.frombuffer(data, dtype="<u2", count=(last - first) // 2, offset=first)
        values = (halves.astype(np.uint32) << 16).view(np.float32) * np.float32(strength)
        bits = values.view(np.uint32)
        # Round to nearest, ties to even; the weights are finite, so no NaN case.
        rounded = ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16).astype("<u2")
        output[first:last] = rounded.tobytes()
        scaled += 1
    if not scaled:
        raise ValueError("Adapter has no lora_B tensors")
    return bytes(output)


def write_scaled_copy(source: Path, target: Path, strength: float) -> dict:
    """Copy the adapter files to a new folder with lora_B scaled; return each file's SHA-256."""
    target.mkdir(parents=True)
    hashes = {}
    for name in ADAPTER_FILES:
        data = Path(source, name).read_bytes()
        if name == "adapter_model.safetensors":
            data = scale_lora_b(data, strength)
            Path(target, name).write_bytes(data)
        else:
            shutil.copyfile(Path(source, name), Path(target, name))
        hashes[name] = hashlib.sha256(data).hexdigest()
    return hashes


def main(argv=None) -> None:
    source, target, strength = argv if argv is not None else sys.argv[1:]
    hashes = write_scaled_copy(Path(source), Path(target), float(strength))
    sys.stdout.write(json.dumps({"strength": float(strength), "sha256": hashes}, indent=2) + "\n")


if __name__ == "__main__":
    main()
