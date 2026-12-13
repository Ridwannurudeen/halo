"""Strength copies change only lora_B bytes, and strength 1.0 is byte-identical."""

import hashlib
import json
import struct

import numpy as np
import pytest

from competition.infra import scale_adapter


def bf16(values):
    return (np.asarray(values, dtype=np.float32).view(np.uint32) >> 16).astype("<u2").tobytes()


def safetensors(tensors):
    header, blobs, offset = {"__metadata__": {"format": "pt"}}, [], 0
    for name, (dtype, payload) in tensors.items():
        header[name] = {"dtype": dtype, "shape": [len(payload) // 2], "data_offsets": [offset, offset + len(payload)]}
        blobs.append(payload)
        offset += len(payload)
    text = json.dumps(header).encode()
    return struct.pack("<Q", len(text)) + text + b"".join(blobs)


def adapter(values_a=(0.5, -1.25, 3.0, 7.0), values_b=(1.0, -2.0, 0.375, 96.0)):
    return safetensors(
        {
            "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight": ("BF16", bf16(values_a)),
            "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight": ("BF16", bf16(values_b)),
        }
    )


def tensor(data, name):
    length = struct.unpack("<Q", data[:8])[0]
    first, last = json.loads(data[8 : 8 + length])[name]["data_offsets"]
    halves = np.frombuffer(data[8 + length + first : 8 + length + last], dtype="<u2")
    return (halves.astype(np.uint32) << 16).view(np.float32)


def test_strength_one_is_byte_identical():
    data = adapter()
    assert scale_adapter.scale_lora_b(data, 1.0) == data


def test_only_lora_b_bytes_change_and_header_is_kept():
    data = adapter()
    scaled = scale_adapter.scale_lora_b(data, 0.5)
    name_b = "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight"
    name_a = name_b.replace("lora_B", "lora_A")
    assert len(scaled) == len(data)
    length = struct.unpack("<Q", data[:8])[0]
    assert scaled[: 8 + length] == data[: 8 + length]
    assert tensor(scaled, name_a).tolist() == tensor(data, name_a).tolist()
    assert tensor(scaled, name_b).tolist() == [0.5, -1.0, 0.1875, 48.0]


def test_rounding_matches_torch_fp32_product_rounded_to_bf16():
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(7)
    values = rng.normal(scale=0.02, size=4096).astype(np.float32)
    data = adapter(values_b=values)
    name = "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight"
    for strength in (0.85, 0.7, 0.5, 0.01):
        expected = (torch.tensor(tensor(data, name)).to(torch.bfloat16) * strength).float().numpy()
        assert np.array_equal(tensor(scale_adapter.scale_lora_b(data, strength), name), expected)


@pytest.mark.parametrize("strength", [0.0, -1.0, float("nan"), float("inf")])
def test_invalid_strengths_are_refused(strength):
    with pytest.raises(ValueError):
        scale_adapter.scale_lora_b(adapter(), strength)


def test_non_bf16_lora_b_and_missing_lora_b_are_refused():
    name = "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight"
    with pytest.raises(ValueError, match="BF16"):
        scale_adapter.scale_lora_b(safetensors({name: ("F32", b"\0" * 8)}), 0.5)
    with pytest.raises(ValueError, match="no lora_B"):
        scale_adapter.scale_lora_b(safetensors({name.replace("lora_B", "lora_A"): ("BF16", bf16([1.0]))}), 0.5)


def test_written_copy_keeps_config_and_provenance_and_reports_hashes(tmp_path, capsys):
    source = tmp_path / "source"
    source.mkdir()
    (source / "adapter_model.safetensors").write_bytes(adapter())
    (source / "adapter_config.json").write_text('{"r": 32, "lora_alpha": 64}')
    (source / "training_provenance.json").write_text('{"gpt_oss_attention_sinks": "live"}')
    (source / "README.md").write_text("not part of the adapter")
    scale_adapter.main([str(source), str(tmp_path / "s100"), "1.0"])
    report = json.loads(capsys.readouterr().out)
    for name in scale_adapter.ADAPTER_FILES:
        digest = hashlib.sha256((source / name).read_bytes()).hexdigest()
        assert (tmp_path / "s100" / name).read_bytes() == (source / name).read_bytes()
        assert report["sha256"][name] == digest
    assert not (tmp_path / "s100" / "README.md").exists()
    with pytest.raises(FileExistsError):
        scale_adapter.main([str(source), str(tmp_path / "s100"), "0.5"])
