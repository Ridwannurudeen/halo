"""Diversifier tests: JSON extraction from the model reply, and that a rewrite that
preserves the interface and behavior still validates through the same grader."""

import json

import pytest

import competition.patchproof.diversify as diversify_module
from competition.patchproof.generator import build_templates, to_task, validate_task

pytestmark = pytest.mark.cpu


def test_pick_json_extracts_object_amid_prose():
    content = 'Here you go:\n```json\n{"description": "a", "vulnerable_source": "x"}\n```'
    assert diversify_module._pick_json(content) == {"description": "a", "vulnerable_source": "x"}


def test_pick_json_handles_nested_braces_in_strings():
    content = '{"description": "uses {braces} inside", "n": 1}'
    assert diversify_module._pick_json(content) == {"description": "uses {braces} inside", "n": 1}


def test_pick_json_raises_without_object():
    with pytest.raises(ValueError):
        diversify_module._pick_json("no json here")


def test_diversifier_apply_records_generator_and_keeps_behavior(monkeypatch):
    template = build_templates(["idor_authz"], 1, seed=3)[0]

    def fake_chat(service, api_key, base_url, model, prompt, temperature):
        # The rewrite must keep the public interface and every exploit-relevant behavior.
        return json_response(template)

    monkeypatch.setattr(diversify_module, "_chat", fake_chat)
    monkeypatch.setattr(diversify_module, "_load_dotenv", lambda: {"NEBIUS_API_KEY": "k"})

    diversifier = diversify_module.Diversifier("nebius", "zai-org/GLM-5.4", rewrite_source=True)
    varied = diversifier.apply([template], "idor_authz")
    assert len(varied) == 1
    rewritten = varied[0]
    assert rewritten.description == "A rewritten description."
    assert rewritten.generator_models == ["nebius: zai-org/GLM-5.4"]
    assert rewritten.vulnerable_source != template.vulnerable_source

    # The rewritten task must still validate: exploits still succeed on vulnerable, fail on fix.
    task = to_task(rewritten, 0, "train")
    detail = validate_task(task, backend="unsafe-local")
    assert not detail["errors"], detail["errors"]
    assert detail["valid"], detail


def test_diversifier_skips_a_malformed_reply(monkeypatch):
    template = build_templates(["idor_authz"], 1, seed=3)[0]
    monkeypatch.setattr(diversify_module, "_chat", lambda *a, **k: "not json at all")
    monkeypatch.setattr(diversify_module, "_load_dotenv", lambda: {"NEBIUS_API_KEY": "k"})
    diversifier = diversify_module.Diversifier("nebius", "zai-org/GLM-5.4")
    varied = diversifier.apply([template], "idor_authz")
    assert varied[0] is template  # unchanged on failure


def json_response(template) -> str:
    vulnerable = template.vulnerable_source.replace("_USERS", "_ACCOUNTS").replace("_DOCS", "_FILES")
    reference = template.reference_fix.replace("_USERS", "_ACCOUNTS").replace("_DOCS", "_FILES")
    return json.dumps(
        {"description": "A rewritten description.", "vulnerable_source": vulnerable, "reference_fix": reference}
    )
