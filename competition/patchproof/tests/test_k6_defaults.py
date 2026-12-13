"""K6 (REVIEW-03 #23 remainder): code written by a model or an LLM runs in the jail unless the host is asked for."""

import inspect
import sys

import pytest

from competition.patchproof import generate, prepare_sft

pytestmark = pytest.mark.cpu


def test_prepare_sft_regrades_teacher_patches_in_the_jail_by_default(monkeypatch):
    assert inspect.signature(prepare_sft.prepare).parameters["backend"].default == "bubblewrap"
    assert inspect.signature(prepare_sft.hidden_grader_passes).parameters["backend"].default == "bubblewrap"
    seen = {}
    monkeypatch.setattr(prepare_sft, "prepare", lambda *args, **kwargs: seen.update(kwargs) or {})
    monkeypatch.setattr(sys, "argv", ["prepare_sft", "--trajectories", "t.jsonl", "--tasks_dir", "d", "--output", "o"])
    prepare_sft.main()
    assert seen["backend"] == "bubblewrap"
    monkeypatch.setattr(
        sys,
        "argv",
        ["prepare_sft", "--trajectories", "t.jsonl", "--tasks_dir", "d", "--grader_backend", "unsafe-local"],
    )
    prepare_sft.main()
    assert seen["backend"] == "unsafe-local"  # only by asking for it


def test_generate_validates_in_the_jail_by_default(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["generate"])
    assert generate.parse_args().backend == "bubblewrap"
    assert inspect.signature(generate.validate_all).parameters["backend"].default is inspect.Parameter.empty


def test_generate_refuses_llm_written_sources_on_the_host(monkeypatch):
    monkeypatch.setattr(
        sys, "argv", ["generate", "--llm", "openai:model", "--rewrite-source", "--backend", "unsafe-local"]
    )
    with pytest.raises(SystemExit, match="bubblewrap"):
        generate.main()
