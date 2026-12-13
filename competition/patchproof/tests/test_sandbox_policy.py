"""The agent sandbox policy: fail closed on unisolated backends, find exposed paths, build the Modal image."""

import pytest

from competition.patchproof.sandbox_policy import (
    BUBBLEWRAP_BOUND_ROOTS,
    MODAL_PIP_PACKAGES,
    exposed_paths,
    modal_sandbox_options,
    require_isolated_agent_sandbox,
)

pytestmark = pytest.mark.cpu


def test_unisolated_agent_sandbox_is_refused():
    with pytest.raises(RuntimeError, match="refuses an unisolated agent sandbox"):
        require_isolated_agent_sandbox(False, "local")


def test_isolated_sandbox_and_explicit_test_opt_in_pass():
    require_isolated_agent_sandbox(True, "bubblewrap")
    require_isolated_agent_sandbox(False, "local", allow_unisolated=True)


def test_exposed_paths_flags_only_paths_under_bound_roots():
    paths = ["/opt/pp/data/sealed.jsonl", "/etc", "/workspace/data/sealed.jsonl", "/optional/x", "/home/u/.env"]
    assert exposed_paths(paths) == ["/opt/pp/data/sealed.jsonl", "/etc"]
    assert "/workspace" not in BUBBLEWRAP_BOUND_ROOTS


class _FakeImage:
    def __init__(self, steps):
        self.steps = steps

    @classmethod
    def debian_slim(cls, python_version):
        return cls([("debian_slim", python_version)])

    def apt_install(self, *packages):
        return _FakeImage(self.steps + [("apt", packages)])

    def pip_install(self, *packages):
        return _FakeImage(self.steps + [("pip", packages)])


class _FakeModal:
    Image = _FakeImage


def test_modal_options_build_an_image_with_cryptography():
    options = modal_sandbox_options({"timeout": 60}, _FakeModal)
    assert options["timeout"] == 60
    assert options["image"].steps == [("debian_slim", "3.12"), ("apt", ("gcc", "g++")), ("pip", MODAL_PIP_PACKAGES)]
    assert any(package.startswith("cryptography==") for package in MODAL_PIP_PACKAGES)


def test_modal_options_keep_a_caller_image():
    assert modal_sandbox_options({"image": "registry/img:tag"}, _FakeModal) == {"image": "registry/img:tag"}
