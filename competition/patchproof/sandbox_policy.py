"""Where the agent's tools may run (findings #4, #6, #11, #20). Pure stdlib, so it is testable on any host.

The agent's ``run_code`` / ``run_tests`` / file tools execute in Halo's agent sandbox. The hidden task
material (dataset rows carry the full task, the reference fix and hidden tests included) lives on the host,
so the sandbox must never see the host filesystem:

- ``local`` has no filesystem isolation and is refused outright, in training and eval alike;
- ``bubblewrap`` binds only system roots read-only (``BUBBLEWRAP_BOUND_ROOTS``), so hidden material must sit
  outside them (:func:`exposed_paths`);
- ``modal`` and ``remote`` run off the host and never see its files.
"""

from pathlib import PurePosixPath

# Read-only binds of Halo's bubblewrap agent jail (halo/environments/sandbox/bubblewrap.py, _DEFAULT_RO_BINDS).
BUBBLEWRAP_BOUND_ROOTS = ("/usr", "/usr/local", "/bin", "/sbin", "/lib", "/lib64", "/etc", "/opt")

# Agent sandbox backends that keep the host filesystem out of the agent's reach.
ISOLATED_AGENT_BACKENDS = ("bubblewrap", "modal", "remote")

GRADER_BACKENDS = ("bubblewrap", "modal", "unsafe-local")
GRADER_FAULT_WINDOW = 200
GRADER_FAULT_MIN_GRADES = 20
GRADER_FAULT_RATE_LIMIT = 0.05

# The service code imports these inside the agent sandbox (run_tests, run_code); the image pins the same.
MODAL_PIP_PACKAGES = ("cryptography==50.0.1",)


def require_isolated_agent_sandbox(isolated: bool, backend: str | None, allow_unisolated: bool = False) -> None:
    """Fail closed when the agent sandbox can read the host (and with it hidden tests and reference fixes)."""
    if isolated or allow_unisolated:
        return
    raise RuntimeError(
        f"PatchProof refuses an unisolated agent sandbox ({backend or 'local'}): the agent could read hidden "
        f"tests, reference fixes and .env from the host. Use one of {', '.join(ISOLATED_AGENT_BACKENDS)}."
    )


def exposed_paths(paths, bound_roots=BUBBLEWRAP_BOUND_ROOTS) -> list[str]:
    """The ``paths`` (absolute POSIX) that a bubblewrap agent jail could read through one of its bound roots."""
    exposed = []
    for path in paths:
        candidate = PurePosixPath(str(path))
        if any(candidate == PurePosixPath(root) or PurePosixPath(root) in candidate.parents for root in bound_roots):
            exposed.append(str(path))
    return exposed


def modal_sandbox_options(options: dict | None, modal_module) -> dict:
    """Sandbox options for the Modal backend with an image that has the service's dependencies (finding #11)."""
    resolved = dict(options or {})
    if "image" not in resolved:
        resolved["image"] = (
            modal_module.Image.debian_slim(python_version="3.12")
            .apt_install("gcc", "g++")
            .pip_install(*MODAL_PIP_PACKAGES)
        )
    return resolved
