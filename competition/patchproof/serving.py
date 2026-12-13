"""vLLM server lifecycle for the one-command PatchProof eval.

The eval runs from a clean checkout on the public Halo image on one GPU node.
Serving follows Halo's documented way (``human-docs/rollout-servers.md``,
``agent-docs/infrastructure/rollout-servers.md``): the pinned vLLM image
``halo:vllm-0.32.0`` is launched through ``docker compose -f
docker-compose.vllm.yml up vllm-server``, which already passes the load-bearing
flags, and the eval waits for ``/health`` before scoring and stops the server
afterwards. ``--base_url`` opts out of server management entirely, for a server
the caller already started.

In the judged rerun the organizers start the server from Halo's vLLM container and this
module only locates it: ``--base_url``, ``$PATCHPROOF_BASE_URL`` or ``$VLLM_SERVER_URL``.
With none of them, and no docker or compose file to start a server from, the eval stops
with a message; it never assumes localhost.

Nothing here imports vLLM or Halo; the module is pure stdlib so its lifecycle
logic is testable on a CPU box with a fake HTTP endpoint and a fake runner.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from collections.abc import Mapping
from pathlib import Path

# Where a caller-run endpoint is read from when ``--base_url`` is not given.
ENDPOINT_ENV_VAR = "PATCHPROOF_BASE_URL"
SERVER_ROOT_ENV_VAR = "VLLM_SERVER_URL"

# The repo-root compose file the docs point at, and the service inside it.
COMPOSE_FILE = Path(__file__).resolve().parents[2] / "docker-compose.vllm.yml"
COMPOSE_SERVICE = "vllm-server"

DEFAULT_PORT = 8000
# The shipped merged checkpoint and the revision every launch line pins (SUBMISSION.md, patchproof/README.md).
SHIPPED_CHECKPOINT = "gudman1/patchproof-gptoss20b-sft600-merged"
SHIPPED_REVISION = "3efb2bd29265f4ad6fa6a1e0579c102397f5aa20"
HEALTH_PATH = "/health"
_HEALTH_TIMEOUT_SECONDS = 300  # model download + weight load can be minutes
_HEALTH_INTERVAL_SECONDS = 3


def compose_env(
    model: str,
    *,
    adapter: str | None = None,
    gpus: str = "0",
    tp: int = 1,
    gpu_mem: str | None = None,
    port: int = DEFAULT_PORT,
    extra_args: list[str] | None = None,
) -> dict[str, str]:
    """The environment ``docker compose up`` needs to serve ``model`` (a Hub id or a
    local path), optionally with a LoRA ``adapter`` served beside it.

    The compose file already sets ``--weight-transfer-config``, the MoE backend,
    token-id/logprob flags and the tool-call parser; these variables only supply
    the model, device split, port and any extra flags. Remaining variables the
    compose file interpolates (``HALO_SCRATCH``, the parser plugins) come from the
    environment this process already has.
    """
    env: dict[str, str] = {
        "VLLM_MODEL": model,
        "VLLM_CUDA_DEVICES": gpus,
        "VLLM_TP": str(tp),
        "VLLM_PORT": str(port),
    }
    # Findings #31/#38: the compose file requires HALO_SCRATCH (a large host volume) and, left to its
    # own default, interpolates an unpullable VLLM_IMAGE tag. Set both here so a clean-shell
    # ``docker compose up`` works: the image `whitehalo setup --with-vllm` pulls, and a scratch dir.
    env["VLLM_IMAGE"] = os.environ.get("VLLM_IMAGE") or "halo:vllm-0.32.0-1.3.0"
    scratch = os.environ.get("HALO_SCRATCH")
    if not scratch:
        scratch = tempfile.mkdtemp(prefix="patchproof-vllm-")
    env["HALO_SCRATCH"] = scratch
    if gpu_mem is not None:
        env["VLLM_GPU_MEM"] = gpu_mem
    if "gptoss" in model.lower().replace("-", "").replace("_", ""):
        # The compose file's GPT-OSS vLLM image expects these parser/chat-template
        # variables to be present for the model family; without them the tool-call
        # and reasoning parsers fall back and the served chat template is wrong.
        env["VLLM_TOOL_PARSER_PLUGIN"] = "/opt/gpt_oss_text_tool_parser.py"
        env["VLLM_TOOL_PARSER"] = "gpt_oss_text"
        env["VLLM_REASONING_PARSER_PLUGIN"] = "/opt/gpt_oss_reasoning_parser.py"
        env["VLLM_REASONING_PARSER"] = "openai_gptoss"
        env["VLLM_CHAT_TEMPLATE"] = "/jinja-templates/gpt-oss/gpt-oss-harmony.jinja"
    args = ["--max-num-seqs", "64", *(extra_args or [])]
    if model == SHIPPED_CHECKPOINT:
        # Serve the measured revision, not the repo's HEAD, exactly as the documented launch line does.
        args += ["--revision", SHIPPED_REVISION, "--tokenizer-revision", SHIPPED_REVISION]
    if adapter is not None:
        # Serve the adapter under a fixed name so the eval can score it via
        # --model <name>; the base stays frozen underneath.
        args.append("--enable-lora")
        args.append("--lora-modules")
        args.append(f"patchproof={adapter}")
        # The trained recipe uses a rank-64 adapter; vLLM's default cap is lower,
        # so it must be raised for the adapter to load.
        args.append("--max-lora-rank")
        args.append("64")
    if args:
        env["VLLM_EXTRA_ARGS"] = " ".join(args)
    return env


def health_url(port: int) -> str:
    return f"http://localhost:{port}{HEALTH_PATH}"


def _healthy(url: str, timeout: float = 5.0, opener=None) -> bool:
    request = urllib.request.Request(url)
    try:
        (opener or urllib.request).urlopen(request, timeout=timeout)
        return True
    except (urllib.error.URLError, urllib.error.HTTPError, OSError, ValueError):
        return False


def wait_until_healthy(
    url: str, *, timeout: float = _HEALTH_TIMEOUT_SECONDS, interval: float = _HEALTH_INTERVAL_SECONDS, poll=None
) -> None:
    """Poll ``/health`` until it answers or ``timeout`` elapses, then raise."""
    poll = poll or _healthy
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if poll(url):
            return
        time.sleep(interval)
    raise TimeoutError(f"vLLM server did not answer {url} within {timeout:g}s")


class ComposeRunner:
    """The docker-compose calls the eval makes; the two methods are the seams tests
    replace with a recorder so the lifecycle can be exercised without Docker."""

    def __init__(self, compose_file: str | os.PathLike = COMPOSE_FILE, compose: str = "docker"):
        self.compose_file = str(compose_file)
        self.compose = compose
        self.env: dict[str, str] | None = None

    def _base(self) -> list[str]:
        return [self.compose, "compose", "-f", self.compose_file]

    def up(self, env: dict[str, str]) -> None:
        # Kept for down(): compose interpolates the whole file for every subcommand, so ``down`` needs the
        # same HALO_SCRATCH and image variables ``up`` was given (K5 #56).
        self.env = {**os.environ, **env}
        subprocess.run(self._base() + ["up", "-d", COMPOSE_SERVICE], env=self.env, check=True)

    def down(self) -> int:
        """Stop the server. Never raises: it runs in ``finally`` and must not replace the run's own result or
        exit code. A failure is reported on stderr (the container would keep the GPU) and returned."""
        try:
            code = subprocess.run(
                self._base() + ["down", "--remove-orphans"], env=self.env or None, check=False
            ).returncode
        except OSError as error:
            print(f"WARNING: could not run docker compose down: {error}", file=sys.stderr)
            return 1
        if code:
            print(
                f"WARNING: docker compose down exited {code}; the vLLM container may still hold the GPU "
                f"(compose file {self.compose_file})",
                file=sys.stderr,
            )
        return code


def add_serving_args(parser: argparse.ArgumentParser) -> None:
    group = parser.add_argument_group("self-managed vLLM server")
    group.add_argument(
        "--base_url",
        default=None,
        help="Score against this already-running OpenAI-compatible endpoint (http://host:port/v1). "
        "Else $PATCHPROOF_BASE_URL, else $VLLM_SERVER_URL (+/v1). With none of them the eval "
        "starts a vLLM server only where docker and the compose file exist, and otherwise "
        "stops; it never assumes localhost.",
    )
    group.add_argument(
        "--adapter",
        default=None,
        help="Optional LoRA adapter repo served beside --model under the name "
        '"patchproof" (then pass --model patchproof to score it).',
    )
    group.add_argument("--vllm_gpus", default="0", help="CUDA_VISIBLE_DEVICES for the server (default: 0).")
    group.add_argument("--vllm_tp", type=int, default=1, help="Tensor-parallel size (default: 1).")
    group.add_argument("--vllm_gpu_mem", default=None, help="--gpu-memory-utilization (default: the compose file's).")
    group.add_argument("--vllm_port", type=int, default=DEFAULT_PORT, help="Server port (default: 8000).")
    group.add_argument(
        "--vllm_extra_args",
        action="append",
        default=[],
        help="Literal --flag [values] forwarded to vLLM (repeatable; each string is one shell token).",
    )
    group.add_argument(
        "--health_timeout",
        type=float,
        default=_HEALTH_TIMEOUT_SECONDS,
        help="Seconds to wait for the server's /health (default: %(default)s).",
    )


def resolve_endpoint(base_url: str | None, environ: Mapping[str, str] | None = None) -> tuple[str, str] | None:
    """``(url, where it came from)`` for an endpoint the caller already runs, or ``None``.

    Order: ``--base_url``, then ``PATCHPROOF_BASE_URL`` (the OpenAI base, ending in ``/v1``), then
    ``VLLM_SERVER_URL`` (the server root the Halo Makefile uses; ``/v1`` is appended). There is no
    localhost fallback here: an unset endpoint is the caller's decision to make, not a default.
    """
    environ = os.environ if environ is None else environ
    if base_url:
        return base_url, "--base_url"
    explicit = (environ.get(ENDPOINT_ENV_VAR) or "").strip()
    if explicit:
        return explicit, ENDPOINT_ENV_VAR
    root = (environ.get(SERVER_ROOT_ENV_VAR) or "").strip()
    if root:
        return root.rstrip("/") + "/v1", SERVER_ROOT_ENV_VAR
    return None


def can_manage_server(which=shutil.which, compose_file: str | os.PathLike | None = None) -> tuple[bool, str]:
    """Whether this process can start the pinned vLLM server itself: ``docker`` on PATH and the compose
    file in the checkout. Where either is missing, the organizers' own server is the only option."""
    compose_file = COMPOSE_FILE if compose_file is None else compose_file
    if which("docker") is None:
        return False, "no `docker` on PATH"
    if not Path(compose_file).is_file():
        return False, f"no compose file at {compose_file}"
    return True, ""


def health_url_for(base_url: str) -> str:
    """``/health`` at the root of an OpenAI base URL (``http://h:8000/v1`` -> ``http://h:8000/health``)."""
    root = base_url.rstrip("/")
    if root.endswith("/v1"):
        root = root[: -len("/v1")]
    return root + HEALTH_PATH


def build_serve_plan(
    args: argparse.Namespace,
    environ: Mapping[str, str] | None = None,
    which=shutil.which,
) -> tuple[str, str | None, dict[str, str]]:
    """``(base_url, served_model, compose_env)`` for the run.

    An endpoint from ``--base_url`` or the environment is used as given and no server is managed
    (``compose_env`` is ``{}``). Without one, a server is started only when this process can manage it
    (``--model`` given, docker and the compose file present); otherwise the run stops with a message
    that names the three ways to supply an endpoint. It never falls back to localhost on its own.
    """
    endpoint = resolve_endpoint(getattr(args, "base_url", None), environ)
    if endpoint:
        # No server is managed, but the eval still needs the served model name to
        # score against: the base model, or "patchproof" when an adapter is named.
        served_model = getattr(args, "served_name", None) or ("patchproof" if args.adapter else args.model)
        return endpoint[0], served_model, {}
    manageable, reason = can_manage_server(which)
    if not args.model or not manageable:
        problems = []
        if not args.model:
            problems.append("--model is not given")
        if not manageable:
            problems.append(f"no server can be started from here ({reason})")
        raise SystemExit(
            "no model endpoint: set PATCHPROOF_BASE_URL (http://host:port/v1) or VLLM_SERVER_URL "
            "(http://host:port), or pass --base_url. The eval never assumes localhost. "
            f"Cannot start a server instead: {'; '.join(problems)}."
        )
    env = compose_env(
        args.model,
        adapter=args.adapter,
        gpus=args.vllm_gpus,
        tp=args.vllm_tp,
        gpu_mem=args.vllm_gpu_mem,
        port=args.vllm_port,
        extra_args=args.vllm_extra_args,
    )
    served_model = getattr(args, "served_name", None) or ("patchproof" if args.adapter else args.model)
    return f"http://localhost:{args.vllm_port}/v1", served_model, env


def listed_models(base_url: str, *, timeout: float = 15.0, opener=None) -> list[str]:
    """The model ids ``GET <base_url>/models`` lists (the OpenAI-compatible endpoint vLLM serves)."""
    # A server started with --api-key refuses the list without it: its key as VLLM_API_KEY, else the placeholder.
    request = urllib.request.Request(
        base_url.rstrip("/") + "/models",
        headers={"Authorization": f"Bearer {os.environ.get('VLLM_API_KEY') or 'EMPTY'}"},
    )
    with (opener or urllib.request).urlopen(request, timeout=timeout) as response:
        payload = json.loads(response.read().decode("utf-8"))
    return [entry["id"] for entry in payload.get("data", []) if isinstance(entry, dict) and "id" in entry]


def check_served_model(base_url: str, served_model: str | None, *, timeout: float = 15.0, opener=None) -> None:
    """Stop the run unless the endpoint lists ``served_model`` (K5 #52).

    A wrong served name (a LoRA served under another name, a base-model id the server renamed) answers every
    request with a 404. The eval would then score 0.000 for a model that never ran. ``/health`` cannot tell:
    it only says the server is up. No fallback and no guess: say which names the endpoint offers.
    """
    try:
        models = listed_models(base_url, timeout=timeout, opener=opener)
    except (urllib.error.URLError, OSError, ValueError, KeyError) as error:
        raise SystemExit(
            f"cannot list the models served at {base_url}/models ({type(error).__name__}: {error}); "
            "check the endpoint (it must end in /v1) before scoring"
        ) from error
    if served_model not in models:
        raise SystemExit(
            f"the endpoint {base_url} does not serve a model named {served_model!r} (it lists {models or 'none'}); "
            "every request would fail. Pass --model with a listed name, or --served_name for the name a "
            "LoRA adapter is served under."
        )
