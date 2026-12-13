"""Co-located evaluator dependencies and bounded, model-free startup checks."""

import shlex

import modal

from competition.infra.h200_workload import SANDBOX_PROBE
from competition.infra.launcher_runtime import SERVER_IMAGE

EVAL_PYTHON = "/usr/local/evalenv/bin/python"
PREFLIGHT_SECONDS = 120


def evaluator_image():
    snapshot = "import importlib.metadata as m,json; from pathlib import Path; import vllm; Path('/opt/vllm-base-versions.json').write_text(json.dumps({d.metadata['Name']: d.version for d in m.distributions()}, sort_keys=True)); print('Base vLLM import PASS')"
    verify = "import importlib.metadata as m,json; from pathlib import Path; import vllm; assert json.loads(Path('/opt/vllm-base-versions.json').read_text()) == {d.metadata['Name']: d.version for d in m.distributions()}; print('Base distributions unchanged; vLLM import PASS')"
    return (
        modal.Image.from_registry(
            SERVER_IMAGE,
            setup_dockerfile_commands=[
                'RUN [ -e /usr/local/bin/python ] || ln -s "$(command -v python3)" /usr/local/bin/python'
            ],
        )
        .env({"PYTHONPATH": ""})
        .entrypoint([])
        .apt_install("bubblewrap")
        .run_commands(
            "python -c " + shlex.quote(snapshot),
            "python -m venv --copies --system-site-packages /usr/local/evalenv",
            "/usr/local/evalenv/bin/python -m pip install ray==2.58.0 datasets==5.0.1 mcp==1.30.0 ddgs==9.10.0 ruamel.yaml==0.19.1 s3fs boto3 "
            "trl==1.14.2 peft==0.22.0 transformers==5.24.1 backoff==2.2.1 flash-linear-attention==0.6.0",
            "python -c " + shlex.quote(verify),
        )
        .apt_install("uidmap")
        .run_commands("usermod --add-subuids 165536-231071 --add-subgids 165536-231071 root")
    )


def runtime_preflight_code():
    checks = [
        ("SANDBOX_PROBE", [EVAL_PYTHON, "-c", SANDBOX_PROBE]),
        ("eval_patchproof.py --help", [EVAL_PYTHON, "competition/patchproof/eval_patchproof.py", "--help"]),
        ("import eval_env", [EVAL_PYTHON, "-c", "import scripts.environments.inference.eval_env"]),
        ("build_replay.py --help", [EVAL_PYTHON, "competition/patchproof/build_replay.py", "--help"]),
    ]
    return f"""
import subprocess
import time
_preflight_deadline = time.monotonic() + {PREFLIGHT_SECONDS}
for _label, _command in {checks!r}:
    print('PREFLIGHT ' + _label, flush=True)
    subprocess.run(_command, check=True, timeout=max(0.001, _preflight_deadline - time.monotonic()))
    print('PREFLIGHT PASS ' + _label, flush=True)
"""
