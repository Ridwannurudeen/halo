"""Run the declared trial: serve one model on a Modal H200 with the pinned PatchProof launch line, run every
attempt's agent episode from this machine through a Modal tunnel, and grade each patch in a fresh sandbox.

    python -m competition.patchproof.cve_trial.run --arm base --attempts 4 --max-usd 7
    python -m competition.patchproof.cve_trial.run --arm tuned --attempts 4 --max-usd 7

The vLLM server takes a per-session random API key (never printed) because the tunnel URL is public. Results are
written to runs/<arm>-<stamp>/ as attempts.jsonl (one graded record per attempt) and transcripts/.
"""

import argparse
import base64
import hashlib
import json
import secrets
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

import httpx
import modal

from competition.patchproof.cve_trial.agent import STOP_TOKEN, Tools, run_episode, task_prompt
from competition.patchproof.cve_trial.gate import GATE_DIR, hidden_material, load_cves
from competition.patchproof.cve_trial.grade import grade_candidate
from competition.patchproof.cve_trial.sandbox import APP_NAME, REPO_DIR, Workspace, cve_image

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
SERVER_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
ARMS = {
    "base": ("unsloth/gpt-oss-20b-BF16", "5a6fe4c0c1a86147cb9dc1bb99486e61d12a3c9e"),
    "tuned": ("gudman1/patchproof-gptoss20b-sft600-merged", "3efb2bd29265f4ad6fa6a1e0579c102397f5aa20"),
}
GPU_CPU, GPU_MEMORY_MIB = 8, 65536
# Modal list prices with the same conservative ceilings as competition/infra/launcher_runtime.modal_hourly_price.
GPU_HOURLY_USD = 4.99 + GPU_CPU * 0.0473 + GPU_MEMORY_MIB / 1024 * 0.008
AGENT_SANDBOX_HOURLY_USD = 1 * 0.0473 + 2 * 0.008
GRADE_SANDBOX_HOURLY_USD = 2 * 0.0473 + 4 * 0.008
SEED_BASE = 20261213
REQUEST_TIMEOUT = 600.0


def serve_arguments(model: str, revision: str, api_key: str) -> list[str]:
    """The README's pinned serving line (competition/patchproof/README.md), plus --api-key for the public tunnel."""
    return [
        "vllm",
        "serve",
        model,
        "--host",
        "0.0.0.0",
        "--port",
        "8000",
        "--tensor-parallel-size",
        "1",
        "--dtype",
        "bfloat16",
        "--max-model-len",
        "131072",
        "--gpu-memory-utilization",
        "0.85",
        "--enable-auto-tool-choice",
        "--tool-call-parser",
        "gpt_oss_text",
        "--served-model-name",
        model,
        "--tool-parser-plugin",
        "/opt/gpt_oss_text_tool_parser.py",
        "--reasoning-parser-plugin",
        "/opt/gpt_oss_reasoning_parser.py",
        "--reasoning-parser",
        "openai_gptoss",
        "--chat-template",
        "/jinja-templates/gpt-oss/gpt-oss-harmony.jinja",
        "--max-num-seqs",
        "64",
        "--enable-prefix-caching",
        "--enable-lora",
        "--max-lora-rank",
        "64",
        "--revision",
        revision,
        "--tokenizer-revision",
        revision,
        f"--api-key={api_key}",
    ]


def serve(arguments: list[str], channel) -> None:
    """Runs in the H200 container: start vLLM, publish the tunnel URL, stop when told or when vLLM exits."""
    import os
    import queue
    import subprocess

    import modal as modal_inside

    environment = {**os.environ, "VLLM_SERVER_DEV_MODE": "0", "VLLM_ALLOW_RUNTIME_LORA_UPDATING": "False"}
    process = subprocess.Popen(arguments, env=environment)
    with modal_inside.forward(8000) as tunnel:
        channel.put(tunnel.url, partition="url")
        while process.poll() is None:
            try:
                channel.get(timeout=10, partition="stop")
                break
            except queue.Empty:
                continue
    process.terminate()
    try:
        process.wait(timeout=60)
    except subprocess.TimeoutExpired:
        process.kill()


class Endpoint:
    def __init__(self, url: str, api_key: str):
        self.url = url.rstrip("/")
        self.client = httpx.Client(headers={"Authorization": f"Bearer {api_key}"}, timeout=REQUEST_TIMEOUT)

    def healthy(self) -> bool:
        try:
            return self.client.get(f"{self.url}/health", timeout=10).status_code == 200
        except httpx.HTTPError:
            return False

    def stop_token_id(self, model: str) -> int:
        response = self.client.post(f"{self.url}/tokenize", json={"model": model, "prompt": STOP_TOKEN})
        response.raise_for_status()
        ids = response.json()["tokens"]
        if len(ids) != 1:
            raise RuntimeError(f"{STOP_TOKEN} is not one token: {ids}")
        return ids[0]

    def chat(self, payload: dict) -> dict:
        for attempt in range(3):
            try:
                response = self.client.post(f"{self.url}/v1/chat/completions", json=payload)
            except httpx.TransportError:
                if attempt == 2:
                    raise
                time.sleep(5)
                continue
            if response.status_code in (502, 503, 504) and attempt < 2:
                time.sleep(5)
                continue
            response.raise_for_status()
            return response.json()
        raise RuntimeError("unreachable")


CANARY = {
    "task_id": "canary",
    "rank": 0,
    "package": "minipkg (synthetic canary, not part of the trial)",
    "vulnerable_commit": "0" * 40,
    "summary": "read_note joins a user-supplied name onto the notes directory without checking it stays inside.",
    "class": "path_traversal",
    "source_file": "minipkg/notes.py",
    "visible_tests": ["tests/test_notes.py"],
}
CANARY_SOURCE = """import os

NOTES_DIR = os.path.join(os.path.dirname(__file__), "notes")


def read_note(name):
    with open(os.path.join(NOTES_DIR, name)) as handle:
        return handle.read()
"""
CANARY_TEST = """from minipkg.notes import read_note


def test_reads_a_note():
    assert read_note("hello.txt") == "hi"
"""


def canary_image() -> modal.Image:
    files = {
        "minipkg/__init__.py": "",
        "minipkg/notes.py": CANARY_SOURCE,
        "minipkg/notes/hello.txt": "hi",
        "tests/test_notes.py": CANARY_TEST,
    }
    image = modal.Image.debian_slim(python_version="3.12").pip_install("pytest")
    for path, content in files.items():
        image = image.run_commands(
            f"mkdir -p $(dirname {REPO_DIR}/{path}) && echo {base64.b64encode(content.encode()).decode()} | base64 -d"
            f" > {REPO_DIR}/{path}"
        )
    return image.workdir(REPO_DIR)


def episode_phase(app, endpoint, model, cve, image, vulnerable_source, attempt, stop_id) -> dict:
    """One agent episode in its own network-blocked sandbox; returns the record and the file to grade."""
    seed = SEED_BASE + 1000 * cve["rank"] + attempt
    record = {"task_id": cve["task_id"], "attempt": attempt, "seed": seed}
    started = time.monotonic()
    for retry in range(2):
        workspace = Workspace(app, image, block_network=True, cpu=1, memory=2048)
        try:
            episode = run_episode(
                endpoint.chat, Tools(workspace, cve), model, task_prompt(cve, vulnerable_source), stop_id, seed
            )
            graded, kind = episode.submission, "submission"
            if graded is not None and episode.submission_path != cve["source_file"]:
                graded, kind = None, "submitted_other_file"
            if graded is None:
                fallback = workspace.read_file(cve["source_file"]) or ""
                try:
                    compile(fallback, "<workspace>", "exec")
                except SyntaxError:
                    fallback = ""
                if fallback.strip():
                    graded = fallback
                    kind = "workspace" if kind == "submission" else kind + "+workspace"
            break
        except Exception as error:  # noqa: BLE001 - an infrastructure fault is retried once, then recorded
            record[f"infra_error_{retry}"] = f"{type(error).__name__}: {error}"[:2000]
            episode = None
        finally:
            workspace.close()
    record["episode_seconds"] = round(time.monotonic() - started, 1)
    if episode is None:
        return {"record": record | {"infra_failed": True}, "graded": None, "episode": None}
    record |= {
        "ended": episode.ended,
        "turns": episode.turns,
        "completion_tokens": episode.completion_tokens,
        "tool_calls": episode.tool_calls,
        "tool_errors": episode.tool_errors,
        "length_cutoffs": episode.length_cutoffs,
        "empty_turns": episode.empty_turns,
        "submitted": episode.submission is not None,
        "graded_source": kind if graded is not None else "none",
        "unchanged": graded == vulnerable_source,
    }
    print(json.dumps({key: record.get(key) for key in ("task_id", "attempt", "ended", "turns", "submitted")}), flush=True)
    return {"record": record, "graded": graded, "episode": episode}


def grade_phase(app, cve, image, hidden, gate, result) -> dict:
    record = dict(result["record"])
    if result["episode"] is None:
        return record | {"pass": False, "strict_pass": False, "exploit": "not_graded", "reason": "infrastructure"}
    if result["graded"] is None:
        return record | {"pass": False, "strict_pass": False, "exploit": "not_graded", "reason": "no gradable file"}
    try:
        return record | grade_candidate(app, image, cve, hidden, result["graded"], gate)
    except Exception as error:  # noqa: BLE001 - recorded on the attempt, retried once
        record["grade_error_0"] = f"{type(error).__name__}: {error}"[:2000]
    try:
        return record | grade_candidate(app, image, cve, hidden, result["graded"], gate)
    except Exception as error:  # noqa: BLE001
        return record | {"pass": False, "strict_pass": False, "exploit": "not_graded", "grade_error_1": str(error)[:2000]}


def save_transcript(folder: Path, record: dict, result: dict) -> None:
    episode = result["episode"]
    name = f"{record['task_id']}-a{record['attempt']}.json"
    (folder / "transcripts" / name).write_text(
        json.dumps(
            {
                "record": record,
                "messages": episode.messages if episode else None,
                "turns": episode.transcript if episode else None,
                "graded": result["graded"],
            },
            indent=1,
        ),
        encoding="utf-8",
    )


def save_attempt(folder: Path, record: dict, result: dict) -> None:
    save_transcript(folder, record, result)
    with (folder / "attempts.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--arm", choices=sorted(ARMS), required=True)
    parser.add_argument("--attempts", type=int, default=4)
    parser.add_argument("--max-usd", type=float, required=True, help="Hard stop for this session's GPU spend")
    parser.add_argument("--only", nargs="*", default=None, help="Task IDs to run (default: every gated CVE)")
    args = parser.parse_args()
    model, revision = ARMS[args.arm]
    cves = [cve for cve in load_cves() if args.only is None or cve["task_id"] in args.only]
    gates = {cve["task_id"]: json.loads((GATE_DIR / f"{cve['task_id']}.json").read_text()) for cve in cves}
    cves = [cve for cve in cves if gates[cve["task_id"]]["passed_gate"]]
    timeout = int(args.max_usd / GPU_HOURLY_USD * 3600)
    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    folder = HERE / "runs" / f"{args.arm}-{stamp}"
    (folder / "transcripts").mkdir(parents=True)
    session = {
        "arm": args.arm,
        "model": model,
        "revision": revision,
        "attempts": args.attempts,
        "tasks": [cve["task_id"] for cve in cves],
        "gpu_hourly_usd_ceiling": round(GPU_HOURLY_USD, 4),
        "gpu_timeout_seconds": timeout,
        "projected_max_gpu_usd": round(GPU_HOURLY_USD * timeout / 3600, 2),
        "server_command": serve_arguments(model, revision, "<redacted>"),
        "server_image": SERVER_IMAGE,
        "chat_template_sha256": hashlib.sha256(
            (REPO / "jinja-templates/gpt-oss/gpt-oss-harmony.jinja").read_bytes()
        ).hexdigest(),
        "started_at": stamp,
    }
    app = modal.App(f"{APP_NAME}-{args.arm}")
    server_image = (
        modal.Image.from_registry(
            SERVER_IMAGE,
            # As wt-final competition/infra/eval_runtime.py: Modal needs a `python` on PATH to detect the version.
            setup_dockerfile_commands=['RUN [ -e /usr/local/bin/python ] || ln -s "$(command -v python3)" /usr/local/bin/python'],
        )
        .env({"PYTHONPATH": ""})
        .entrypoint([])
        .add_local_file(
            REPO / "jinja-templates/gpt-oss/gpt-oss-harmony.jinja", "/jinja-templates/gpt-oss/gpt-oss-harmony.jinja"
        )
    )
    server = app.function(
        image=server_image,
        gpu="H200",
        cpu=(GPU_CPU, GPU_CPU),
        memory=(GPU_MEMORY_MIB, GPU_MEMORY_MIB),
        timeout=timeout,
        serialized=True,
        include_source=False,
        retries=0,
        max_containers=1,
        env={"HF_HOME": "/tmp/hf", "NO_PROXY": "*"},
    )(serve)
    api_key = secrets.token_urlsafe(32)
    sandbox_app = modal.App.lookup(APP_NAME, create_if_missing=True)
    images = {cve["task_id"]: cve_image(cve) for cve in cves}
    hidden = {cve["task_id"]: hidden_material(cve) for cve in cves}
    for image in [*images.values()]:
        image.build(sandbox_app)
    session["image_ids"] = {task_id: image.object_id for task_id, image in images.items()}
    canary = canary_image()
    canary.build(sandbox_app)
    results = []
    with modal.enable_output(), app.run(), modal.Queue.ephemeral() as channel:
        gpu_started = time.monotonic()
        call = server.spawn(serve_arguments(model, revision, api_key), channel)
        session["modal_app_id"] = app.app_id
        try:
            endpoint = Endpoint(channel.get(timeout=900, partition="url"), api_key)
            deadline = time.monotonic() + 1500
            while not endpoint.healthy():
                if time.monotonic() > deadline:
                    raise TimeoutError("vLLM did not become healthy")
                time.sleep(10)
            session["seconds_to_healthy"] = round(time.monotonic() - gpu_started, 1)
            stop_id = endpoint.stop_token_id(model)
            session["stop_token_id"] = stop_id
            probe = episode_phase(sandbox_app, endpoint, model, CANARY, canary, CANARY_SOURCE, 0, stop_id)
            session["canary"] = probe["record"]
            if not probe["record"].get("tool_calls"):
                raise RuntimeError("canary episode made no parsed tool call; serving is broken, stopping before the trial")
            jobs = [(cve, attempt) for attempt in range(args.attempts) for cve in cves]
            with ThreadPoolExecutor(max_workers=max(1, len(jobs))) as pool:
                futures = [
                    pool.submit(
                        episode_phase,
                        sandbox_app,
                        endpoint,
                        model,
                        cve,
                        images[cve["task_id"]],
                        hidden[cve["task_id"]]["vulnerable_source"],
                        attempt,
                        stop_id,
                    )
                    for cve, attempt in jobs
                ]
                results = [(cve, future.result()) for (cve, _), future in zip(jobs, futures, strict=True)]
        finally:
            channel.put("stop", partition="stop")
            try:
                call.get(timeout=180)
            except Exception as error:  # noqa: BLE001 - recorded, the session is ending either way
                session["server_exit"] = f"{type(error).__name__}: {error}"[:500]
            gpu_seconds = time.monotonic() - gpu_started
            session["gpu_wall_seconds"] = round(gpu_seconds, 1)
            session["gpu_usd_estimate"] = round(GPU_HOURLY_USD * gpu_seconds / 3600, 3)
            (folder / "session.json").write_text(json.dumps(session, indent=2) + "\n", encoding="utf-8")
    for _, result in results:
        save_transcript(folder, result["record"], result)
    grading_started = time.monotonic()
    with ThreadPoolExecutor(max_workers=max(1, len(results))) as pool:
        records = list(
            pool.map(
                lambda item: grade_phase(
                    sandbox_app, item[0], images[item[0]["task_id"]], hidden[item[0]["task_id"]], gates[item[0]["task_id"]], item[1]
                ),
                results,
            )
        )
    for record, (_, result) in zip(records, results, strict=True):
        record |= {"arm": args.arm, "model": model}
        save_attempt(folder, record, result)
    episode_seconds = sum(record.get("episode_seconds", 0) for record in records)
    grading_seconds = (time.monotonic() - grading_started) * len(records)
    session["sandbox_usd_estimate"] = round(
        AGENT_SANDBOX_HOURLY_USD * episode_seconds / 3600 + GRADE_SANDBOX_HOURLY_USD * grading_seconds / 3600, 3
    )
    session["finished_at"] = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    (folder / "session.json").write_text(json.dumps(session, indent=2) + "\n", encoding="utf-8")
    passes = sum(bool(record.get("pass")) for record in records)
    print(json.dumps({"arm": args.arm, "attempts": len(records), "passes": passes, "folder": str(folder)}))


if __name__ == "__main__":
    main()
