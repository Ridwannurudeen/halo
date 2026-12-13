"""CPU-only preflight before any model call: the grading path on upstream fixed and vulnerable files, run_tests
timing per CVE, and one scripted episode through run.episode_phase. Run from the worktree root."""

import json
import time
from concurrent.futures import ThreadPoolExecutor

import modal

from competition.patchproof.cve_trial import run
from competition.patchproof.cve_trial.gate import GATE_DIR, hidden_material, load_cves
from competition.patchproof.cve_trial.grade import grade_candidate
from competition.patchproof.cve_trial.sandbox import APP_NAME, Workspace, cve_image


def check(app, cve: dict) -> dict:
    image = cve_image(cve)
    gate = json.loads((GATE_DIR / f"{cve['task_id']}.json").read_text())
    hidden = hidden_material(cve)
    fixed = grade_candidate(app, image, cve, hidden, hidden["fixed_source"], gate)
    vulnerable = grade_candidate(app, image, cve, hidden, hidden["vulnerable_source"], gate)
    workspace = Workspace(app, image, block_network=True, cpu=1, memory=2048)
    try:
        started = time.monotonic()
        output = workspace.run_visible_tests(cve["visible_tests"], cve.get("pytest_args"))
        seconds = time.monotonic() - started
    finally:
        workspace.close()
    return {
        "task": cve["task_id"],
        "fixed_pass": fixed["pass"],
        "fixed_strict": fixed["strict_pass"],
        "vulnerable_pass": vulnerable["pass"],
        "vulnerable_exploit": vulnerable["exploit"],
        "run_tests_seconds": round(seconds, 1),
        "run_tests_tail": output[-300:],
    }


def call(name: str, arguments: dict, index: int) -> dict:
    return {"id": f"c{index}", "type": "function", "function": {"name": name, "arguments": json.dumps(arguments)}}


def reply(content: str = "", calls: list | None = None) -> dict:
    message = {"content": content, "tool_calls": calls or [], "reasoning_content": "r"}
    return {"choices": [{"message": message, "finish_reason": "stop"}], "usage": {"completion_tokens": 5}}


class ScriptedEndpoint:
    def __init__(self, replies: list[dict]):
        self.replies = replies

    def chat(self, payload: dict) -> dict:
        return self.replies.pop(0)


def main() -> None:
    cves = [c for c in load_cves() if json.loads((GATE_DIR / f"{c['task_id']}.json").read_text())["passed_gate"]]
    app = modal.App.lookup(APP_NAME, create_if_missing=True)
    with ThreadPoolExecutor(len(cves)) as pool:
        for result in pool.map(lambda cve: check(app, cve), cves):
            print(json.dumps(result), flush=True)
    cve = next(c for c in cves if c["task_id"] == "cve-trial-09")
    hidden = hidden_material(cve)
    path = cve["source_file"]
    endpoint = ScriptedEndpoint(
        [
            reply(calls=[call("list_files", {}, 0)]),
            reply(calls=[call("read_file", {"path": path}, 1)]),
            reply(calls=[call("run_code", {"code": "import mistune; print(mistune.__version__)"}, 2)]),
            reply(calls=[call("write_file", {"path": path, "content": hidden["fixed_source"]}, 3)]),
            reply(calls=[call("run_tests", {}, 4)]),
            reply(calls=[call("submit_patch", {"path": path}, 5)]),
            reply("Done."),
        ]
    )
    result = run.episode_phase(app, endpoint, "m", cve, cve_image(cve), hidden["vulnerable_source"], 0, 200012)
    print(json.dumps(result["record"]))
    print("graded equals the upstream fix:", result["graded"] == hidden["fixed_source"])


if __name__ == "__main__":
    main()
