"""Pre-model-call text-overlap check between the gated CVEs' code and the tuned model's training data.

Run from the worktree root (needs ../patchproof-sft and ../wt-final): prints aggregate counts only.
"""

import json
import random
import re
import subprocess
from pathlib import Path

from competition.patchproof.cve_trial.gate import load_cves, raw_file

HC = Path("..").resolve()
SFT = [HC / "patchproof-sft/fix/train_fix.jsonl", HC / "patchproof-sft/replay.jsonl", HC / "patchproof-sft/replay_v2.jsonl"]
TASKS = ("train-grpo.jsonl", "train-grpo-mixed.jsonl", "train-pq.jsonl", "harvest-protected.jsonl")


def unescape(text: str) -> str:
    return text.lower().replace("\\n", "\n").replace('\\"', '"')


def main() -> None:
    corpus = {path.name: path.read_text(encoding="utf-8", errors="replace") for path in SFT}
    for name in TASKS:
        corpus[name] = subprocess.run(
            ["git", "-C", str(HC / "wt-final"), "show", f"7a6a6534^:competition/patchproof/data/{name}"],
            capture_output=True, text=True, encoding="utf-8", errors="replace", check=True,
        ).stdout  # fmt: skip
    print({name: len(text) for name, text in corpus.items()})
    low = unescape("\n".join(corpus.values()))
    for cve in load_cves():
        if cve.get("not_fix_reason"):
            continue
        vuln = raw_file(cve["repo"], cve["source_file"], cve["vulnerable_commit"])
        fixed = raw_file(cve["repo"], cve["source_file"], cve["fix_commit"])
        lines = [line.strip() for line in vuln.splitlines() if len(line.strip()) >= 40]
        added = [line.strip() for line in fixed.splitlines() if len(line.strip()) >= 40 and line.strip() not in vuln]
        names = sorted(set(re.findall(r"^\s*(?:def|class)\s+(\w{6,})", vuln, re.M)))
        print(
            cve["task_id"],
            f"vulnerable long lines {sum(line.lower() in low for line in lines)}/{len(lines)}",
            f"fix-added long lines {sum(line.lower() in low for line in added)}/{len(added)}",
            "names found:", [n for n in names if re.search(r"\b" + re.escape(n.lower()) + r"\b", low)],
        )  # fmt: skip
    # Positive control: code lines taken from training rows must be found by the same matching.
    rows = SFT[0].read_text(encoding="utf-8").splitlines()
    sft_low = unescape(corpus[SFT[0].name])
    random.seed(0)
    found = tried = 0
    for row in random.sample(rows, 20):
        lines = [
            line.strip()
            for message in json.loads(row).get("messages") or []
            if isinstance(message.get("content"), str)
            for line in message["content"].splitlines()
            if len(line.strip()) >= 40 and ("def " in line or "return " in line)
        ]
        if lines:
            tried += 1
            found += lines[0].lower() in sft_low
    print(f"positive control: found {found} of {tried}")


if __name__ == "__main__":
    main()
