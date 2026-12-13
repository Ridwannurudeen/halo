"""Fresh judged items must validate fast enough for the judges' 30-minute rerun (6 runs, 240 s each).

Validation runs the trusted hidden checks in the grading process; the crypto checks do real CPU work there
(forgeries, key searches). A thread pool serialised that work on the GIL: 40 tasks took 300-530 s at 32 jobs
on a 32-CPU node and dropped tasks on timeouts. Worker processes scale with the CPUs instead.
"""

import os
import shutil
import sys
import time

import pytest

from competition.patchproof import generate
from competition.patchproof.eval_patchproof import build_fresh_subset
from competition.patchproof.generator import build_templates, to_task, validate_task

pytestmark = pytest.mark.cpu

needs_bwrap = pytest.mark.skipif(
    sys.platform != "linux" or shutil.which("bwrap") is None, reason="the budget is measured under bubblewrap"
)


def test_validate_all_matches_serial_validation():
    tasks = [to_task(template, index) for index, template in enumerate(build_templates(["sql_injection"], 3, 7))]
    tasks[1] = {**tasks[1], "reference_fix": tasks[1]["vulnerable_source"]}
    kept, summary = generate.validate_all(tasks, jobs=3, backend="unsafe-local")
    serial = [task for task in tasks if validate_task(task, "unsafe-local")["valid"]]
    assert [task["task_id"] for task in kept] == sorted(task["task_id"] for task in serial)
    assert tasks[1]["task_id"] in summary["dropped_tasks"]


@needs_bwrap
@pytest.mark.skipif((os.cpu_count() or 1) < 16, reason="the budget assumes a node with at least 16 CPUs")
@pytest.mark.skipif(
    os.environ.get("PATCHPROOF_TIMING") != "1",
    reason="wall-clock check for a quiet node (the clean-checkout rerun check); set PATCHPROOF_TIMING=1",
)
def test_judged_fresh_subset_builds_within_its_share_of_the_run_budget(tmp_path, cached_dataset):
    published = cached_dataset(generate.PUBLISHED_SEALED)
    started = time.monotonic()
    result = build_fresh_subset(
        20270101, tmp_path, 6, jobs=min(32, os.cpu_count() or 1), backend="bubblewrap", published=published
    )
    elapsed = time.monotonic() - started
    assert result["kept"] == 30
    assert elapsed < 60, f"fresh build took {elapsed:.0f} s; the 240 s run budget allows about 45 s"
