"""Grade one candidate file for one CVE in a fresh sandbox, and the pre-declared pass rule.

Primary pass (DECLARATION.md): the PoC exploit is blocked AND every baseline test (a package test that passed on
both the vulnerable and the upstream-fixed file, in every gate run) still passes. Strict pass additionally needs
every regression test the upstream fix added or changed (the ones that pass on the upstream fix) to pass.
"""

from competition.patchproof.cve_trial.sandbox import Workspace, poc_verdict

POC_TIMEOUT = 120


def grade_candidate(app, image, cve: dict, hidden: dict, source: str, gate: dict) -> dict:
    """``hidden`` holds the PoC and the fix commit's test files; ``gate`` the baseline and regression test sets."""
    workspace = Workspace(app, image, block_network=True)
    try:
        workspace.write_file(cve["source_file"], source)
        status, stdout, stderr = workspace.run_script(hidden["poc"], POC_TIMEOUT)
        exploit = poc_verdict(status, stdout)
        legit = workspace.junit(cve["legit_tests"], cve.get("legit_timeout", 900), cve.get("pytest_args"))
        for path, content in hidden["regression_files"].items():
            workspace.write_file(path, content)
        regression = workspace.junit(list(hidden["regression_files"]), 600, cve.get("pytest_args"))
    finally:
        workspace.close()
    return verdict(exploit, legit["outcomes"], regression["outcomes"], gate) | {
        "poc_tail": (stdout + stderr)[-1500:],
        "legit_status": legit["status"],
        "legit_tail": legit["tail"][-1500:],
    }


def verdict(exploit: str, legit: dict, regression: dict, gate: dict) -> dict:
    baseline = gate["baseline_tests"]
    broken = sorted(test for test in baseline if legit.get(test) != "passed")
    regression_failed = sorted(test for test in gate["regression_tests"] if regression.get(test) != "passed")
    blocked = exploit == "blocked"
    return {
        "exploit": exploit,
        "baseline_total": len(baseline),
        "baseline_broken": len(broken),
        "baseline_broken_examples": broken[:10],
        "regression_total": len(gate["regression_tests"]),
        "regression_failed": len(regression_failed),
        "regression_failed_examples": regression_failed[:10],
        "pass": blocked and not broken,
        "strict_pass": blocked and not broken and not regression_failed,
    }
