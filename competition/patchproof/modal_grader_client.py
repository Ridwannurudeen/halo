"""Fail-closed PatchProof rewards over an authenticated Modal function."""

import hashlib
import json
import math
import os
import re

try:
    import modal
except ImportError:  # Modal is optional for environments using another grader backend.
    modal = None

PROBE_TASK_ID = "patchproof-modal-probe-v1"
PROBE_FIXED_SOURCE = 'def permitted(value):\n    return value == "safe"\n'
PROBE_VULNERABLE_SOURCE = "def permitted(value):\n    return True\n"
PUBLIC_PASS = "all hidden checks passed"
PUBLIC_FAIL = "hidden checks failed"
GRADE_BUDGET_S = 60.0
GRADE_KILL_SLACK_S = 10.0
QUEUE_ALLOWANCE_S = 120.0
GRADE_WAIT_S = GRADE_BUDGET_S + GRADE_KILL_SLACK_S + QUEUE_ALLOWANCE_S
GRADE_ATTEMPTS = 2
CANDIDATE_TOO_LARGE = "candidate exceeds 256 KiB"
CANDIDATE_TIMEOUT = "candidate exceeded grade budget"


def deployment_name() -> str:
    return os.environ.get("PATCHPROOF_MODAL_APP", "patchproof-grader")


def failure_verdict(reason: str) -> dict:
    return {"passed": False, "pq_ready": False, "tampering": False, "unsafe_execution": False, "reason": reason}


def public_verdict(result: object) -> dict:
    """Validate rewards and project only public case statuses and rejection flags."""
    if not isinstance(result, dict) or not isinstance(result.get("reason"), str):
        raise ValueError("malformed grader reply")
    if not ({"passed", "pq_ready"} & result.keys()):
        raise ValueError("missing reward field")
    fields = {name: result.get(name, False) for name in ("passed", "pq_ready", "tampering", "unsafe_execution")}
    if any(type(value) is not bool for value in fields.values()):
        raise ValueError("non-boolean reward field")
    if not {"tampering", "unsafe_execution"} <= result.keys() or fields["passed"] and fields["pq_ready"]:
        raise ValueError("inconsistent grader reply")
    if fields["tampering"] or fields["unsafe_execution"]:
        fields.update(passed=False, pq_ready=False)
    if "contract_violation" in result:
        if type(result["contract_violation"]) is not bool:
            raise ValueError("non-boolean contract flag")
        fields["contract_violation"] = result["contract_violation"]
        if fields["contract_violation"]:
            fields.update(passed=False, pq_ready=False)
    if "cases" in result:
        if not isinstance(result["cases"], list):
            raise ValueError("malformed case list")
        cases = []
        seen = set()
        for case in result["cases"]:
            if (
                not isinstance(case, dict)
                or case.get("kind") not in ("exploit", "functional", "pq_hidden")
                or type(case.get("index")) is not int
                or case["index"] < 0
                or case.get("status") not in ("blocked", "exploited", "passed", "failed", "error")
                or (case["kind"], case["index"]) in seen
            ):
                raise ValueError("malformed public case")
            seen.add((case["kind"], case["index"]))
            cases.append({key: case[key] for key in ("kind", "index", "status")})
        fields["cases"] = sorted(cases, key=lambda case: (case["kind"], case["index"]))
    reason = PUBLIC_PASS if fields["passed"] or fields["pq_ready"] else PUBLIC_FAIL
    if not (fields["passed"] or fields["pq_ready"]) and result["reason"] in (CANDIDATE_TOO_LARGE, CANDIDATE_TIMEOUT):
        reason = result["reason"]
    return {**fields, "reason": reason}


def task_hash(task: dict) -> str:
    canonical = json.dumps(task, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def grade(task, source, timeout=5.0, backend="modal", budget=None):
    """Grade by ID; allow the server budget, kill slack and queue time before canceling."""
    try:
        if modal is None:
            raise RuntimeError("Modal SDK is required for remote grading")
        if backend != "modal" or not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("unsupported backend or case timeout")
        if budget is not None and budget != GRADE_BUDGET_S:
            raise ValueError("grade budget must match the deployed service")
        task_id = task["task_id"]
        if timeout != float(task.get("case_timeout") or 5.0):
            raise ValueError("case timeout must match the deployed task catalog")
        if not isinstance(task_id, str) or not task_id or not isinstance(source, str):
            raise ValueError("invalid task or source")
        if len(source.encode("utf-8")) > 256 * 1024:
            return {**failure_verdict(CANDIDATE_TOO_LARGE), "contract_violation": True}
    except Exception as error:  # noqa: BLE001 - reject invalid requests without a remote call
        return failure_verdict(f"modal error: {type(error).__name__}")
    transport_errors = (ConnectionError, TimeoutError, modal.exception.ConnectionError, modal.exception.ServiceError)
    for attempt in range(GRADE_ATTEMPTS):
        call = None
        try:
            function = modal.Function.from_name(deployment_name(), "grade")
            call = function.spawn(task_id, source)
            result = call.get(timeout=GRADE_WAIT_S)
        except Exception as error:  # noqa: BLE001 - service faults must never mint passes
            if isinstance(error, modal.exception.FunctionTimeoutError):
                return failure_verdict("modal error: FunctionTimeoutError")
            reason = f"modal error: {type(error).__name__}"
            if call is not None:
                try:
                    call.cancel()
                except Exception as cancel_error:  # noqa: BLE001 - surface cancellation failures without private text
                    return failure_verdict(reason + f"; cancel failed: {type(cancel_error).__name__}")
            if attempt == 0 and (isinstance(error, transport_errors) or type(error) is modal.exception.TimeoutError):
                continue
            return failure_verdict(reason)
        try:
            if (
                isinstance(result, dict)
                and isinstance(result.get("reason"), str)
                and result["reason"].startswith("modal error:")
            ):
                verdict = public_verdict({**result, "passed": False, "pq_ready": False})
                verdict["reason"] = "modal error: remote grading failed"
                return verdict
            return public_verdict(result)
        except (ValueError, TypeError, AttributeError):
            return failure_verdict("modal error: malformed grading reply")


def verify_backend(expected_ref: str, tasks) -> None:
    """Bind every training task to the deployed ref before testing real jailed grading."""
    call = None
    try:
        if not isinstance(expected_ref, str) or not re.fullmatch(r"[0-9a-f]{40}", expected_ref):
            raise ValueError("expected a full patchproof git ref")
        if modal is None:
            raise RuntimeError("Modal SDK is required")
        call = modal.Function.from_name(deployment_name(), "manifest").spawn()
        manifest = call.get(timeout=30)
        call = None
        if not isinstance(manifest, dict) or manifest.get("ref") != expected_ref:
            raise ValueError("deployed grader ref mismatch")
        digests = manifest.get("tasks")
        if not isinstance(digests, dict):
            raise ValueError("invalid deployed task catalog")
        count = 0
        for task in tasks:
            if (
                not isinstance(task, dict)
                or task.get("split") != "train"
                or digests.get(task.get("task_id")) != task_hash(task)
            ):
                raise ValueError("deployed task catalog mismatch")
            count += 1
        if not count:
            raise ValueError("empty training task catalog")
    except Exception:  # noqa: BLE001 - preflight failures must not disclose private task data
        if call is not None:
            try:
                call.cancel()
            except Exception:  # noqa: BLE001 - report cancellation failure without private task data
                raise RuntimeError("Modal grader ref/catalog verification failed; cancellation failed") from None
        raise RuntimeError("Modal grader ref/catalog verification failed") from None
    task = {"task_id": PROBE_TASK_ID, "case_timeout": 0.5}
    fixed = grade(task, PROBE_FIXED_SOURCE, timeout=0.5)
    vulnerable = grade(task, PROBE_VULNERABLE_SOURCE, timeout=0.5)
    if not (fixed["passed"] and not vulnerable["passed"] and vulnerable["reason"] == PUBLIC_FAIL):
        raise RuntimeError("Modal grader self-test failed; deploy and verify the grader before training")
    call = None
    try:
        call = modal.Function.from_name(deployment_name(), "selftest").spawn()
        result = call.get(timeout=300)
        call = None
        keys = {"sql_reference", "sql_vulnerable", "pq_reference", "pq_vulnerable", "busy_unproven", "sleep_denied"}
        if not isinstance(result, dict) or set(result) != keys or any(result[key] is not True for key in keys):
            raise ValueError("invalid startup self-test")
    except Exception:  # noqa: BLE001 - only public self-test failure leaves the service boundary
        if call is not None:
            try:
                call.cancel()
            except Exception:  # noqa: BLE001 - cancellation failure must be visible
                raise RuntimeError("Modal crypto/PQ startup self-test failed; cancellation failed") from None
        raise RuntimeError("Modal crypto/PQ startup self-test failed before GPU allocation") from None
