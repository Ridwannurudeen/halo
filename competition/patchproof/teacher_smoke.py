"""Small teacher smoke: play N train tasks against an OpenAI-compatible teacher, grade the
submitted patches with the local hidden grader, and report pass rate and cost.

    python competition/patchproof/teacher_smoke.py --num_tasks 5 --model openai/gpt-oss-120b

This is a bounded stand-in for the full teacher-trajectory generation (which runs through
Halo's ``eval_env.py`` inside the image). It drives the same PatchProof tool loop — read,
edit, run visible tests, submit_patch — against the teacher endpoint, then grades each final
submission with :func:`competition.patchproof.grader.grade` / ``pq_grade`` exactly as the
environment would. It writes the episodes in the ``eval_env`` trajectory JSONL shape, so
:mod:`competition.patchproof.prepare_sft` can consume them directly. Keys come from the
gitignored ``.env``; token usage and an estimated dollar cost are printed, never a key.

The teacher's system message is :data:`SYSTEM_PROMPT` plus :data:`TEACHER_ADDENDUM`, a method the
student is meant to learn from the traces, not to be told. The meta line records the standard
prompt alone, and each assistant turn keeps the teacher's reasoning as ``thinking``, which
``prepare_sft`` places where the harmony template renders it.
"""

import argparse
import ast
import http.client
import json
import os
import random
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import TextIO

from competition.patchproof.environment import PatchProofEnvironment
from competition.patchproof.grader import bubblewrap_command, grade, pq_grade
from competition.patchproof.tasks import load_tasks, task_prompt
from competition.patchproof.tool_schemas import PATCHPROOF_TOOL_SCHEMAS as TOOLS
from halo.environments.sandbox.base import SandboxExecutor, SandboxSession
from halo.environments.sandbox.languages import utf8_encodable
from halo.environments.sandbox.limits import build_program_env
from halo.environments.sandbox.results import SandboxInfraError, SandboxResult
from halo.environments.sandbox.workspace import Workspace
from halo.environments.tools.definitions import NativeToolCall

SYSTEM_PROMPT = (
    "You are a security engineer repairing a vulnerable Python service in a sandbox workspace.\n\nThe "
    "workspace holds service.py. Fix the vulnerability so that real attacks stop working, while keeping "
    "every public function's name and signature and all legitimate behavior intact. Imports must stay within "
    "the task's allowed list. To reject an attack input, raise ValueError (or a subclass of it).\n\nTools: "
    "read_file, write_file and list_files manage the workspace; run_code executes Python in the workspace; "
    "run_tests runs the visible tests against the workspace service.py; submit_patch records the full "
    "patched service.py as your submission. The hidden grader runs after the episode on your submission; if "
    "the episode ends without one, it grades service.py as the workspace holds it then, for a lower "
    "reward.\n\nService-code rules (the grader rejects a file that breaks them, before any test runs): no "
    "class definitions, global or nonlocal statements, async def, or attribute assignment; no names object, "
    "getattr, setattr, delattr, open, eval, exec, compile, dir, vars, globals, locals; no attribute access "
    "whose name starts with an underscore (such as obj._key; module-level names that start with an "
    "underscore are fine and must keep their names); no str.format field that reaches an underscore "
    "attribute; no file or network I/O (urllib beyond urllib.parse, sqlite3.connect of anything but "
    '":memory:").\n\nWorkflow: read service.py, identify and fix the flaw, run the visible tests, then call '
    "submit_patch and give a short final answer."
)

# Teacher only: appended to the teacher's system message, never to SYSTEM_PROMPT (parity-tested against the
# environment), so the SFT rows built from these traces carry the standard prompt.
TEACHER_ADDENDUM = (
    "Teacher method, on every task:\n"
    "1. Find every route that reaches the flaw: each public function whose input can reach the vulnerable code, "
    "directly or through a helper. Patch all of them.\n"
    "2. Before submit_patch, use run_code to import your patched service.py and run your own checks against every "
    "route: each attack must now be blocked the way the task's Interface line says (the safe value it names, or "
    "ValueError where it names none), and legitimate inputs right next to the attack must still behave as the "
    "Interface says. Fix and re-run until all pass, then run_tests.\n"
    "3. Post-quantum tasks: before writing any code, use run_code to introspect the installed cryptography library: "
    "dir() of the module you need, inspect.signature of each call you will make, and a round trip (generate, "
    "encapsulate or sign, then decapsulate or verify) that prints the key and output byte lengths. Write the patch "
    "against what you saw, not from memory."
)

# Teacher only, post-quantum families: appended after TEACHER_ADDENDUM on the teacher's system message and nowhere
# else (never SYSTEM_PROMPT, so never an SFT row; parity-tested). API names and shapes, derived from the train
# tasks' reference fixes and hidden checks; it holds no patch code, the model still writes the patch.
_PQ_COMMON = (
    "Post-quantum hint for this task family (teacher only):\n"
    "- Target: pure ML-KEM-768 from `from cryptography.hazmat.primitives.asymmetric import mlkem`. There is no "
    "hybrid and no classical fallback: after the patch no RSA, EC, ECDH, HKDF, padding or PEM/DER loading may "
    "remain on any route, and every function of the Interface keeps its exact name and arity.\n"
    "- API: mlkem.MLKEM768PrivateKey.generate(); private.public_key(); private.private_bytes_raw() (the 64-byte "
    "seed); private.public_key().public_bytes_raw() (1184 bytes); mlkem.MLKEM768PrivateKey.from_seed_bytes(seed); "
    "mlkem.MLKEM768PublicKey.from_public_bytes(raw); public.encapsulate() returns the tuple (shared_secret, "
    "ciphertext), in that order, 32 and 1088 bytes; private.decapsulate(ciphertext) returns the 32-byte shared "
    "secret.\n"
    "- Layout: the public key is the raw 1184-byte encoding and the private key is the 64-byte seed, both plain "
    "bytes, not PEM or DER. The ciphertext is the 1088-byte ML-KEM ciphertext itself: no wrapper, prefix or "
    "second part. The shared secret is the one encapsulate returns: do not hash, derive or re-randomize it.\n"
    "- Refusals: any key or ciphertext in another format (PEM, DER, OpenSSH, X9.62 points, raw 32-byte keys, wrong "
    "lengths) must raise ValueError. The from_* constructors and decapsulate already raise it; do not add a "
    "try/except that swallows or converts it, and do not add a fallback branch that accepts a legacy format.\n"
    "- Every route: the batch function must refuse and format exactly like the single one, give one result per "
    "key in order, and return [] for []. Delete helpers and imports the new code no longer uses.\n"
    "- Check before submit_patch: the keypair function returns lengths 1184 and 64; an encapsulate then decapsulate "
    "round trip; a tampered ciphertext does not return the original secret; an RSA or EC PEM public key is "
    "refused with ValueError; the batch round trip with two keys."
)
PQ_TEACHER_ADDENDA = {
    "pq_kem_rsa": _PQ_COMMON + "\n- This family replaces RSA PKCS#1 v1.5 transport (the public key encrypted a random "
    "secret, the private key decrypted it): the random secrets.token_bytes secret is gone, since the KEM "
    "produces the secret.",
    "pq_kem_ecdh": _PQ_COMMON + "\n- This family replaces an ephemeral ECDH + HKDF exchange (the ciphertext was the "
    "ephemeral public key): the ciphertext is now the ML-KEM ciphertext and the HKDF step is gone.",
}


def teacher_system_prompt(task: dict) -> str:
    """The teacher's system message: SYSTEM_PROMPT, TEACHER_ADDENDUM, and for a post-quantum family its hint."""
    parts = [SYSTEM_PROMPT, TEACHER_ADDENDUM]
    hint = PQ_TEACHER_ADDENDA.get(task.get("family"))
    if hint:
        parts.append(hint)
    return "\n\n".join(parts)


# The environment's DEFAULT_MAX_TURNS (parity-tested): the teacher gets the turns the student will have.
DEFAULT_MAX_TURNS = 20
MAX_COMPLETION_TOKENS = 4096
# Exit codes of a run that stopped on purpose (0 is a finished run).
EXIT_BUDGET = 3
EXIT_REASONING = 4
# Of the first GUARD_TASKS finished tasks, more than GUARD_EMPTY_SHARE of the tool-call turns without
# reasoning means the response shape is not being read: stop before the money is spent. Only tool-call
# turns count: they always reason, while the plain-text summary after submit_patch often has none.
GUARD_TASKS = 10
GUARD_EMPTY_SHARE = 0.20
# A request that fails for a transient reason is sent again: MAX_ATTEMPTS in all, waiting 2, 4, 8, 16 s (plus up
# to 25% jitter) between them, never more than RETRY_CAP_SECONDS.
MAX_ATTEMPTS = 5
RETRY_BASE_SECONDS = 2
RETRY_CAP_SECONDS = 60
RETRY_JITTER = 0.25


def _load_dotenv() -> dict[str, str]:
    values: dict[str, str] = {}
    path = Path(__file__).resolve().parents[2] / ".env"
    if not path.is_file():
        return values
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        values[key.strip()] = value.strip().strip("\"'")
    return values


def chat(
    base_url: str, api_key: str, model: str, messages: list[dict], max_tokens: int = MAX_COMPLETION_TOKENS
) -> dict:
    request = urllib.request.Request(
        base_url,
        data=json.dumps(
            {"model": model, "messages": messages, "tools": TOOLS, "tool_choice": "auto", "max_tokens": max_tokens}
        ).encode("utf-8"),
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=180) as response:
        return json.loads(response.read().decode("utf-8"))


class RetriesExhausted(Exception):
    """A request failed on every attempt; its task is abandoned, not written, and a resume replays it."""


def _sleep(seconds: float) -> None:
    time.sleep(seconds)


def retry_wait(attempt: int, retry_after: float | None) -> float:
    """Seconds to wait after failed attempt number ``attempt`` (1 for the first): the server's ``Retry-After``
    when it sent one, else exponential backoff with jitter; at most RETRY_CAP_SECONDS either way."""
    if retry_after is not None:
        return min(retry_after, RETRY_CAP_SECONDS)
    base = min(RETRY_CAP_SECONDS, RETRY_BASE_SECONDS * 2 ** (attempt - 1))
    return min(RETRY_CAP_SECONDS, base * (1 + random.uniform(0, RETRY_JITTER)))


def _transient(error: BaseException) -> tuple[bool, float | None]:
    """(whether ``error`` is worth another attempt, its ``Retry-After`` in seconds if it sent one).

    Retried: HTTP 429 and 5xx, connection errors, timeouts. Every other HTTP status (400, 401, 403, 404, ...) is not."""
    if isinstance(error, urllib.error.HTTPError):
        if error.code != 429 and error.code < 500:
            return False, None
        try:
            return True, max(0.0, float(error.headers.get("Retry-After")))
        except (TypeError, ValueError):
            return True, None
    return isinstance(error, (urllib.error.URLError, ConnectionError, TimeoutError, http.client.HTTPException)), None


def chat_with_retries(
    base_url: str, api_key: str, model: str, messages: list[dict], spend: "SpendLedger | None" = None
) -> tuple[dict, float]:
    """``chat`` with up to MAX_ATTEMPTS attempts; returns the response and its spend reservation.

    Every attempt is reserved against the cap before it is sent, and a failed attempt releases its reservation:
    it returned no usage, so it costs nothing. :class:`RetriesExhausted` is raised when the attempts run out."""
    for attempt in range(1, MAX_ATTEMPTS + 1):
        reservation = spend.reserve(messages) if spend is not None else 0.0
        try:
            return chat(base_url, api_key, model, messages), reservation
        except BaseException as error:
            if spend is not None:
                spend.release(reservation)
            transient, retry_after = _transient(error)
            if not transient:
                raise
            if attempt == MAX_ATTEMPTS:
                raise RetriesExhausted(f"{type(error).__name__} on all {MAX_ATTEMPTS} attempts: {error}") from error
            _sleep(retry_wait(attempt, retry_after))
    raise AssertionError("unreachable")


class BudgetExceeded(Exception):
    """One more request could pass the spend cap."""


class SpendLedger:
    """Thread-safe running cost of the run, kept across restarts in ``path`` (never holds a key).

    A request is reserved at its worst-case cost before it is sent and settled at its real cost after, so
    the spend plus everything in flight never passes ``cap_usd``."""

    def __init__(self, cap_usd: float, prices: tuple[float, float, float], path: Path | None = None) -> None:
        self.cap_usd = cap_usd
        self.prices = prices  # $/M tokens: prompt, cached, completion
        self.path = path
        self.exhausted = False
        self._pending = 0.0
        self._lock = threading.Lock()
        self._totals = {"cost_usd": 0.0, "prompt_tokens": 0, "cached_tokens": 0, "completion_tokens": 0}
        if path is not None and path.is_file():
            self._totals.update(json.loads(path.read_text(encoding="utf-8")))

    @property
    def cost_usd(self) -> float:
        return self._totals["cost_usd"]

    def worst_case(self, messages: list[dict]) -> float:
        """Upper bound on one request: a token per byte of the request, all uncached, and a full completion."""
        prompt_tokens = len(json.dumps({"messages": messages, "tools": TOOLS}).encode("utf-8"))
        return (prompt_tokens * max(self.prices[0], self.prices[1]) + MAX_COMPLETION_TOKENS * self.prices[2]) / 1e6

    def reserve(self, messages: list[dict]) -> float:
        estimate = self.worst_case(messages)
        with self._lock:
            if self.cost_usd + self._pending + estimate > self.cap_usd:
                self.exhausted = True
                raise BudgetExceeded(f"spend cap ${self.cap_usd:.2f}")
            self._pending += estimate
        return estimate

    def release(self, estimate: float) -> None:
        with self._lock:
            self._pending -= estimate

    def settle(self, estimate: float, usage: dict) -> None:
        uncached = max(0, usage["prompt_tokens"] - usage["cached_tokens"])
        cost = (
            uncached * self.prices[0]
            + usage["cached_tokens"] * self.prices[1]
            + usage["completion_tokens"] * self.prices[2]
        ) / 1e6
        with self._lock:
            self._pending -= estimate
            self._totals["cost_usd"] += cost
            for name in ("prompt_tokens", "cached_tokens", "completion_tokens"):
                self._totals[name] += usage[name]
            if self.path is not None:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                scratch = self.path.with_name(self.path.name + ".tmp")
                scratch.write_text(json.dumps(self._totals, indent=2) + "\n", encoding="utf-8")
                scratch.replace(self.path)


# The environment's tool parameters (name, required), in its order: halo's file tools, run_code, run_tests and
# submit_patch as competition/patchproof/environment.py registers them.
TOOL_PARAMETERS = {
    "read_file": (("path", True),),
    "write_file": (("path", True), ("content", True)),
    "list_files": (("directory", False),),
    "run_code": (("code", True),),
    "run_tests": (),
    "submit_patch": (("path", False),),
}


def parse_arguments(raw) -> dict:
    """A call's arguments as halo's ``NativeToolCall.from_openai_format`` reads them: JSON, else a Python literal
    (single quotes, trailing commas, ``True``/``None``), else ``{}``; anything that is not an object is ``{}``."""
    if not isinstance(raw, str):
        return raw if isinstance(raw, dict) else {}
    arguments = {}
    try:
        try:
            arguments = json.loads(raw or "{}")
        except json.JSONDecodeError:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", SyntaxWarning)
                arguments = ast.literal_eval(ast.parse(raw.lstrip(" \t"), mode="eval").body)
    except (SyntaxError, ValueError, TypeError, MemoryError, RecursionError):
        arguments = {}
    return arguments if isinstance(arguments, dict) else {}


def bind_tool_call(name: str, arguments: dict) -> tuple[dict, str | None]:
    """``(arguments, None)`` for a call the environment would run, else ``({}, error)`` with the exact tool-error
    text the environment sends the model (halo ``NativeTool.bind`` and ``NativeToolRegistry.unknown_tool_message``).

    A JSON scalar for a string parameter reads as its ``str()`` and a null as an omission."""
    if name not in TOOL_PARAMETERS:
        return {}, f"Error: Unknown tool '{name}'. Available tools: {', '.join(sorted(TOOL_PARAMETERS))}"
    declared = TOOL_PARAMETERS[name]
    names = [parameter for parameter, _ in declared]
    unknown = [key for key in arguments if key not in names]
    if unknown and names:
        return {}, (
            f"Error: {name}: unknown argument {', '.join(map(repr, unknown))}; its arguments are {', '.join(names)}"
        )
    if unknown:  # a tool with no parameters: the handler's signature refuses the keyword
        return {}, f"Error: {name}: got an unexpected keyword argument {unknown[0]!r}"
    bound = dict(arguments)
    for parameter, required in declared:
        if parameter in bound:
            value = bound[parameter]
            if value is None:
                del bound[parameter]
            elif not isinstance(value, str | int | float):
                return {}, f"Error: {name}: {parameter} must be a string, got {type(value).__name__}"
            else:
                bound[parameter] = str(value)
        if required and parameter not in bound:
            return {}, f"Error: {name}: missing a required argument: {parameter!r}"
    return bound, None


def _jail_command(inner: list[str], workspace: Path) -> list[str]:
    """Only the active workspace is writable; no host environment or network."""
    try:
        command = bubblewrap_command(inner, rw_binds=[(workspace, "/sandbox")], chdir="/sandbox")
    except RuntimeError as error:
        raise SandboxInfraError(str(error)) from error
    settings = []
    for key, value in {"PATH": os.defpath, **build_program_env("/sandbox")}.items():
        settings.extend(["--setenv", key, value])
    command[command.index("--") : command.index("--")] = settings
    return command


def require_tool_jail() -> None:
    """Refuse a teacher run unless bubblewrap can execute the active interpreter."""
    command = bubblewrap_command([sys.executable, "-I", "-c", "pass"])
    subprocess.run(command, check=True, capture_output=True, timeout=30)


class _TeacherSession(SandboxSession):
    def __init__(self, workspace: Path, jail: bool):
        self.workspace = Workspace(str(workspace))
        self.jail = jail

    def read_file(self, path: str) -> str | None:
        self.reject_unsafe_path(path)
        return self.workspace.read(path)

    def write_file(self, path: str, content: str) -> None:
        self.reject_unsafe_path(path)
        self.workspace.write(path, utf8_encodable(content))

    def list_files(self) -> list[str]:
        return self.workspace.files()

    def run(
        self,
        code: str,
        *,
        stdin: str = "",
        timeout: float = 30,
        language: str = "python",
        files: dict[str, str] | None = None,
    ) -> SandboxResult:
        if language != "python" or files or stdin:
            raise ValueError("teacher tools run Python without auxiliary files or stdin")
        self.write_file("main.py", code)
        return _run_python(Path(self.workspace.path), self.jail, timeout)


class _TeacherSandbox(SandboxExecutor):
    def __init__(self, session: _TeacherSession):
        self.session = session
        self.isolated = session.jail

    def open_session(self) -> SandboxSession:
        return self.session


class TeacherTools:
    """The live environment's six tools over a CPU-only, jailed teacher workspace.

    The caller owns the workspace lifetime. No hidden grading or model endpoint runs here.
    """

    def __init__(self, workspace: Path, task: dict, jail: bool = True):
        session = _TeacherSession(workspace, jail)
        self.env = PatchProofEnvironment(
            sandbox=_TeacherSandbox(session),
            code_timeout=30,
            allow_unsafe_for_tests=not jail,
        )
        self.trajectory = self.env._reset_single("", context={"task": task})
        self.trajectory.info["episode_id"] = 0
        # This workspace is already seeded by the caller; never overwrite edits between calls.
        self.env._sessions[0] = session

    @property
    def submission(self) -> str | None:
        return self.trajectory.info.get("patch_submission")

    def call(self, name: str, arguments: dict) -> str:
        call = NativeToolCall(id="teacher", name=name, arguments=arguments)
        result = self.env._execute_tool_calls([call], self.trajectory)[0][0]
        if result.sandbox_fault is not None:
            raise result.sandbox_fault
        return result.content

    def close(self) -> None:
        self.env.close()


def call_tool(name: str, arguments: dict, workspace: Path, task: dict, jail: bool = True) -> str:
    """Execute a tool through the live environment; ``jail=False`` is for trusted CPU tests only."""
    tools = TeacherTools(workspace, task, jail)
    try:
        return tools.call(name, arguments if isinstance(arguments, dict) else {})
    finally:
        tools.close()


def _run_python(workspace: Path, jail: bool = True, timeout: float = 30) -> SandboxResult:
    inner = [sys.executable, "-s", "-E", "main.py"]
    command = _jail_command(inner, workspace) if jail else inner
    try:
        proc = subprocess.run(
            command,
            cwd=workspace,
            capture_output=True,
            timeout=timeout,
            input=b"",
            env={"PATH": os.defpath, **build_program_env(str(workspace))},
        )
    except subprocess.TimeoutExpired:
        return SandboxResult(timed_out=True)
    stdout = proc.stdout.decode("utf-8", errors="replace")
    stderr = proc.stderr.decode("utf-8", errors="replace")
    if jail and proc.returncode and stderr.startswith("bwrap:"):
        raise SandboxInfraError(stderr.strip())
    return SandboxResult(stdout=stdout, stderr=stderr, returncode=proc.returncode)


def play_task(
    base_url: str,
    api_key: str,
    model: str,
    task: dict,
    max_turns: int = DEFAULT_MAX_TURNS,
    backend: str = "bubblewrap",
    spend: "SpendLedger | None" = None,
) -> tuple[dict, dict]:
    """Play one task. ``backend`` is the one place model-written code runs and is graded: ``bubblewrap``
    (default) or ``unsafe-local`` (trusted CPU tests only, off unless asked for).

    With a ``spend`` ledger, every request attempt is reserved against the cap first; :class:`BudgetExceeded`
    is raised, and the task abandoned, when one more could pass it. :class:`RetriesExhausted` is raised, and
    the task abandoned, when a request fails transiently on every attempt."""
    jail = backend == "bubblewrap"
    with tempfile.TemporaryDirectory(prefix="patchproof-smoke-") as directory:
        workspace = Path(directory)
        (workspace / "service.py").write_text(task["vulnerable_source"], encoding="utf-8")
        messages = [
            {"role": "system", "content": teacher_system_prompt(task)},
            {"role": "user", "content": task_prompt(task)},
        ]
        tools = TeacherTools(workspace, task, jail)
        submission = None
        usage = {"prompt_tokens": 0, "completion_tokens": 0, "cached_tokens": 0}
        for _ in range(max_turns):
            # The recorded reasoning is for SFT; the teacher is sent its turns without it.
            sent = [{key: value for key, value in message.items() if key != "thinking"} for message in messages]
            response, reservation = chat_with_retries(base_url, api_key, model, sent, spend)
            u = response.get("usage") or {}
            details = u.get("prompt_tokens_details") or {}
            turn_usage = {
                "prompt_tokens": u.get("prompt_tokens", 0),
                "completion_tokens": u.get("completion_tokens", 0),
                "cached_tokens": details.get("cached_tokens") or 0,
            }
            for name, count in turn_usage.items():
                usage[name] += count
            if spend is not None:
                spend.settle(reservation, turn_usage)
            choice = response["choices"][0]["message"]
            tool_calls = choice.get("tool_calls")
            # vLLM answers ``reasoning``, SGLang ``reasoning_content`` (as halo.inference.response reads them).
            reasoning = choice.get("reasoning") or choice.get("reasoning_content")
            messages.append(
                {
                    "role": "assistant",
                    "content": choice.get("content") or "",
                    **({"thinking": reasoning} if reasoning else {}),
                    **({"tool_calls": tool_calls} if tool_calls else {}),
                }
            )
            if not tool_calls:
                break
            for call in tool_calls:
                fn = call.get("function") if isinstance(call.get("function"), dict) else {}
                arguments = parse_arguments(fn.get("arguments"))
                result = tools.call(fn.get("name") or "", arguments)
                submission = tools.submission
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call.get("id") or "",
                        "content": result,
                        "name": fn.get("name") or "",
                    }
                )
        tools.close()
    record = {
        "type": "episode",
        "id": task.get("task_id"),
        "group": None,
        "sample_index": 0,
        "messages": messages,
        "total_reward": 0.0,
        "passed": False,
        "turns": sum(1 for message in messages if message["role"] == "assistant"),
        "usage": usage,
        "done": True,
        "truncated": False,
        "info": {"patch_submission": submission} if submission else {},
    }
    if submission is not None:
        passed = (
            pq_grade(task, submission, backend=backend)["pq_ready"]
            if task["metric"] == "pq"
            else grade(task, submission, backend=backend)["passed"]
        )
        record["passed"] = bool(passed)
        record["total_reward"] = 1.0 if passed else 0.0
        record["info"]["exploitfix"] = float(passed and task["metric"] == "exploitfix")
        record["info"]["pq_ready"] = float(passed and task["metric"] == "pq")
    else:
        record["info"]["patchproof_reason"] = "no submit_patch"
    return record, usage


def _open_output(path: Path, model: str) -> tuple[TextIO, list[str]]:
    """Open ``path`` for appending and return it with the ids of the tasks it already holds.

    A crash can leave a torn last line; it is cut off so the next line starts clean. A new file gets its meta line."""
    path.parent.mkdir(parents=True, exist_ok=True)
    text = ""
    if path.is_file():
        with path.open(encoding="utf-8", newline="") as handle:
            text = handle.read()
    complete = text[: text.rfind("\n") + 1]
    if complete != text:
        with path.open("w", encoding="utf-8", newline="\n") as handle:
            handle.write(complete)
    rows = [json.loads(line) for line in complete.splitlines() if line.strip()]
    handle = path.open("a", encoding="utf-8", newline="\n")
    if not rows:
        handle.write(
            json.dumps(
                {
                    "type": "meta",
                    "model": model,
                    "env_type": "patchproof",
                    "system_prompt": SYSTEM_PROMPT,
                    "tools": TOOLS,
                }
            )
            + "\n"
        )
        handle.flush()
    return handle, [row["id"] for row in rows if row.get("type") == "episode"]


def _reasoning_counts(record: dict) -> tuple[int, int]:
    """(tool-call turns without reasoning, tool-call turns) of one episode."""
    turns = [message for message in record["messages"] if message["role"] == "assistant" and message.get("tool_calls")]
    return sum(1 for turn in turns if not turn.get("thinking")), len(turns)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--num_tasks", type=int, default=5, help="Train tasks to play (default: 5).")
    parser.add_argument("--model", default="openai/gpt-oss-120b", help="Teacher model name.")
    parser.add_argument(
        "--tasks",
        default="competition/patchproof/generated/tasks/train.jsonl",
        help="Train tasks file for the teacher to play.",
    )
    parser.add_argument(
        "--service",
        default="nebius",
        choices=["nebius", "openrouter"],
        help="Service to call (reads NEBIUS_API_KEY / OPENROUTER_API_KEY).",
    )
    parser.add_argument("--base_url", default=None, help="Override the service's chat-completions URL.")
    parser.add_argument(
        "--max_turns",
        type=int,
        default=DEFAULT_MAX_TURNS,
        help=f"Model turns per task (default: {DEFAULT_MAX_TURNS}, the environment's).",
    )
    parser.add_argument("--workers", type=int, default=8, help="Tasks played at the same time (default: 8).")
    parser.add_argument(
        "--max_usd",
        type=float,
        default=8.0,
        help="Hard spend cap in dollars across restarts (default: 8.0). When one more request could "
        f"pass it, no new request is sent and the run exits with code {EXIT_BUDGET}.",
    )
    parser.add_argument(
        "--unsafe_local",
        action="store_true",
        help="TRUSTED CPU TESTS ONLY: run the teacher's tool code and grade its patches as plain host "
        "processes instead of in the bubblewrap jail. Off by default; never use it with a real teacher.",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Write the trajectories JSONL here for prepare_sft.py, one line per finished task. "
        "Rerunning with the same path resumes: tasks already in it are skipped, and "
        "<output>.ledger.json carries the spend. <output>.summary.json is written at the end.",
    )
    parser.add_argument(
        "--price_prompt_per_mtok",
        type=float,
        default=0.15,
        help="Prompt $/M input tokens (default: Nebius gpt-oss-120b).",
    )
    parser.add_argument(
        "--price_cached_per_mtok",
        type=float,
        default=0.10,
        help="Cached $/M input tokens (default: Nebius gpt-oss-120b).",
    )
    parser.add_argument(
        "--price_completion_per_mtok",
        type=float,
        default=0.60,
        help="Completion $/M output tokens (default: Nebius gpt-oss-120b).",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.workers < 1:
        raise SystemExit("--workers must be at least 1")

    backend = "unsafe-local" if args.unsafe_local else "bubblewrap"
    if backend == "bubblewrap":
        require_tool_jail()  # K5 #21/#23: no jail, no run. Model-written code never touches the host by default.
    else:
        print("WARNING: --unsafe_local runs model-written code on this host; use it for trusted tests only.")
    keys = _load_dotenv()
    base_urls = {
        "nebius": "https://api.tokenfactory.nebius.com/v1/chat/completions",
        "openrouter": "https://openrouter.ai/api/v1/chat/completions",
    }
    variable = "NEBIUS_API_KEY" if args.service == "nebius" else "OPENROUTER_API_KEY"
    api_key = keys.get(variable)
    if not api_key:
        raise SystemExit(f"{variable} is not set in the checkout's .env")
    base_url = args.base_url or base_urls[args.service]

    prices = (args.price_prompt_per_mtok, args.price_cached_per_mtok, args.price_completion_per_mtok)
    destination = Path(args.output) if args.output else None
    ledger = SpendLedger(args.max_usd, prices, Path(f"{destination}.ledger.json") if destination else None)
    carried = ledger.cost_usd
    handle, finished = _open_output(destination, args.model) if destination else (None, [])
    selected = load_tasks(args.tasks)[: args.num_tasks]
    todo = [task for task in selected if task["task_id"] not in finished]
    skipped = len(selected) - len(todo)
    guard_at = min(GUARD_TASKS, len(todo))

    stop = threading.Event()

    def play(task: dict) -> tuple[dict, dict] | None:
        if stop.is_set():
            return None
        try:
            return play_task(base_url, api_key, args.model, task, args.max_turns, backend, spend=ledger)
        except BudgetExceeded:
            stop.set()
            return None
        except urllib.error.HTTPError:
            stop.set()  # a client error (bad key, model or request) would hit every task: fail loudly, now
            raise
        except Exception:
            raise  # this task only (retries spent, or any unexpected error): the other workers go on
        except BaseException:
            stop.set()
            raise

    done = passed = empty_turns = all_turns = abandoned = 0
    abandoned_errors: dict[str, int] = {}
    totals = {"prompt_tokens": 0, "completion_tokens": 0, "cached_tokens": 0}
    reason = None
    error = None
    message = None
    try:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(play, task) for task in todo]
            try:
                for future in as_completed(futures):
                    try:
                        played = future.result()
                    except RetriesExhausted as caught:
                        abandoned += 1
                        print(f"ABANDONED a task (it will be replayed on a resume): {caught}")
                        continue
                    except urllib.error.HTTPError as caught:  # not retried: it would hit every task
                        error = error or caught
                        stop.set()
                        continue
                    except Exception as caught:  # one task's own failure: not written, so a resume replays it
                        kind = type(caught).__name__
                        abandoned_errors[kind] = abandoned_errors.get(kind, 0) + 1
                        print(f"ABANDONED a task after {kind} (it will be replayed on a resume): {caught}")
                        continue
                    if played is None:
                        continue
                    record, usage = played
                    done += 1
                    passed += 1 if record["passed"] else 0
                    for name in totals:
                        totals[name] += usage[name]
                    if handle is not None:
                        handle.write(json.dumps(dict(record, index=len(finished) + done - 1), default=str) + "\n")
                        handle.flush()
                    empty, turns = _reasoning_counts(record)
                    if done <= GUARD_TASKS:
                        empty_turns, all_turns = empty_turns + empty, all_turns + turns
                    if done == guard_at and empty_turns > GUARD_EMPTY_SHARE * all_turns:
                        reason = reason or "reasoning_guard"
                        message = (
                            f"STOPPED: {empty_turns} of {all_turns} tool-call turns in the first {done} tasks "
                            f"carry no reasoning (more than {GUARD_EMPTY_SHARE:.0%}). The response shape probably "
                            "differs from message.reasoning_content / message.reasoning; fix the reading before "
                            "spending more."
                        )
                        stop.set()
            except BaseException as caught:  # an interrupt: let queued tasks fall through, then report
                error = error or caught
                stop.set()
    finally:
        if handle is not None:
            handle.close()

    if error is not None:
        reason = f"crashed: {type(error).__name__}"
    elif reason is None and ledger.exhausted:
        reason = "budget"
        message = (
            f"STOPPED: spend cap ${args.max_usd:.2f} reached (${ledger.cost_usd:.4f} spent in total); "
            f"{len(todo) - done} of {len(todo)} tasks unfinished. Rerun the same command to resume; "
            "raise --max_usd to go past the cap."
        )
    elif reason is None:
        reason = "completed"

    cost = ledger.cost_usd - carried
    print(f"model={args.model}")
    print(
        f"tasks={done}  skipped_on_resume={skipped}  passed={passed}  pass_rate={passed / done if done else 0:.0%}  "
        f"abandoned_after_retries={abandoned}  abandoned_errors={abandoned_errors}"
    )
    print(
        f"prompt_tokens={totals['prompt_tokens']}  cached_tokens={totals['cached_tokens']}  "
        f"completion_tokens={totals['completion_tokens']}"
    )
    print(
        f"ESTIMATED COST: ${cost:.4f} this run, ${ledger.cost_usd:.4f} in total "
        f"(input ${prices[0]}/M, cached ${prices[1]}/M, output ${prices[2]}/M)"
    )
    if destination is not None:
        summary = {
            "model": args.model,
            "tasks_selected": len(selected),
            "tasks_done": done,
            "tasks_skipped_resume": skipped,
            "abandoned_after_retries": abandoned,
            "abandoned_errors": abandoned_errors,
            "passed": passed,
            "pass_rate": passed / done if done else 0.0,
            "cost_usd": cost,
            "cumulative_cost_usd": ledger.cost_usd,
            "max_usd": args.max_usd,
            "prompt_tokens": totals["prompt_tokens"],
            "cached_tokens": totals["cached_tokens"],
            "completion_tokens": totals["completion_tokens"],
            "stop_reason": reason,
        }
        Path(f"{destination}.summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(f"trajectories -> {destination}")
    if error is not None:
        raise error
    if message is not None:
        print(message)
        raise SystemExit(EXIT_BUDGET if reason == "budget" else EXIT_REASONING)


if __name__ == "__main__":
    main()
