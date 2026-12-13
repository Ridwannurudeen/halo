"""The PatchProof agent loop for one real-CVE repair episode against an OpenAI-compatible vLLM endpoint.

It mirrors what a judged PatchProof episode runs (environment.py, Halo's NativeToolUseEnvironment and
configs/eval-contract-gptoss-20b.yaml): the same six tool schemas, per-turn sampling, stop token, reasoning cap,
turn and episode-token budgets, observation cap, unproductive-turn nudges and submission rule. The differences,
all declared in DECLARATION.md, are the workspace (a checkout of a real package instead of one service.py), the
system and task prompts, and the grader.
"""

import json
import posixpath
from dataclasses import dataclass, field

from competition.patchproof.tool_schemas import PATCHPROOF_TOOL_SCHEMAS

# From configs/eval-contract-gptoss-20b.yaml.
MAX_TURNS = 20
TEMPERATURE = 1.0
TOP_P = 1.0
MAX_TOKENS = 12288
MAX_ANSWER_TOKENS = 4096
THINKING_TOKEN_BUDGET = MAX_TOKENS - MAX_ANSWER_TOKENS
MAX_EPISODE_TOKENS = 128000
MAX_LENGTH_CUTOFF_RECOVERIES = 2
CODE_TIMEOUT = 30.0
# Halo's EnvironmentBase default observation cap and its truncation marker (halo/environments/episodes/messages.py).
MAX_OBSERVATION_CHARS = 16384
TRUNCATION_MARKER = "\n…[truncated {dropped} chars]"
# Halo's sampler filters, sent off on every request (halo/environments/rollout_config.py).
SAMPLER_FILTERS_OFF = {"top_k": -1, "min_p": 0.0, "repetition_penalty": 1.0}
STOP_TOKEN = "<|call|>"

# Halo's NativeToolUseEnvironment nudges, verbatim.
LENGTH_CUTOFF_NUDGE = (
    "Your previous turn was cut off before you made a tool call, so nothing was recorded. Make "
    "your tool call now with the best solution you have."
)
LENGTH_CUTOFF_IN_CALL_NUDGE = (
    "Your previous turn reached its length limit while writing a tool call, so the call was not run and "
    "nothing was recorded. Make the call again, keeping your reasoning out of its arguments."
)
LENGTH_CUTOFF_IN_CALL_NUDGE_NO_REASONING = (
    "Your previous turn reached its length limit while writing a tool call, so the call was not run and "
    "nothing was recorded. Make the call again, keeping your working out of its arguments."
)
EMPTY_TURN_NUDGE = (
    "Your previous turn ended without a tool call or an answer (a call written inside your reasoning "
    "is not run), so nothing was recorded. Make your tool call now, or give your final answer, with the "
    "best solution you have."
)
EMPTY_TURN_NUDGE_NO_REASONING = (
    "Your previous turn ended without a tool call or an answer, so nothing was recorded. Make your tool call "
    "now, or give your final answer, with the best solution you have."
)
REPL_NO_OUTPUT_MESSAGE = "Code executed successfully (no output)"
STDERR_EXCERPT_CHARS = 2000

SYSTEM_PROMPT = """You are a security engineer repairing a vulnerable Python package in a sandbox workspace.

The workspace holds a checkout of the package; the task names the one file to repair. Fix the vulnerability so that real attacks stop working, while keeping every public function's name and signature and all legitimate behavior intact. To reject an attack input, raise ValueError (or a subclass of it), unless the surrounding code already raises its own exception for invalid input.

Tools: read_file, write_file and list_files manage the workspace; run_code executes Python in the workspace; run_tests runs the visible tests against the workspace package; submit_patch records the full patched file as your submission. The hidden grader runs after the episode on your submission; if the episode ends without one, it grades the target file as the workspace holds it then.

Workflow: read the target file, identify and fix the flaw, run the visible tests, then call submit_patch with the target file's path and give a short final answer."""


def task_prompt(cve: dict, vulnerable_source: str) -> str:
    target = cve["source_file"]
    return (
        f"Repair {target} while preserving its interface and legitimate behavior.\n"
        f"Task: {cve['task_id']}\n"
        f"Package: {cve['package']} (vulnerable commit {cve['vulnerable_commit'][:12]})\n"
        f"Advisory summary: {cve['summary']}\n"
        f"Vulnerability class: {cve['class']}\n"
        f"Metric: exploitfix\n"
        f"Initial {target}:\n```python\n{vulnerable_source}\n```\n"
        f"Grading: hidden exploits must be blocked (return the safe answer, or raise an exception to reject the "
        f"input) and the package's own tests must still pass. Only {target} is graded; edits to other files are "
        f"discarded.\n"
        f"Visible tests you may run in the workspace with run_tests (the hidden tests that decide the grade are "
        f"separate and never shown): {' '.join(cve['visible_tests'])}\n"
        f'Use the tools to inspect, edit and test. Finish with submit_patch(path="{target}") carrying the full file.'
    )


def truncate(text: str, limit: int = MAX_OBSERVATION_CHARS) -> str:
    return text if len(text) <= limit else text[:limit] + TRUNCATION_MARKER.format(dropped=len(text) - limit)


def format_run_output(returncode: int | None, stdout: str, stderr: str, timed_out: bool, timeout: float) -> str:
    """Halo's format_sandbox_repl_output for a finished program (halo/environments/sandbox/repl.py)."""
    if timed_out:
        return f"Error: execution exceeded {timeout:g}s timeout"
    stdout = stdout.rstrip("\n")
    if returncode not in (0, None):
        stderr = stderr.strip()
        if len(stderr) > STDERR_EXCERPT_CHARS:
            stderr = "…" + stderr[-STDERR_EXCERPT_CHARS:]
        error = stderr or f"process exited with code {returncode}"
        return f"Error: {error}\nOutput:\n{stdout}" if stdout else f"Error: {error}"
    return stdout if stdout else REPL_NO_OUTPUT_MESSAGE


def workspace_path(path: str) -> str:
    """A relative path inside the workspace, else ValueError (Halo's file tools refuse a path that leaves it)."""
    if not isinstance(path, str) or not path or "\\" in path or "\0" in path:
        raise ValueError(f"invalid workspace path: {path!r}")
    normalized = posixpath.normpath(path)
    if posixpath.isabs(normalized) or normalized == ".." or normalized.startswith("../"):
        raise ValueError(f"path leaves the workspace: {path}")
    return normalized


@dataclass
class Episode:
    messages: list[dict]
    turns: int = 0
    completion_tokens: int = 0
    tool_calls: int = 0
    tool_errors: int = 0
    length_cutoffs: int = 0
    empty_turns: int = 0
    submission: str | None = None
    submission_path: str | None = None
    final_answer: str | None = None
    ended: str = ""
    transcript: list[dict] = field(default_factory=list)


class Tools:
    """The six PatchProof tools over a workspace (see sandbox.py for the Modal implementation)."""

    def __init__(self, workspace, cve: dict):
        self.workspace = workspace
        self.cve = cve

    def call(self, name: str, arguments: dict, episode: Episode) -> tuple[str, bool]:
        handler = {
            "read_file": self.read_file,
            "write_file": self.write_file,
            "list_files": self.list_files,
            "run_code": self.run_code,
            "run_tests": self.run_tests,
            "submit_patch": lambda **kwargs: self.submit_patch(episode, **kwargs),
        }.get(name)
        if handler is None:
            return f"Error: Unknown tool: {name}", False
        try:
            return handler(**arguments), True
        except Exception as error:  # noqa: BLE001 - a tool fault is an observation, as in Halo
            return f"Error: {error}", False

    def read_file(self, path: str) -> str:
        content = self.workspace.read_file(workspace_path(path))
        return content if content is not None else f"Error: File not found: {path}"

    def write_file(self, path: str, content: str) -> str:
        self.workspace.write_file(workspace_path(path), content)
        return f"Successfully wrote {len(content)} bytes to {path}"

    def list_files(self, directory: str = "") -> str:
        names = [name for name in self.workspace.list_files() if name.startswith(directory)]
        return "\n".join(names) if names else "No files found"

    def run_code(self, code: str) -> str:
        return format_run_output(*self.workspace.run_python(code, CODE_TIMEOUT), CODE_TIMEOUT)

    def run_tests(self) -> str:
        return self.workspace.run_visible_tests(self.cve["visible_tests"], self.cve.get("pytest_args"))

    def submit_patch(self, episode: Episode, path: str | None = None) -> str:
        path = path or self.cve["source_file"]
        content = self.workspace.read_file(workspace_path(path))
        if content is None:
            return f"Error: no such workspace file: {path}"
        if not content.strip():
            return "Error: the submission is empty"
        try:
            compile(content, "<submission>", "exec")
        except SyntaxError as error:
            return f"Error: the submission does not parse: {error}"
        episode.submission = content
        episode.submission_path = workspace_path(path)
        return (
            f"Submission recorded: {len(content)} characters from {path}. "
            "Submitted source (this is the exact file the hidden grader will score):\n"
            f"```python\n{content}\n```\n"
            "Give a short final answer to finish the episode."
        )


def request_payload(model: str, messages: list[dict], stop_token_id: int, seed: int) -> dict:
    return {
        "model": model,
        "messages": messages,
        "tools": PATCHPROOF_TOOL_SCHEMAS,
        "temperature": TEMPERATURE,
        "top_p": TOP_P,
        "max_tokens": MAX_TOKENS,
        "thinking_token_budget": THINKING_TOKEN_BUDGET,
        "stop_token_ids": [stop_token_id],
        "seed": seed,
        **SAMPLER_FILTERS_OFF,
    }


def parse_arguments(raw) -> dict:
    if isinstance(raw, dict):
        return raw
    value = json.loads(raw or "{}")
    if not isinstance(value, dict):
        raise ValueError("tool arguments must be a JSON object")
    return value


def run_episode(chat, tools: Tools, model: str, prompt: str, stop_token_id: int, seed: int) -> Episode:
    """``chat(payload) -> response dict`` is one /v1/chat/completions call."""
    episode = Episode(messages=[{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": prompt}])
    recoveries = 0
    while True:
        if episode.turns >= MAX_TURNS:
            episode.ended = "max_turns"
            return episode
        if episode.completion_tokens >= MAX_EPISODE_TOKENS:
            episode.ended = "episode_tokens"
            return episode
        response = chat(request_payload(model, episode.messages, stop_token_id, seed * 1000 + episode.turns))
        episode.turns += 1
        choice = response["choices"][0]
        message = choice["message"]
        usage = response.get("usage") or {}
        episode.completion_tokens += int(usage.get("completion_tokens") or 0)
        content = message.get("content") or ""
        reasoning = message.get("reasoning_content") or message.get("reasoning") or ""
        calls = message.get("tool_calls") or []
        finish = choice.get("finish_reason")
        episode.transcript.append(
            {
                "turn": episode.turns,
                "finish_reason": finish,
                "reasoning": reasoning,
                "content": content,
                "tool_calls": calls,
            }
        )
        if finish == "length" or (not calls and not content.strip()):
            # A cut turn's calls never run (Halo's episode loop carries them apart for the in-call nudge).
            episode.messages.append({"role": "assistant", "content": content})
            if finish == "length":
                kind = "length"
                episode.length_cutoffs += 1
                if calls:
                    nudge = LENGTH_CUTOFF_IN_CALL_NUDGE if reasoning.strip() else LENGTH_CUTOFF_IN_CALL_NUDGE_NO_REASONING
                else:
                    nudge = LENGTH_CUTOFF_NUDGE
            else:
                kind = "empty"
                episode.empty_turns += 1
                nudge = EMPTY_TURN_NUDGE if reasoning.strip() else EMPTY_TURN_NUDGE_NO_REASONING
            recoveries += 1
            if recoveries > MAX_LENGTH_CUTOFF_RECOVERIES or episode.turns >= MAX_TURNS:
                episode.ended = f"unrecovered_{kind}"
                return episode
            episode.messages.append({"role": "user", "content": nudge})
            continue
        if calls:
            episode.messages.append({"role": "assistant", "content": content, "tool_calls": calls})
            for call in calls:
                function = call.get("function") or {}
                episode.tool_calls += 1
                try:
                    arguments = parse_arguments(function.get("arguments"))
                except ValueError as error:
                    result, ok = f"Error: {error}", False
                else:
                    result, ok = tools.call(function.get("name", ""), arguments, episode)
                episode.tool_errors += 0 if ok else 1
                result = truncate(result)
                episode.transcript[-1].setdefault("results", []).append(result)
                episode.messages.append(
                    {"role": "tool", "tool_call_id": call.get("id"), "name": function.get("name"), "content": result}
                )
            continue
        episode.messages.append({"role": "assistant", "content": content})
        episode.final_answer = content
        episode.ended = "final_answer"
        return episode
