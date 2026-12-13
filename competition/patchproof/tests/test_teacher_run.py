"""The teacher run: parallel, resumable, with a hard spend cap, against a fake OpenAI-compatible endpoint."""

import ast
import inspect
import json
import threading
import time
import urllib.error
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from competition.patchproof import teacher_smoke as ts
from competition.patchproof.generator import build_templates, to_task

pytestmark = pytest.mark.cpu

KEY = "sk-fake-key-for-tests"
PRICES = ["--price_prompt_per_mtok", "0.15", "--price_cached_per_mtok", "0.10", "--price_completion_per_mtok", "0.60"]


class FakeEndpoint:
    """A local chat-completions server. A task takes two requests: a submit_patch call, then a final answer."""

    def __init__(
        self,
        delay=0.0,
        reasoning="I checked the routes.",
        reasoning_key="reasoning_content",
        prompt_tokens=1000,
        completion_tokens=2000,
        script=(),
        fail_when=None,
        tool_call=None,
        final_reasoning=None,
    ):
        # script: one (status, headers) per request, consumed first; fail_when(body) -> status or None, always.
        self.script = list(script)
        # the first turn's call: (name, raw arguments); a submit_patch with no arguments by default
        self.tool_call = tool_call or ("submit_patch", "{}")
        self.fail_when = fail_when
        self.delay, self.reasoning, self.reasoning_key = delay, reasoning, reasoning_key
        # the final summary's reasoning; the tool-call turn's own reasoning by default
        self.final_reasoning = reasoning if final_reasoning is None else final_reasoning
        self.usage = {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens}
        self.lock = threading.Lock()
        self.requests = 0
        self.active = 0
        self.max_active = 0
        endpoint = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                with endpoint.lock:
                    endpoint.requests += 1
                    endpoint.active += 1
                    endpoint.max_active = max(endpoint.max_active, endpoint.active)
                time.sleep(endpoint.delay)
                with endpoint.lock:
                    status, headers = endpoint.script.pop(0) if endpoint.script else (None, {})
                status = status or (endpoint.fail_when(body) if endpoint.fail_when else None)
                if status:
                    with endpoint.lock:
                        endpoint.active -= 1
                    self.send_response(status)
                    for name, value in headers.items():
                        self.send_header(name, value)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                answered = any(message["role"] == "tool" for message in body["messages"])
                message = {"role": "assistant", "content": "done" if answered else ""}
                if endpoint.reasoning_key:
                    message[endpoint.reasoning_key] = endpoint.reasoning if not answered else endpoint.final_reasoning
                if not answered:
                    message["tool_calls"] = [
                        {
                            "id": "c1",
                            "type": "function",
                            "function": {"name": endpoint.tool_call[0], "arguments": endpoint.tool_call[1]},
                        }
                    ]
                payload = json.dumps({"choices": [{"message": message}], "usage": endpoint.usage}).encode("utf-8")
                with endpoint.lock:
                    endpoint.active -= 1
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, *args):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}/v1/chat/completions"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def endpoint():
    made = []

    def make(**kwargs):
        made.append(FakeEndpoint(**kwargs))
        return made[-1]

    yield make
    for fake in made:
        fake.close()


@pytest.fixture
def run(tmp_path, monkeypatch):
    """``run(endpoint, num_tasks, *flags)`` runs ``main`` on generated tasks; returns the exit code."""
    templates = build_templates(["sql_injection"], 12, 20261205)
    tasks = [to_task(template, index, "train") for index, template in enumerate(templates)]
    tasks_file = tmp_path / "train.jsonl"
    tasks_file.write_text("".join(json.dumps(task) + "\n" for task in tasks), encoding="utf-8")
    monkeypatch.setattr(ts, "_load_dotenv", lambda: {"NEBIUS_API_KEY": KEY})
    monkeypatch.setattr(ts, "grade", lambda task, submission, backend: {"passed": True})
    output = tmp_path / "out" / "run.jsonl"

    def go(fake, num_tasks, *flags):
        argv = [
            "--unsafe_local",
            "--tasks",
            str(tasks_file),
            "--base_url",
            fake.url,
            "--output",
            str(output),
            "--num_tasks",
            str(num_tasks),
            *PRICES,
            *flags,
        ]
        monkeypatch.setattr("sys.argv", ["teacher_smoke.py", *argv])
        try:
            ts.main()
        except SystemExit as stop:
            return stop.code or 0
        return 0

    go.output = output
    go.tasks = tasks
    return go


def episodes(path):
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert rows[0]["type"] == "meta"
    return [row for row in rows[1:] if row["type"] == "episode"]


def summary_of(output):
    return json.loads(Path(str(output) + ".summary.json").read_text(encoding="utf-8"))


def ledger_of(output):
    return json.loads(Path(str(output) + ".ledger.json").read_text(encoding="utf-8"))


def test_workers_play_tasks_at_the_same_time(endpoint, run):
    fake = endpoint(delay=0.3)
    started = time.monotonic()
    assert run(fake, 4, "--workers", "4") == 0
    assert fake.max_active >= 2
    assert time.monotonic() - started < 4 * 2 * 0.3
    assert len(episodes(run.output)) == 4


def test_one_worker_plays_one_task_at_a_time(endpoint, run):
    fake = endpoint(delay=0.05)
    assert run(fake, 3, "--workers", "1") == 0
    assert fake.max_active == 1


def test_the_cost_cap_refuses_before_overspending_and_keeps_finished_tasks(endpoint, run, capsys):
    fake = endpoint(delay=0.05)
    code = run(fake, 12, "--workers", "2", "--max_usd", "0.02")
    assert code == ts.EXIT_BUDGET != 0
    assert "spend cap" in capsys.readouterr().out
    ledger = ledger_of(run.output)
    assert ledger["cost_usd"] <= 0.02
    done = episodes(run.output)
    assert 0 < len(done) < 12
    assert all(episode["info"].get("patch_submission") for episode in done)
    summary = summary_of(run.output)
    assert summary["stop_reason"] == "budget"
    assert summary["tasks_done"] == len(done)


def test_resume_skips_finished_tasks_and_carries_the_ledger(endpoint, run):
    fake = endpoint()
    assert run(fake, 4) == 0
    first_cost = ledger_of(run.output)["cost_usd"]
    assert first_cost == pytest.approx(4 * 2 * (1000 * 0.15 + 2000 * 0.60) / 1e6)
    requests_before = fake.requests

    assert run(fake, 8) == 0
    assert fake.requests - requests_before == 4 * 2
    ids = [episode["id"] for episode in episodes(run.output)]
    assert sorted(ids) == sorted(task["task_id"] for task in run.tasks[:8])
    assert ledger_of(run.output)["cost_usd"] == pytest.approx(2 * first_cost)
    summary = summary_of(run.output)
    assert summary["tasks_skipped_resume"] == 4 and summary["tasks_done"] == 4
    assert summary["cumulative_cost_usd"] == pytest.approx(2 * first_cost)

    requests_before = fake.requests
    assert run(fake, 12, "--max_usd", str(first_cost)) == ts.EXIT_BUDGET
    assert fake.requests == requests_before
    assert len(episodes(run.output)) == 8


def test_the_ledger_never_holds_a_key(endpoint, run):
    assert run(endpoint(), 2) == 0
    for name in ("", ".ledger.json", ".summary.json"):
        assert KEY not in Path(str(run.output) + name).read_text(encoding="utf-8")


def test_an_error_in_one_task_abandons_that_task_alone(endpoint, run, monkeypatch, capsys):
    fake = endpoint()
    real = ts.play_task
    calls = []

    def crashing(*args, **kwargs):
        calls.append(1)
        if len(calls) == 2:
            raise RuntimeError("connection lost")
        return real(*args, **kwargs)

    monkeypatch.setattr(ts, "play_task", crashing)
    assert run(fake, 4, "--workers", "1") == 0
    assert len(episodes(run.output)) == 3  # the other tasks finished and were written
    summary = summary_of(run.output)
    assert summary["stop_reason"] == "completed"
    assert summary["abandoned_errors"] == {"RuntimeError": 1}
    assert summary["abandoned_after_retries"] == 0 and summary["tasks_done"] == 3
    assert "abandoned_errors={'RuntimeError': 1}" in capsys.readouterr().out
    monkeypatch.setattr(ts, "play_task", real)  # a resume replays the abandoned task
    assert run(fake, 4, "--workers", "1") == 0
    assert sorted(episode["id"] for episode in episodes(run.output)) == [task["task_id"] for task in run.tasks[:4]]
    assert summary_of(run.output)["abandoned_errors"] == {}


def test_an_error_in_one_worker_does_not_stop_the_others(endpoint, run, monkeypatch):
    fake = endpoint(delay=0.05)
    real = ts.play_task
    bad = run.tasks[0]["task_id"]

    def crashing(base_url, api_key, model, task, *args, **kwargs):
        if task["task_id"] == bad:
            raise KeyError("code")
        return real(base_url, api_key, model, task, *args, **kwargs)

    monkeypatch.setattr(ts, "play_task", crashing)
    assert run(fake, 6, "--workers", "3") == 0
    assert bad not in [episode["id"] for episode in episodes(run.output)]
    assert len(episodes(run.output)) == 5
    assert summary_of(run.output)["abandoned_errors"] == {"KeyError": 1}


CALLS = {
    "missing code": (("run_code", "{}"), "Error: run_code: missing a required argument: 'code'"),
    "bad JSON": (("run_code", "{not json"), "Error: run_code: missing a required argument: 'code'"),
    "unknown tool": (
        ("hack", "{}"),
        "Error: Unknown tool 'hack'. Available tools: "
        "list_files, read_file, run_code, run_tests, submit_patch, write_file",
    ),
    "wrong type": (("run_code", '{"code": ["x"]}'), "Error: run_code: code must be a string, got list"),
}


@pytest.mark.parametrize("case", CALLS)
def test_a_malformed_tool_call_gets_the_environments_error_and_the_episode_goes_on(endpoint, run, case):
    call, expected = CALLS[case]
    fake = endpoint(tool_call=call)
    assert run(fake, 2, "--workers", "1") == 0
    played = episodes(run.output)
    assert len(played) == 2 and summary_of(run.output)["abandoned_errors"] == {}
    for episode in played:
        tool_messages = [message for message in episode["messages"] if message["role"] == "tool"]
        assert [message["content"] for message in tool_messages] == [expected]
        assert episode["messages"][-1] == {"role": "assistant", "content": "done", "thinking": "I checked the routes."}


def test_a_torn_last_line_is_dropped_on_resume(endpoint, run):
    fake = endpoint()
    assert run(fake, 2) == 0
    with run.output.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write('{"type": "episode", "id": "patchproof-sql_inj')
    assert run(fake, 3) == 0
    assert sorted(episode["id"] for episode in episodes(run.output)) == [task["task_id"] for task in run.tasks[:3]]


@pytest.mark.parametrize("key", ["reasoning_content", "reasoning"])
def test_reasoning_is_saved_under_thinking_for_both_response_shapes(endpoint, run, key):
    fake = endpoint(reasoning="Check each route.", reasoning_key=key)
    assert run(fake, 2) == 0
    for episode in episodes(run.output):
        turns = [message for message in episode["messages"] if message["role"] == "assistant"]
        assert turns and all(turn["thinking"] == "Check each route." for turn in turns)


def test_the_teacher_is_not_sent_its_own_reasoning_back(monkeypatch):
    task = to_task(build_templates(["sql_injection"], 1, 20261205)[0], 0, "train")
    sent = []
    replies = iter(
        [
            {
                "choices": [
                    {
                        "message": {
                            "content": "",
                            "reasoning": "r1",
                            "tool_calls": [{"id": "1", "function": {"name": "submit_patch", "arguments": "{}"}}],
                        }
                    }
                ]
            },
            {"choices": [{"message": {"content": "done"}}]},
        ]
    )
    monkeypatch.setattr(
        ts, "chat", lambda url, key, model, messages, **k: sent.append(json.dumps(messages)) or next(replies)
    )
    monkeypatch.setattr(ts, "grade", lambda task, submission, backend: {"passed": True})
    ts.play_task("u", "k", "m", task, backend="unsafe-local")
    assert "r1" not in sent[1]


def test_the_empty_reasoning_guard_stops_the_run_before_money_is_spent(endpoint, run, capsys):
    fake = endpoint(reasoning="")
    assert run(fake, 12, "--workers", "1") == ts.EXIT_REASONING
    assert "reasoning" in capsys.readouterr().out
    assert fake.requests < 12 * 2
    assert summary_of(run.output)["stop_reason"] == "reasoning_guard"


def test_final_summaries_without_reasoning_do_not_trip_the_guard(endpoint, run):
    fake = endpoint(final_reasoning="")
    assert run(fake, 12, "--workers", "1") == 0
    assert summary_of(run.output)["stop_reason"] == "completed"
    assert all(
        not turn.get("thinking")
        for record in episodes(run.output)
        for turn in record["messages"]
        if turn["role"] == "assistant" and not turn.get("tool_calls")
    )


def test_the_guard_passes_when_most_turns_carry_reasoning(endpoint, run):
    assert run(endpoint(), 10, "--workers", "2") == 0
    assert summary_of(run.output)["stop_reason"] == "completed"


def test_max_turns_defaults_to_the_environments_value():
    source = Path(ts.__file__).with_name("environment.py").read_text(encoding="utf-8")
    environment_default = next(
        node.value.value
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", None) == "DEFAULT_MAX_TURNS"
    )
    args = ts.build_parser().parse_args([])
    assert args.max_turns == ts.DEFAULT_MAX_TURNS == environment_default == 20
    assert inspect.signature(ts.play_task).parameters["max_turns"].default == 20
    assert args.workers == 8 and args.max_usd == 8.0


def test_the_summary_reports_the_run(endpoint, run):
    assert run(endpoint(), 3, "--workers", "2") == 0
    summary = summary_of(run.output)
    assert summary["tasks_done"] == 3 and summary["tasks_skipped_resume"] == 0
    assert summary["passed"] == 3 and summary["pass_rate"] == 1.0
    assert summary["cost_usd"] == pytest.approx(3 * 2 * (1000 * 0.15 + 2000 * 0.60) / 1e6)
    assert summary["prompt_tokens"] == 3 * 2 * 1000 and summary["completion_tokens"] == 3 * 2 * 2000
    assert summary["stop_reason"] == "completed"
    for episode in episodes(run.output):
        assert episode["passed"] is True and episode["turns"] == 2
        assert episode["usage"]["prompt_tokens"] == 2000 and episode["usage"]["completion_tokens"] == 4000


@pytest.fixture
def sleeps(monkeypatch):
    """Retry waits, recorded instead of slept."""
    waited = []
    monkeypatch.setattr(ts, "_sleep", waited.append)
    return waited


ONE_TASK_COST = 2 * (1000 * 0.15 + 2000 * 0.60) / 1e6


def test_a_429_is_retried_and_the_task_finishes(endpoint, run, sleeps):
    fake = endpoint(script=[(429, {})])
    assert run(fake, 1) == 0
    assert len(episodes(run.output)) == 1 and fake.requests == 3
    assert len(sleeps) == 1 and 2 <= sleeps[0] <= 2.5
    assert ledger_of(run.output)["cost_usd"] == pytest.approx(ONE_TASK_COST)
    assert summary_of(run.output)["abandoned_after_retries"] == 0


@pytest.mark.parametrize("status", [500, 502, 503])
def test_5xx_is_retried(endpoint, run, sleeps, status):
    fake = endpoint(script=[(status, {})])
    assert run(fake, 1) == 0
    assert len(episodes(run.output)) == 1 and fake.requests == 3


def test_a_dropped_connection_is_retried(endpoint, run, sleeps, monkeypatch):
    real = ts.urllib.request.urlopen
    calls = []

    def flaky(*args, **kwargs):
        calls.append(1)
        if len(calls) == 1:
            raise ConnectionResetError("reset")
        if len(calls) == 2:
            raise TimeoutError("timed out")
        return real(*args, **kwargs)

    monkeypatch.setattr(ts.urllib.request, "urlopen", flaky)
    assert run(endpoint(), 1) == 0
    assert len(episodes(run.output)) == 1 and len(sleeps) == 2


def test_retry_after_is_honoured(endpoint, run, sleeps):
    fake = endpoint(script=[(429, {"Retry-After": "7"}), (503, {"Retry-After": "0"})])
    assert run(fake, 1) == 0
    assert sleeps == [7.0, 0.0]


def test_the_wait_backs_off_and_is_capped(endpoint, run, sleeps):
    fake = endpoint(fail_when=lambda body: 503)
    assert run(fake, 1) == 0
    assert fake.requests == 5 and len(sleeps) == 4
    for wait, base in zip(sleeps, [2, 4, 8, 16], strict=False):
        assert base <= wait <= base * 1.25
    assert ts.retry_wait(6, None) <= 60 and ts.retry_wait(9, None) <= 60
    assert ts.retry_wait(2, 500.0) == 60


@pytest.mark.parametrize("status", [400, 401, 403, 404])
def test_client_errors_are_not_retried(endpoint, run, sleeps, status):
    fake = endpoint(script=[(status, {})] * 10)
    with pytest.raises(urllib.error.HTTPError):
        run(fake, 1)
    assert fake.requests == 1 and sleeps == []
    assert not Path(str(run.output) + ".ledger.json").exists()
    assert summary_of(run.output)["stop_reason"].startswith("crashed")


def test_exhausted_retries_abandon_only_that_task(endpoint, run, sleeps, capsys):
    bad = ts.task_prompt(run.tasks[1])
    assert all(ts.task_prompt(task) != bad for task in run.tasks[:3] if task is not run.tasks[1])
    fake = endpoint(fail_when=lambda body: 503 if body["messages"][1]["content"] == bad else None)
    assert run(fake, 3, "--workers", "1") == 0
    done = [episode["id"] for episode in episodes(run.output)]
    assert done == [run.tasks[0]["task_id"], run.tasks[2]["task_id"]]
    summary = summary_of(run.output)
    assert summary["abandoned_after_retries"] == 1 and summary["tasks_done"] == 2
    assert summary["stop_reason"] == "completed"
    assert "abandoned_after_retries=1" in capsys.readouterr().out
    assert ledger_of(run.output)["cost_usd"] == pytest.approx(2 * ONE_TASK_COST)

    fake.fail_when = None  # the next run replays the abandoned task
    assert run(fake, 3, "--workers", "1") == 0
    assert sorted(episode["id"] for episode in episodes(run.output)) == [task["task_id"] for task in run.tasks[:3]]
    assert summary_of(run.output)["abandoned_after_retries"] == 0


def test_the_cap_check_runs_before_every_attempt(endpoint, run, sleeps, monkeypatch):
    reserved, released = [], []
    real_reserve, real_release = ts.SpendLedger.reserve, ts.SpendLedger.release
    monkeypatch.setattr(ts.SpendLedger, "reserve", lambda self, m: reserved.append(1) or real_reserve(self, m))
    monkeypatch.setattr(ts.SpendLedger, "release", lambda self, e: released.append(1) or real_release(self, e))
    fake = endpoint(script=[(503, {}), (429, {})])
    assert run(fake, 1) == 0
    assert fake.requests == 4 and len(reserved) == 4 and len(released) == 2


def test_the_cap_stops_a_retry_before_it_is_sent(endpoint, run, sleeps, monkeypatch):
    refuse_after = []
    real_reserve = ts.SpendLedger.reserve

    def reserve(self, messages):
        refuse_after.append(1)
        if len(refuse_after) > 1:
            self.exhausted = True
            raise ts.BudgetExceeded("spend cap")
        return real_reserve(self, messages)

    monkeypatch.setattr(ts.SpendLedger, "reserve", reserve)
    fake = endpoint(script=[(503, {})])
    assert run(fake, 1) == ts.EXIT_BUDGET
    assert fake.requests == 1
    assert summary_of(run.output)["stop_reason"] == "budget"
