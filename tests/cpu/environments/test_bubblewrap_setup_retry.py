"""Bubblewrap setup retries cannot replay a program that started."""

import contextlib
import os
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from halo.environments.sandbox import bubblewrap as bwrap
from halo.environments.sandbox.local import LocalSubprocessSandbox
from halo.environments.sandbox.results import SandboxInfraError, SandboxResult
from halo.environments.sandbox.workspace import Owner

ERROR = "bwrap: loopback: Failed RTM_NEWADDR: No such file or directory"


@pytest.fixture
def sandbox(monkeypatch):
    sandbox = object.__new__(bwrap.BubblewrapSandbox)
    sandbox.setup_retries = 0
    sandbox.program_owner = Owner(os.getuid(), os.getgid())
    sandbox._keyring_filter = b""
    monkeypatch.setattr(bwrap._jail_reaper, "held", contextlib.nullcontext)
    monkeypatch.setattr(sandbox, "_jail_prefix", lambda: ["bwrap", "--seccomp", bwrap._FILTER_FD_PLACEHOLDER])
    monkeypatch.setattr(bwrap.time, "sleep", lambda _: None)
    return sandbox


@pytest.mark.parametrize("started", [None, (123, 124)])
def test_one_shot_setup_retries_count_and_recover(sandbox, monkeypatch, started):
    calls = []

    def run(self, argv, **kwargs):
        calls.append(argv)
        if len(calls) < 3:
            return "", ERROR, 1, False
        os.write(kwargs["inherited"][-1], b".")
        return "ok", "", 0, False

    monkeypatch.setattr(LocalSubprocessSandbox, "_run_in_new_session", run)
    result = sandbox._run_in_new_session(
        sandbox._wrap_command(["python", "main.py"], "/tmp"), stdin="", timeout=1, cwd="/tmp", env={}, started=started
    )
    assert result == ("ok", "", 0, False)
    assert len(calls) == 3
    assert sandbox.setup_retries == 2


@pytest.mark.parametrize(
    "started,error", [(True, ERROR), (False, "candidate: " + ERROR), (False, "bwrap: another failure")]
)
def test_one_shot_started_or_other_error_never_retries(sandbox, monkeypatch, started, error):
    calls = []

    def run(self, argv, **kwargs):
        calls.append(argv)
        if started:
            os.write(kwargs["inherited"][-1], b".")
        return "", error, 1, False

    monkeypatch.setattr(LocalSubprocessSandbox, "_run_in_new_session", run)
    assert (
        sandbox._run_in_new_session(
            sandbox._wrap_command(["python"], "/tmp"), stdin="", timeout=1, cwd="/tmp", env={}
        )[1]
        == error
    )
    assert len(calls) == 1
    assert sandbox.setup_retries == 0


def test_one_shot_persistent_setup_error_is_infra(sandbox, monkeypatch):
    run = Mock(return_value=("", ERROR, 1, False))
    monkeypatch.setattr(LocalSubprocessSandbox, "_run_in_new_session", run)
    with pytest.raises(SandboxInfraError, match="bwrap: loopback"):
        sandbox._run_in_new_session(sandbox._wrap_command(["python"], "/tmp"), stdin="", timeout=1, cwd="/tmp", env={})
    assert run.call_count == 5
    assert sandbox.setup_retries == 4


def test_batch_failure_after_run_request_never_replays_current_input(monkeypatch):
    session = object.__new__(bwrap.BubblewrapSession)
    session._executor = object()
    session._batch_lost = False
    session.workspace = Mock(path="/tmp")
    session._ready = Mock(return_value=(object(), None))
    jail = Mock()
    jail.run.side_effect = SandboxInfraError(ERROR)
    monkeypatch.setattr(bwrap, "_BatchJail", Mock(return_value=jail))
    fallback = Mock(return_value=iter([SandboxResult(stdout="later", returncode=0)]))
    monkeypatch.setattr(bwrap.LocalSession, "run_batch", fallback)
    results = list(session.run_batch("pass", ["current", "later"]))
    assert results[0].error and ERROR in results[0].error
    assert results[1].stdout == "later"
    assert list(fallback.call_args.args[1]) == ["later"]
    jail.run.assert_called_once()


@pytest.mark.parametrize("failures", [2, 5])
def test_batch_setup_retry_and_persistent_infra(sandbox, monkeypatch, tmp_path, failures):
    jail = object.__new__(bwrap._BatchJail)
    jail._sandbox = sandbox
    jail._dirs = SimpleNamespace(workdir=str(tmp_path))
    jail._config = {}
    jail._proc = None
    jail._resources = contextlib.ExitStack()
    calls = []

    def command(dirs):
        calls.append(dirs)
        if len(calls) <= failures:
            source = f"import sys;sys.stderr.write({ERROR!r});sys.exit(1)"
        else:
            source = "import socket;s=socket.socket(fileno=0);s.recv(65536);s.send(b'{\"ready\":true}');s.recv(65536)"
        return [sys.executable, "-c", source, bwrap._FILTER_FD_PLACEHOLDER]

    monkeypatch.setattr(sandbox, "_batch_jail_command", command)
    try:
        if failures == 5:
            with pytest.raises(SandboxInfraError, match="after 5 attempts"):
                jail._launch()
            assert len(calls) == 5
            assert sandbox.setup_retries == 4
        else:
            jail._launch()
            assert len(calls) == 3
            assert sandbox.setup_retries == 2
    finally:
        jail.close()


def test_one_shot_marker_is_written_and_closed_before_program(sandbox, monkeypatch, tmp_path):
    monkeypatch.setattr(sandbox, "_jail_prefix", lambda: [])
    # Keep the real trusted inner wrapper; remove only the bubblewrap mount argv in this local launcher test.
    wrapped = sandbox._wrap_command(
        [sys.executable, "-c", f"import sys;sys.stderr.write({ERROR!r});sys.exit(1)"], str(tmp_path)
    )
    wrapped = wrapped[wrapped.index("setsid") + 1 :]
    wrapped += [bwrap._FILTER_FD_PLACEHOLDER]
    # The filter placeholder must be present once, but is just an unused argument to the program here.
    stdout, stderr, code, timed_out = sandbox._run_in_new_session(
        wrapped, stdin="", timeout=1, cwd=str(tmp_path), env={}
    )
    assert (stdout, stderr, code, timed_out) == ("", ERROR, 1, False)
    assert sandbox.setup_retries == 0


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
