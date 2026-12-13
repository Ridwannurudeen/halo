"""Exercise source isolation, credential redaction and compute ceilings."""

import io
import os
import signal
import subprocess
import sys
import tarfile
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from competition.infra import launcher_runtime as runtime


@pytest.mark.parametrize(
    "maximum,rate,seconds", [(float("nan"), 5, 60), (1, float("inf"), 60), (1, 5, 0), (-1, 5, 60)]
)
def test_invalid_budget_is_refused(maximum, rate, seconds):
    with pytest.raises(ValueError, match="finite and positive"):
        runtime.require_budget(maximum, rate, seconds)


def test_budget_counts_both_jobs_and_rounds_up_billing_minutes():
    assert runtime.require_budget(1, 6, 61, workers=2) == pytest.approx(0.4)
    with pytest.raises(ValueError, match="exceeds --max-usd"):
        runtime.require_budget(0.39, 6, 61, workers=2)


def test_archive_uses_committed_ref_and_disables_autocrlf():
    sha, archive = runtime.load_ref("HEAD")
    assert len(sha) == 40
    with tarfile.open(fileobj=io.BytesIO(archive)) as source:
        assert ".env" not in source.getnames()
        assert ".git" not in source.getnames()
        assert b"\r\n" not in source.extractfile("competition/infra/launcher_runtime.py").read()


def test_archive_never_reads_working_tree():
    output = io.BytesIO()
    with tarfile.open(fileobj=output, mode="w") as source:
        item = tarfile.TarInfo("program.py")
        item.size = 4
        source.addfile(item, io.BytesIO(b"x=1\n"))
    with patch.object(runtime.subprocess, "check_output", side_effect=[b"a" * 40, output.getvalue()]) as check:
        runtime.load_ref("chosen")
    assert check.call_args_list[1].args[0] == ["git", "-c", "core.autocrlf=false", "archive", "--format=tar", "a" * 40]


def test_redaction_longer_secrets_first_and_no_empty_replacement(tmp_path):
    path = tmp_path / "record.json"
    runtime.write_json(path, {"message": "credential-long credential"}, ["", "credential", "credential-long"])
    assert path.read_text() == '{\n  "message": "[REDACTED] [REDACTED]"\n}\n'


def test_relative_ref_path_cannot_escape():
    with pytest.raises(ValueError, match="relative"):
        runtime.read_ref_file("HEAD", "../.env")


def test_bootstrap_preserves_serving_image_patch_path():
    code = runtime.remote_setup()
    setup_env = code[code.index("os.environ['PYTHONPATH']") :]
    environment = {"PYTHONPATH": "/opt/vllm_patches:/opt/nccl_compat"}
    exec(setup_env, {"os": SimpleNamespace(environ=environment), "source_root": "/tmp/halo-source"})
    assert environment["PYTHONPATH"] == "/tmp/halo-source:/opt/vllm_patches:/opt/nccl_compat"


def test_serving_bootstrap_keeps_image_nccl_type_identity(tmp_path):
    image = tmp_path / "image"
    shim = image / "halo/weight_sync/transport"
    shim.mkdir(parents=True)
    for package in (image / "halo", image / "halo/weight_sync", shim):
        (package / "__init__.py").write_text("")
    (image / "fake_vllm.py").write_text("class ncclUniqueId: pass\n")
    (shim / "nccl_library.py").write_text("from fake_vllm import ncclUniqueId\n")
    source = tmp_path / "checkout"
    library = source / "halo/weight_sync/transport"
    library.mkdir(parents=True)
    for package in (source / "halo", source / "halo/weight_sync", library):
        (package / "__init__.py").write_text("")
    (library / "nccl_library.py").write_text("class ncclUniqueId: pass\n")
    archive_path = tmp_path / "source.tar"
    with tarfile.open(archive_path, "w") as archive:
        archive.add(source / "halo", arcname="halo")
    code = runtime.remote_setup(str(archive_path), serving=True).replace(
        "/tmp/halo-source", (tmp_path / "extracted").as_posix()
    )
    code = code.replace("os.chdir('/tmp')", f"os.chdir({str(tmp_path)!r})")
    code += "\nfrom halo.weight_sync.transport.nccl_library import ncclUniqueId\n"
    code += "from fake_vllm import ncclUniqueId as expected\nassert ncclUniqueId is expected\n"
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONPATH": str(image)},
    )
    assert result.returncode == 0, result.stderr


def test_nested_run_directory_is_confined_and_never_overwritten(tmp_path, monkeypatch):
    monkeypatch.setattr(runtime, "REPO", tmp_path)
    target = tmp_path / "competition/infra/runs/chain-test/sft"
    folder, record = runtime.new_run("sft", "a" * 40, 1, target)
    assert folder == target
    assert record["run_id"] == "sft"
    with pytest.raises(FileExistsError):
        runtime.new_run("sft", "a" * 40, 1, target)
    with pytest.raises(ValueError, match="below competition/infra/runs"):
        runtime.new_run("sft", "a" * 40, 1, tmp_path / "elsewhere")


def test_remote_redaction_covers_split_writes_and_tracebacks(monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "test-sensitive-token")
    code = runtime.redacted_remote_script(
        "import sys\nsys.stdout.write('test-sensitive-')\nsys.stdout.flush()\n"
        "sys.stdout.write('token\\n')\nraise RuntimeError('test-sensitive-token')"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode != 0
    assert "test-sensitive" not in result.stdout + result.stderr
    assert "[REDACTED]" in result.stdout
    assert "RuntimeError: [REDACTED]" in result.stderr


def test_remote_streams_report_no_tty_for_progress_bar_libraries():
    # huggingface_hub's upload_folder asks sys.stderr.isatty(); the merge upload crashed without it.
    code = runtime.redacted_remote_script(
        "import sys\nassert sys.stdout.isatty() is False\nassert sys.stderr.isatty() is False"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_cleanup_shields_both_signals_and_restores_handlers():
    previous = {sig: signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM)}
    with pytest.raises(RuntimeError), runtime.shield_cleanup():
        assert all(signal.getsignal(sig) == signal.SIG_IGN for sig in previous)
        raise RuntimeError("cleanup failed")
    assert all(signal.getsignal(sig) == handler for sig, handler in previous.items())


def test_cli_redacts_prelaunch_failures(monkeypatch, capsys):
    monkeypatch.setattr(runtime, "sensitive_values", lambda: ("private-token",))

    def fail():
        raise RuntimeError("API failed: private-token")

    with pytest.raises(SystemExit) as caught:
        runtime.redacted_cli(fail)
    assert caught.value.code == 1
    assert "private-token" not in capsys.readouterr().err


def test_profile_only_modal_credentials_are_redacted(monkeypatch, capsys):
    monkeypatch.setattr(runtime, "project_secret", lambda name: "")
    monkeypatch.setattr(
        "modal.config.Config.get", lambda self, key: "profile-secret" if key == "token_secret" else "profile-id"
    )

    def fail():
        raise RuntimeError("Modal transport failed: profile-secret profile-id")

    with pytest.raises(SystemExit):
        runtime.redacted_cli(fail)
    output = capsys.readouterr().err
    assert "profile-secret" not in output
    assert "profile-id" not in output
    assert "[REDACTED]" in output
