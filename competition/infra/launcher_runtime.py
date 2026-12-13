"""Source snapshots, credentials, evidence and compute limits for cloud launchers."""

import io
import json
import math
import os
import signal
import subprocess
import sys
import tarfile
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from uuid import uuid4

from huggingface_hub import get_token
from modal.config import Config

REPO = Path(__file__).resolve().parents[2]
TRAINER_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
SERVER_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"


def read_ref_file(ref: str, path: str) -> str:
    relative = PurePosixPath(path)
    if relative.is_absolute() or ".." in relative.parts or "\\" in path:
        raise ValueError("Config and entrypoint paths must be relative to the selected git ref")
    return subprocess.check_output(["git", "show", f"{ref}:{path}"], cwd=REPO).decode("utf-8")


def load_ref(ref: str) -> tuple[str, bytes]:
    sha = subprocess.check_output(["git", "rev-parse", "--verify", f"{ref}^{{commit}}"], cwd=REPO).decode().strip()
    archive = subprocess.check_output(["git", "-c", "core.autocrlf=false", "archive", "--format=tar", sha], cwd=REPO)
    normalized = io.BytesIO()
    with tarfile.open(fileobj=io.BytesIO(archive)) as source, tarfile.open(fileobj=normalized, mode="w") as target:
        for member in source:
            path = PurePosixPath(member.name)
            if path.is_absolute() or ".." in path.parts:
                raise ValueError("Unsafe path in git archive")
            if (
                path.name == ".env"
                or path.name.startswith(".env.")
                and path.suffix not in {".example", ".sample", ".template", ".dist"}
            ):
                raise ValueError("Git ref contains a real environment file; no upload attempted")
            if member.isfile():
                content = source.extractfile(member).read()
                if b"\0" not in content:
                    try:
                        content.decode("utf-8")
                    except UnicodeDecodeError:
                        pass
                    else:
                        content = content.replace(b"\r\n", b"\n")
                member.size = len(content)
                target.addfile(member, io.BytesIO(content))
            else:
                target.addfile(member)
    return sha, normalized.getvalue()


def project_secret(name: str) -> str:
    value = os.environ.get(name, "")
    if not value and (REPO / ".env").is_file():
        for line in (REPO / ".env").read_text(encoding="utf-8-sig").splitlines():
            key, separator, candidate = line.partition("=")
            if separator and key.strip() == name:
                value = candidate.strip().strip('"').strip("'")
                break
    if not value and name == "HF_TOKEN":
        value = get_token() or ""
    return value


def redact(text: str, secrets: tuple[str, ...] | list[str]) -> str:
    for secret in sorted(filter(None, secrets), key=len, reverse=True):
        text = text.replace(secret, "[REDACTED]")
    return text


def sensitive_values() -> tuple[str, ...]:
    values = tuple(
        project_secret(name) for name in ("HF_TOKEN", "MODAL_TOKEN_SECRET", "MODAL_TOKEN_ID", "WHITECIRCLE_API_KEY")
    )
    profile = Config()
    return (*values, profile.get("token_secret") or "", profile.get("token_id") or "")


def redacted_cli(main) -> None:
    try:
        main()
    except BaseException as exc:
        if isinstance(exc, SystemExit) and (exc.code is None or isinstance(exc.code, int)):
            raise
        print(redact(f"{type(exc).__name__}: {exc}", sensitive_values()), file=sys.stderr)  # noqa: T201
        raise SystemExit(1) from None


@contextmanager
def shield_cleanup():
    previous = {sig: signal.signal(sig, signal.SIG_IGN) for sig in (signal.SIGINT, signal.SIGTERM)}
    try:
        yield
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


def redacted_remote_script(code: str) -> str:
    return (
        """
import os as _os
import sys as _sys
import traceback as _traceback
_secrets = sorted(filter(None, (_os.environ.get(k) for k in
    ('HF_TOKEN', 'MODAL_TOKEN_SECRET', 'MODAL_TOKEN_ID', 'WHITECIRCLE_API_KEY'))), key=len, reverse=True)
def _redact(value):
    for secret in _secrets:
        value = value.replace(secret, '[REDACTED]')
    return value
class _RedactedStream:
    def __init__(self, stream):
        self.stream = stream
        self.pending = ''
    def write(self, value):
        self.pending += value
        while '\\n' in self.pending:
            line, self.pending = self.pending.split('\\n', 1)
            self.stream.write(_redact(line) + '\\n')
            self.stream.flush()
        return len(value)
    def flush(self):
        self.stream.flush()
    def isatty(self):
        return False
    def finish(self):
        self.stream.write(_redact(self.pending))
        self.pending = ''
        self.stream.flush()
_out, _err = _RedactedStream(_sys.stdout), _RedactedStream(_sys.stderr)
_sys.stdout, _sys.stderr = _out, _err
_status = 0
try:
    exec(compile("""
        + repr(code)
        + """, '<remote>', 'exec'), {'__name__': '__main__'})
except BaseException as _exc:
    if isinstance(_exc, SystemExit) and (_exc.code is None or isinstance(_exc.code, int)):
        _status = _exc.code or 0
    else:
        _err.write(_traceback.format_exc())
        _status = 1
finally:
    _out.finish()
    _err.finish()
raise SystemExit(_status)
"""
    )


def write_json(path: Path, value: object, secrets: tuple[str, ...] | list[str] = ()) -> None:
    path.write_text(
        redact(json.dumps(value, indent=2, default=str, allow_nan=False) + "\n", secrets), encoding="utf-8"
    )


def require_budget(max_usd: float, hourly_usd: float, timeout_seconds: int, workers: int = 1) -> float:
    if not all(math.isfinite(value) and value > 0 for value in (max_usd, hourly_usd, timeout_seconds, workers)):
        raise ValueError("Budget, rate, timeout and worker count must be finite and positive")
    ceiling = hourly_usd * math.ceil(timeout_seconds / 60) / 60 * workers
    if ceiling > max_usd:
        raise ValueError(f"Compute timeout ceiling ${ceiling:.6f} exceeds --max-usd ${max_usd:.6f}")
    return ceiling


def modal_hourly_price(gpu: str | None, cpu: float = 4, memory_gib: float = 80) -> float:
    # Conservative ceilings of the published GPU, CPU and RAM rates, checked 2026-12-05.
    return {None: 0, "H100": 4.2912, "H200": 4.99}[gpu] + cpu * 0.0473 + memory_gib * 0.008


def new_run(prefix: str, ref: str, max_usd: float, run_dir: Path | None = None) -> tuple[Path, dict]:
    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    root = (REPO / "competition/infra/runs").resolve()
    path = root / f"{prefix}-{stamp}-{uuid4().hex[:8]}" if run_dir is None else run_dir.resolve()
    if not path.is_relative_to(root) or path == root:
        raise ValueError("--run-dir must be below competition/infra/runs")
    path.mkdir(parents=True)
    return path, {"run_id": path.name, "ref": ref, "started_at": stamp, "max_usd": max_usd}


def remote_setup(archive_path: str = "/inputs/source.tar", *, serving: bool = False) -> str:
    code = f"""
import os
import sys
import tarfile
from pathlib import Path

source_root = Path('/tmp/halo-source')
source_root.mkdir(parents=True, exist_ok=True)
with tarfile.open({archive_path!r}) as archive:
    archive.extractall(source_root, filter='data')
os.environ['PYTHONIOENCODING'] = 'utf-8'
os.environ['HALO_IN_CONTAINER'] = '1'
"""
    if serving:
        return code + "\nos.chdir('/tmp')\n"
    return (
        code
        + """
os.chdir(source_root)
sys.path.insert(0, str(source_root))
os.environ['PYTHONPATH'] = str(source_root) + (':' + os.environ['PYTHONPATH'] if os.environ.get('PYTHONPATH') else '')
"""
    )
