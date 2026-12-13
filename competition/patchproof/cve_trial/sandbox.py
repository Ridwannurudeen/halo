"""Per-CVE Modal images and sandboxes: the agent workspace and the fresh grading container.

Each CVE image is Debian slim with the package checked out at its vulnerable commit, installed in editable mode
with its test dependencies, and with ``.git`` removed, so the workspace holds no history and no fixed code. Hidden
material (the PoC, the upstream fixed file and the fix's regression tests) never enters the image: the grader writes
it into a fresh sandbox at grade time. Agent sandboxes run with networking blocked.
"""

import json
import shlex
import xml.etree.ElementTree as ET

import modal

REPO_DIR = "/work/repo"
APP_NAME = "patchproof-cve-trial"
SANDBOX_TIMEOUT = 3 * 3600
VISIBLE_TEST_TIMEOUT = 300
LIST_EXCLUDES = ("__pycache__", ".egg-info", ".pytest_cache", ".tox", ".mypy_cache")

_LIST = f"""
import os
out = []
for root, dirs, files in os.walk('.'):
    dirs[:] = sorted(d for d in dirs if not any(x in d for x in {LIST_EXCLUDES!r}))
    for name in sorted(files):
        if not name.endswith('.pyc'):
            out.append(os.path.relpath(os.path.join(root, name), '.').replace(os.sep, '/'))
print('\\n'.join(out))
"""
_READ = """
import sys
try:
    data = open(sys.argv[1], 'rb').read()
except (FileNotFoundError, IsADirectoryError, NotADirectoryError):
    sys.exit(3)
sys.stdout.write(data.decode('utf-8'))
"""
_WRITE = """
import os, sys
path = sys.argv[1]
parent = os.path.dirname(path)
if parent:
    os.makedirs(parent, exist_ok=True)
with open(path, 'wb') as handle:
    handle.write(sys.stdin.buffer.read())
"""


def cve_image(cve: dict) -> modal.Image:
    repo, commit = cve["repo"], cve["vulnerable_commit"]
    install = cve.get("install", "pip install -e .")
    return (
        modal.Image.debian_slim(python_version=cve.get("python", "3.12"))
        .apt_install("git", *cve.get("apt", []))
        .run_commands(
            f"git clone --quiet https://github.com/{repo}.git {REPO_DIR}",
            f"cd {REPO_DIR} && git checkout --quiet {commit}",
            f"cd {REPO_DIR} && {install}",
            f"cd {REPO_DIR} && pip install --quiet pytest {' '.join(cve.get('test_deps', []))}",
            f"rm -rf {REPO_DIR}/.git",
        )
        .workdir(REPO_DIR)
    )


class Workspace:
    """One live sandbox for one episode or one grade."""

    def __init__(
        self, app: modal.App, image: modal.Image, *, block_network: bool = True, cpu: float = 2, memory: int = 4096
    ):
        self.sandbox = modal.Sandbox.create(
            app=app,
            image=image,
            workdir=REPO_DIR,
            block_network=block_network,
            timeout=SANDBOX_TIMEOUT,
            cpu=cpu,
            memory=memory,
        )

    def _exec(self, *args: str, stdin: bytes | None = None, timeout: int | None = None) -> tuple[int, str, str]:
        process = self.sandbox.exec(*args, workdir=REPO_DIR, timeout=timeout)
        if stdin is not None:
            process.stdin.write(stdin)
            process.stdin.write_eof()
            process.stdin.drain()
        stdout = process.stdout.read()
        stderr = process.stderr.read()
        return process.wait(), stdout, stderr

    def read_file(self, path: str) -> str | None:
        code, stdout, _ = self._exec("python", "-c", _READ, path)
        return stdout if code == 0 else None

    def write_file(self, path: str, content: str) -> None:
        code, _, stderr = self._exec("python", "-c", _WRITE, path, stdin=content.encode("utf-8"))
        if code != 0:
            raise OSError(stderr.strip().splitlines()[-1] if stderr.strip() else f"write failed ({code})")

    def list_files(self) -> list[str]:
        _, stdout, _ = self._exec("python", "-c", _LIST)
        return [line for line in stdout.splitlines() if line]

    def run_python(self, code: str, timeout: float) -> tuple[int | None, str, str, bool]:
        status, stdout, stderr = self._exec("timeout", "-s", "KILL", str(int(timeout)), "python", "-c", code)
        return status, stdout, stderr, status in (124, 137)

    def run_visible_tests(self, targets: list[str], extra: list[str] | None = None) -> str:
        status, stdout, stderr = self._exec(
            "timeout",
            "-s",
            "KILL",
            str(VISIBLE_TEST_TIMEOUT),
            "python",
            "-m",
            "pytest",
            "-q",
            "--tb=short",
            "-p",
            "no:cacheprovider",
            *(extra or []),
            *targets,
        )
        if status in (124, 137):
            return f"Error: the visible tests exceeded {VISIBLE_TEST_TIMEOUT}s"
        return (stdout + stderr).strip() or f"pytest exited with code {status}"

    def junit(self, targets: list[str], timeout: int, extra: list[str] | None = None) -> dict:
        """Per-test outcomes for a pytest run: {test_id: passed|failed|error|skipped}, plus the exit status."""
        report = "/tmp/junit.xml"
        self._exec("rm", "-f", report)
        command = [
            "timeout",
            "-s",
            "KILL",
            str(timeout),
            "python",
            "-m",
            "pytest",
            "-q",
            "-p",
            "no:cacheprovider",
            f"--junitxml={report}",
            "-o",
            "junit_family=xunit2",
            *(extra or []),
            *targets,
        ]
        status, stdout, stderr = self._exec(*command)
        xml = self.read_file(report)
        outcomes = parse_junit(xml) if xml else {}
        return {
            "status": status,
            "outcomes": outcomes,
            "tail": (stdout + stderr)[-3000:],
            "command": shlex.join(command),
        }

    def run_script(self, code: str, timeout: int) -> tuple[int, str, str]:
        self.write_file("/tmp/poc.py", code)
        return self._exec("timeout", "-s", "KILL", str(timeout), "python", "/tmp/poc.py")

    def close(self) -> None:
        self.sandbox.terminate()


def parse_junit(xml: str) -> dict:
    outcomes = {}
    for case in ET.fromstring(xml).iter("testcase"):
        name = f"{case.get('classname', '')}::{case.get('name', '')}"
        tags = {child.tag for child in case}
        if "failure" in tags:
            outcomes[name] = "failed"
        elif "error" in tags:
            outcomes[name] = "error"
        elif "skipped" in tags:
            outcomes[name] = "skipped"
        else:
            outcomes[name] = "passed"
    return outcomes


def poc_verdict(status: int, stdout: str) -> str:
    """The PoC prints one JSON line {"verdict": "exploited"|"blocked"|"broken"}; anything else is an error.

    "broken" means a benign control call failed: the code no longer does its normal job."""
    for line in reversed(stdout.strip().splitlines()):
        try:
            value = json.loads(line)
        except ValueError:
            continue
        if isinstance(value, dict) and value.get("verdict") in ("exploited", "blocked", "broken"):
            return value["verdict"]
    return "error"

