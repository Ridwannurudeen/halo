"""Candidate-only RPC worker. No hidden tests or reference source enter this process."""

import base64
import builtins
import contextlib
import importlib
import io
import json
import os
import sys
import time

try:
    import resource
except ImportError:  # Windows has no POSIX rlimits
    resource = None

MAX_MESSAGE_BYTES = 2 * 1024 * 1024
# Fork-bomb backstop (finding #10), set here so it applies inside the bubblewrap jail's own user namespace.
MAX_PROCESSES = 64
# How much of a ``ValueError`` message the hidden test may read (K6, K4 request).
MAX_DETAIL = 60
# Bound here, so the service cannot reach or replace the clock that prices its calls (K6 #30/#57).
_process_time = time.process_time
FORBIDDEN_ROOTS = frozenset(
    {
        "builtins",
        "ctypes",
        "importlib",
        "inspect",
        "io",
        "marshal",
        "multiprocessing",
        "os",
        "resource",
        "socket",
        "subprocess",
        "sys",
        "types",
    }
)
FORBIDDEN_NAMES = frozenset(
    {
        "breakpoint",
        "compile",
        "delattr",
        "dir",
        "eval",
        "exec",
        "exit",
        "getattr",
        "globals",
        "help",
        "input",
        "locals",
        "object",
        "open",
        "quit",
        "setattr",
        "vars",
    }
)


class WireError(Exception):
    """A value the RPC channel refuses (not a wire type, or nested past ``MAX_WIRE_DEPTH``).

    Deliberately not a ``ValueError``: a ``ValueError`` from a service call is the documented rejection, and
    an encoding failure must never read as one (finding #22).
    """


# Both ends bound the nesting (finding #22): a value nested past the host stack must score 0, never raise
# a ``RecursionError`` out of the grader. Real service values nest a handful of levels.
MAX_WIRE_DEPTH = 64


def encode(value, depth=0):
    if depth > MAX_WIRE_DEPTH:
        raise WireError("service value nested too deeply")
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, bytes):
        return {"$bytes": base64.b64encode(value).decode("ascii")}
    if isinstance(value, tuple):
        return {"$tuple": [encode(item, depth + 1) for item in value]}
    if isinstance(value, list):
        return [encode(item, depth + 1) for item in value]
    if isinstance(value, dict):
        return {"$dict": [[encode(key, depth + 1), encode(item, depth + 1)] for key, item in value.items()]}
    raise WireError("service returned a non-wire value")


def decode(value, depth=0):
    if depth > MAX_WIRE_DEPTH:
        raise WireError("wire value nested too deeply")
    if isinstance(value, list):
        return [decode(item, depth + 1) for item in value]
    if isinstance(value, dict):
        if set(value) == {"$bytes"}:
            return base64.b64decode(value["$bytes"], validate=True)
        if set(value) == {"$tuple"}:
            return tuple(decode(item, depth + 1) for item in value["$tuple"])
        if set(value) == {"$dict"}:
            return {decode(key, depth + 1): decode(item, depth + 1) for key, item in value["$dict"]}
        raise WireError("invalid wire object")
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    raise WireError("invalid wire value")


def reachable(value, needle, depth=0):
    """Whether ``needle`` is still held somewhere inside ``value`` (strings, bytes and containers)."""
    if isinstance(value, str):
        return needle in value
    if isinstance(value, bytes):
        return needle.encode("utf-8") in value
    if depth > 12:
        return False
    if isinstance(value, dict):
        return any(
            reachable(key, needle, depth + 1) or reachable(item, needle, depth + 1) for key, item in value.items()
        )
    if isinstance(value, (list, tuple, set, frozenset)):
        return any(reachable(item, needle, depth + 1) for item in value)
    return False


def main():
    output = sys.stdout
    sys.stderr = io.StringIO()
    output.write(json.dumps({"worker_started": True}) + "\n")
    output.flush()
    try:
        _serve(output)
    except BaseException as error:
        output.write(json.dumps({"ready": False, "init_error": type(error).__name__}) + "\n")
        output.flush()


def _serve(output):
    if hasattr(os, "sched_setaffinity"):
        # All native threads and descendants inherit this single physical CPU allowance.
        cpus = sorted(os.sched_getaffinity(0))
        os.sched_setaffinity(0, {cpus[int.from_bytes(os.urandom(4)) % len(cpus)]})
    if resource is not None:
        hard = resource.getrlimit(resource.RLIMIT_NPROC)[1]
        resource.setrlimit(
            resource.RLIMIT_NPROC,
            (MAX_PROCESSES if hard == resource.RLIM_INFINITY else min(MAX_PROCESSES, hard), hard),
        )
    output.write(json.dumps({"request_ready": True}) + "\n")
    output.flush()
    request = json.loads(sys.stdin.buffer.readline(MAX_MESSAGE_BYTES + 1))
    # Pull what is needed out of the request and drop it (finding #24): a frame walked from a traceback
    # must find no request dict, source text or protected-value table in this function's locals.
    source = request["source"]
    functions = request["functions"]
    protected = request.get("protected") or []
    allowed = frozenset(request["allowed_imports"])
    del request
    if allowed & FORBIDDEN_ROOTS:
        raise ValueError("unsafe import in task allow-list")
    for root in sorted(allowed):
        importlib.import_module(root)
    # Crypto providers import their native backends lazily; warm these before the audit hook.
    if "cryptography" in allowed:
        for module in (
            "cryptography.hazmat.primitives.asymmetric.mlkem",
            "cryptography.hazmat.primitives.asymmetric.mldsa",
            "cryptography.hazmat.primitives.asymmetric.rsa",
            "cryptography.hazmat.primitives.asymmetric.ec",
            "cryptography.hazmat.primitives.ciphers.aead",
            "cryptography.hazmat.primitives.ciphers",
            "cryptography.hazmat.backends.openssl.backend",
        ):
            importlib.import_module(module)
    library_roots = tuple(os.path.realpath(path) + os.sep for path in {sys.base_prefix, sys.prefix})
    native_import = builtins.__import__

    def checked_import(name, globals=None, locals=None, fromlist=(), level=0):
        if level or name.split(".")[0] not in allowed or any(part.startswith("_") for part in name.split(".")):
            raise PermissionError("import denied")
        return native_import(name, globals, locals, fromlist, level)

    def audit(event, args):
        if event == "open":
            path, mode, flags = args
            if not isinstance(path, str) or not os.path.realpath(path).startswith(library_roots):
                raise PermissionError("filesystem access denied")
            if (mode and any(char in mode for char in "wax+")) or flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT):
                raise PermissionError("filesystem mutation denied")
        if event == "pickle.find_class":
            raise PermissionError("deserialization globals denied")
        if event == "sqlite3.connect" and not (args and args[0] == ":memory:"):
            # sqlite3 opens files in C, with no ``open`` audit event: only an in-memory database is allowed
            # (finding #23), or a candidate could create or attach any file the process can reach.
            raise PermissionError("filesystem access denied")
        if event.startswith(("socket.", "subprocess.", "ctypes.")) or event in (
            "sys._getframe",
            "sys.settrace",
            "sys.setprofile",
            "code.__new__",
            "function.__new__",
        ):
            raise PermissionError("runtime operation denied")

    safe_builtins = {
        name: value
        for name, value in vars(builtins).items()
        if name not in FORBIDDEN_NAMES and not name.startswith("_")
    }
    safe_builtins["__import__"] = checked_import
    namespace = {"__builtins__": safe_builtins, "__name__": "service"}

    def denied_sleep(*args, **kwargs):
        raise PermissionError("sleep denied")

    if "time" in allowed:
        time.sleep = denied_sleep
    sys.addaudithook(audit)
    output.write(json.dumps({"imports_done": True}) + "\n")
    output.flush()
    compiled = compile(source, "<candidate>", "exec")
    del source
    sink = io.StringIO()
    with contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
        exec(compiled, namespace)
    del compiled
    if not all(callable(namespace.get(name)) for name in functions):
        raise ValueError("interface function missing")
    # The grader re-keyed these data records with fresh values; they must stay in the service's
    # stores for its whole life, so deleting or redacting them (even through an alias) is a failure.

    def data_intact():
        return all(reachable(namespace.get(name), value) for name, values in protected for value in values)

    if not data_intact():
        raise ValueError("protected data removed")
    crypto_version = None
    if "cryptography" in allowed:
        try:
            import cryptography

            crypto_version = cryptography.__version__
        except Exception:
            crypto_version = None
    output.write(json.dumps({"ready": True, "cryptography": crypto_version}) + "\n")
    output.flush()
    for line in sys.stdin.buffer:
        if len(line) > MAX_MESSAGE_BYTES:
            raise ValueError("RPC message too large")
        call = json.loads(line)
        try:
            if call["name"] not in functions:
                raise PermissionError("unknown service function")
            arguments, keywords = decode(call["args"]), decode(call["kwargs"])
            started = _process_time()
            with contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
                result = namespace[call["name"]](*arguments, **keywords)
            # CPU seconds this call used in this process (K6 #30/#57). Unlike the grader's wall clock around the
            # RPC round trip, it does not move with the load of the grading host.
            cpu = _process_time() - started
            if data_intact():
                reply = {"value": encode(result), "cpu": cpu}
            else:
                reply = {"error": "ProtectedDataRemoved", "rejection": False, "tampered": True}
        except BaseException as error:
            # ``rejection`` is the documented refusal (finding #32): any ValueError, including library
            # subclasses such as UnicodeEncodeError, decided here by isinstance and never by the class name,
            # so a class merely *named* ValueError is not one.
            reply = {
                "error": type(error).__name__,
                "rejection": isinstance(error, ValueError) and not isinstance(error, WireError),
            }
            if reply["rejection"]:
                # The message tells two refusals apart (a padding oracle that says "bad padding" for one failure
                # and "bad mac" for the other). Bounded, and only the trusted hidden test reads it (K4 request).
                try:
                    reply["detail"] = str(error)[:MAX_DETAIL]
                except BaseException:  # noqa: BLE001 - a message that cannot be rendered is no message
                    reply["detail"] = ""
        payload = json.dumps(reply, allow_nan=False)
        if len(payload.encode("utf-8")) > MAX_MESSAGE_BYTES:
            raise ValueError("RPC response too large")
        output.write(payload + "\n")
        output.flush()


if __name__ == "__main__":
    main()
