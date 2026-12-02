"""Foreground supervisor for one reserved slot. The trusted phase CLI supplies the grant,
clean environment, repo cwd and fixed preview argv. No PID from disk is a signal target.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import signal
import stat
import subprocess
import sys
import time
from contextlib import ExitStack
from pathlib import Path

from .paired_host import process_instance
from .paired_plan import digest, file_digest, number, require, serve_flags

LAUNCH, STOP, SHUTDOWN = RECEIPTS = ("launch.json", "stop.json", "shutdown.json")
_GRACE = 60.0
_CLEANUP = 5.0
_POLL = 0.1
_LIMIT = 2 * 1024 * 1024
_SHA = re.compile(r"[0-9a-f]{64}")


def _stat(path: Path, *, directory: bool = False) -> os.stat_result:
    info = path.lstat()
    require((stat.S_ISDIR if directory else stat.S_ISREG)(info.st_mode), "linked or wrong file")
    return info


def _private(info: os.stat_result) -> None:
    require(
        os.name == "posix" and info.st_uid == os.getuid() and not info.st_mode & 0o077,
        "need private owned slot",
    )


def _read(path: Path) -> tuple[dict, str]:
    _stat(path)
    with path.open("rb") as f:
        raw = f.read(_LIMIT + 1)
    require(len(raw) <= _LIMIT, "oversized slot receipt")
    doc = json.loads(raw)
    require(isinstance(doc, dict), "expected slot receipt object")
    return doc, hashlib.sha256(raw).hexdigest()


def _create(path: Path):
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0)
    return os.fdopen(os.open(path, flags, 0o600), "wb")


def _publish(path: Path, doc: dict) -> str:
    # Neither a partial JSON document nor replacement of an existing request is observable.
    raw = (json.dumps(doc, sort_keys=True, allow_nan=False) + "\n").encode()
    part = path.with_suffix(".json.part")
    f = _create(part)
    try:
        with f:
            f.write(raw)
        os.link(part, path)
    finally:
        part.unlink()
    return hashlib.sha256(raw).hexdigest()


def _binding(d: Path, plan_sha256: str, slot: str) -> dict:
    _stat(d, directory=True)
    begin, pin = _read(d / "begin.json")
    a = begin["assignment"]
    require(
        _SHA.fullmatch(plan_sha256) is not None
        and a["plan_sha256"] == plan_sha256
        and a["assignment"]["name"] == slot == d.name
        and type(a["assignment"]["traced"]) is bool
        and _SHA.fullmatch(begin["window_sha256"]) is not None,
        "slot reservation mismatch",
    )
    return {
        "schema": "trace-supervisor-v1",
        "plan_sha256": plan_sha256,
        "slot": slot,
        "begin_sha256": pin,
        "traced": a["assignment"]["traced"],
    }


def _fresh(d: Path, traced: bool) -> None:
    _private(_stat(d, directory=True))
    inputs = {"begin.json", "engine.json", "sut-info.json"}
    require(
        {p.name for p in d.iterdir()} == inputs | ({"worker"} if traced else set()),
        "launch requires a fresh probed reservation",
    )
    for name in inputs:
        info = _stat(d / name)
        _private(info)
        require(info.st_nlink == 1, "linked launch input")
    if traced:
        _private(_stat(d / "worker", directory=True))
        require(not any((d / "worker").iterdir()), "worker directory is not fresh")


def _stop_fields(d: Path, base: dict, capture: dict | None = None) -> tuple[dict, dict]:
    require(not os.path.lexists(d / "invalid.json"), "record failed")
    _stat(d / "record.started")
    launch, launch_pin = _read(d / LAUNCH)
    record, record_pin = _read(d / "capture.json")
    writers, writers_pin = _read(d / "writers.json")
    before = record["before"]
    require(
        base.items() <= launch.items()
        and launch["status"] == "launched"
        and _SHA.fullmatch(launch["argv_sha256"]) is not None
        and type(launch["pid"]) is int
        and launch["pid"] > 1
        and type(before["pid"]) is int
        and before["pid"] == launch["pid"]
        and _SHA.fullmatch(launch["instance_sha256"]) is not None
        and before["instance_sha256"] == launch["instance_sha256"]
        and record["plan_sha256"] == base["plan_sha256"]
        and record["slot"] == base["slot"]
        and (capture is None or capture == record)
        and bool(writers) == base["traced"]
        and all(
            isinstance(v, dict)
            and isinstance(v.get("instance"), str)
            and _SHA.fullmatch(v["instance"])
            and isinstance(v.get("prefix_sha256"), str)
            and _SHA.fullmatch(v["prefix_sha256"])
            for v in writers.values()
        ),
        "recorded listener, reservation or writers mismatch",
    )
    return launch, {
        **base,
        "status": "stop_requested",
        "launch_sha256": launch_pin,
        "capture_sha256": record_pin,
        "writers_sha256": writers_pin,
    }


def request_stop(d: Path, *, plan_sha256: str, slot: str) -> None:
    """Commit operator intent after record returned; never look up or signal a process."""
    _private(_stat(d, directory=True))
    require(
        not any(os.path.lexists(d / n) for n in (SHUTDOWN, "seal.started", "seal.json")),
        "teardown already finished",
    )
    launch, fields = _stop_fields(d, _binding(d, plan_sha256, slot))
    now = time.time_ns()
    require(now < launch["stop_by_unix_s"] * 1e9, "window spent")
    _publish(
        d / STOP, {**fields, "requested_unix_ns": now, "log_bytes": _stat(d / "server.log").st_size}
    )


def _stop(d: Path, base: dict, capture: dict | None = None) -> tuple[dict, dict, str]:
    launch, fields = _stop_fields(d, base, capture)
    stop, pin = _read(d / STOP)
    require(
        fields.items() <= stop.items()
        and type(stop["requested_unix_ns"]) is int
        and type(launch["launched_unix_ns"]) is int
        and 0 < launch["launched_unix_ns"] <= stop["requested_unix_ns"]
        and number(launch["stop_by_unix_s"])
        and stop["requested_unix_ns"] < launch["stop_by_unix_s"] * 1e9
        and type(stop["log_bytes"]) is int
        and stop["log_bytes"] >= 0,
        "stop request not bound to this completed record",
    )
    return launch, stop, pin


def _clean_log(path: Path, pid: int, offset: int) -> str:
    require(0 <= offset < _stat(path).st_size, "no post-signal server log")
    with path.open("rb") as f:
        f.seek(max(0, offset - 1))
        midline = offset > 0 and f.read(1) != b"\n"
        tail = f.read(_LIMIT + 1)
    require(len(tail) <= _LIMIT, "oversized shutdown log")
    if midline:
        tail = tail.partition(b"\n")[2]
    tail = re.sub(rb"\x1b\[[0-9;]*m", b"", tail)
    # The pinned server logs vanilla uvicorn INFO lines, optionally tagged by vLLM.
    # Require the *start* as well as completion after our TERM, not a stale substring.
    prefix = rb"^(?:\(APIServer pid=%d\)[ \t]*)?INFO:[ \t]+" % pid
    witness = re.findall(
        prefix + rb"(Shutting down|Application shutdown complete\.)\r?$", tail, re.M
    )
    require(
        witness == [b"Shutting down", b"Application shutdown complete."]
        and not re.search(
            rb"\b(?:ERROR|CRITICAL|FATAL|Traceback)\b|Application shutdown failed", tail
        ),
        "orderly post-signal uvicorn shutdown not verified",
    )
    return file_digest(path)


def _proof(d: Path, base: dict, end: dict, capture: dict | None = None) -> str:
    launch, stop, stop_pin = _stop(d, base, capture)
    require(
        base.items() <= end.items()
        and end["status"] == "orderly"
        and end["launch_sha256"] == stop["launch_sha256"]
        and end["stop_sha256"] == stop_pin
        and end["signal"] == "SIGTERM"
        and end["forced"] is False
        and type(end["returncode"]) is int
        and end["returncode"] in (0, -signal.SIGTERM)
        and type(end["signal_unix_ns"]) is int
        and type(end["wait_unix_ns"]) is int
        and stop["requested_unix_ns"]
        <= end["signal_unix_ns"]
        <= end["wait_unix_ns"]
        < launch["stop_by_unix_s"] * 1e9
        and end["wait_unix_ns"] - end["signal_unix_ns"] <= _GRACE * 1e9
        and type(end["log_offset"]) is int
        and stop["log_bytes"] <= end["log_offset"],
        "no qualifying shutdown receipt",
    )
    return _clean_log(d / "server.log", launch["pid"], end["log_offset"])


def check_shutdown(d: Path, *, plan_sha256: str, slot: str, capture: dict) -> None:
    """Offline, including on an exported copy: recompute bindings and log evidence."""
    require(isinstance(capture, dict), "expected captured listener")
    end, _ = _read(d / SHUTDOWN)
    pin = _proof(d, _binding(d, plan_sha256, slot), end, capture)
    require(end["server_log_sha256"] == pin, "server log changed after wait")


def _runtime() -> None:
    require(
        sys.platform == "linux"
        and hasattr(os, "pidfd_open")
        and hasattr(signal, "pidfd_send_signal")
        and signal.getsignal(signal.SIGCHLD) == signal.SIG_DFL,
        "need foreground Linux parent with pidfd support and normal child wait status",
    )


def _cleanup(child: subprocess.Popen, fd: int | None, end: dict) -> None:
    """Never use a receipt PID. Only this foreground thread waits for this direct child."""

    def send(sig: int) -> None:
        if fd is None:  # pidfd_open itself failed; sole parent still owns the unreaped child.
            child.send_signal(sig)
        else:
            signal.pidfd_send_signal(fd, sig)

    if child.poll() is not None:
        return
    try:
        if end["signal"] is None:
            send(signal.SIGTERM)
        child.wait(timeout=_CLEANUP)
    except (OSError, subprocess.TimeoutExpired):
        if child.poll() is not None:
            return
        try:
            send(signal.SIGKILL)
            end["forced"] = True
        except ProcessLookupError:
            pass
        child.wait(timeout=_CLEANUP)


def supervise(
    d: Path, *, argv: list[str], plan_sha256: str, slot: str, stop_by_unix_s: float
) -> int:
    """Run exactly the parent's preview in its cwd. 0 only for verified normal shutdown.

    The caller subtracts recovery time from its signed-off absolute cutoff. Neither
    wall-clock corrections nor a TERM in progress extend it. Fault cleanup may take
    up to two further five-second waits; workers/Pod are never separate signal targets.
    """
    _runtime()
    base = _binding(d, plan_sha256, slot)
    _fresh(d, base["traced"])
    require(
        isinstance(argv, list)
        and argv[1:3] == ["-m", "vllm.entrypoints.openai.api_server"]
        and Path(argv[0]).is_absolute()
        and argv[0] == os.environ.get("ENGINE_PYTHON")
        and os.environ.get("HF_HUB_OFFLINE") == "1"
        and bool(os.environ.get("VLLM_API_KEY")),
        "need fixed offline, authenticated engine preview",
    )
    flags = serve_flags(argv[3:])
    require(
        flags.get("--host") == ["127.0.0.1"]
        and flags.get("--port") == ["8000"]
        and "--api-key" not in flags,
        "need pinned loopback launch",
    )
    require(number(stop_by_unix_s) and stop_by_unix_s > time.time(), "no remaining window")
    limit = time.monotonic() + (stop_by_unix_s - time.time())
    interrupted = ""

    def interrupt(signum, _frame):
        nonlocal interrupted
        interrupted = "budget_stop" if signum == getattr(signal, "SIGALRM", None) else "interrupted"

    def remaining() -> float:
        return min(limit - time.monotonic(), stop_by_unix_s - time.time())

    child = None
    fd = None
    end = {
        **base,
        "status": "error",
        "signal": None,
        "forced": False,
        "launch_sha256": None,
        "stop_sha256": None,
        "returncode": None,
    }
    with ExitStack() as stack:
        for name in ("SIGINT", "SIGTERM", "SIGHUP", "SIGALRM"):
            sig = getattr(signal, name, None)
            if sig is not None:
                stack.callback(signal.signal, sig, signal.signal(sig, interrupt))
        log = stack.enter_context(_create(d / "server.log"))  # exclusive launch reservation
        try:
            require(not interrupted and remaining() > 0, "window ended before spawn")
            child = subprocess.Popen(
                argv,
                shell=False,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                cwd=Path.cwd(),
                start_new_session=True,
            )
            fd = os.pidfd_open(child.pid)
            stack.callback(os.close, fd)
            instance = process_instance(child.pid)
            launch = {
                **base,
                "status": "launched",
                "pid": child.pid,
                "instance_sha256": instance,
                "argv_sha256": digest(argv),
                "launched_unix_ns": time.time_ns(),
                "stop_by_unix_s": stop_by_unix_s,
            }
            end["launch_sha256"] = _publish(d / LAUNCH, launch)
            grace_end = float("inf")
            while True:
                if interrupted or remaining() <= 0:
                    end["status"] = interrupted or "budget_stop"
                    break
                if time.monotonic() >= grace_end:
                    end["status"] = "stop_timeout"
                    break
                if child.poll() is not None:
                    end["wait_unix_ns"] = time.time_ns()
                    if not end["signal"]:
                        end["status"] = "unexpected_exit"
                    elif child.returncode in (0, -signal.SIGTERM):
                        # uvicorn can re-raise the delivered TERM after lifespan shutdown.
                        require(
                            os.path.samestat(os.fstat(log.fileno()), _stat(d / "server.log")),
                            "server log was replaced",
                        )
                        end.update(status="orderly", returncode=child.returncode)
                        end["server_log_sha256"] = _proof(d, _binding(d, plan_sha256, slot), end)
                    break
                require(not os.path.lexists(d / "invalid.json"), "record failed")
                if not end["signal"] and os.path.lexists(d / STOP):
                    _private(_stat(d / STOP))
                    current, stop, stop_pin = _stop(d, _binding(d, plan_sha256, slot))
                    info = os.fstat(log.fileno())
                    require(
                        current == launch
                        and stop["launch_sha256"] == end["launch_sha256"]
                        and os.path.samestat(info, _stat(d / "server.log"))
                        and info.st_size >= stop["log_bytes"]
                        and process_instance(child.pid) == instance,
                        "changed launch or log",
                    )
                    if child.poll() is not None or interrupted or remaining() <= 0:
                        continue
                    offset, when = os.fstat(log.fileno()).st_size, time.time_ns()
                    signal.pidfd_send_signal(fd, signal.SIGTERM)
                    end.update(
                        signal="SIGTERM",
                        signal_unix_ns=when,
                        log_offset=offset,
                        stop_sha256=stop_pin,
                    )
                    grace_end = time.monotonic() + _GRACE
                time.sleep(max(0.0, min(_POLL, remaining(), grace_end - time.monotonic())))
        except KeyboardInterrupt:
            end["status"] = "interrupted"
        except (ValueError, OSError, TypeError, KeyError, subprocess.SubprocessError):
            end["status"] = interrupted or ("budget_stop" if remaining() <= 0 else "error")
        finally:
            if child is not None:
                try:
                    _cleanup(child, fd, end)
                except (OSError, subprocess.SubprocessError):
                    end["status"] = "error"
                end["returncode"] = child.returncode
                if child.returncode is not None:
                    end.setdefault("wait_unix_ns", time.time_ns())
        _publish(d / SHUTDOWN, end)
    return 0 if end["status"] == "orderly" else 1
