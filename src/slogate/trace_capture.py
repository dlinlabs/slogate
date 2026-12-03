"""Private single-slot diagnostic capture. Never starts, stops or selects a server.

The staging wrapper exclusively reserves the slot. Before launching vLLM it must run
scripts/gpu/probe_engine.py and collect_host.py into this slot's engine.json and
sut-info.json (the former actually exercises CUDA; do NOT run it alongside vLLM).
The listener writes server.log here. ON also has a private worker/ directory.
The eventual all-file seal, worker ownership/coverage and plan order live above this API.
"""

from __future__ import annotations

import json
import math
import os
import platform
import re
import stat
import subprocess
import sys
import time
from contextlib import contextmanager
from importlib.metadata import version
from itertools import pairwise
from pathlib import Path, PurePosixPath

import httpx

from . import __version__, graph_capture, trace_gc
from .cli import build_parser, run_once
from .fidelity import FidelityPolicy, assess
from .metrics import distribution
from .paired_host import TRACE_MIDDLEWARE, verify_diagnostic_server
from .paired_plan import digest, file_digest, number, pin
from .replay import ReplayResult
from .report import RECORDS_FILE, RUN_FILE, read_records, read_run
from .trace_requests import clock_domain
from .workload import Workload, load

SCHEMA = "slogate-trace-diagnostic-slot-v2"
URL = "http://127.0.0.1:8000"
WORKLOAD_SHA256 = "821ec458b144aa45b4126af56d360f055615aafeb34ac3467c604144664aa13c"
# Canonical JSON of the repository's E0 config and week3_candidates' small-graphs config.
CONFIG_SHA256 = {
    "A": "3cdd93540fe56725eae5c2bcfa8b1b69c38bf4fc4709a6c993b6625c8841d0f8",
    "B": "f2d4ad0c6aab0661336d85e64486f885d0d94e79890e0176adaa9f25fd3e48b3",
}
_TRANSPORT = {"name": "aiohttp", "version": "3.14.5"}
_INPUTS = ("engine.json", "sut-info.json")
_METRICS = ("metrics-before.txt", "metrics-after.txt")
_IMMUTABLE = (*_INPUTS, *_METRICS, f"capture/{RUN_FILE}", f"capture/{RECORDS_FILE}")
_SHA = re.compile("[0-9a-f]{64}")
_ENTRY = "slogate.vllm_plugin:register"


class CaptureError(ValueError):
    """Public errors have fixed, secret-free messages; never echo procfs, HTTP or JSON."""


def _need(condition: bool, message: str) -> None:
    if not condition:
        raise CaptureError(message)


@contextmanager
def _stage(message: str):
    try:
        yield
    except CaptureError:
        raise
    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        AttributeError,
        IndexError,
        EOFError,
        ArithmeticError,
        ImportError,
        RuntimeError,
        subprocess.SubprocessError,
        httpx.HTTPError,
        SystemExit,
    ) as exc:
        raise CaptureError(f"{message} ({type(exc).__name__})") from None


def _sha(value: object) -> bool:
    return isinstance(value, str) and _SHA.fullmatch(value) is not None


def _assignment(
    config: dict,
    workload: Workload,
    plan_sha256: str,
    slot: str,
    arm: str,
    traced: bool,
) -> str | None:
    _need(
        _sha(plan_sha256)
        and isinstance(slot, str)
        and re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,127}", slot) is not None
        and arm in CONFIG_SHA256
        and type(traced) is bool,
        "invalid diagnostic slot assignment",
    )
    _need(digest(config) == CONFIG_SHA256[arm], "expected the pinned diagnostic arm config")
    _need(
        len(workload.requests) == 787
        and workload.duration_s == 30
        and workload.digest == WORKLOAD_SHA256,
        "expected the original E0 787-request, 30 s workload",
    )
    return digest([plan_sha256, slot]) if traced else None


def _file(path: Path) -> None:
    _need(not path.is_symlink() and path.is_file(), "expected a regular diagnostic artifact")


def _directory(path: Path) -> None:
    _need(not path.is_symlink() and path.is_dir(), "expected a real diagnostic directory")


def _worker(directory: Path, traced: bool) -> None:
    worker = directory / "worker"
    if traced:
        _directory(worker)
    else:
        _need(not worker.exists() and not worker.is_symlink(), "OFF must not have a worker path")


def _private(path: Path) -> None:
    info = path.lstat()
    _need(
        info.st_uid == os.getuid()
        and stat.S_IMODE(info.st_mode) & 0o077 == 0
        and (stat.S_ISDIR(info.st_mode) or info.st_nlink == 1),
        "diagnostic inputs must be private and owned by this operator",
    )


def _write_new(path: Path, data: bytes) -> None:
    fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY | getattr(os, "O_BINARY", 0), 0o600)
    with os.fdopen(fd, "wb") as stream:
        stream.write(data)


def _artifacts(directory: Path) -> dict[str, str]:
    _directory(directory / "capture")
    for name in _IMMUTABLE:
        _file(directory / name)
    return {name: file_digest(directory / name) for name in _IMMUTABLE}


def _sut(directory: Path, config: dict, traced: bool) -> dict:
    for name in _INPUTS:
        _file(directory / name)
    engine, sut = (json.loads((directory / name).read_bytes()) for name in _INPUTS)
    _need(
        sut["worker_step_trace_requested"] is traced
        and sut["config"] == config
        and sut["engine"] == engine
        and all(engine.get(k) == v for k, v in config["engine"]["expect"].items()),
        "engine/host probe, config or requested worker mode mismatch",
    )
    host = sut["host"]
    devices = host["gpus"]
    _need(isinstance(devices, list) and len(devices) == 1, "expected a single SUT device")
    device = devices[0]
    _need(
        isinstance(device.get("name"), str)
        and config["hardware"]["gpu_name_contains"] in device["name"]
        and engine["gpus"] == [device["name"]]
        and _sha(device.get("device_id"))
        and isinstance(device.get("driver_version"), str)
        and re.fullmatch(r"\d+(?:\.\d+)*", device["driver_version"]) is not None
        and isinstance(host.get("cpu_model"), str)
        and host["cpu_model"] not in ("", "unknown")
        and bool(host.get("kernel"))
        and type(host.get("cpu_count")) is int
        and host["cpu_count"] > 0,
        "missing or contradictory GPU, driver or host identity",
    )
    return sut


def _client_runtime() -> dict:
    return {
        "implementation": sys.implementation.name,
        "platform": sys.platform,
        "kernel": platform.release(),
        "clock_domain": clock_domain(),
        "python": sys.version.split()[0],
        **trace_gc.gc_state(),
        "build_sha256": trace_gc.build_sha256(),
        "gc_baseline": trace_gc.reference(),
        "versions": {p: version(p) for p in ("slogate", "aiohttp", "httpx", "numpy")},
        "path_sha256": digest([sys.executable, sys.prefix, str(Path.cwd())]),
    }


def _check_client(runtime: dict) -> None:
    _need(
        runtime["implementation"] == "cpython"
        and runtime["python"] == "3.12.3"
        and runtime["platform"] == "linux"
        and _sha(runtime["clock_domain"])
        and runtime["gc_enabled"] is True
        and runtime["gc_threshold"] == [700, 10, 10]
        and type(runtime["gc_debug"]) is int
        and runtime["gc_debug"] == 0
        and runtime["profiled"] is False
        and runtime["versions"]["aiohttp"] == _TRANSPORT["version"]
        and runtime["versions"]["httpx"] == "0.28.1"
        and runtime["versions"]["numpy"] == "2.5.5"
        and all(
            isinstance(runtime["versions"].get(k), str) and runtime["versions"][k]
            for k in ("slogate", "httpx", "numpy")
        )
        and _sha(runtime["path_sha256"]),
        "need the unprofiled Linux CPython 3.12.3 client, normal GC and pinned transport",
    )
    _need(
        trace_gc.matches_reference(runtime),
        "client GC permanent generation does not match three clean same-build startup samples",
    )


def client_preflight() -> dict:
    """CPU only, before reservation or replay. Control probes never inherit the client's heap."""
    runtime = _client_runtime()
    _check_client(runtime)
    _need(
        os.environ.get("CLIENT_PYTHON", sys.executable) == sys.executable,
        "wrong declared client interpreter",
    )
    return runtime


def _check_reserved_client(directory: Path, runtime: dict) -> None:
    path = directory / "begin.json"
    _file(path)
    _need(
        json.loads(path.read_bytes()).get("client_runtime_sha256") == digest(runtime),
        "client runtime differs from the checked pre-reservation baseline",
    )


# Metadata/files only: confirm the installed plugin and interpreter in BOTH modes without
# importing vLLM/torch, loading a model or creating a second CUDA context.
_ENGINE_PROBE = """
import hashlib, json, os, sys
from importlib.metadata import distribution, distributions
from importlib.util import find_spec
from pathlib import Path
d = distribution('slogate')
mods = ('slogate.vllm_plugin', 'slogate.step_trace', 'slogate.trace_requests')
paths = [Path(find_spec(m).origin) for m in mods]
print(json.dumps(dict(python=sys.version.split()[0], executable=sys.executable,
    prefix=sys.prefix, base=sys.base_prefix, cwd=os.getcwd(), slogate=d.version,
    entries=[e.value for e in d.entry_points if e.group=='vllm.general_plugins'
             and e.name=='slogate'], paths=[str(p) for p in paths],
    sources=[hashlib.sha256(p.read_bytes()).hexdigest() for p in paths],
    packages=sorted((x.metadata['Name'], x.version) for x in distributions()),
    vllm=distribution('vllm').version, torch=distribution('torch').version)))
"""


def _engine_install(config: dict) -> dict:
    exe = os.environ.get("ENGINE_PYTHON", "")
    _need(Path(exe).is_absolute(), "absolute ENGINE_PYTHON required")
    raw = subprocess.run(
        [exe, "-B", "-c", _ENGINE_PROBE], check=True, capture_output=True, timeout=30
    ).stdout
    e = json.loads(raw)
    prefix = Path(__file__).parent
    sources = [
        file_digest(prefix / name)
        for name in ("vllm_plugin.py", "step_trace.py", "trace_requests.py")
    ]
    _need(
        e["executable"] == exe
        and e["prefix"] != e["base"]
        and e["cwd"] == str(Path.cwd())
        and e["entries"] == [_ENTRY]
        and e["slogate"] == __version__
        and e["sources"] == sources
        and all(e[k] == config["engine"]["expect"][k] for k in ("vllm", "torch"))
        and e["python"] == "3.12.3",
        "pinned engine venv and matching installed slogate plugin not observed",
    )
    return {
        "python": e["python"],
        "slogate": e["slogate"],
        "plugin_entry": _ENTRY,
        "vllm": e["vllm"],
        "torch": e["torch"],
        "sources_sha256": digest(sources),
        "executable_sha256": file_digest(Path(exe)),
        "packages_sha256": digest(e["packages"]),
        "paths_sha256": digest([exe, e["prefix"], e["base"], e["cwd"], e["paths"]]),
    }


def _inode(path: Path) -> str:
    info = path.stat()
    return digest([info.st_dev, info.st_ino])


def _prelaunch_probes(directory: Path, pid: int) -> dict:
    # /proc starttime is in ticks since boot. Use an upper bound (tick quantization
    # plus clock sampling), not the creation time of a lazily materialized /proc inode.
    ticks = int(Path(f"/proc/{pid}/stat").read_bytes().rsplit(b")", 1)[1].split()[19])
    hz = os.sysconf("SC_CLK_TCK")
    boot_elapsed = time.clock_gettime_ns(time.CLOCK_BOOTTIME)
    latest = time.time_ns() - boot_elapsed + ((ticks + 1) * 10**9 // hz) + 50_000_000
    stats = [(directory / n).stat() for n in _INPUTS]
    return {
        "mtime_ns": [s.st_mtime_ns for s in stats],
        "last_change_ns": max(s.st_ctime_ns for s in stats),
        "launch_latest_unix_ns": latest,
    }


def _check_prelaunch(probes: dict) -> None:
    first, second = probes["mtime_ns"]
    change, launch = probes["last_change_ns"], probes["launch_latest_unix_ns"]
    _need(
        all(type(t) is int and t > 0 for t in (first, second, change, launch))
        and first <= second <= change <= launch,
        "need the fresh engine and SUT probe files in that order before listener launch",
    )


def _observe(
    directory: Path,
    pid: int,
    config: dict,
    sut: dict,
    arm: str,
    tag: str | None,
) -> dict:
    _worker(directory, tag is not None)
    log = directory / "server.log"
    _file(log)
    worker = directory / "worker" if tag is not None else None
    with _stage("diagnostic listener, executable, device or environment not verified"):
        live = verify_diagnostic_server(
            pid,
            URL,
            pin("vllm", config),
            sut["host"]["gpus"][0],
            trace_directory=worker,
            trace_slot=tag,
        )
    with _stage("graph startup or listener stdout not verified"):
        graphs = graph_capture.startup_evidence(log, arm, pid=pid)
    return {
        **live,
        "pid": pid,
        "slot_directory": str(directory),
        "graph_startup": graphs,
        "log_inode_sha256": _inode(log),
        "worker_inode_sha256": _inode(worker) if worker else None,
    }


def _clock() -> dict:
    return {"monotonic_ns": time.monotonic_ns(), "unix_ns": time.time_ns()}


def _metrics(directory: Path, name: str) -> dict:
    begin = _clock()
    with _stage("diagnostic /metrics scrape failed"):
        reply = httpx.get(
            URL + "/metrics",
            headers={"Authorization": "Bearer " + os.environ["VLLM_API_KEY"]},
            timeout=10.0,
            trust_env=False,
            follow_redirects=False,
        )
        end = _clock()
        _need(
            reply.status_code == 200
            and reply.headers.get("content-type", "").split(";")[0]
            in ("text/plain", "application/openmetrics-text")
            and bool(reply.content.strip()),
            "expected a successful text /metrics scrape",
        )
        reply.content.decode("utf-8")
        _write_new(directory / name, reply.content)
    return {"start": begin, "end": end}


def _label(plan_sha256: str, slot: str) -> str:
    return f"{SCHEMA}/{plan_sha256}/{slot}"  # Never the release label "<plan>/<pair>".


def capture_slot(
    directory: Path,
    *,
    config: dict,
    workload_path: Path,
    plan_sha256: str,
    slot: str,
    arm: str,
    traced: bool,
    server_pid: int,
) -> None:
    """Capture once into an already reserved, private slot. Keep failures; never retry in place."""
    with _stage("diagnostic slot preflight failed"):
        work = load(workload_path)
        tag = _assignment(config, work, plan_sha256, slot, arm, traced)
        runtime = client_preflight()
        _directory(directory)
        directory = directory.resolve(strict=True)
        _check_reserved_client(directory, runtime)
        _worker(directory, traced)
        _file(directory / "server.log")
        sut = _sut(directory, config, traced)
        for path in [directory, *(directory / n for n in (*_INPUTS, "server.log"))]:
            _private(path)
        if traced:
            _private(directory / "worker")
        _need(
            not any(
                (directory / n).exists() or (directory / n).is_symlink()
                for n in ("capture", "capture.json", *_METRICS)
            ),
            "diagnostic slot already contains capture output",
        )
        hashes = {n: file_digest(directory / n) for n in _INPUTS}
        before = _observe(directory, server_pid, config, sut, arm, tag)
        probes = _prelaunch_probes(directory, server_pid)
        _check_prelaunch(probes)
        install = _engine_install(config)

    scrapes: dict[str, dict] = {}

    def scrape(name: str) -> None:
        scrapes[name] = _metrics(directory, name)

    with _stage("diagnostic warmup or measured replay failed"):
        capture = directory / "capture"
        args = build_parser().parse_args(
            [
                "run",
                "--base-url",
                URL,
                "--workload",
                str(workload_path),
                "--out",
                str(capture),
                "--sut-info",
                str(directory / "sut-info.json"),
                "--warmup-requests",
                "2",
                "--wait-ready-s",
                "15",
                "--api-key-env",
                "VLLM_API_KEY",
            ]
        )
        run_once(
            args,
            work,
            capture,
            _label(plan_sha256, slot),
            trace_slot=tag,
            before_replay=lambda: scrape(_METRICS[0]),
            after_replay=lambda: scrape(_METRICS[1]),
            diagnostic_capture=True,
        )
    with _stage("diagnostic slot final attestation failed"):
        after = _observe(directory, server_pid, config, sut, arm, tag)
        _need(before == after, "listener, mode, trace directory or graph startup changed")
        runtime_after = client_preflight()
        _need(runtime == runtime_after and install == _engine_install(config), "rig changed")
        artifacts = _artifacts(directory)
        _need(all(artifacts[n] == hashes[n] for n in _INPUTS), "slot probe files changed")
        manifest = {
            "schema": SCHEMA,
            "plan_sha256": plan_sha256,
            "slot": slot,
            "arm": arm,
            "traced": traced,
            "untagged_postflight_after_metrics": 1,
            "trace_slot": tag,
            "client_runtime": runtime,
            "client_runtime_after": runtime_after,
            "engine_install": install,
            "prelaunch_probes": probes,
            "before": before,
            "after": after,
            "scrapes": scrapes,
            "artifacts": artifacts,
        }
        doc = read_run(capture)
        manifest["rig_sha256"] = _rig(sut, manifest, doc)
        _write_new(
            directory / "capture.json",
            (json.dumps(manifest, sort_keys=True, indent=2, allow_nan=False) + "\n").encode(),
        )
        validate_capture(
            directory,
            config=config,
            workload=work,
            plan_sha256=plan_sha256,
            slot=slot,
            arm=arm,
            traced=traced,
        )


def _rig(sut: dict, manifest: dict, doc: dict) -> str:
    # Exclude only the intended independent variables (arm, slot/tag, requested trace);
    # never mix the API key, dynamic model cards, listener PID or per-process inodes into a rig.
    return digest(
        [
            sut["host"],
            sut["engine"],
            doc["client"],
            doc["meta"]["base_url"],
            doc["meta"]["replay_config"],
            manifest["client_runtime"],
            manifest["engine_install"],
            manifest["before"]["env_sha256"],
        ]
    )


def _check_identity(
    directory: Path,
    m: dict,
    config: dict,
    sut: dict,
    doc: dict,
    arm: str,
    tag: str | None,
) -> None:
    client, runtime, e = doc["client"], m["client_runtime"], m["engine_install"]
    _check_client(runtime)
    _check_client(m["client_runtime_after"])
    _need(
        digest(m["client_runtime_after"]) == digest(runtime), "client runtime changed after replay"
    )
    _check_reserved_client(directory, runtime)
    _need(
        isinstance(client["host_id"], str)
        and re.fullmatch("[0-9a-f]{12}", client["host_id"]) is not None
        and client["platform"].startswith("Linux-")
        and client["python"] == "3.12.3"
        and client["cpu_count"] == sut["host"]["cpu_count"]
        and runtime["kernel"] == sut["host"]["kernel"]
        and bool(client.get("machine"))
        and client["slogate_version"] == runtime["versions"]["slogate"] == e["slogate"]
        and e["plugin_entry"] == _ENTRY
        and e["python"] == "3.12.3"
        and all(e[k] == sut["engine"][k] for k in ("vllm", "torch"))
        and all(
            _sha(e[k])
            for k in ("paths_sha256", "packages_sha256", "sources_sha256", "executable_sha256")
        ),
        "unverified host, client, engine venv or installed plugin identity",
    )
    live = m["before"]
    # Slot archives can be moved to another host for analysis. Check the original
    # absolute path recorded against the live environment, not this offline mount point.
    original = PurePosixPath(live["slot_directory"])
    _need(original.is_absolute() and ".." not in original.parts, "invalid original slot path")
    _need(
        live == m["after"]
        and type(live["pid"]) is int
        and live["pid"] > 0
        and live["pin_sha256"] == digest(pin("vllm", config))
        and live["device_id"] == sut["host"]["gpus"][0]["device_id"]
        and isinstance(live["gpu_process_instances"], list)
        and bool(live["gpu_process_instances"])
        and all(_sha(p) for p in live["gpu_process_instances"])
        and live["VLLM_BATCH_INVARIANT"] == "0"
        and live["worker_trace"] == ("on" if tag else "off")
        and live["middleware"] == (TRACE_MIDDLEWARE if tag else None)
        and live["trace_slot"] == tag
        and live["trace_dir"] == (str(original / "worker") if tag else None)
        and (_sha(live["worker_inode_sha256"]) if tag else live["worker_inode_sha256"] is None)
        and all(
            _sha(live[k])
            for k in (
                "instance_sha256",
                "listener_sha256",
                "log_inode_sha256",
                "env_sha256",
            )
        ),
        "diagnostic listener instance, arm, device or trace mode not verified across replay",
    )
    _need(
        live["graph_startup"] == graph_capture.startup_evidence(directory / "server.log", arm),
        "resolved graph startup evidence mismatch",
    )
    _need(_rig(sut, m, doc) == m["rig_sha256"], "comparable rig fingerprint mismatch")


def _check_scrapes(directory: Path, m: dict, rr: ReplayResult, tag: str | None) -> None:
    scrapes = m["scrapes"]
    _check_prelaunch(m["prelaunch_probes"])
    _need(scrapes.keys() == set(_METRICS), "missing boundary /metrics scrape")
    for n in _METRICS:
        _need(bool((directory / n).read_text(encoding="utf-8").strip()), "empty /metrics scrape")
    anchors = [scrapes[n][t] for n in _METRICS for t in ("start", "end")]
    for clock in ("unix_ns", "monotonic_ns"):
        times = [a[clock] for a in anchors]
        _need(
            all(type(t) is int and t > 0 for t in times) and times == sorted(times),
            "missing or disordered /metrics clock anchors",
        )
    offsets = [a["unix_ns"] - a["monotonic_ns"] for a in anchors]
    # This tolerance is only for wall-clock stability, never for a crossing.
    _need(
        max(offsets) - min(offsets) <= 50_000_000
        and m["prelaunch_probes"]["launch_latest_unix_ns"] < anchors[0]["unix_ns"]
        and anchors[1]["unix_ns"] / 1e9 <= rr.started_unix_s
        and rr.started_unix_s + rr.wall_s <= anchors[2]["unix_ns"] / 1e9,
        "boundary scrapes do not bracket the measured replay on a stable clock",
    )
    di = rr.diagnostics or {}
    window = di.get("replay_window")
    _need(
        isinstance(window, dict)
        and set(window) == {"clock_domain", "end_clock_domain", "start_ns", "end_ns"}
        and window["clock_domain"]
        == window["end_clock_domain"]
        == m["client_runtime"]["clock_domain"]
        and type(window["start_ns"]) is int
        and type(window["end_ns"]) is int
        and anchors[1]["monotonic_ns"]
        <= window["start_ns"]
        < window["end_ns"]
        <= anchors[2]["monotonic_ns"]
        and rr.wall_s == (window["end_ns"] - window["start_ns"]) / 1e9,
        "boundary scrapes do not bracket the monotonic replay window",
    )
    if tag is None:
        _need("trace_window" not in di, "OFF replay contains diagnostic request tracing")
    else:
        w = di.get("trace_window")
        _need(
            isinstance(w, dict)
            and w.get("slot") == tag
            and all(w.get(k) == v for k, v in window.items())
            and type(w.get("start_ns")) is int
            and type(w.get("end_ns")) is int
            and isinstance(w.get("requests"), list)
            and len(w["requests"]) == len(rr.records),
            "ON replay lacks its measured client window or complete request population",
        )
        # Both views must come from the very same samples, not two nearby clock reads.
        for r, client in zip(rr.records, w["requests"], strict=True):
            _need(
                type(client["launch_ns"]) is int
                and type(client["first_content_ns"]) is int
                and client["launch_ns"] == r.launch_ns
                and client["first_content_ns"] - client["launch_ns"] == r.ttft_ns,
                "ON request contradicts exact client timing evidence",
            )


def _checked_replay(doc: dict, rr: ReplayResult, workload: Workload) -> int:
    _need(
        rr.workload_name == workload.name
        and rr.model == workload.model
        and rr.workload_digest == WORKLOAD_SHA256
        and rr.duration_s == workload.duration_s
        and number(rr.started_unix_s)
        and rr.started_unix_s > 0
        and number(rr.wall_s)
        and rr.wall_s >= rr.duration_s
        and rr.in_flight_limit_hit is False
        and len(rr.records) == len(workload.requests),
        "incomplete replay, clock or workload layout",
    )
    di = rr.diagnostics
    _need(isinstance(di, dict) and "timing_trace" not in di, "unexpected or missing monitors")
    loop, gc_stats = di["event_loop_lag_s"], di["gc"]
    _need(
        type(loop["n"]) is int
        and loop["n"] > 0
        and number(loop["max"])
        and loop["max"] >= 0
        and type(gc_stats["collections"]) is int
        and gc_stats["collections"] >= 0
        and type(gc_stats["dropped"]) is int
        and gc_stats["dropped"] == 0
        and (
            (gc_stats["collections"] == 0 and gc_stats["pause_max"] is None)
            or (
                gc_stats["collections"] > 0
                and number(gc_stats["pause_max"])
                and gc_stats["pause_max"] >= 0
            )
        ),
        "missing or incomplete loop/GC observations",
    )
    start, end = (di["replay_window"][k] for k in ("start_ns", "end_ns"))
    ttfts_ns = []
    for q, r in zip(workload.requests, rr.records, strict=True):
        _need(
            q.id == r.id
            and number(r.scheduled_s)
            and q.arrival_s == r.scheduled_s
            and r.success is True
            and type(r.status) is int
            and r.status == 200
            and r.error is None
            and r.error_phase is None
            and r.finish_reason == "length"
            and r.terminal_usage is True
            and type(r.output_tokens) is int
            and r.output_tokens == q.max_tokens
            and type(r.prompt_tokens) is int
            and r.prompt_tokens == q.input_tokens,
            "unexpected request, schedule, failed stream or incomplete final usage",
        )
        _need(
            isinstance(r.chunk_times_s, list)
            and bool(r.chunk_times_s)
            and isinstance(r.chunk_tokens, list)
            and len(r.chunk_times_s) == len(r.chunk_tokens)
            and all(type(n) is int and 0 < n <= q.max_tokens for n in r.chunk_tokens)
            and r.first_token_s == r.chunk_times_s[0],
            "incomplete visible-token timings",
        )
        times = [
            r.scheduled_s,
            r.launched_s,
            r.headers_s,
            r.first_token_s,
            *r.chunk_times_s,
            r.finished_s,
            rr.wall_s,
        ]
        _need(
            all(number(t) for t in times) and all(a <= b for a, b in pairwise(times)),
            "missing, nonfinite or unordered request timings",
        )
        _need(
            type(r.launch_ns) is int
            and type(r.ttft_ns) is int
            and start <= r.launch_ns <= r.launch_ns + r.ttft_ns <= end
            and r.launched_s == (r.launch_ns - start) / 1e9
            and r.first_token_s == (r.launch_ns + r.ttft_ns - start) / 1e9,
            "missing or contradictory exact launch-to-content timing",
        )
        ttfts_ns.append(r.ttft_ns)
    verdict = assess(rr)
    _need(verdict.valid and doc["fidelity"] == verdict.to_dict(), "invalid replay fidelity")
    # Visible chunks need not equal final usage on these real streams. Preserve that
    # mismatch count; don't discard such requests or reinterpret chunks as native tokens.
    counts = doc["metrics"]["requests"]
    stored = doc["metrics"]["ttft_s"]
    n = len(rr.records)
    # Audit the ordinary floating-point summary on its own terms. It must not be
    # rounded back to ns or used for the diagnostic overhead decision.
    p99 = distribution([r.ttft_s for r in rr.records])["p99"]
    _need(
        counts["offered"] == counts["launched"] == counts["succeeded"] == stored["n"] == n
        and counts["failed"] == 0
        and counts["errors"] == {}
        and counts["usage_token_mismatch"]
        == sum(r.streamed_tokens != r.output_tokens for r in rr.records)
        and number(p99)
        and number(stored["p99"])
        and math.isclose(stored["p99"], p99, rel_tol=1e-12),
        "stored metrics contradict replay records",
    )
    ttfts_ns.sort()
    lo, rem = divmod(99 * (n - 1), 100)
    return (100 - rem) * ttfts_ns[lo] + rem * ttfts_ns[lo + bool(rem)]


def validate_capture(
    directory: Path,
    *,
    config: dict,
    workload: Workload,
    plan_sha256: str,
    slot: str,
    arm: str,
    traced: bool,
) -> dict:
    """Offline only. A complete capture is not a release sample or a verified worker join."""
    with _stage("invalid diagnostic capture evidence"):
        tag = _assignment(config, workload, plan_sha256, slot, arm, traced)
        _directory(directory)
        _worker(directory, traced)
        _file(directory / "capture.json")
        m = json.loads((directory / "capture.json").read_bytes())
        _need(
            m["schema"] == SCHEMA
            and m["plan_sha256"] == plan_sha256
            and m["arm"] == arm
            and m["slot"] == slot
            and m["traced"] is traced
            and type(m.get("untagged_postflight_after_metrics")) is int
            and m["untagged_postflight_after_metrics"] == 1
            and m["trace_slot"] == tag,
            "manifest does not belong to this diagnostic slot/mode",
        )
        _need(m["artifacts"] == _artifacts(directory), "diagnostic artifact hash mismatch")
        capture = directory / "capture"
        doc = read_run(capture, expected_sha256=m["artifacts"][f"capture/{RUN_FILE}"])
        sut = _sut(directory, config, traced)
        meta = doc["meta"]
        _need(
            doc["schema_version"] == 1
            and meta["label"] == _label(plan_sha256, slot)
            and meta["workload"] == workload.summary()
            and meta["base_url"] == URL
            and meta["sut_info"] == sut
            and meta["server"]["version"]["version"] == sut["engine"]["vllm"]
            and any(model.get("id") == workload.model for model in meta["server"]["models"]["data"])
            and meta["replay_config"]
            == {
                "model": workload.model,
                "ignore_eos": True,
                "diagnostic_capture": True,
                "warmup_requests": 2,
                "max_in_flight": 4096,
                "request_timeout_s": 300.0,
                "drain_timeout_s": 300.0,
                "transport": _TRANSPORT,
            }
            and meta["slo"] == {"ttft_s": None, "tpot_s": None}
            and meta["fidelity_policy"] == FidelityPolicy().to_dict(),
            "run namespace, endpoint, settings, model or slot identity mismatch",
        )
        _check_identity(directory, m, config, sut, doc, arm, tag)
        records = read_records(capture, expected_sha256=m["artifacts"][f"capture/{RECORDS_FILE}"])
        rr = ReplayResult.from_dict({**doc["replay"], "records": records})
        _check_scrapes(directory, m, rr, tag)
        p99_ns_x100 = _checked_replay(doc, rr, workload)
        return {
            "ttft_p99_ns_x100": p99_ns_x100,
            "ttft_p99_ms": p99_ns_x100 / 100_000_000,
            "rig_sha256": m["rig_sha256"],
            "start_unix_s": rr.started_unix_s,
            "end_unix_s": rr.started_unix_s + rr.wall_s,
            "replay": rr,
        }
