"""Staged, diagnostic-only protocol for the pinned 4090 small-graphs comparison."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import time
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from . import trace_capture, trace_gc, trace_supervisor
from .paired_host import process_instance
from .paired_plan import digest, file_digest, require
from .paired_stats import paired_interval
from .trace_evidence import compare_worker_summaries, metrics_delta, worker_summary
from .trace_requests import request_summary
from .workload import Workload, load

MARGIN_MS = 200
PAIRS = 6
UNITS_PER_MS = 100_000_000  # Linear p99 numerator is in hundredths of an integer nanosecond.
SCHEMA = "small-graphs-trace-diagnostic-v2"
WORK = "workload.json.gz"
CONFIGS = {"A": "reference.json", "B": "small-graphs.json"}
TRACE_FILE = re.compile(r"(steps|requests-(?:api|core|send))-([1-9][0-9]*)\.jsonl")


@dataclass(frozen=True)
class Slot:
    name: str
    phase: str
    pair: int
    arm: str
    traced: bool


def schedule() -> list[Slot]:
    result = []
    for phase in ("overhead-A", "overhead-B", "compare"):
        for i in range(1, PAIRS + 1):
            if phase == "compare":
                modes = [("A", True), ("B", True)]
            else:
                modes = [(phase[-1], False), (phase[-1], True)]
            for arm, on in modes if i % 2 else reversed(modes):
                name = f"{phase}-{i:02d}-{arm}-{'on' if on else 'off'}"
                result.append(Slot(name, phase, i, arm, on))
    return result


def _new(path: Path, obj: Any) -> None:
    with path.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, sort_keys=True, indent=2, allow_nan=False)
        f.write("\n")


def read_json(path: Path) -> dict:
    require(not path.is_symlink() and path.is_file(), "missing or linked diagnostic artifact")
    obj = json.loads(path.read_bytes())
    require(isinstance(obj, dict), "expected diagnostic JSON object")
    return obj


def _policy() -> dict:
    return {
        "scope": "diagnostic_only_not_a_release_verdict",
        "primary": "run-level TTFT p99 ms",
        "overhead": "ON minus OFF; entire two-sided sign interval strictly inside (-200,+200) ms",
        "equivalence_bound_ms": MARGIN_MS,
        "pairs_per_phase": PAIRS,
        "block_pairs": 1,
        "require_both_equivalent": True,
        "warmup_requests": 2,
        "untagged_postflight_after_metrics": 1,
        "max_client_launch_loop_gc_ms": 50,
        "client_gc_reference": {"policy": trace_gc.POLICY, "clean_startups": trace_gc.SAMPLES},
        "trace_evidence": "complete joins, queue/prefill deltas, concrete graph mode, ready CUDA",
    }


def prepare(root: Path, source: Path, configs: dict[str, dict]) -> str:
    work = load(source)
    require(
        source.suffix == ".gz" and work.digest == trace_capture.WORKLOAD_SHA256,
        "expected the pinned compressed 787-request workload",
    )
    require(
        {arm: digest(doc) for arm, doc in configs.items()} == trace_capture.CONFIG_SHA256,
        "expected the original reference and small-graphs configs",
    )
    root.mkdir(parents=True, mode=0o700, exist_ok=False)
    for arm, file in CONFIGS.items():
        _new(root / file, configs[arm])
    shutil.copyfile(source, root / WORK)
    slots = schedule()
    plan = {
        "schema": SCHEMA,
        "trial_id": uuid.uuid4().hex,
        "frozen_unix_ns": time.time_ns(),
        "policy": _policy(),
        "schedule": [asdict(s) for s in slots],
        "workload_digest": work.digest,
        "inputs": {f: file_digest(root / f) for f in (*CONFIGS.values(), WORK)},
    }
    (root / "slots").mkdir(mode=0o700)
    _new(root / "plan.json", plan)
    return file_digest(root / "plan.json")


@dataclass(frozen=True)
class Kit:
    root: Path
    pin: str
    frozen_ns: int
    work: Workload
    configs: dict[str, dict]

    @classmethod
    def open(cls, root: Path, pin: str) -> Kit:
        require(not root.is_symlink() and root.is_dir(), "expected diagnostic kit directory")
        root = root.resolve()
        path = root / "plan.json"
        require(path.is_file() and not path.is_symlink(), "invalid diagnostic plan file")
        data = path.read_bytes()
        require(hashlib.sha256(data).hexdigest() == pin, "diagnostic plan file pin mismatch")
        plan = json.loads(data)
        require(
            plan.get("schema") == SCHEMA,
            "unsupported diagnostic plan: use the original release for historical v1 evidence",
        )
        require(
            plan["policy"] == _policy()
            and plan["schedule"] == [asdict(s) for s in schedule()]
            and re.fullmatch(r"[a-f0-9]{32}", plan["trial_id"]) is not None
            and type(plan["frozen_unix_ns"]) is int
            and plan["frozen_unix_ns"] > 0,
            "not the preregistered diagnostic design",
        )
        files = (*CONFIGS.values(), WORK)
        require(
            all((root / f).is_file() and not (root / f).is_symlink() for f in files)
            and (root / "slots").is_dir()
            and not (root / "slots").is_symlink()
            and plan["inputs"] == {f: file_digest(root / f) for f in files},
            "diagnostic kit inputs changed",
        )
        configs = {arm: read_json(root / file) for arm, file in CONFIGS.items()}
        work = load(root / WORK)
        require(
            {arm: digest(doc) for arm, doc in configs.items()} == trace_capture.CONFIG_SHA256
            and work.digest == plan["workload_digest"] == trace_capture.WORKLOAD_SHA256,
            "wrong diagnostic configuration or workload",
        )
        return cls(root, pin, plan["frozen_unix_ns"], work, configs)

    def directory(self, slot: Slot) -> Path:
        return self.root / "slots" / slot.name


def equivalence(deltas_ns_x100: list[int]) -> dict:
    require(
        len(deltas_ns_x100) == PAIRS == 6 and all(type(d) is int for d in deltas_ns_x100),
        "all six exact overhead differences required",
    )
    deltas = [d / UNITS_PER_MS for d in deltas_ns_x100]
    result = paired_interval(deltas, margin_ms=MARGIN_MS, block_pairs=1)
    # For six pairs the two-sided sign interval is [min, max]. Compare before float conversion.
    lo, hi = min(deltas_ns_x100), max(deltas_ns_x100)
    bound = MARGIN_MS * UNITS_PER_MS
    if lo > -bound and hi < bound:
        status = "equivalent"
    elif hi < -bound or lo > bound:
        status = "material_interference"
    else:
        status = "inconclusive"
    return {
        "status": status,
        "on_minus_off_ns_x100": deltas_ns_x100,
        "on_minus_off_ms": deltas,
        "median_ms": result["estimate_ms"],
        "lower_ms": result["lower_ms"],
        "upper_ms": result["upper_ms"],
        "nominal_coverage": result["coverage"],
    }


def _payloads(d: Path, slot: Slot) -> dict[str, str]:
    required = {
        *trace_supervisor.RECEIPTS,
        "begin.json",
        "record.started",
        "writers.json",
        "engine.json",
        "sut-info.json",
        "server.log",
        "metrics-before.txt",
        "metrics-after.txt",
        "capture.json",
        "capture/run.json",
        "capture/records.json.gz",
    }
    allowed_dirs = {"capture"} | ({"worker"} if slot.traced else set())
    result = {}
    for p in d.rglob("*"):
        name = p.relative_to(d).as_posix()
        require(not p.is_symlink(), "linked diagnostic evidence")
        if p.is_dir():
            require(name in allowed_dirs, "unplanned diagnostic directory")
        elif name not in ("seal.json", "seal.started"):
            require(
                p.is_file()
                and (
                    name in required
                    or (slot.traced and p.parent == d / "worker" and TRACE_FILE.fullmatch(p.name))
                ),
                "unplanned diagnostic file: keep unrelated logs outside the slot",
            )
            result[name] = file_digest(p)
    require(required <= result.keys(), "missing diagnostic artifacts")
    return result


def analyze(kit: Kit, slot: Slot, *, at_seal: bool = False) -> dict:
    d = kit.directory(slot)
    v = trace_capture.validate_capture(
        d,
        config=kit.configs[slot.arm],
        workload=kit.work,
        plan_sha256=kit.pin,
        slot=slot.name,
        arm=slot.arm,
        traced=slot.traced,
    )
    rr = v.pop("replay")
    capture = read_json(d / "capture.json")
    bindings = read_json(d / "writers.json")
    require(
        bindings == _writer_bindings(capture, d, slot, live=False, saved=bindings, at_seal=at_seal),
        "trace files differ from the live process binding",
    )
    v["instance"] = capture["before"]["instance_sha256"]
    trace_supervisor.check_shutdown(d, plan_sha256=kit.pin, slot=slot.name, capture=capture)
    metrics = metrics_delta(
        *((d / f"metrics-{key}.txt").read_text(encoding="utf-8") for key in ("before", "after")),
        expected_requests=len(kit.work.requests),
        expected_model=kit.work.model,
        expected_warmups=2,
    )
    require(metrics["usable"], f"unusable metric evidence: {metrics.get('reason')}")
    v["metric_phases"] = metrics["phases"]
    if slot.traced:
        window = rr.diagnostics["trace_window"]
        details = request_summary(d / "worker", rr)
        require(
            details["status"] == "available"
            and details.get("asgi_first_content_send") == "observed",
            f"unavailable native/ASGI request join: {details.get('reason', 'missing_send')}",
        )
        require(
            math.isclose(details["ttft_p99_ms"], v["ttft_p99_ms"], rel_tol=1e-12, abs_tol=1e-5),
            "joined requests do not reconcile with run TTFT p99",
        )
        steps = worker_summary(
            d / "worker",
            start_ns=window["start_ns"],
            end_ns=window["end_ns"],
            clock_domain=window["clock_domain"],
            slot=digest([kit.pin, slot.name]),
            require_close=True,
            min_request_visits=sum(r.max_tokens for r in kit.work.requests),
            capture_sizes=capture["after"]["graph_startup"]["sizes"],
        )
        require(steps["usable"], f"unusable measured worker trace: {steps.get('reason')}")
        require(
            steps["coverage"]["unknown_padding_steps"] == 0,
            "unverified padded size in measured steps",
        )
        # First worker step (normally warmup) reports the serving runner's resolved config.
        step_file = next((d / "worker").glob("steps-*.jsonl"))
        with step_file.open(encoding="utf-8") as lines:
            next(lines)
            first = json.loads(lines.readline())
        cfg = first.get("compilation_config")
        require(
            first.get("kind") == "step"
            and first.get("step_id") == 1
            and isinstance(cfg, dict)
            and cfg.get("mode") == "VLLM_COMPILE"
            and cfg.get("cudagraph_mode") == "FULL_AND_PIECEWISE"
            and isinstance(cfg.get("cudagraph_capture_sizes"), list)
            and all(type(n) is int for n in cfg["cudagraph_capture_sizes"])
            and sorted(cfg["cudagraph_capture_sizes"])
            == capture["after"]["graph_startup"]["sizes"],
            "serving worker compilation config disagrees with the verified startup",
        )
        v.update(requests=details, worker=steps)
    return v


def _controls(rows: dict[str, dict]) -> dict[str, dict]:
    result = {}
    for arm in "AB":
        stage = [s for s in schedule() if s.phase == "overhead-" + arm]
        if all(s.name in rows for s in stage):
            by_key = {(s.pair, s.traced): rows[s.name]["ttft_p99_ns_x100"] for s in stage}
            result[arm] = equivalence(
                [by_key[i, True] - by_key[i, False] for i in range(1, PAIRS + 1)]
            )
    return result


def _permitted(slot: Slot, controls: dict) -> bool:
    required = {"overhead-A": (), "overhead-B": ("A",), "compare": ("A", "B")}[slot.phase]
    return all(controls.get(arm, {}).get("status") == "equivalent" for arm in required)


def _assignment(kit: Kit, slot: Slot, previous: str | None) -> dict:
    return {"plan_sha256": kit.pin, "assignment": asdict(slot), "previous_seal_sha256": previous}


@dataclass
class Progress:
    rows: dict[str, dict]
    seals: list[str]
    active: Slot | None
    pending: Slot | None
    windows: dict[str, str]
    client_runtime_sha256: str | None


def progress(kit: Kit, *, deep: bool) -> Progress:
    """Rebuild gates from source; never accept an operator-edited readiness/report file."""
    slots = schedule()
    entries = {p.name for p in (kit.root / "slots").iterdir()}
    require(entries == {s.name for s in slots[: len(entries)]}, "gap or extra slot in frozen order")
    rows: dict[str, dict] = {}
    seals: list[str] = []
    instances: set[str] = set()
    active = None
    windows: dict[str, str] = {}
    client_pin = None
    rig = None
    end = kit.frozen_ns / 1e9
    for s in slots[: len(entries)]:
        require(
            active is None and _permitted(s, _controls(rows)),
            "slot follows unfinished or blocked controls",
        )
        d = kit.directory(s)
        require(not d.is_symlink() and d.is_dir(), "not a reserved diagnostic directory")
        assignment = _assignment(kit, s, seals[-1] if seals else None)
        begin = read_json(d / "begin.json")
        actual = begin.get("client_runtime_sha256")
        require(
            isinstance(actual, str)
            and re.fullmatch("[0-9a-f]{64}", actual) is not None
            and client_pin in (None, actual),
            "missing or changed client preflight",
        )
        client_pin = actual
        require(
            begin["assignment"] == assignment
            and re.fullmatch(r"[a-f0-9]{64}", begin["window_sha256"])
            and windows.setdefault(s.phase, begin["window_sha256"]) == begin["window_sha256"],
            "reservation or phase authorization changed",
        )
        if not (d / "seal.json").exists():
            active = s
            continue
        seal = read_json(d / "seal.json")
        require(
            (d / "seal.started").is_file() and not (d / "seal.started").is_symlink(),
            "missing seal reservation",
        )
        require(
            seal["assignment"] == assignment
            and seal["files"]["begin.json"] == file_digest(d / "begin.json"),
            "slot seal or predecessor binding mismatch",
        )
        row = seal["summary"]
        if deep:
            require(seal["files"] == _payloads(d, s), "sealed trace payloads changed")
            require(row == analyze(kit, s), "sealed diagnostic summary differs from raw evidence")
        require(
            re.fullmatch(r"[a-f0-9]{64}", row["rig_sha256"])
            and (rig is None or row["rig_sha256"] == rig)
            and re.fullmatch(r"[a-f0-9]{64}", row["instance"])
            and row["instance"] not in instances
            and math.isfinite(row["ttft_p99_ms"])
            and row["ttft_p99_ms"] >= 0
            and type(row["ttft_p99_ns_x100"]) is int
            and row["ttft_p99_ns_x100"] / UNITS_PER_MS == row["ttft_p99_ms"]
            and end <= row["start_unix_s"] < row["end_unix_s"],
            "changed rig, reused listener or overlapping slots",
        )
        rows[s.name] = row
        rig = row["rig_sha256"]
        end = row["end_unix_s"]
        instances.add(row["instance"])
        seals.append(file_digest(d / "seal.json"))
    pending = slots[len(rows)] if len(rows) < len(slots) else None
    return Progress(rows, seals, active, pending, windows, client_pin)


def next_slot(kit: Kit, name: str, *, reserved: bool) -> tuple[Slot, Progress]:
    p = progress(kit, deep=False)
    s = p.pending
    if s is None or s.name != name or (p.active is not None) != reserved:
        raise ValueError("not the expected next slot or reservation state")
    require(_permitted(s, _controls(p.rows)), "prior overhead interval did not qualify")
    if not reserved and s.phase != "overhead-A" and len(p.rows) % (2 * PAIRS) == 0:
        p = progress(
            kit, deep=True
        )  # Recompute the entire prerequisite before crossing a stage gate.
    return s, p


def reserve(kit: Kit, s: Slot, p: Progress, window_pin: str, *, client_runtime_sha256: str) -> None:
    require(
        p.windows.get(s.phase, window_pin) == window_pin,
        "do not extend or replace the approved phase window",
    )
    require(
        re.fullmatch("[0-9a-f]{64}", client_runtime_sha256) is not None
        and p.client_runtime_sha256 in (None, client_runtime_sha256),
        "client preflight differs from the first reservation",
    )
    d = kit.directory(s)
    d.mkdir(mode=0o700)
    _new(
        d / "begin.json",
        {
            "assignment": _assignment(kit, s, p.seals[-1] if p.seals else None),
            "window_sha256": window_pin,
            "client_runtime_sha256": client_runtime_sha256,
        },
    )
    if s.traced:
        (d / "worker").mkdir(mode=0o700)


def writer_prefix(
    path: Path, instance: str, *, prior: dict | None = None, at_seal: bool = False
) -> dict:
    """Pin the live prefix. Only deferred CUDA events and a footer may be appended after record."""
    with path.open("rb") as f:
        info = os.fstat(f.fileno())
        n = info.st_size if prior is None else prior["prefix_bytes"]
        require(type(n) is int and 0 < n <= info.st_size, "trace writer was truncated")
        if at_seal and prior is not None:
            require(
                (info.st_dev, info.st_ino) == (prior["device"], prior["inode"]),
                "live writer file replaced",
            )
        h = hashlib.sha256()
        left = n
        while left:
            block = f.read(min(1024 * 1024, left))
            require(bool(block), "truncated live trace")
            h.update(block)
            left -= len(block)
        f.seek(n - 1)
        require(f.read(1) == b"\n", "partial last live trace row")
        while line := f.readline(4096):
            event = json.loads(line) if len(line) < 4096 and line.endswith(b"\n") else None
            require(
                prior is not None
                and path.name.startswith("steps-")
                and isinstance(event, dict)
                and event.get("kind") in ("cuda", "close"),
                "unexpected writes after live trace bound",
            )
    return {
        "instance": instance,
        "device": info.st_dev if prior is None else prior["device"],
        "inode": info.st_ino if prior is None else prior["inode"],
        "prefix_bytes": n,
        "prefix_sha256": h.hexdigest(),
    }


def _writer_bindings(
    capture: dict, directory: Path, s: Slot, *, live: bool, saved: dict, at_seal: bool = False
) -> dict:
    """Bind PID-named files to the observed API/core/GPU processes before teardown."""
    meta = capture["after"]
    api = meta["pid"]
    found = {}
    for path in sorted((directory / "worker").glob("*.jsonl")):
        match = TRACE_FILE.fullmatch(path.name)
        require(
            s.traced and match is not None and path.is_file() and not path.is_symlink(),
            "unexpected worker file",
        )
        assert match is not None
        kind, number = match.groups()
        pid = int(number)
        prior = None if live else saved.get(path.name)
        require(live or isinstance(prior, dict), "missing live writer prefix")
        process = process_instance(pid) if live else prior["instance"]
        require(
            isinstance(process, str) and re.fullmatch(r"[a-f0-9]{64}", process) is not None,
            "trace writer could not be identified",
        )
        if live:
            target = path.stat()
            opened = False
            for fd in Path(f"/proc/{pid}/fd").iterdir():
                try:
                    if os.path.samestat(fd.stat(), target):
                        opened = True
                        break
                except FileNotFoundError:
                    continue
            require(
                opened and os.path.samestat(path.stat(), target),
                "named writer does not own trace file",
            )
            parent = pid
            visited = set()
            while parent != api:
                require(
                    parent > 1 and parent not in visited, "trace writer is not owned by listener"
                )
                visited.add(parent)
                parent = int(
                    Path(f"/proc/{parent}/stat").read_bytes().rsplit(b")", 1)[1].split()[1]
                )
            require(
                process_instance(api) == meta["instance_sha256"]
                and process_instance(pid) == process,
                "trace writer changed before final attestation",
            )
        if kind == "steps":
            require(
                process in meta["gpu_process_instances"], "step writer not an observed GPU process"
            )
        if kind in {"requests-api", "requests-send"}:
            require(
                pid == api and process == meta["instance_sha256"], "wrong API-side trace writer"
            )
        found[path.name] = writer_prefix(path, process, prior=prior, at_seal=at_seal)
        if live:
            require(
                (found[path.name]["device"], found[path.name]["inode"])
                == (target.st_dev, target.st_ino),
                "live trace file replaced while hashing",
            )
    kinds = {name.rsplit("-", 1)[0] for name in found}
    require(
        kinds
        == ({"steps", "requests-api", "requests-core", "requests-send"} if s.traced else set()),
        "required trace writer missing, or unexpected trace on OFF",
    )
    return found


def record(kit: Kit, s: Slot, pid: int) -> None:
    d = kit.directory(s)
    (d / "record.started").touch(exist_ok=False)
    try:
        trace_capture.capture_slot(
            d,
            config=kit.configs[s.arm],
            workload_path=kit.root / WORK,
            plan_sha256=kit.pin,
            slot=s.name,
            arm=s.arm,
            traced=s.traced,
            server_pid=pid,
        )
        _new(
            d / "writers.json",
            _writer_bindings(read_json(d / "capture.json"), d, s, live=True, saved={}),
        )
    except (ValueError, TypeError, KeyError, OSError) as exc:
        _new(
            d / "invalid.json",
            {"status": "invalid_evidence", "stage": "record", "category": type(exc).__name__},
        )
        raise


def seal(kit: Kit, s: Slot, p: Progress) -> str:
    d = kit.directory(s)
    (d / "seal.started").touch(exist_ok=False)
    files = _payloads(d, s)
    summary = analyze(kit, s, at_seal=True)
    require(_payloads(d, s) == files, "capture changed during sealing")
    previous = list(p.rows.values())
    require(
        summary["start_unix_s"] >= kit.frozen_ns / 1e9
        and (
            not previous
            or (
                summary["rig_sha256"] == previous[0]["rig_sha256"]
                and summary["start_unix_s"] >= previous[-1]["end_unix_s"]
            )
        )
        and all(r["instance"] != summary["instance"] for r in previous),
        "cannot seal a different rig, repeated listener or unordered replay",
    )
    _new(
        d / "seal.json",
        {
            "assignment": _assignment(kit, s, p.seals[-1] if p.seals else None),
            "files": files,
            "summary": summary,
        },
    )
    return file_digest(d / "seal.json")


def report(kit: Kit) -> dict[str, Any]:
    result: dict[str, Any] = {
        "scope": "diagnostic_only",
        "plan_sha256": kit.pin,
        "max_slots": 36,
        "equivalence_bound_ms": MARGIN_MS,
        "comparison": None,
    }
    try:
        p = progress(kit, deep=True)
    except (ValueError, OSError, KeyError, TypeError, OverflowError) as exc:
        return {**result, "status": "invalid_evidence", "reason": str(exc)}
    controls = _controls(p.rows)
    result.update(
        sealed_slots=len(p.rows),
        overhead=controls,
        unsealed_slot=p.active.name if p.active else None,
    )
    if p.active:
        d = kit.directory(p.active)
        failed = (d / "invalid.json").exists() or (d / "seal.started").exists()
        if (d / trace_supervisor.SHUTDOWN).exists():
            failed |= read_json(d / trace_supervisor.SHUTDOWN).get("status") != "orderly"
        return {
            **result,
            "status": "invalid_evidence" if failed else "unsealed",
            "reason": "reserved slot not sealed; retain it, never replace it",
        }
    if p.pending and not _permitted(p.pending, controls):
        return {**result, "status": "overhead_not_qualified", "next_slot": None}
    if p.pending:
        return {**result, "status": "incomplete", "next_slot": p.pending.name}
    pairs = []
    for i in range(1, PAIRS + 1):
        a, b = [p.rows[f"compare-{i:02d}-{arm}-on"] for arm in "AB"]
        ar, br = (r["requests"]["at_ttft_p99_ms"] for r in (a, b))
        require(ar.keys() == br.keys(), "incomparable native boundary sets")
        delta = b["ttft_p99_ms"] - a["ttft_p99_ms"]
        phases = {k: br[k] - ar[k] for k in ar}
        require(
            math.isclose(sum(phases.values()), delta, abs_tol=1e-4),
            "paired native phases do not reconcile with traced TTFT",
        )
        pairs.append(
            {
                "pair": i,
                "ttft_p99_b_minus_a_ms": delta,
                "request_phase_b_minus_a_ms": phases,
                "aggregate_mean_b_minus_a_ms": {
                    k: 1000 * (b["metric_phases"][k]["mean_s"] - a["metric_phases"][k]["mean_s"])
                    for k in ("queue", "prefill")
                },
                "worker": compare_worker_summaries(a["worker"], b["worker"]),
            }
        )
    comparable = all(
        pair["worker"]["usable"] and pair["worker"].get("common_above_8", 0) > 0 for pair in pairs
    )
    return {
        **result,
        "status": "diagnostic_complete" if comparable else "insufficient_comparable_shapes",
        "comparison": pairs,
        "unobserved": ["per-request GPU completion", "socket flush", "causal kernel contribution"],
    }
