"""Offline evidence for a single-GPU diagnostic slot. Not an SLO or a request join."""

from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from itertools import pairwise
from pathlib import Path
from statistics import mean
from typing import Any


class _Invalid(ValueError):
    """Only raise with a fixed, public reason; inputs can contain private identities."""


def _require(condition: bool, reason: str) -> None:
    if not condition:
        raise _Invalid(reason)


def _ns(value: object) -> bool:
    return type(value) is int and 0 <= value < 2**63


def _digest(value: object) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[a-fA-F0-9]{64}", value) is not None


def _unique(items: list[tuple[str, Any]]) -> dict[str, Any]:
    result = dict(items)
    _require(len(result) == len(items), "duplicate_json_field")
    return result


def _record(line: str) -> dict[str, Any]:
    row = json.loads(line, object_pairs_hook=_unique)
    _require(isinstance(row, dict), "invalid_record")
    return row


_GRAPH_MODES = ("NONE", "PIECEWISE", "FULL")  # Concrete dispatches, not configuration modes.


@dataclass(slots=True)
class _Step:
    start: int
    end: int
    ok: bool
    tokens: int
    requests: int
    padded: int | None
    mode: str | None
    cuda_status: str


def _unavailable(value: object) -> bool:
    return isinstance(value, str) and re.fullmatch(r"unavailable:[A-Za-z_]\w*", value) is not None


def _step(row: dict[str, Any], previous_end: int) -> _Step:
    start, end = row.get("host_start_ns"), row.get("host_end_ns")
    _require(_ns(start) and _ns(end) and previous_end <= start <= end, "invalid_host_interval")
    ok = row.get("ok")
    _require(type(ok) is bool, "invalid_step_outcome")
    tokens, requests = row.get("scheduled_tokens"), row.get("scheduled_requests")
    _require(
        type(tokens) is int and type(requests) is int and tokens >= requests > 0,
        "invalid_scheduled_work",
    )
    padded = row.get("padded_tokens")
    _require(padded is None or (type(padded) is int and padded >= tokens), "invalid_padding")
    mode = row.get("graph_mode")
    status = row.get("cuda_status")
    if _unavailable(status):
        status = "unavailable"
    _require(status in ("pending", "queue_full", "unavailable"), "invalid_cuda_status")
    return _Step(
        start, end, ok, tokens, requests, padded, mode if mode in _GRAPH_MODES else None, status
    )


def _terminal(row: dict[str, Any]) -> tuple[str, float | None]:
    status = row.get("status")
    _require("cuda_elapsed_s" in row, "invalid_cuda_terminal")
    elapsed = row["cuda_elapsed_s"]
    if status == "ready":
        _require(
            type(elapsed) in (float, int) and math.isfinite(elapsed) and elapsed >= 0,
            "invalid_cuda_duration",
        )
        return "ready", float(elapsed)
    _require(
        (status == "not_ready_at_exit" or _unavailable(status)) and elapsed is None,
        "invalid_cuda_terminal",
    )
    return ("not_ready_at_exit" if status == "not_ready_at_exit" else "unavailable"), None


def _read_worker(
    path: Path, clock_domain: str, slot: str, *, require_close: bool
) -> tuple[list[_Step], dict[int, tuple[str, float | None]]]:
    steps: list[_Step] = []
    terminals: dict[int, tuple[str, float | None]] = {}
    with path.open(encoding="utf-8") as source:
        header = _record(source.readline())
        pid = header.get("pid")
        previous_end = header.get("monotonic_ns")
        _require(
            header.get("kind") == "header"
            and type(header.get("schema_version")) is int
            and header["schema_version"] == 1
            and type(pid) is int
            and pid > 0
            and path.name == f"steps-{pid}.jsonl"
            and _ns(previous_end)
            and _ns(header.get("unix_ns")),
            "invalid_worker_header",
        )
        _require(
            header.get("clock_domain") == clock_domain and header.get("slot") == slot,
            "worker_identity_mismatch",
        )
        closed = False
        for line in source:
            row = _record(line)
            _require(not closed, "data_after_worker_close")
            if row.get("kind") == "close":
                _require(
                    row.get("slot") == slot
                    and type(row.get("last_step_id")) is int
                    and row["last_step_id"] == len(steps),
                    "invalid_worker_close",
                )
                closed = True
                continue
            _require(
                row.get("slot", slot) == slot
                and row.get("clock_domain", clock_domain) == clock_domain
                and row.get("pid", pid) == pid,
                "worker_identity_mismatch",
            )
            step_id = row.get("step_id")
            _require(type(step_id) is int and step_id > 0, "invalid_step_id")
            if row.get("kind") == "step":
                _require(step_id == len(steps) + 1, "step_id_sequence")
                step = _step(row, previous_end)
                steps.append(step)
                previous_end = step.end
            elif row.get("kind") == "cuda":
                _require(step_id not in terminals, "duplicate_cuda_terminal")
                terminals[step_id] = _terminal(row)
            else:
                raise _Invalid("unexpected_record")
    _require(not require_close or closed, "worker_close_missing")
    _require(all(i <= len(steps) for i in terminals), "orphan_cuda_terminal")
    return steps, terminals


def _duration(values: list[float]) -> dict[str, Any]:
    n = len(values)
    if not n:
        return {"n": 0, "mean": None, "median": None}
    ordered = sorted(values)
    low, high = ordered[(n - 1) // 2], ordered[n // 2]
    return {"n": n, "mean": mean(values), "median": low + (high - low) / 2}


@dataclass
class _Timings:
    host: list[float] = field(default_factory=list)
    cuda: list[float] = field(default_factory=list)

    def observe(self, step: _Step, elapsed: float | None) -> None:
        self.host.append((step.end - step.start) / 1e9)
        if elapsed is not None:
            self.cuda.append(elapsed)

    def report(self) -> dict[str, Any]:
        return {
            "steps": len(self.host),
            "host_step_s": _duration(self.host),
            "cuda_ready_s": _duration(self.cuda),
        }


def _worker_report(
    steps: list[_Step],
    terminals: dict[int, tuple[str, float | None]],
    start: int,
    end: int,
    *,
    require_close: bool,
    min_request_visits: int | None,
    capture_sizes: frozenset[int] | None,
) -> dict[str, Any]:
    locations: Counter[str] = Counter()
    statuses: Counter[str] = Counter()
    outside_statuses: Counter[str] = Counter()
    dispatch_issues: set[str] = set()
    totals: defaultdict[tuple[int, int], _Timings] = defaultdict(_Timings)
    paths: defaultdict[tuple[int, int], dict[tuple[int | None, str | None], _Timings]] = (
        defaultdict(dict)
    )
    failed = unknown_mode = unknown_padding = above_8 = outside_failed = 0
    request_visits = scheduled_tokens = 0
    for i, step in enumerate(steps, start=1):
        if step.cuda_status == "pending":
            _require(not require_close or i in terminals, "missing_cuda_terminal")
            status, elapsed = terminals.get(i, ("missing_terminal", None))
        else:
            _require(i not in terminals, "conflicting_cuda_terminal")
            status, elapsed = step.cuda_status, None
        if start <= step.start <= step.end <= end:
            location = "contained"
        elif step.end <= start:
            location = "before"
        elif step.start >= end:
            location = "after"
        else:
            location = "spill"
        locations[location] += 1
        if require_close or capture_sizes is not None:
            if step.padded is None:
                if location == "contained" or step.mode is not None:
                    dispatch_issues.add("unknown_padding")
            elif step.mode == "NONE" and step.padded != step.tokens:
                # On this single GPU a NONE descriptor carries the actual token count.
                dispatch_issues.add("padded_none_dispatch")
            elif (
                step.mode in ("FULL", "PIECEWISE")
                and capture_sizes is not None
                and step.padded not in capture_sizes
            ):
                dispatch_issues.add("unsupported_graph_size")
        if location != "contained":
            outside_failed += not step.ok
            outside_statuses[status] += 1
            continue
        request_visits += step.requests
        scheduled_tokens += step.tokens
        statuses[status] += 1
        above_8 += step.tokens > 8
        unknown_mode += step.mode is None
        unknown_padding += step.padded is None
        if not step.ok:
            failed += 1
            continue
        shape = (step.tokens, step.requests)
        totals[shape].observe(step, elapsed)
        dispatch = paths[shape]
        key = (step.padded, step.mode)
        if key not in dispatch:
            dispatch[key] = _Timings()
        dispatch[key].observe(step, elapsed)

    strata = []
    for shape, timings in sorted(totals.items()):
        by_dispatch = sorted(paths[shape].items(), key=lambda x: (x[0][0] or -1, x[0][1] or ""))
        modes: Counter[str] = Counter()
        for (_, mode), observed in by_dispatch:
            modes[mode or "unknown"] += len(observed.host)
        strata.append(
            {
                "scheduled_tokens": shape[0],
                "scheduled_requests": shape[1],
                "above_8": shape[0] > 8,
                "graph_mode_counts": dict(sorted(modes.items())),
                **timings.report(),
                "dispatch": [
                    {"padded_tokens": pad, "graph_mode": mode, **t.report()}
                    for (pad, mode), t in by_dispatch
                ],
            }
        )
    measured = locations["contained"]
    issues = [
        reason
        for condition, reason in (
            (not measured, "no_contained_steps"),
            (locations["spill"], "steps_cross_window"),
            (failed, "failed_measured_steps"),
            (unknown_mode, "unknown_graph_mode"),
            (statuses["ready"] != measured, "incomplete_cuda"),
        )
        if condition
    ]
    issues.extend(sorted(dispatch_issues))
    if min_request_visits is not None and request_visits < min_request_visits:
        issues.append("insufficient_request_visits")
    coverage = {
        "total_steps": len(steps),
        "before_window_steps": locations["before"],
        "after_window_steps": locations["after"],
        "spill_steps": locations["spill"],
        "measured_steps": measured,
        "failed_steps": failed,
        "above_8_steps": above_8,
        "unknown_mode_steps": unknown_mode,
        "unknown_padding_steps": unknown_padding,
        "ready_cuda_steps": statuses["ready"],
        "cuda_status_counts": dict(sorted(statuses.items())),
        "outside_failed_steps": outside_failed,
        "outside_nonready_steps": outside_statuses.total() - outside_statuses["ready"],
    }
    if require_close:
        coverage["outside_cuda_status_counts"] = dict(sorted(outside_statuses.items()))
    if min_request_visits is not None:
        coverage.update(
            min_request_visits=min_request_visits,
            measured_request_visits=request_visits,
            measured_scheduled_tokens=scheduled_tokens,
        )
    return {
        "usable": not issues,
        **({"reason": issues[0]} if issues else {}),
        "issues": issues,
        "coverage": coverage,
        "strata": strata,
    }


def worker_summary(
    trace_dir: Path,
    *,
    start_ns: int,
    end_ns: int,
    clock_domain: str,
    slot: str,
    require_close: bool = False,
    min_request_visits: int | None = None,
    capture_sizes: list[int] | tuple[int, ...] | None = None,
) -> dict[str, Any]:
    """Select whole host intervals within [start_ns, end_ns], never by CUDA row position.

    Usable means every *recorded* measured step succeeded, with concrete dispatch
    and ready current-stream elapsed time, and none crossed a boundary. Pre-window
    steps (including warmup) and post-window steps do not enter any stratum.
    A closed file needs a footer and exactly one terminal for every pending
    step, including outside the window. An explicit non-ready status outside
    is counted separately and does not invalidate measured CUDA observations.

    With require_close or capture_sizes, measured padding must be known, and
    any concrete NONE dispatch must be unpadded (pinned single-GPU setup).
    capture_sizes pins a nonempty, strictly increasing list or tuple of positive
    ints: every FULL/PIECEWISE dispatch must report a size in it. Never infer
    a mode from a size. With neither option, null padding is counted, not imputed.

    min_request_visits is a positive int floor for the sum of scheduled_requests
    over contained steps. For non-speculative n=1, each visit can produce at
    most one output token; prompt tokens or outside visits cannot pay the floor.
    Coverage reports measured_request_visits, measured_scheduled_tokens and the
    requested floor when supplied. This is necessary, not proof of a request
    join or complete hook coverage. Partial strata describe successful steps only.

    Returns usable, issues, coverage, strata, plus the first reason if unusable.
    Invalid structure has null coverage and no strata. Otherwise coverage counts
    before/after/spill/contained steps and the measured outcomes. Each scheduled
    (tokens, requests) stratum has graph_mode_counts and (pad, mode) dispatch rows;
    its host_step_s and cuda_ready_s, and those of each dispatch, are {n, mean, median}.
    """
    try:
        _require(_ns(start_ns) and _ns(end_ns) and start_ns < end_ns, "invalid_window")
        _require(_digest(clock_domain) and _digest(slot), "invalid_slot_or_clock_domain")
        _require(type(require_close) is bool, "invalid_require_close")
        _require(
            min_request_visits is None
            or (type(min_request_visits) is int and min_request_visits > 0),
            "invalid_min_request_visits",
        )
        pins = None
        if capture_sizes is not None:
            _require(
                type(capture_sizes) in (list, tuple)
                and bool(capture_sizes)
                and all(type(n) is int and n > 0 for n in capture_sizes)
                and all(a < b for a, b in pairwise(capture_sizes)),
                "invalid_capture_sizes",
            )
            pins = frozenset(capture_sizes)
        files = list(trace_dir.glob("steps-*.jsonl"))
        _require(len(files) == 1, "expected_one_worker_file")
        path = files[0]
        _require(path.is_file() and not path.is_symlink(), "invalid_worker_file")
        steps, terminals = _read_worker(path, clock_domain, slot, require_close=require_close)
        return _worker_report(
            steps,
            terminals,
            start_ns,
            end_ns,
            require_close=require_close,
            min_request_visits=min_request_visits,
            capture_sizes=pins,
        )
    except _Invalid as exc:
        reason = str(exc)
    except (OSError, ValueError, RecursionError, OverflowError):
        reason = "unreadable_worker_trace"
    return {"usable": False, "reason": reason, "issues": [reason], "coverage": None, "strata": []}


def compare_worker_summaries(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
    """For outputs of worker_summary; never pool different scheduled shapes.

    Within each common exact (tokens, requests), compare dispatch counts / steps
    and elapsed distributions side by side, *including* changed padding/mode mix.
    To hold that mix fixed, compare only dispatch rows with identical non-null pad
    and mode in both arms. Null padding is not a padded-shape match. Neither key
    controls context lengths or the per-request token allocation.
    """
    if not (a["usable"] and b["usable"]):
        return {"usable": False, "reason": "unusable_worker_summary"}
    left, right = [
        {(s["scheduled_tokens"], s["scheduled_requests"]): s for s in arm["strata"]}
        for arm in (a, b)
    ]
    shared = sorted(left.keys() & right.keys())
    return {
        "usable": bool(shared),
        **({} if shared else {"reason": "no_common_scheduled_shape"}),
        "common": [{"a": left[k], "b": right[k]} for k in shared],
        "common_above_8": sum(k[0] > 8 for k in shared),
        "only_a": [left[k] for k in sorted(left.keys() - right.keys())],
        "only_b": [right[k] for k in sorted(right.keys() - left.keys())],
    }


# v0.30.0 PrometheusStatLogger initializes every FinishReason and observes both
# histograms once for each finished_request, with labels model_name and engine.
# https://github.com/vllm-project/vllm/blob/v0.30.0/vllm/v1/metrics/loggers.py
# https://github.com/vllm-project/vllm/blob/v0.30.0/vllm/v1/metrics/buckets.py
# https://github.com/vllm-project/vllm/blob/v0.30.0/vllm/v1/engine/__init__.py
_PHASES = {p: f"vllm:request_{p}_time_seconds" for p in ("queue", "prefill")}
_SUCCESS = "vllm:request_success"
_FINISH = {"stop", "length", "abort", "error", "repetition"}
_BOUNDS = (
    "0.3",
    "0.5",
    "0.8",
    "1.0",
    "1.5",
    "2.0",
    "2.5",
    "5.0",
    "10.0",
    "15.0",
    "20.0",
    "30.0",
    "40.0",
    "50.0",
    "60.0",
    "120.0",
    "240.0",
    "480.0",
    "960.0",
    "1920.0",
    "7680.0",
    "+Inf",
)
_PROCESS = "process_start_time_seconds"
_TYPES = {
    **dict.fromkeys(_PHASES.values(), "histogram"),
    _SUCCESS + "_total": "counter",
    _SUCCESS: "counter",
    _PROCESS: "gauge",
}
_SAMPLES = {
    base + suffix: (base, suffix)
    for base in _PHASES.values()
    for suffix in ("_bucket", "_count", "_sum", "_created")
}
_SAMPLES.update({_SUCCESS + suffix: (_SUCCESS, suffix) for suffix in ("_total", "_created")})
_SAMPLES[_PROCESS] = (_PROCESS, "")
_NAME = re.compile(r"[a-zA-Z_:][a-zA-Z_0-9:]*")
_SAMPLE = re.compile(r"(?:\{(.*)\})?[ \t]+(\S+)")
_LABEL = re.compile(r'[ \t]*([a-zA-Z_][a-zA-Z_0-9]*)[ \t]*=[ \t]*"((?:[^"\\]|\\[n"\\])*)"[ \t]*')
_NUMERIC = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")


def _labels(text: str | None) -> dict[str, str]:
    result: dict[str, str] = {}
    if text:
        pos = 0
        while True:
            m = _LABEL.match(text, pos)
            if m is None:
                raise _Invalid("malformed_labels")
            name, value = m.groups()
            _require(name not in result, "duplicate_label")
            result[name] = re.sub(r"\\(.)", lambda x: "\n" if x[1] == "n" else x[1], value)
            pos = m.end()
            if pos == len(text):
                break
            _require(text[pos] == ",", "malformed_labels")
            pos += 1
    return result


@dataclass
class _Snapshot:
    identity: tuple[str, str] | None = None
    # Each key is a family, sample suffix and (bucket boundary or finish reason).
    samples: dict[tuple[str, str, str], Decimal] = field(default_factory=dict)


def _snapshot(text: str) -> _Snapshot:
    result = _Snapshot()
    types: set[str] = set()
    for raw in text.splitlines():
        line = raw.strip()
        if line.startswith("#"):
            fields = line.split()
            if len(fields) >= 3 and fields[:2] == ["#", "TYPE"] and fields[2] in _TYPES:
                name = fields[2]
                _require(name not in types and fields[3:] == [_TYPES[name]], "invalid_metric_type")
                types.add(name)
            continue
        metric = _NAME.match(line)
        if metric is None or metric[0] not in _SAMPLES:
            continue
        base, suffix = _SAMPLES[metric[0]]
        sample = _SAMPLE.fullmatch(line, metric.end())
        if sample is None:
            raise _Invalid("malformed_sample")
        labels = _labels(sample[1])
        dimension = ""
        if base != _PROCESS:
            model, engine = labels.pop("model_name", ""), labels.pop("engine", "")
            _require(
                bool(model) and re.fullmatch(r"0|[1-9][0-9]*", engine) is not None,
                "invalid_series_labels",
            )
            if result.identity is None:
                result.identity = (model, engine)
            _require(result.identity == (model, engine), "multiple_series_identities")
            if base == _SUCCESS:
                dimension = labels.pop("finished_reason", "")
                _require(dimension in _FINISH, "invalid_finish_series")
            elif suffix == "_bucket":
                dimension = labels.pop("le", "")
                _require(dimension in _BOUNDS, "invalid_bucket_boundary")
        _require(not labels, "unexpected_series_labels")
        key = (base, suffix, dimension)
        _require(key not in result.samples, "duplicate_series")
        _require(_NUMERIC.fullmatch(sample[2]) is not None, "invalid_sample_value")
        value = Decimal(sample[2])
        as_float = float(value)
        _require(
            value >= 0 and math.isfinite(as_float) and (value == 0 or as_float > 0),
            "invalid_sample_value",
        )
        if suffix in ("_bucket", "_count", "_total"):
            # The exporter stores doubles; above this range unit increments can disappear.
            _require(value < 2**53 and value == value.to_integral_value(), "invalid_count")
        result.samples[key] = value
    return result


def _histogram(
    samples: dict[tuple[str, str, str], Decimal], base: str
) -> tuple[int, float, list[int]]:
    try:
        count = int(samples[base, "_count", ""])
        total = float(samples[base, "_sum", ""])
        buckets = [int(samples[base, "_bucket", bound]) for bound in _BOUNDS]
    except KeyError:
        raise _Invalid("incomplete_histogram") from None
    _require(buckets[-1] == count and buckets == sorted(buckets), "inconsistent_buckets")
    _require(count > 0 or total == 0, "sum_without_observations")
    # Counts in (previous_le, le] constrain the sum too. Allow ordinary
    # floating-point accumulation error, not (say) zero elapsed for a tail bin.
    lower = upper = previous_le = 0.0
    previous_n = 0
    for bound, n in zip(_BOUNDS, buckets, strict=True):
        le = float(bound)
        if n > previous_n:
            lower += previous_le * (n - previous_n)
            upper += le * (n - previous_n)
        previous_le, previous_n = le, n
    _require(
        (total >= lower or math.isclose(total, lower))
        and (total <= upper or math.isclose(total, upper)),
        "sum_outside_buckets",
    )
    return count, total, buckets


def _finish_count(samples: dict[tuple[str, str, str], Decimal]) -> int:
    try:
        return sum(int(samples[_SUCCESS, "_total", r]) for r in _FINISH)
    except KeyError:
        raise _Invalid("incomplete_finish_series") from None


def metrics_delta(
    before_text: str,
    after_text: str,
    *,
    expected_requests: int,
    expected_model: str | None = None,
    expected_warmups: int | None = None,
) -> dict[str, Any]:
    """Subtract two raw pinned /metrics (classic text) scrapes bracketing an idle-to-idle slot.

    Require one stable model/engine, full identical series, monotone per-series
    counters and cumulative bucket *deltas*, and both counts and finished-request
    deltas equal to the expected population. Detect changed creation/start markers
    when exported. expected_model also pins engine "0". For the fixed-cap,
    ignore_eos workload, pass expected_warmups (a nonnegative int): the fresh
    listener's BEFORE success count and both histogram counts must equal it.
    All warmup and measured finishes must be "length". These aggregate counters
    cannot identify untagged warmups, exclude substituted traffic, or exclude a
    reset that catches up without a marker. WAITING and PREFILL seconds do not
    describe a client TTFT rank.

    Success: {usable, request_success_delta, phases: {queue, prefill}}, each phase
    with count_delta, sum_s_delta, mean_s, and cumulative bucket deltas (le_s is
    numeric or "+Inf"). Strict mode also returns request_success_before and
    each phase's count_before. Failure: {usable: False, reason}, without partial deltas.
    """
    try:
        _require(type(expected_requests) is int and expected_requests > 0, "invalid_population")
        _require(
            expected_warmups is None or (type(expected_warmups) is int and expected_warmups >= 0),
            "invalid_expected_warmups",
        )
        before, after = _snapshot(before_text), _snapshot(after_text)
        _require(
            before.identity is not None and before.identity == after.identity,
            "series_identity_mismatch",
        )
        if expected_model is not None:
            _require(before.identity == (expected_model, "0"), "unexpected_model_or_engine")
        _require(before.samples.keys() == after.samples.keys(), "series_set_changed")
        delta = {}
        for key, old in before.samples.items():
            new = after.samples[key]
            if key[0] == _PROCESS or key[1] == "_created":
                _require(new == old, "reset_marker_changed")
            else:
                _require(new >= old, "counter_reset")
                delta[key] = new - old
        requests = _finish_count(delta)
        _require(requests == expected_requests, "population_mismatch")
        report = {"usable": True, "request_success_delta": requests}
        if expected_warmups is not None:
            warmups = _finish_count(before.samples)
            _require(warmups == expected_warmups, "warmup_population_mismatch")
            # All counts and deltas are nonnegative: equality rules out every other reason.
            _require(before.samples[_SUCCESS, "_total", "length"] == warmups, "non_length_warmups")
            _require(delta[_SUCCESS, "_total", "length"] == requests, "non_length_requests")
            report["request_success_before"] = warmups
        else:
            _require(
                not (delta[_SUCCESS, "_total", "abort"] or delta[_SUCCESS, "_total", "error"]),
                "unsuccessful_requests",
            )
        phases = {}
        for phase, base in _PHASES.items():
            before_count, _, _ = _histogram(before.samples, base)
            if expected_warmups is not None:
                _require(before_count == expected_warmups, "warmup_population_mismatch")
            _histogram(after.samples, base)
            count, total, buckets = _histogram(delta, base)
            _require(count == expected_requests, "population_mismatch")
            phases[phase] = {
                "count_delta": count,
                **({"count_before": before_count} if expected_warmups is not None else {}),
                "sum_s_delta": total,
                "mean_s": total / count,
                "buckets": [
                    {
                        "le_s": bound if bound == "+Inf" else float(bound),
                        "cumulative_count_delta": n,
                    }
                    for bound, n in zip(_BOUNDS, buckets, strict=True)
                ],
            }
        return {**report, "phases": phases}
    except _Invalid as exc:
        return {"usable": False, "reason": str(exc)}
    except (InvalidOperation, OverflowError):
        return {"usable": False, "reason": "invalid_sample_value"}
