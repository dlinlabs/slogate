"""Private, slot-bound observations for the vLLM 0.30.0 chat streaming diagnostic.

The engine, API and client have different jobs (and potentially different clocks).
Never turn a missing observation into a zero, or use order, a stripped engine-ID
suffix, wall time, or the first native token's *identity* to fill in a boundary.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import math
import os
import re
import sys
import time
from collections.abc import Callable
from contextlib import suppress
from dataclasses import dataclass
from functools import lru_cache
from itertools import groupby, pairwise
from operator import itemgetter
from pathlib import Path
from typing import TYPE_CHECKING, Any
from weakref import finalize

if TYPE_CHECKING:
    from .replay import ReplayResult

_NS = 1_000_000_000
_HEX = re.compile(r"[0-9a-f]{64}")
_BOOT = re.compile(r"[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}")
_FILE = re.compile(r"requests-(core|api|send)-([1-9][0-9]*)\.jsonl")


def valid_token(value: object) -> bool:
    return isinstance(value, str) and _HEX.fullmatch(value) is not None


def clock_domain() -> str | None:
    """Fingerprint a *known shared* kernel clock, not a hostname, PID or wall time."""
    if sys.platform != "linux" or any(
        time.get_clock_info(name).implementation != "clock_gettime(CLOCK_MONOTONIC)"
        for name in ("monotonic", "perf_counter")
    ):
        return None
    try:
        boot = Path("/proc/sys/kernel/random/boot_id").read_text(encoding="ascii").strip()
        namespace = os.readlink("/proc/self/ns/time")
    except (OSError, UnicodeError):
        return None
    if not _BOOT.fullmatch(boot) or not re.fullmatch(r"time:\[[0-9]+\]", namespace):
        return None
    return hashlib.sha256(f"CLOCK_MONOTONIC\0{boot}\0{namespace}".encode("ascii")).hexdigest()


def _calibration() -> dict[str, int]:
    # Both samples lie inside the monotonic bracket. Unix is calibration evidence
    # for other consumers; request attribution never converts through Unix time.
    before = time.monotonic_ns()
    perf = time.perf_counter_ns()
    unix = time.time_ns()
    after = time.monotonic_ns()
    return {"before_ns": before, "perf_ns": perf, "unix_ns": unix, "after_ns": after}


def start_window(slot: str, lead_s: float) -> dict[str, Any]:
    domain = clock_domain()
    if domain is None or not valid_token(slot):
        raise ValueError("traced replay requires a valid slot and shared Linux CLOCK_MONOTONIC")
    sample = _calibration()
    lead_ns = round(lead_s * _NS)
    return {
        "slot": slot,
        "clock_domain": domain,
        "start_ns": sample["perf_ns"] + lead_ns,
        "lead_ns": lead_ns,
        "start_calibration": sample,
        "requests": [],
    }


def end_window(window: dict[str, Any]) -> None:
    sample = _calibration()
    window.update(end_ns=sample["perf_ns"], end_calibration=sample, end_clock_domain=clock_domain())


def _digest(slot: str, purpose: str, value: str) -> str:
    return hmac.digest(bytes.fromhex(slot), f"{purpose}\0{value}".encode(), "sha256").hex()


@dataclass(slots=True)
class ClientObservation:
    slot: str
    tag: str
    start_ns: int
    external: str | None = None
    launch_ns: int | None = None
    first_content_ns: int | None = None
    _seen_id: str | None = None
    _bad_id: bool = False

    @classmethod
    def create(cls, window: dict[str, Any], workload_id: str) -> ClientObservation:
        slot = window["slot"]
        return cls(slot, _digest(slot, "workload", workload_id), window["start_ns"])

    def header_id(self) -> str:
        return f"sg-{self.slot}-{self.tag}"

    def observe_id(self, actual: object) -> None:
        # Check *every* data event, including usage-only frames. Don't hash on the
        # per-token path once we have observed a consistent, bounded identifier.
        if not isinstance(actual, str) or not actual or len(actual) > 512:
            self._bad_id = True
        elif self._seen_id is None:
            if not actual.isascii():
                self._bad_id = True
                return
            self._seen_id = actual
            self.external = _digest(self.slot, "external", actual)
        elif actual != self._seen_id:
            self._bad_id = True

    def private_row(self) -> dict[str, Any]:
        return {
            "tag": self.tag,
            "external": None if self._bad_id else self.external,
            "launch_ns": self.launch_ns,
            "first_content_ns": self.first_content_ns,
        }


class _Writer:
    """One synchronous, exclusive, line-buffered file per role/PID; no lossy queue."""

    def __init__(self, path: Path, header: dict[str, Any]) -> None:
        self.path = path
        self.sequence = 0
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        self.file = os.fdopen(fd, "w", encoding="ascii", buffering=1)
        finalize(self, self.file.close)
        self._write(header)

    def _write(self, record: dict[str, Any]) -> None:
        try:
            self.file.write(json.dumps(record, separators=(",", ":"), allow_nan=False) + "\n")
        except OSError:
            # Poison this capture, including any earlier rows. Never retry by
            # appending to a stale file under the same name.
            try:
                self.file.close()
            finally:
                self.path.unlink(missing_ok=True)

    def row(self, record: dict[str, Any]) -> None:
        if not self.file.closed:
            self.sequence += 1
            self._write({"seq": self.sequence, **record})


@lru_cache(maxsize=16)
def _writer(directory: str, slot: str, role: str, pid: int) -> _Writer | None:
    domain = clock_domain()
    if domain is None:
        return None
    try:
        return _Writer(
            Path(directory) / f"requests-{role}-{pid}.jsonl",
            {
                "kind": "header",
                "schema_version": 1,
                "pid": pid,
                "role": role,
                "slot": slot,
                "clock_domain": domain,
            },
        )
    except OSError:
        return None


def _emit(directory: str, slot: str, role: str, **fields: Any) -> None:
    sink = _writer(directory, slot, role, os.getpid())
    if sink is not None:
        # Failed writes do not interrupt serving; the exact population is required.
        with suppress(OSError):
            sink.row(fields)


def _event_ns(value: object) -> int | None:
    if type(value) is float and 0 < value < 2**33 and math.isfinite(value):
        return round(value * _NS)
    return None


def _native_times(events: Any, output_ns: int | None) -> tuple[int | None, int | None]:
    # A fresh v0.30.0 request logs QUEUED, SCHEDULED, then zero or more
    # PREEMPTED/SCHEDULED pairs. Don't rebase the wait on a later reschedule.
    if not isinstance(events, list) or output_ns is None:
        return None, None
    expected, previous = "QUEUED", 0
    queued = first = None
    for event in events:
        name = getattr(getattr(event, "type", None), "name", None)
        stamp = _event_ns(getattr(event, "timestamp", None))
        if name != expected or stamp is None or not previous <= stamp <= output_ns:
            return None, None
        previous = stamp
        if name == "QUEUED":
            queued = stamp
        elif name == "SCHEDULED" and first is None:
            first = stamp
        expected = "PREEMPTED" if name == "SCHEDULED" else "SCHEDULED"
    return (queued, first) if expected == "PREEMPTED" else (None, None)


def observe_enqueue(directory: str, slot: str, request: Any, before_ns: int, after_ns: int) -> None:
    rid = getattr(request, "request_id", None)
    # The prefix is ONLY a measured-traffic filter. Join on the digest of the
    # *entire* observed internal ID, never by stripping a random vLLM suffix.
    if isinstance(rid, str) and rid.startswith(f"chatcmpl-sg-{slot}-"):
        events = getattr(request, "events", None)
        queued = events[0] if isinstance(events, list) and len(events) == 1 else None
        _emit(
            directory,
            slot,
            "core",
            internal=_digest(slot, "internal", rid),
            queued_ns=_event_ns(getattr(queued, "timestamp", None))
            if getattr(getattr(queued, "type", None), "name", None) == "QUEUED"
            else None,
            before_ns=before_ns,
            after_ns=after_ns,
        )


def observe_api_output(
    directory: str, slot: str, state: Any, output: Any, timestamp: Any, observed_ns: int
) -> None:
    if getattr(state, "is_prefilling", None) is not True:
        return
    external = getattr(state, "external_req_id", None)
    prefix = f"chatcmpl-sg-{slot}-"
    if not isinstance(external, str) or not external.startswith(prefix):
        return
    internal = getattr(state, "request_id", None)
    output_ns = _event_ns(timestamp)
    queued, scheduled = _native_times(getattr(output, "events", None), output_ns)
    ids = getattr(output, "new_token_ids", None)
    tag = external[len(prefix) :]
    _emit(
        directory,
        slot,
        "api",
        tag=tag if valid_token(tag) else None,
        external=_digest(slot, "external", external),
        internal=(
            _digest(slot, "internal", internal)
            if isinstance(internal, str)
            and internal
            and internal == getattr(output, "request_id", None)
            and getattr(state, "parent_req", False) is None
            else None
        ),
        queued_ns=queued,
        scheduled_ns=scheduled,
        core_output_ns=output_ns
        if isinstance(ids, list) and ids and all(type(t) is int and t >= 0 for t in ids)
        else None,
        api_observed_ns=observed_ns,
    )


def _first_content(body: bytes) -> str | None:
    """v0.30.0 yields complete SSE frames. Fragmentation is unsupported, not guessed."""
    if not body:
        return None
    body = body.replace(b"\r\n", b"\n")
    if not body.endswith(b"\n\n"):
        raise ValueError
    for frame in body[:-2].split(b"\n\n"):
        if not frame or frame.startswith(b":"):
            continue
        if not frame.startswith(b"data:") or b"\n" in frame:
            raise ValueError
        data = frame[5:].strip()
        if data == b"[DONE]":
            continue
        event = json.loads(data)
        for choice in event["choices"]:
            content = choice["delta"].get("content")
            if isinstance(content, str) and content:
                external = event["id"]
                if (
                    not isinstance(external, str)
                    or not external.isascii()
                    or not 0 < len(external) <= 512
                ):
                    raise ValueError
                return external
    return None


class TraceMiddleware:
    """Pass to vLLM's --middleware. Observe entry to a successful ASGI body send."""

    def __init__(self, app: Callable[..., Any]) -> None:
        self.app = app
        self.directory = os.environ.get("SLOGATE_TRACE_DIR", "")
        self.slot = os.environ.get("SLOGATE_TRACE_SLOT", "")
        self.enabled = valid_token(self.slot) and Path(self.directory).is_absolute()

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        if not self.enabled or scope["type"] != "http":
            return await self.app(scope, receive, send)
        headers = [v for k, v in scope.get("headers", ()) if k.lower() == b"x-request-id"]
        prefix = f"sg-{self.slot}-".encode("ascii")
        if len(headers) != 1 or not headers[0].startswith(prefix):
            return await self.app(scope, receive, send)
        tag = headers[0][len(prefix) :].decode("ascii", "replace")
        if not valid_token(tag):
            return await self.app(scope, receive, send)
        streaming = False
        captured = False

        async def observed(message: Any) -> None:
            nonlocal streaming, captured
            if message["type"] == "http.response.start":
                streaming = message["status"] == 200 and any(
                    k.lower() == b"content-type"
                    and v.split(b";")[0].lower() == b"text/event-stream"
                    for k, v in message.get("headers", ())
                )
            elif streaming and message["type"] == "http.response.body":
                try:
                    actual = _first_content(message.get("body", b""))
                except (KeyError, TypeError, ValueError, AttributeError, RecursionError):
                    streaming = False  # Never take a later frame as the first content.
                    actual = None
                if actual is not None:
                    streaming = False
                    stamp = time.monotonic_ns()
                    await send(message)
                    captured = True
                    _emit(
                        self.directory,
                        self.slot,
                        "send",
                        tag=tag,
                        external=_digest(self.slot, "external", actual),
                        send_ns=stamp,
                    )
                    return
            await send(message)

        await self.app(scope, receive, observed)
        if not captured:
            _emit(self.directory, self.slot, "send", tag=tag, external=None, send_ns=None)


class _Unavailable(ValueError):
    """Only fixed, non-identifying reason codes may leave request_summary."""


def _require(condition: object, reason: str) -> None:
    if not condition:
        raise _Unavailable(reason)


def _ns(value: Any) -> int:
    _require(type(value) is int and 0 < value < 2**63, "invalid_timestamp")
    return value


def _between(sample: dict[str, Any]) -> tuple[int, int]:
    before, after = _ns(sample["before_ns"]), _ns(sample["after_ns"])
    perf, unix = _ns(sample["perf_ns"]), _ns(sample["unix_ns"])
    _require(before <= perf <= after and after - before <= 1_000_000, "clock_calibration")
    return unix - after, unix - before


def _window(replay: ReplayResult) -> dict[str, Any]:
    w = (replay.diagnostics or {}).get("trace_window")
    _require(isinstance(w, dict), "missing_trace_window")
    _require(valid_token(w["slot"]) and valid_token(w["clock_domain"]), "invalid_binding")
    _require(w["end_clock_domain"] == w["clock_domain"], "clock_changed")
    start, end = _ns(w["start_ns"]), _ns(w["end_ns"])
    cal1, cal2 = w["start_calibration"], w["end_calibration"]
    lo1, hi1 = _between(cal1)
    lo2, hi2 = _between(cal2)
    _require(
        type(w["lead_ns"]) is int
        and w["lead_ns"] >= 0
        and start == cal1["perf_ns"] + w["lead_ns"]
        and start <= end == cal2["perf_ns"]
        and max(lo1, lo2) <= min(hi1, hi2) + 1_000_000,
        "clock_calibration",
    )
    _require(
        type(replay.wall_s) in (float, int)
        and math.isfinite(replay.wall_s)
        and abs(round(replay.wall_s * _NS) - (end - start)) <= 1,
        "replay_boundary_mismatch",
    )
    _require(type(w["dropped"]) is int and w["dropped"] == 0, "client_drop")
    return w


def _unique(obj: list[tuple[str, Any]]) -> dict[str, Any]:
    result = dict(obj)
    _require(len(result) == len(obj), "duplicate_field")
    return result


def _line(file: Any) -> dict[str, Any] | None:
    line = file.readline(4096)
    if not line:
        return None
    _require(line.endswith(b"\n"), "truncated_or_oversize_record")
    row = json.loads(line, object_pairs_hook=_unique)
    _require(isinstance(row, dict), "invalid_record")
    return row


_PRIVATE_KEYS = {
    "core": {"seq", "internal", "before_ns", "after_ns", "queued_ns"},
    "api": {
        "seq",
        "tag",
        "external",
        "internal",
        "queued_ns",
        "scheduled_ns",
        "core_output_ns",
        "api_observed_ns",
    },
    "send": {"seq", "tag", "external", "send_ns"},
}


def _private_rows(
    directory: Path, window: dict[str, Any], count: int
) -> dict[str, dict[str, dict[str, Any]]]:
    result: dict[str, dict[str, dict[str, Any]]] = {"core": {}, "api": {}, "send": {}}
    _require(directory.is_dir() and not directory.is_symlink(), "missing_trace_directory")
    for path in directory.glob("requests-*.jsonl"):
        match = _FILE.fullmatch(path.name)
        if match is None or path.is_symlink() or not path.is_file():
            raise _Unavailable("invalid_request_file")
        role, pid = match.groups()
        with path.open("rb") as file:
            header = _line(file)
            _require(
                header
                == {
                    "kind": "header",
                    "schema_version": 1,
                    "pid": int(pid),
                    "role": role,
                    "slot": window["slot"],
                    "clock_domain": window["clock_domain"],
                }
                and header is not None
                and type(header["schema_version"]) is int
                and type(header["pid"]) is int,
                "server_binding_mismatch",
            )
            sequence = 0
            while (row := _line(file)) is not None:
                sequence += 1
                _require(set(row) == _PRIVATE_KEYS[role], "invalid_record")
                _require(type(row["seq"]) is int and row["seq"] == sequence, "server_drop")
                key = row["internal" if role == "core" else "tag"]
                _require(valid_token(key) and key not in result[role], "duplicate_or_invalid_id")
                result[role][key] = row
                _require(len(result[role]) <= count, "population_mismatch")
            _require(sequence > 0, "empty_request_file")
    return result


def _q(values: list[int], percentile: int) -> float:
    ordered = sorted(values)
    index, rem = divmod(percentile * (len(values) - 1), 100)
    hi = ordered[index + bool(rem)]
    return (ordered[index] + (hi - ordered[index]) * (rem / 100)) / 1e6


def _stats(values: list[int]) -> dict[str, float]:
    return {"p50": _q(values, 50), "p99": _q(values, 99), "max": max(values) / 1e6}


def _aggregate(names: list[str], parts: list[list[int]]) -> dict[str, Any]:
    # Rank by the *total*, averaging allocations within exact ties, then
    # interpolate between the two ranks. Independent phase p99s do not add.
    ranked = sorted(((sum(row), row) for row in parts), key=itemgetter(0))
    lo, rem = divmod(99 * (len(ranked) - 1), 100)
    weights = {ranked[lo][0]: 1 - rem / 100}
    hi_time = ranked[lo + bool(rem)][0]
    weights[hi_time] = weights.get(hi_time, 0) + rem / 100
    tail = dict.fromkeys(names, 0.0)
    for total, group in groupby(ranked, key=itemgetter(0)):
        if total in weights:
            rows = [row for _, row in group]
            for name, column in zip(names, zip(*rows, strict=True), strict=True):
                tail[name] += weights[total] * sum(column) / len(column) / 1e6
    return {
        "status": "available",
        "requests": len(parts),
        "asgi_first_content_send": "observed"
        if "send_to_client_content" in names
        else "unavailable",
        "ttft_p99_ms": _q([total for total, _ in ranked], 99),
        "at_ttft_p99_ms": tail,
        "phase_ms": {
            name: _stats(list(column))
            for name, column in zip(names, zip(*parts, strict=True), strict=True)
        },
        "core_output_to_client_content_ms": _stats([sum(row[3:]) for row in parts]),
        "unobserved": ["gpu_completion", "socket_flush", "native_token_identity_at_first_content"],
    }


def _summarize(directory: Path, replay: ReplayResult) -> dict[str, Any]:
    window = _window(replay)
    count = len(replay.records)
    _require(count and replay.in_flight_limit_hit is False, "incomplete_replay")
    slot = window["slot"]
    private = _private_rows(directory, window, count)
    clients: dict[str, dict[str, Any]] = {}
    observations = window["requests"]
    _require(isinstance(observations, list) and len(observations) == count, "population_mismatch")
    for row in observations:
        _require(set(row) == {"tag", "external", "launch_ns", "first_content_ns"}, "invalid_record")
        tag = row["tag"]
        _require(valid_token(tag) and tag not in clients, "duplicate_or_invalid_id")
        clients[tag] = row
    core, api, sends = private["core"], private["api"], private["send"]
    _require(len(core) == count and api.keys() == clients.keys(), "missing_native_join")
    _require(not sends or sends.keys() == clients.keys(), "incomplete_asgi_join")
    names = [
        "launch_to_queued",
        "queued_to_first_scheduled",
        "first_scheduled_to_core_output",
        "core_output_to_api_observed",
    ]
    names += (
        ["api_observed_to_send", "send_to_client_content"]
        if sends
        else ["api_observed_to_client_content"]
    )
    parts = []
    for record in replay.records:
        _require(
            record.success is True
            and record.status == 200
            and record.error is None
            and isinstance(record.id, str)
            and record.id,
            "incomplete_replay",
        )
        tag = _digest(slot, "workload", record.id)
        client = clients.pop(tag, None)
        _require(client is not None, "duplicate_or_missing_client")
        assert client is not None
        native = api[tag]
        queued = core.pop(native["internal"], None)
        _require(queued is not None, "duplicate_or_missing_internal")
        assert queued is not None
        external = client["external"]
        _require(
            valid_token(external)
            and external == native["external"]
            and external == _digest(slot, "external", f"chatcmpl-sg-{slot}-{tag}"),
            "external_id_mismatch",
        )
        launch, first = _ns(client["launch_ns"]), _ns(client["first_content_ns"])
        start = window["start_ns"]
        offsets = (record.launched_s, record.headers_s, record.first_token_s, record.finished_s)
        _require(
            all(type(t) in (float, int) and math.isfinite(t) for t in offsets)
            and 0 <= offsets[0] <= offsets[1] <= offsets[2] <= offsets[3] <= replay.wall_s
            and round(offsets[0] * _NS) == launch - start
            and round(offsets[2] * _NS) == first - start,
            "client_boundary_mismatch",
        )
        q = _ns(queued["queued_ns"])
        sched = _ns(native["scheduled_ns"])
        _require(
            _ns(native["queued_ns"]) == q
            and launch <= _ns(queued["before_ns"]) <= q <= _ns(queued["after_ns"]) <= sched,
            "native_queue_witness_mismatch",
        )
        times = [launch, q, sched, _ns(native["core_output_ns"]), _ns(native["api_observed_ns"])]
        if sends:
            sent = sends[tag]
            _require(sent["external"] == external, "asgi_id_mismatch")
            times.append(_ns(sent["send_ns"]))
        times.append(first)
        _require(start <= launch and first <= window["end_ns"], "outside_replay_window")
        intervals = [b - a for a, b in pairwise(times)]
        _require(min(intervals) >= 0, "request_chronology")
        parts.append(intervals)
    return _aggregate(names, parts)


def request_summary(trace_dir: Path, replay: ReplayResult) -> dict[str, Any]:
    """Return only aggregates, or ``{status: unavailable, reason: <fixed code>}``.

    Requires a complete native/client join. ASGI is optional only if *entirely*
    absent: report that boundary unavailable, never interpolate a missing send.
    No PID, ID, clock nonce, timing row, user-supplied string or path is exported.
    """
    try:
        return _summarize(trace_dir, replay)
    except _Unavailable as exc:
        return {"status": "unavailable", "reason": str(exc)}
    except (
        OSError,
        KeyError,
        TypeError,
        ValueError,
        AttributeError,
        OverflowError,
        RecursionError,
    ):
        return {"status": "unavailable", "reason": "malformed_request_evidence"}
