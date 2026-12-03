from __future__ import annotations

import asyncio
import gc
import json
import os
import sys
import time
from dataclasses import replace
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace

import pytest
from starlette.responses import StreamingResponse

from slogate import trace_requests as tr
from slogate import vllm_plugin as plugin
from slogate.cli import warmup
from slogate.fake_engine import FakeEngine, serve_in_thread
from slogate.replay import ReplayConfig, ReplayResult, RequestRecord, replay
from slogate.workload import Request, Workload

SLOT = "ab" * 32
DOMAIN = "12" * 32
NS = 10**9


@pytest.fixture(autouse=True)
def clear_writers():
    yield
    tr._writer.cache_clear()


def event(kind, seconds):
    return SimpleNamespace(type=SimpleNamespace(name=kind), timestamp=seconds)


def test_real_local_domain_and_brackets():
    if sys.platform != "linux":
        assert tr.clock_domain() is None
        with pytest.raises(ValueError, match="CLOCK_MONOTONIC"):
            tr.start_window(SLOT, 0)
        return
    assert tr.valid_token(tr.clock_domain())
    window = tr.start_window(SLOT, 0)
    tr.end_window(window)
    assert window["clock_domain"] == window["end_clock_domain"] == tr.clock_domain()
    for boundary in ("start", "end"):
        sample = window[f"{boundary}_calibration"]
        assert sample["before_ns"] <= window[f"{boundary}_ns"] == sample["perf_ns"]
        assert sample["perf_ns"] <= sample["after_ns"] and sample["unix_ns"] > 0


@pytest.mark.parametrize("bad", ["", "a" * 63, "A" * 64, "a" * 64 + "\n", True, 1])
def test_invalid_slot_is_not_off(bad):
    with pytest.raises(ValueError, match="trace_slot"):
        ReplayConfig("http://localhost", trace_slot=bad)


def test_clock_never_falls_back_to_hostname_or_wall(monkeypatch):
    clock = SimpleNamespace(implementation="clock_gettime(CLOCK_MONOTONIC)")
    monkeypatch.setattr(tr.sys, "platform", "linux")
    monkeypatch.setattr(tr.time, "get_clock_info", lambda name: clock)
    monkeypatch.setattr(
        tr.Path, "read_text", lambda *a, **k: "abcd0000-1111-2222-3333-444455556666"
    )
    monkeypatch.setattr(tr.os, "readlink", lambda _: "time:[100]")
    first = tr.clock_domain()
    monkeypatch.setattr(tr.os, "readlink", lambda _: "time:[200]")
    assert tr.valid_token(first) and first != tr.clock_domain()
    monkeypatch.setattr(tr.os, "readlink", lambda _: "mnt:[200]")
    assert tr.clock_domain() is None
    clock.implementation = "unknown"
    assert tr.clock_domain() is None


def test_real_http_replay_warmup_and_supported_native_hooks(tmp_path, monkeypatch, caplog):
    if sys.platform != "linux":
        monkeypatch.setattr(tr, "clock_domain", lambda: DOMAIN)
    domain = tr.clock_domain()
    monkeypatch.setattr(import_module("slogate.replay"), "START_LEAD_S", 0.01)
    monkeypatch.setenv("SLOGATE_TRACE_SLOT", SLOT)
    monkeypatch.setenv("SLOGATE_TRACE_DIR", str(tmp_path))
    markers = []
    result_object = object()

    class Scheduler:
        def add_request(self, request):
            request.events.append(event("QUEUED", time.monotonic()))
            return result_object

    class Processor:
        def _update_stats_from_output(
            self, req_state, engine_core_output, engine_core_timestamp, iteration_stats
        ):
            return result_object

    def load(module):
        if module.endswith(".scheduler"):
            return SimpleNamespace(Scheduler=Scheduler)
        if module.endswith(".output_processor"):
            return SimpleNamespace(OutputProcessor=Processor)
        raise ImportError

    monkeypatch.setattr(plugin, "import_module", load)
    plugin.register()
    installed = Processor._update_stats_from_output
    plugin.register()
    assert installed is Processor._update_stats_from_output

    class Engine(FakeEngine):
        def app(self):
            app = super().app()
            app.add_middleware(tr.TraceMiddleware)
            return app

        async def chat_completions(self, request):
            received = request.headers.get("x-request-id")
            body = await request.json()
            markers.append((received is not None, "request_id" in body))
            ext = "chatcmpl-" + (received or "private-warmup-id")
            internal = ext + "-private-random-suffix"
            req = SimpleNamespace(request_id=internal, events=[])
            state = SimpleNamespace(
                is_prefilling=True, request_id=internal, external_req_id=ext, parent_req=None
            )
            assert Scheduler().add_request(request=req) is result_object
            req.events.append(event("SCHEDULED", time.monotonic()))
            req.new_token_ids = [978137034]
            processor = Processor()
            assert (
                processor._update_stats_from_output(state, req, time.monotonic(), None)
                is result_object
            )
            state.is_prefilling = False
            processor._update_stats_from_output(state, req, time.monotonic(), None)

            async def stream():
                yield b": keep-alive\n\n"
                for content in ("", "private-response"):
                    chunk = {"id": ext, "choices": [{"delta": {"content": content}}]}
                    yield f"data: {json.dumps(chunk)}\n\n"
                yield f"data: {json.dumps({'id': ext, 'choices': []})}\n\n"
                yield b"data: [DONE]\n\n"

            return StreamingResponse(stream(), media_type="text/event-stream")

    work = Workload(
        "cpu", "unused", 0.002, (Request("private-client-id", 0, 3, 1, "private-prompt"),)
    )
    with serve_in_thread(Engine()) as url:
        cfg = ReplayConfig(url, api_key="private-credential", trace_slot=SLOT)
        assert asyncio.run(warmup(work, cfg, 1)) == 1
        normal = asyncio.run(replay(work, replace(cfg, trace_slot=None), diagnostics=False))
        assert normal.records[0].success and normal.diagnostics is None
        assert not list(tmp_path.iterdir())
        before = gc.isenabled(), gc.get_threshold(), list(gc.callbacks)
        measured = asyncio.run(replay(work, cfg, diagnostics=True))
        assert before == (gc.isenabled(), gc.get_threshold(), gc.callbacks)
    assert markers == [(False, False), (False, False), (True, False)]
    window = measured.diagnostics["trace_window"]
    assert window["slot"] == SLOT and window["end_clock_domain"] == domain
    result = tr.request_summary(tmp_path, ReplayResult.from_dict(measured.to_dict()))
    assert result["status"] == "available" and result["asgi_first_content_send"] == "observed"
    assert result["ttft_p99_ms"] == pytest.approx(measured.records[0].ttft_s * 1000)
    assert sum(result["at_ttft_p99_ms"].values()) == pytest.approx(result["ttft_p99_ms"])
    outputs = [json.dumps(window), json.dumps(result), caplog.text]
    outputs.extend(p.read_text() for p in tmp_path.glob("requests-*.jsonl"))
    assert not any("private-" in s or "chatcmpl-" in s or "978137034" in s for s in outputs)


@pytest.fixture
def capture(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(tr, "clock_domain", lambda: DOMAIN)
    start = NS
    result = ReplayResult("cpu", "", "", 1, -999, 1.0, [], False, {})

    def sample(stamp):
        return {
            "before_ns": stamp - 5,
            "perf_ns": stamp,
            "unix_ns": stamp + 99 * NS,
            "after_ns": stamp + 5,
        }

    w = result.diagnostics["trace_window"] = {
        "slot": SLOT,
        "clock_domain": DOMAIN,
        "end_clock_domain": DOMAIN,
        "lead_ns": 10,
        "start_ns": start,
        "end_ns": start + NS,
        "start_calibration": sample(start - 10),
        "end_calibration": sample(start + NS),
        "requests": [],
        "dropped": 0,
    }
    native = []
    # Two equal-TTFT tail requests with very different allocations.
    for i, phases in enumerate(([2, 5, 3, 7, 1, 2], [1, 11, 1, 1, 5, 1], [1, 3, 2, 1, 2, 1])):
        stamps = [start + (i + 1) * 1_000_000]
        for ms in phases:
            stamps.append(stamps[-1] + ms * 1_000_000)
        launch, q, s, output, api, send, first = stamps
        wid = f"private-work-{i}"
        client = tr.ClientObservation.create(w, wid)
        ext = "chatcmpl-" + client.header_id()
        # A distinct internal value. Joining by suffix stripping would be wrong.
        rid = f"chatcmpl-sg-{SLOT}-different-internal-{i}"
        client.observe_id(ext)
        client.launch_ns, client.first_content_ns = launch, first
        w["requests"].insert(0, client.private_row())
        result.records.append(
            RequestRecord(
                wid,
                0,
                launched_s=(launch - start) / NS,
                headers_s=(launch - start) / NS,
                first_token_s=(first - start) / NS,
                finished_s=(first - start + 1) / NS,
                status=200,
                success=True,
            )
        )
        events = [event("QUEUED", q / NS)]
        req = SimpleNamespace(request_id=rid, events=events, new_token_ids=[224903])
        tr.observe_enqueue(str(tmp_path), SLOT, req, q - 10, q + 10)
        events += [
            event("SCHEDULED", s / NS),
            event("PREEMPTED", (s + 1) / NS),
            event("SCHEDULED", (s + 2) / NS),
        ]
        state = SimpleNamespace(
            is_prefilling=True, external_req_id=ext, request_id=rid, parent_req=None
        )
        native.append((state, req, output / NS, api))
        tr._emit(
            str(tmp_path), SLOT, "send", tag=client.tag, external=client.external, send_ns=send
        )
    for args in reversed(native):
        tr.observe_api_output(str(tmp_path), SLOT, *args)
    tr._writer.cache_clear()
    return result


def test_fully_bound_out_of_order_tail_and_optional_asgi(capture, tmp_path):
    result = tr.request_summary(tmp_path, capture)
    assert result["requests"] == 3 and result["ttft_p99_ms"] == 20
    assert result["at_ttft_p99_ms"]["queued_to_first_scheduled"] == 8
    assert result["phase_ms"]["queued_to_first_scheduled"]["p99"] == pytest.approx(10.88)
    assert sum(result["at_ttft_p99_ms"].values()) == 20
    assert "native_token_identity_at_first_content" in result["unobserved"]
    (send,) = tmp_path.glob("requests-send-*.jsonl")
    send.unlink()
    result = tr.request_summary(tmp_path, capture)
    assert result["asgi_first_content_send"] == "unavailable"
    assert result["at_ttft_p99_ms"]["api_observed_to_client_content"] == 4.5
    assert "send_to_client_content" not in result["phase_ms"]


@pytest.mark.parametrize(
    ("role", "damage"),
    [
        ("core", "remove"),
        ("api", "remove"),
        ("send", "drop_one"),
        ("api", "truncate"),
        ("api", "duplicate"),
        ("core", "id"),
        ("api", "internal"),
        ("api", "external"),
        ("send", "external"),
        ("send", "chronology"),
        ("core", "clock_domain"),
        ("api", "slot"),
        ("api", "queued_ns"),
        ("api", "scheduled_ns"),
        ("api", "core_output_ns"),
        ("core", "witness"),
        ("api", "sequence"),
    ],
)
def test_no_partial_population_or_leaking_errors(role, damage, capture, tmp_path):
    (path,) = tmp_path.glob(f"requests-{role}-*.jsonl")
    rows = [json.loads(s) for s in path.read_bytes().splitlines()]
    if damage == "remove":
        path.unlink()
    elif damage == "truncate":
        path.write_bytes(path.read_bytes()[:-1])
    else:
        if damage == "drop_one":
            rows.pop()
        elif damage == "duplicate":
            rows.append({**rows[-1], "seq": rows[-1]["seq"] + 1})
        elif damage in ("clock_domain", "slot"):
            rows[0][damage] = "ff" * 32
        elif damage == "chronology":
            rows[-1]["send_ns"] = 1
        elif damage == "sequence":
            rows[-1]["seq"] += 1
        elif damage == "witness":
            rows[-1]["before_ns"] = rows[-1]["queued_ns"] + 1
        elif damage == "id":
            rows[-1]["internal"] = rows[1]["internal"]
        else:
            rows[-1][damage] = "private-invalid"
        path.write_bytes(b"".join(json.dumps(row).encode() + b"\n" for row in rows))
    result = tr.request_summary(tmp_path, capture)
    assert result["status"] == "unavailable" and set(result) == {"status", "reason"}
    assert "private" not in result["reason"]


@pytest.mark.parametrize(
    "damage",
    [
        "no_window",
        "failed",
        "workload_id",
        "client_drop",
        "duplicate",
        "absent_id",
        "launch",
        "clock",
        "calibration",
        "wall_step",
        "wall_s",
        "epoch",
    ],
)
def test_unbound_client_clocks_and_ids(capture, tmp_path, damage):
    w = capture.diagnostics["trace_window"]
    if damage == "no_window":
        capture.diagnostics = None
    elif damage == "failed":
        capture.records[0].success = False
    elif damage == "workload_id":
        capture.records[0].id = capture.records[-1].id
    elif damage == "client_drop":
        w["dropped"] = 1
    elif damage == "duplicate":
        w["requests"][0] = w["requests"][-1]
    elif damage == "absent_id":
        w["requests"][0]["external"] = None
    elif damage == "launch":
        w["requests"][0]["launch_ns"] += 1
    elif damage == "clock":
        w["end_clock_domain"] = "ee" * 32
    elif damage == "calibration":
        w["start_calibration"]["before_ns"] = w["start_ns"] + 1
    elif damage == "wall_step":
        w["end_calibration"]["unix_ns"] += NS
    elif damage == "wall_s":
        capture.wall_s += 1
    elif damage == "epoch":
        w["start_ns"] -= 500
    assert tr.request_summary(tmp_path, capture)["status"] == "unavailable"


def test_missing_or_changed_sse_id_poisoned_for_whole_stream():
    w = {"slot": SLOT, "start_ns": 10}
    for identities in (("x", None), (None, "x"), ("x", "y"), ("", "x")):
        client = tr.ClientObservation.create(w, "private-client")
        for value in identities:
            client.observe_id(value)
        assert client.private_row()["external"] is None


@pytest.mark.parametrize("damage", ["no-token", "no-stats", "id-change", "disorder", "child"])
def test_no_guesses_on_unsupported_native_first_output(damage, monkeypatch):
    got = []
    monkeypatch.setattr(tr, "_emit", lambda directory, slot, role, **row: got.append(row))
    ext = f"chatcmpl-sg-{SLOT}-" + "0" * 64
    state = SimpleNamespace(
        is_prefilling=True, request_id="original", external_req_id=ext, parent_req=None
    )
    output = SimpleNamespace(
        request_id=state.request_id,
        new_token_ids=[8],
        events=[event("QUEUED", 1.0), event("SCHEDULED", 1.2)],
    )
    if damage == "no-token":
        output.new_token_ids = []
    elif damage == "no-stats":
        output.events = None
    elif damage == "id-change":
        output.request_id = "different"
    elif damage == "disorder":
        output.events.reverse()
    else:
        state.parent_req = object()
    tr.observe_api_output("unused", SLOT, state, output, 1.3, 1_300_000_001)
    assert len(got) == 1 and None in got[0].values()


def test_fragmented_body_or_failed_send_is_not_a_later_content_observation(monkeypatch, tmp_path):
    create = os.open
    opened = []

    def private_create(path, flags, mode):
        opened.append((flags, mode))
        return create(path, flags, mode)

    monkeypatch.setattr(tr.os, "open", private_create)
    monkeypatch.setenv("SLOGATE_TRACE_DIR", str(tmp_path))
    monkeypatch.setenv("SLOGATE_TRACE_SLOT", SLOT)
    monkeypatch.setattr(tr, "clock_domain", lambda: DOMAIN)
    client = tr.ClientObservation.create({"slot": SLOT, "start_ns": 1}, "private-client")
    scope = {"type": "http", "headers": [(b"x-request-id", client.header_id().encode())]}
    first = {
        "type": "http.response.start",
        "status": 200,
        "headers": [(b"content-type", b"text/event-stream")],
    }
    frame = b'data: {"id":"private-id","choices":[{"delta":{"content":"yes"}}]}\n\n'

    async def app(scope, receive, send):
        await send(first)
        for body in (frame[:3], frame[3:], frame):
            await send({"type": "http.response.body", "body": body})

    passed = []

    async def sink(message):
        passed.append(message["type"])

    asyncio.run(tr.TraceMiddleware(app)(scope, None, sink))
    assert passed == ["http.response.start", *(["http.response.body"] * 3)]
    (path,) = tmp_path.glob("requests-send-*.jsonl")
    header, row = map(json.loads, path.read_bytes().splitlines())
    assert header["role"] == "send" and row["send_ns"] is row["external"] is None

    async def complete(scope, receive, send):
        await send(first)
        await send({"type": "http.response.body", "body": frame})

    async def disconnected(message):
        if message["type"] == "http.response.body":
            raise OSError

    with pytest.raises(OSError):
        asyncio.run(tr.TraceMiddleware(complete)(scope, None, disconnected))
    assert len(path.read_bytes().splitlines()) == 2
    assert opened == [(os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)]
