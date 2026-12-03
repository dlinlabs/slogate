"""Loopback HTTP only: exercise the diagnostic readers, headers, and private run path."""

import asyncio
import json
import time
from dataclasses import replace

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from slogate import cli, replay, report, trace_requests
from slogate.workload import Request, Workload

SLOT = "a" * 64
DOMAIN = "b" * 64
WORK = Workload(
    "local", "m", 0.012, (Request("one", 0, 3, 2, "p"), Request("two", 0.005, 3, 4, "q"))
)


@pytest.fixture(autouse=True)
def local_clock(monkeypatch):
    monkeypatch.setattr(trace_requests, "clock_domain", lambda: DOMAIN)
    monkeypatch.setattr(replay, "START_LEAD_S", 0.002)


def stream(cap, external, fault=None):
    def usage(count):
        return {"prompt_tokens": 3, "completion_tokens": count, "total_tokens": 3 + count}

    def choice(text, count, reason=None):
        return {
            "id": external,
            "choices": [{"index": 0, "delta": {"content": text}, "finish_reason": reason}],
            "usage": usage(count),
        }

    role, content, finish = choice("", 0), choice("☃", 1), choice("x", cap, "length")
    final = {"id": external, "choices": [], "usage": usage(cap)}
    error, done = {"error": {"message": "private server error"}}, "[DONE]"
    frames = [role, content, finish, final, done]
    if fault == "stream_error":
        frames.insert(3, error)
    elif fault == "finish_reason":
        finish["choices"][0]["finish_reason"] = "stop"
    elif fault == "finish_count":
        finish["usage"] = usage(cap - 1)
    elif fault == "no_finish":
        finish["choices"][0]["finish_reason"] = None
    elif fault == "no_visibility":
        for frame in (content, finish):
            frame["choices"][0]["delta"]["content"] = ""
    elif fault == "choice_after_finish":
        frames.insert(3, finish)
    elif fault == "no_final":
        del frames[3]  # The continuous usage on the length chunk already equals the cap.
    elif fault == "missing_choices":
        del final["choices"]
    elif fault == "missing_count":
        del final["usage"]["completion_tokens"]
    elif fault == "missing_prompt":
        del final["usage"]["prompt_tokens"]
    elif fault == "wrong_cap":
        final["usage"] = usage(cap - 1)
    elif fault == "wrong_prompt":
        final["usage"]["prompt_tokens"] += 1
        final["usage"]["total_tokens"] += 1
    elif fault == "bad_total":
        final["usage"]["total_tokens"] = False
    elif fault == "multiple_choices":
        finish["choices"] *= 2
    elif fault == "no_done":
        frames.pop()
    elif fault == "after_usage":
        frames.insert(-1, finish)
    elif fault == "after_done":
        frames.append(error)
    return b": keepalive\r\n\r\n" + b"".join(
        b"data: "
        + (f if isinstance(f, str) else json.dumps(f, ensure_ascii=False)).encode()
        + b"\r\n\r\n"
        for f in frames
    )


async def local_run(tmp_path, traced, bad_at=None):
    received, bounds = [], []

    async def handler(request):
        tag = request.headers.get("X-Request-Id")
        body = await request.json()
        assert "request_id" not in body
        assert body["stream_options"] == {"include_usage": True, "continuous_usage_stats": True}
        fault = "stream_error" if len(received) == bad_at else None
        received.append(tag)
        wire = stream(body["max_tokens"], "chatcmpl-" + (tag or "private-untagged"), fault)
        response = web.StreamResponse(headers={"Content-Type": "text/event-stream; charset=utf-8"})
        await response.prepare(request)
        cut = wire.index("☃".encode()) + 1
        await response.write(wire[:cut])
        await asyncio.sleep(0.001)
        await response.write(wire[cut:])
        return response

    app = web.Application()
    app.router.add_post("/v1/chat/completions", handler)
    out = tmp_path / "capture"
    async with TestServer(app) as server:
        args = cli.build_parser().parse_args(
            [
                "run",
                "--base-url",
                str(server.make_url("/")),
                "--workload",
                "unused",
                "--out",
                str(out),
                "--warmup-requests",
                "2",
                "--wait-ready-s",
                "0",
            ]
        )
        await asyncio.to_thread(
            cli.run_once,
            args,
            WORK,
            out,
            "diagnostic",
            trace_slot=SLOT if traced else None,
            diagnostic_capture=True,
            before_replay=lambda: bounds.append(time.monotonic_ns()),
            after_replay=lambda: bounds.append(time.monotonic_ns()),
        )
    return received, bounds, out


@pytest.mark.parametrize("traced", [False, True])
def test_run_once_real_streams_only_tags_measured_on_requests(tmp_path, traced):
    received, (before, after), out = asyncio.run(local_run(tmp_path, traced))
    assert len(received) == 5 and received[:2] == [None, None] and received[-1] is None
    di = report.read_run(out)["replay"]["diagnostics"]
    w, records = di["replay_window"], report.read_records(out)
    assert w["clock_domain"] == w["end_clock_domain"] == DOMAIN
    assert before <= w["start_ns"] < w["end_ns"] <= after
    for r, q in zip(records, WORK.requests, strict=True):
        assert r["success"] is r["terminal_usage"] is True and r["finish_reason"] == "length"
        assert (r["prompt_tokens"], r["output_tokens"], r["chunk_tokens"]) == (
            3,
            q.max_tokens,
            [1, q.max_tokens - 1],
        )
        first = r["launch_ns"] + r["ttft_ns"]
        assert type(r["ttft_ns"]) is int and w["start_ns"] <= r["launch_ns"] <= first <= w["end_ns"]
        assert r["launched_s"] == (r["launch_ns"] - w["start_ns"]) / 1e9
        assert r["first_token_s"] == (first - w["start_ns"]) / 1e9
    if traced:
        rows = di["trace_window"]["requests"]
        assert received[2:4] == [f"sg-{SLOT}-{row['tag']}" for row in rows]
        assert all(row["external"] for row in rows)
        for row, r in zip(rows, records, strict=True):
            assert row["launch_ns"] == r["launch_ns"]
            assert row["first_content_ns"] - row["launch_ns"] == r["ttft_ns"]
    else:
        assert "trace_window" not in di and not any(received)
        assert "private-untagged" not in json.dumps([di, records])


@pytest.mark.parametrize("traced", [False, True])
@pytest.mark.parametrize("bad_at", [0, 1, 4], ids=["warmup-1", "warmup-2", "postflight"])
def test_run_once_rejects_bad_untagged_probe(tmp_path, traced, bad_at):
    with pytest.raises((SystemExit, ValueError), match=r"warmup failed|postflight failed"):
        asyncio.run(local_run(tmp_path, traced, bad_at))
    assert not (tmp_path / "capture").exists()


@pytest.mark.parametrize(
    "fault",
    [
        "http",
        "media_type",
        "stream_error",
        "finish_reason",
        "finish_count",
        "no_finish",
        "no_visibility",
        "choice_after_finish",
        "no_final",
        "missing_choices",
        "missing_count",
        "missing_prompt",
        "wrong_cap",
        "wrong_prompt",
        "bad_total",
        "multiple_choices",
        "no_done",
        "after_usage",
        "after_done",
    ],
)
def test_both_measured_readers_and_probe_reader_reject_malformed_stream(fault):
    async def test():
        async def handler(request):
            wire = stream(2, "chatcmpl-" + (request.headers.get("X-Request-Id") or "probe"), fault)
            return web.Response(
                body=wire,
                status=503 if fault == "http" else 200,
                content_type="text/plain" if fault == "media_type" else "text/event-stream",
            )

        app = web.Application()
        app.router.add_post("/v1/chat/completions", handler)
        work = replace(WORK, requests=WORK.requests[:1])
        async with TestServer(app) as server:
            cfg = replay.ReplayConfig(str(server.make_url("/")), diagnostic_capture=True)
            assert await cli.warmup(work, cfg, 1) == 0
            for slot in (None, SLOT):
                result = await replay.replay(work, replace(cfg, trace_slot=slot))
                (r,) = result.records
                assert not r.success
                assert (r.error, r.error_phase) == (
                    ("HTTP503", "status") if fault == "http" else ("InvalidSSE", "body")
                )

    asyncio.run(test())


def test_ordinary_replay_and_archived_schema_do_not_require_diagnostic_protocol():
    async def test():
        async def handler(_):
            return web.Response(
                body=stream(2, "ordinary", "no_final"), content_type="text/event-stream"
            )

        app = web.Application()
        app.router.add_post("/v1/chat/completions", handler)
        work = replace(WORK, requests=WORK.requests[:1])
        async with TestServer(app) as server:
            result = await replay.replay(work, replay.ReplayConfig(str(server.make_url("/"))))
        assert result.records[0].success and "replay_window" not in result.diagnostics
        archived = result.to_dict()
        assert not {"launch_ns", "ttft_ns", "terminal_usage"} & archived["records"][0].keys()
        assert replay.ReplayResult.from_dict(archived).to_dict() == archived

    asyncio.run(test())
