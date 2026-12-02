"""Open-loop replay of a workload against an OpenAI-compatible streaming endpoint.

Requests are launched on the workload's arrival schedule and never wait for earlier
responses, so server slowdowns show up as latency instead of silently reducing offered load.
"""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import AsyncIterator, Mapping
from dataclasses import dataclass, field
from functools import partial
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit

import aiohttp

from .diagnostics import ClientDiagnostics
from .workload import Request, Workload

if TYPE_CHECKING:
    from . import trace_requests

START_LEAD_S = 0.5
_NS = 1_000_000_000
FIXTURE_EPOCH_HEADER = "X-Slogate-Fixture-Epoch"
_wire_json = partial(json.dumps, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


@dataclass(slots=True)
class RequestRecord:
    """Client-observed timeline of one request; times are seconds since replay start."""

    id: str
    scheduled_s: float
    launched_s: float | None = None
    headers_s: float | None = None
    first_token_s: float | None = None
    finished_s: float | None = None
    status: int | None = None
    prompt_tokens: int | None = None
    output_tokens: int | None = None
    chunk_times_s: list[float] = field(default_factory=list)
    chunk_tokens: list[int] = field(default_factory=list)
    finish_reason: str | None = None
    error: str | None = None
    error_phase: str | None = None
    success: bool = False
    # Private diagnostic kit only. Never reconstruct these from rounded seconds.
    launch_ns: int | None = None
    ttft_ns: int | None = None
    terminal_usage: bool | None = None

    @property
    def launch_lag_s(self) -> float | None:
        return None if self.launched_s is None else self.launched_s - self.scheduled_s

    @property
    def ttft_s(self) -> float | None:
        if self.first_token_s is None or self.launched_s is None:
            return None
        return self.first_token_s - self.launched_s

    @property
    def e2e_s(self) -> float | None:
        if self.finished_s is None or self.launched_s is None:
            return None
        return self.finished_s - self.launched_s

    @property
    def streamed_tokens(self) -> int:
        return sum(self.chunk_tokens)

    def token_gaps_s(self) -> list[float]:
        """Per-token inter-token latencies.

        A chunk that carries ``k`` tokens after a gap ``g`` contributes ``k`` samples of
        ``g / k``. With one token per chunk this is the plain gap between chunks.
        """
        gaps: list[float] = []
        for i in range(1, len(self.chunk_times_s)):
            gap = self.chunk_times_s[i] - self.chunk_times_s[i - 1]
            tokens = max(1, self.chunk_tokens[i])
            gaps.extend([gap / tokens] * tokens)
        return gaps

    @property
    def tpot_s(self) -> float | None:
        """Mean time per output token after the first one."""
        tokens = self.output_tokens if self.output_tokens is not None else self.streamed_tokens
        if self.first_token_s is None or not self.chunk_times_s or tokens < 2:
            return None
        return (self.chunk_times_s[-1] - self.first_token_s) / (tokens - 1)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "scheduled_s": self.scheduled_s,
            "launched_s": self.launched_s,
            "headers_s": self.headers_s,
            "first_token_s": self.first_token_s,
            "finished_s": self.finished_s,
            "status": self.status,
            "prompt_tokens": self.prompt_tokens,
            "output_tokens": self.output_tokens,
            "chunk_times_s": self.chunk_times_s,
            "chunk_tokens": self.chunk_tokens,
            "finish_reason": self.finish_reason,
            "error": self.error,
            "error_phase": self.error_phase,
            "success": self.success,
            **(
                {
                    "launch_ns": self.launch_ns,
                    "ttft_ns": self.ttft_ns,
                    "terminal_usage": self.terminal_usage,
                }
                if self.launch_ns is not None
                else {}
            ),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> RequestRecord:
        return cls(**{name: data[name] for name in cls.__slots__ if name in data})


@dataclass(frozen=True)
class ReplayConfig:
    base_url: str
    model: str | None = None
    api_key: str | None = None
    path: str = "/v1/chat/completions"
    temperature: float = 0.0
    ignore_eos: bool = True
    request_timeout_s: float = 300.0
    drain_timeout_s: float = 300.0
    max_in_flight: int = 4096
    extra_body: Mapping[str, Any] = field(default_factory=dict)
    local_fixture_clock: bool = False
    trace_slot: str | None = None
    diagnostic_capture: bool = False

    def __post_init__(self) -> None:
        if self.trace_slot is not None:
            from .trace_requests import valid_token

            if not valid_token(self.trace_slot):
                raise ValueError("trace_slot must be a 64-character lowercase hex token")
        if self.local_fixture_clock:
            url = urlsplit(self.base_url)
            if url.scheme != "http" or url.hostname not in {"127.0.0.1", "::1"}:
                raise ValueError("shared fixture clock requires an HTTP loopback address")


@dataclass
class ReplayResult:
    workload_name: str
    workload_digest: str
    model: str
    duration_s: float
    started_unix_s: float
    wall_s: float
    records: list[RequestRecord]
    in_flight_limit_hit: bool
    diagnostics: dict[str, Any] | None

    def to_dict(self, include_records: bool = True) -> dict[str, Any]:
        data: dict[str, Any] = {
            "workload_name": self.workload_name,
            "workload_digest": self.workload_digest,
            "model": self.model,
            "duration_s": self.duration_s,
            "started_unix_s": self.started_unix_s,
            "wall_s": self.wall_s,
            "in_flight_limit_hit": self.in_flight_limit_hit,
            "diagnostics": self.diagnostics,
        }
        if include_records:
            data["records"] = [record.to_dict() for record in self.records]
        return data

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ReplayResult:
        return cls(
            workload_name=data["workload_name"],
            workload_digest=data["workload_digest"],
            model=data["model"],
            duration_s=data["duration_s"],
            started_unix_s=data["started_unix_s"],
            wall_s=data["wall_s"],
            records=[RequestRecord.from_dict(r) for r in data.get("records", [])],
            in_flight_limit_hit=data["in_flight_limit_hit"],
            diagnostics=data.get("diagnostics"),
        )


def build_payload(request: Request, model: str, config: ReplayConfig) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": request.prompt}],
        "max_tokens": request.max_tokens,
        "temperature": config.temperature,
        "stream": True,
        "stream_options": {"include_usage": True, "continuous_usage_stats": True},
        "ignore_eos": config.ignore_eos,
    }
    payload.update(config.extra_body)
    return payload


async def _sse_data(blocks: AsyncIterator[bytes]) -> AsyncIterator[bytes]:
    """OpenAI streams use one JSON data line per event. Ignore blank and comment lines."""
    pending = bytearray()
    async for block in blocks:
        for part in block.splitlines(keepends=True):
            if not part.endswith((b"\n", b"\r")):
                pending.extend(part)
                continue
            if pending:
                pending.extend(part)
                part = bytes(pending)
                pending.clear()
            if part.startswith(b"data:"):
                yield part[5:].strip()
    if pending.startswith(b"data:"):
        yield bytes(pending[5:]).strip()


@dataclass(slots=True)
class _DiagnosticCompletion:
    request: Request
    previous_count: int = 0
    visible: bool = False
    finished: bool = False
    terminal: bool = False

    def usage_count(self, usage: Any) -> int | None:
        if usage is None:
            return None
        if not isinstance(usage, dict):
            raise ValueError("invalid diagnostic usage")
        prompt = usage.get("prompt_tokens")
        count = usage.get("completion_tokens")
        total = usage.get("total_tokens")
        if not (
            type(prompt) is int
            and prompt == self.request.input_tokens
            and type(count) is int
            and self.previous_count <= count <= self.request.max_tokens
            and type(total) is int
            and total == prompt + count
        ):
            raise ValueError("invalid diagnostic token counts")
        return count

    def observe(
        self,
        data: bytes,
        record: RequestRecord | None,
        start_ns: int,
        observation: trace_requests.ClientObservation | None,
    ) -> None:
        # As in the ordinary reader, don't retain a decoded JSON tree across an await.
        now = time.monotonic_ns() if record is not None else 0
        event = json.loads(data)
        if (
            self.terminal
            or not isinstance(event, dict)
            or "error" in event
            or event.get("object") == "error"
        ):
            raise ValueError("unexpected diagnostic stream event")
        if observation is not None:
            observation.observe_id(event.get("id"))
        usage = event.get("usage")
        count = self.usage_count(usage)
        choices = event.get("choices")
        if choices == []:
            if not (self.visible and self.finished and count == self.request.max_tokens):
                raise ValueError("incomplete diagnostic final usage")
            self.terminal = True
            if record is not None:
                record.prompt_tokens = usage["prompt_tokens"]
                record.output_tokens = count
                record.terminal_usage = True
            return
        if self.finished or not isinstance(choices, list) or len(choices) != 1:
            raise ValueError("unexpected diagnostic stream choices")
        choice = choices[0]
        if (
            not isinstance(choice, dict)
            or type(choice.get("index")) is not int
            or choice["index"] != 0
        ):
            raise ValueError("invalid diagnostic choice index")
        delta, reason = choice.get("delta"), choice.get("finish_reason")
        if not isinstance(delta, dict) or reason not in (None, "length"):
            raise ValueError("invalid diagnostic delta or finish reason")
        content = delta.get("content")
        if content is not None and not isinstance(content, str):
            raise ValueError("invalid diagnostic content")
        if content and record is not None:
            offset = (now - start_ns) / _NS
            record.chunk_times_s.append(offset)
            # Visible text need not account for every native token.
            tokens = (
                count - self.previous_count
                if count is not None and count > self.previous_count
                else 1
            )
            record.chunk_tokens.append(tokens)
            if not self.visible:
                assert record.launch_ns is not None
                record.ttft_ns = now - record.launch_ns
                record.first_token_s = offset
                if observation is not None:
                    observation.first_content_ns = now
        self.visible = self.visible or bool(content)
        if count is not None:
            self.previous_count = count
        if reason == "length":
            if count is not None and count != self.request.max_tokens:
                raise ValueError("diagnostic length finish contradicts its token count")
            self.finished = True
            if record is not None:
                record.finish_reason = reason


async def read_diagnostic_stream(
    blocks: AsyncIterator[bytes],
    request: Request,
    content_type: str,
    *,
    record: RequestRecord | None = None,
    start_ns: int = 0,
    observation: trace_requests.ClientObservation | None = None,
) -> None:
    """Validate one pinned n=1, ignore_eos chat stream, including unmeasured probes.

    vLLM v0.30.0 chat_completion/serving.py:chat_completion_stream_generator emits
    continuous usage on choices, a finish choice, then a separate choices=[] usage
    chunk. Its exception handler emits an error *followed by [DONE]*.
    """
    if content_type.partition(";")[0].strip().lower() != "text/event-stream":
        raise ValueError("expected diagnostic SSE response")
    state = _DiagnosticCompletion(request)
    done = False
    async for data in _sse_data(blocks):
        if done:
            raise ValueError("data after diagnostic [DONE]")
        if data == b"[DONE]":
            if not state.terminal:
                raise ValueError("missing terminal diagnostic usage")
            done = True
        else:
            state.observe(data, record, start_ns, observation)
    if not done:
        raise ValueError("incomplete diagnostic stream")


def _record_chunk(
    record: RequestRecord,
    data: bytes,
    now: float,
    observation: trace_requests.ClientObservation | None = None,
) -> None:
    # Keep the decoded JSON tree out of the suspended per-stream reader frame.
    event = json.loads(data)
    if not isinstance(event, dict):
        raise ValueError("expected an SSE JSON object")
    if observation is not None:
        observation.observe_id(event.get("id"))
    choices = event.get("choices")
    if choices is not None and not isinstance(choices, list):
        raise ValueError("invalid SSE choices")
    has_content = False
    for choice in choices or ():
        if not isinstance(choice, dict):
            raise ValueError("invalid SSE choice")
        delta = choice.get("delta") or {}
        if not isinstance(delta, dict):
            raise ValueError("invalid SSE delta")
        has_content |= bool(delta.get("content"))
        if choice.get("finish_reason"):
            record.finish_reason = choice["finish_reason"]
    usage = event.get("usage")
    if usage is not None and not isinstance(usage, dict):
        raise ValueError("invalid SSE usage")
    reported = usage.get("completion_tokens") if usage else None
    if reported is not None and (type(reported) is not int or reported < 0):
        raise ValueError("invalid SSE token count")
    if has_content:
        previous = record.output_tokens or 0
        tokens = reported - previous if reported is not None and reported > previous else 1
        record.chunk_times_s.append(now)
        record.chunk_tokens.append(tokens)
        if record.first_token_s is None:
            record.first_token_s = now
    if usage:
        record.prompt_tokens = usage.get("prompt_tokens", record.prompt_tokens)
        if reported is not None:
            record.output_tokens = reported


async def _send(
    client: aiohttp.ClientSession,
    request: Request,
    record: RequestRecord,
    model: str,
    config: ReplayConfig,
    origin: float,
    observation: trace_requests.ClientObservation | None = None,
    diagnostic_start_ns: int | None = None,
) -> None:
    clock = time.perf_counter
    # Only measured ON requests have a join header.
    headers = {"X-Request-Id": observation.header_id()} if observation is not None else None
    if diagnostic_start_ns is not None:
        record.launch_ns = time.monotonic_ns()
        record.launched_s = (record.launch_ns - diagnostic_start_ns) / _NS
        if observation is not None:
            observation.launch_ns = record.launch_ns
    elif observation is None:
        record.launched_s = clock() - origin
    else:
        observation.launch_ns = time.monotonic_ns()
        record.launched_s = (observation.launch_ns - observation.start_ns) / 1e9
    try:
        async with client.post(
            config.path.lstrip("/"),
            json=build_payload(request, model, config),
            allow_redirects=False,
            headers=headers,
        ) as response:
            record.headers_s = (
                clock() - origin
                if diagnostic_start_ns is None
                else (time.monotonic_ns() - diagnostic_start_ns) / _NS
            )
            record.status = response.status
            if response.status != 200:
                async for _ in response.content.iter_chunked(65_536):
                    pass
                record.error, record.error_phase = f"HTTP{response.status}", "status"
                return
            if diagnostic_start_ns is not None:
                try:
                    await read_diagnostic_stream(
                        response.content.iter_any(),
                        request,
                        response.content_type,
                        record=record,
                        start_ns=diagnostic_start_ns,
                        observation=observation,
                    )
                except ValueError:
                    record.error, record.error_phase = "InvalidSSE", "body"
                else:
                    record.success = True
                return
            async for data in _sse_data(response.content.iter_any()):
                if data == b"[DONE]":
                    if record.first_token_s is None:
                        record.error, record.error_phase = "EmptyStream", "body"
                    else:
                        record.success = True
                    return
                try:
                    if observation is None:
                        _record_chunk(record, data, clock() - origin)
                    else:
                        now = time.monotonic_ns()
                        _record_chunk(record, data, (now - observation.start_ns) / 1e9, observation)
                        if (
                            observation.first_content_ns is None
                            and record.first_token_s is not None
                        ):
                            observation.first_content_ns = now
                except ValueError:  # Malformed JSON, UTF-8 or OpenAI event shape.
                    record.error, record.error_phase = "InvalidSSE", "body"
                    return
            record.error, record.error_phase = "IncompleteStream", "body"
    except TimeoutError:
        record.error = "Timeout"
        record.error_phase = "headers" if record.headers_s is None else "body"
    except aiohttp.ClientError as exc:
        record.error = type(exc).__name__
        record.error_phase = "headers" if record.headers_s is None else "body"
    except asyncio.CancelledError:
        record.error = "Cancelled"
        record.error_phase = "headers" if record.headers_s is None else "body"
        raise
    finally:
        record.finished_s = (
            clock() - origin
            if diagnostic_start_ns is None
            else (time.monotonic_ns() - diagnostic_start_ns) / _NS
        )


async def replay(
    workload: Workload,
    config: ReplayConfig,
    *,
    diagnostics: bool = True,
    client_timing: bool = False,
) -> ReplayResult:
    """Offer every request at its scheduled time and collect client-side timelines."""
    model = config.model or workload.model
    records = [RequestRecord(id=r.id, scheduled_s=r.arrival_s) for r in workload.requests]
    headers = {"Authorization": f"Bearer {config.api_key}"} if config.api_key else {}
    timeout = aiohttp.ClientTimeout(
        total=None, sock_connect=30.0, sock_read=config.request_timeout_s
    )
    if client_timing and not diagnostics:
        raise ValueError("client timing capture requires diagnostics")
    monitors = ClientDiagnostics.create(timing_trace=client_timing) if diagnostics else None
    clock = time.perf_counter
    active: set[asyncio.Task[None]] = set()
    in_flight_limit_hit = False
    window = None
    diagnostic_start_ns = None
    observed: list[trace_requests.ClientObservation] | None = None

    # The replay scheduler owns the in-flight limit. A second connector queue
    # would silently pace the workload and turn client waiting time into apparent engine latency.
    async with aiohttp.ClientSession(
        base_url=config.base_url.rstrip("/") + "/",
        headers=headers,
        connector=aiohttp.TCPConnector(limit=0),
        timeout=timeout,
        trust_env=False,
        json_serialize=_wire_json,
    ) as client:
        started_unix = time.time() + START_LEAD_S
        if config.trace_slot is not None or config.diagnostic_capture:
            from . import trace_requests

            if config.trace_slot is not None:
                window = trace_requests.start_window(config.trace_slot, START_LEAD_S)
                observed = []
            else:
                domain = trace_requests.clock_domain()
                if domain is None:
                    raise ValueError("diagnostic replay requires a shared Linux CLOCK_MONOTONIC")
                window = {
                    "clock_domain": domain,
                    "start_ns": time.monotonic_ns() + round(START_LEAD_S * _NS),
                }
            origin = window["start_ns"] / _NS
            if config.diagnostic_capture:
                diagnostic_start_ns = window["start_ns"]
        else:
            origin = clock() + START_LEAD_S
        if config.local_fixture_clock:
            client.headers[FIXTURE_EPOCH_HEADER] = repr(origin)
        if monitors is not None:
            monitors.start(origin)
        try:
            for request, record in zip(workload.requests, records, strict=True):
                delay = origin + request.arrival_s - clock()
                if delay > 0:
                    await asyncio.sleep(delay)
                if len(active) >= config.max_in_flight:
                    in_flight_limit_hit = True
                    record.error, record.error_phase = "NotLaunched", "client"
                    continue
                observation = None
                if observed is not None:
                    assert window is not None
                    observation = trace_requests.ClientObservation.create(window, request.id)
                    observed.append(observation)
                task = asyncio.create_task(
                    _send(
                        client,
                        request,
                        record,
                        model,
                        config,
                        origin,
                        observation,
                        diagnostic_start_ns,
                    )
                )
                active.add(task)
                task.add_done_callback(active.discard)
            await asyncio.sleep(max(0.0, origin + workload.duration_s - clock()))
            if active:
                _, pending = await asyncio.wait(set(active), timeout=config.drain_timeout_s)
                for task in pending:
                    task.cancel()
                await asyncio.gather(*pending, return_exceptions=True)
        finally:
            remaining = list(active)
            for task in remaining:
                task.cancel()
            await asyncio.gather(*remaining, return_exceptions=True)
            if window is not None:
                trace_requests.end_window(window)
            if monitors is not None:
                await monitors.stop()
        if window is None:
            wall = clock() - origin
        else:
            wall = (window["end_ns"] - window["start_ns"]) / 1e9

    summary = monitors.summary() if monitors is not None else None
    if window is not None:
        if summary is None:
            summary = {}
        if config.diagnostic_capture:
            summary["replay_window"] = {
                k: window[k] for k in ("clock_domain", "end_clock_domain", "start_ns", "end_ns")
            }
        if observed is not None:
            window["requests"] = [observation.private_row() for observation in observed]
            window["dropped"] = len(records) - len(observed)
            summary["trace_window"] = window
    return ReplayResult(
        workload_name=workload.name,
        workload_digest=workload.digest,
        model=model,
        duration_s=workload.duration_s,
        started_unix_s=started_unix,
        wall_s=wall,
        records=records,
        in_flight_limit_hit=in_flight_limit_hit,
        diagnostics=summary,
    )
