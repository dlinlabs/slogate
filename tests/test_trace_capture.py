"""CPU doubles only: no sockets, live procfs, CUDA, vLLM imports or server subprocesses."""

from __future__ import annotations

import gzip
import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest

from slogate import cli, graph_capture, paired_gate, paired_plan, report, workload
from slogate import trace_capture as tc
from slogate.paired_plan import digest, file_digest, pin
from slogate.replay import ReplayResult, RequestRecord

BASE = (
    Path(__file__).resolve().parents[1]
    / "configs/sut/vllm-0.30.0_qwen3-4b-instruct-2507_rtx4090.json"
)
KEY = "test-credential-not-for-artifacts"
PLAN = "9" * 64


@pytest.fixture
def kit(tmp_path, monkeypatch, graph_log):
    a = json.loads(BASE.read_bytes())
    configs = {
        "A": a,
        "B": {
            **a,
            "name": a["name"] + "-small-graphs",
            "serve_args": [*a["serve_args"], graph_capture.FLAG, graph_capture.VALUE],
        },
    }
    work = workload.Workload(
        "layout",
        a["model"]["id"],
        30.0,
        # Batches of ten let the CPU worker fixture actually schedule ten live requests.
        tuple(workload.Request(f"id-{k}", (k // 10) / 3, 2, 2, "prompt") for k in range(787)),
    )
    path = workload.save(work, tmp_path / "input.json.gz")
    monkeypatch.setattr(tc, "WORKLOAD_SHA256", work.digest)
    monkeypatch.setenv("VLLM_API_KEY", KEY)
    monkeypatch.setattr(cli.aiohttp, "__version__", "3.14.5")
    monkeypatch.setattr(tc, "_private", lambda p: None)
    monkeypatch.delenv("CLIENT_PYTHON", raising=False)
    monkeypatch.setattr(
        tc,
        "_prelaunch_probes",
        lambda directory, pid: {
            "mtime_ns": [50, 60],
            "last_change_ns": 60,
            "launch_latest_unix_ns": 100,
        },
    )
    h = digest("test")
    gc_state = {
        "gc_enabled": True,
        "gc_threshold": [700, 10, 10],
        "gc_debug": 0,
        "gc_frozen": 375,
        "profiled": False,
    }
    runtime = {
        "platform": "linux",
        "implementation": "cpython",
        "python": "3.12.3",
        **gc_state,
        "clock_domain": h,
        "kernel": "test",
        "build_sha256": h,
        "gc_baseline": {
            "policy": tc.trace_gc.POLICY,
            "samples": [
                {**gc_state, "build_sha256": h, "isolated_no_site": True}
                for _ in range(tc.trace_gc.SAMPLES)
            ],
        },
        "path_sha256": h,
        "versions": {"aiohttp": "3.14.5", "httpx": "0.28.1", "numpy": "2.5.5", "slogate": "x"},
    }
    monkeypatch.setattr(tc, "_client_runtime", lambda: runtime)
    monkeypatch.setattr(
        report,
        "client_environment",
        lambda: {
            "python": "3.12.3",
            "platform": "Linux-stub",
            "cpu_count": 8,
            "host_id": h[:12],
            "machine": "x86_64",
            "slogate_version": "x",
        },
    )
    monkeypatch.setattr(
        tc,
        "_engine_install",
        lambda cfg: {
            "python": "3.12.3",
            "slogate": "x",
            "plugin_entry": tc._ENTRY,
            "paths_sha256": h,
            "executable_sha256": h,
            "sources_sha256": h,
            "packages_sha256": h,
            "torch": cfg["engine"]["expect"]["torch"],
            "vllm": "0.30.0",
        },
    )
    checked = []

    def observe(directory, pid, cfg, sut, arm, tag):
        checked.append((pid, arm, tag))
        original = "/host/reserved/" + directory.name
        return {
            "pid": pid,
            "slot_directory": original,
            "pin_sha256": digest(pin("vllm", cfg)),
            "VLLM_BATCH_INVARIANT": "0",
            "device_id": sut["host"]["gpus"][0]["device_id"],
            "gpu_process_instances": [h],
            "instance_sha256": digest([pid, "instance"]),
            "log_inode_sha256": h,
            "worker_inode_sha256": h if tag else None,
            "env_sha256": h,
            "listener_sha256": h,
            "trace_dir": original + "/worker" if tag else None,
            "trace_slot": tag,
            "worker_trace": "on" if tag else "off",
            "middleware": tc.TRACE_MIDDLEWARE if tag else None,
            "graph_startup": graph_capture.startup_evidence(directory / "server.log", arm),
        }

    monkeypatch.setattr(tc, "_observe", observe)
    monkeypatch.setattr(cli, "wait_ready", lambda *args: None)
    monkeypatch.setattr(
        cli,
        "probe_server",
        lambda *args: {
            "version": {"version": "0.30.0"},
            "models": {"data": [{"id": a["model"]["id"]}]},
        },
    )
    events = []

    async def warm(load, config, count):
        assert config.diagnostic_capture and config.trace_slot is None
        events.append(("warm", count, config.trace_slot))
        return count

    async def replay(load, config, *, client_timing):
        assert config.diagnostic_capture and not client_timing and config.api_key == KEY
        events.append(("replay", len(load.requests), config.trace_slot))
        di = {
            "event_loop_lag_s": {"n": 3000, "max": 0.001},
            "gc": {"collections": 0, "dropped": 0, "pause_max": None},
            "replay_window": {
                "clock_domain": h,
                "end_clock_domain": h,
                "start_ns": 10_600_000_000,
                "end_ns": 41_100_000_000,
            },
        }
        records = []
        for r in load.requests:
            offset = round(r.arrival_s * 1e9) + 1_000_000
            records.append(
                RequestRecord(
                    id=r.id,
                    scheduled_s=r.arrival_s,
                    launch_ns=di["replay_window"]["start_ns"] + offset,
                    ttft_ns=40_000_000,
                    launched_s=offset / 1e9,
                    headers_s=(offset + 24_000_000) / 1e9,
                    first_token_s=(offset + 40_000_000) / 1e9,
                    chunk_times_s=[(offset + 40_000_000) / 1e9],
                    chunk_tokens=[1],
                    finished_s=r.arrival_s + 0.1,
                    status=200,
                    prompt_tokens=2,
                    output_tokens=2,
                    success=True,
                    finish_reason="length",
                    terminal_usage=True,
                )
            )
        if config.trace_slot:
            di["trace_window"] = {
                **di["replay_window"],
                "slot": config.trace_slot,
                "requests": [
                    {"launch_ns": r.launch_ns, "first_content_ns": r.launch_ns + r.ttft_ns}
                    for r in records
                ],
            }
        return ReplayResult(
            load.name, load.digest, load.model, 30.0, 100.6, 30.5, records, False, di
        )

    def get(url, **kwargs):
        assert url == tc.URL + "/metrics" and kwargs["headers"] == {
            "Authorization": "Bearer " + KEY
        }
        assert kwargs["trust_env"] is kwargs["follow_redirects"] is False
        events.append("metrics")
        return SimpleNamespace(
            status_code=200,
            content=b"# HELP private\nvllm:counter 2\n",
            headers={"content-type": "text/plain; version=0.0.4"},
        )

    monkeypatch.setattr(cli, "warmup", warm)
    monkeypatch.setattr(cli, "replay", replay)
    monkeypatch.setattr(tc.httpx, "get", get)

    def prepare(arm="A", traced=False, plan=PLAN, slot=None):
        slot = slot or f"{arm}-{'on' if traced else 'off'}"
        d = tmp_path / slot
        d.mkdir(mode=0o700)
        report.write_json(d / "begin.json", {"client_runtime_sha256": digest(runtime)})
        if traced:
            (d / "worker").mkdir(mode=0o700)
        (d / "server.log").write_bytes(graph_log(arm))
        name = "NVIDIA GeForce RTX 4090"
        engine = {**a["engine"]["expect"], "gpus": [name]}
        sut = {
            "engine": engine,
            "worker_step_trace_requested": traced,
            "config": configs[arm],
            "host": {
                "gpus": [{"name": name, "device_id": h, "driver_version": "600.1"}],
                "kernel": "test",
                "cpu_model": "processor",
                "cpu_count": 8,
            },
        }
        report.write_json(d / "engine.json", engine)
        report.write_json(d / "sut-info.json", sut)
        opts = {
            "config": configs[arm],
            "slot": slot,
            "arm": arm,
            "traced": traced,
            "plan_sha256": plan,
        }
        times = iter((10, 10.1, 41.2, 41.3))

        def clock():
            ns = round(next(times) * 1e9)
            return {"monotonic_ns": ns, "unix_ns": ns + 90_000_000_000}

        monkeypatch.setattr(tc, "_clock", clock)
        return (
            d,
            lambda: tc.capture_slot(d, workload_path=path, server_pid=43, **opts),
            lambda at=d: tc.validate_capture(at, workload=work, **opts),
        )

    return SimpleNamespace(prepare=prepare, events=events, checked=checked, configs=configs, w=work)


def test_boundary_capture_and_rig_across_all_modes(kit, tmp_path):
    rigs = set()
    for arm in ("A", "B"):
        for traced in (False, True):
            d, capture, validate = kit.prepare(arm, traced)
            assert capture() is None
            tag = digest([PLAN, d.name]) if traced else None
            assert kit.events[-5:] == [
                ("warm", 2, None),
                "metrics",
                ("replay", 787, tag),
                "metrics",
                ("warm", 1, None),
            ]
            assert kit.checked[-2:] == [(43, arm, tag)] * 2
            assert (d / "metrics-before.txt").read_bytes() == (d / "metrics-after.txt").read_bytes()
            assert not (d / "run.json").exists() and not (d / "seal.json").exists()
            assert all(KEY.encode() not in p.read_bytes() for p in d.rglob("*") if p.is_file())
            with pytest.raises(tc.CaptureError, match="already contains"):
                capture()
            moved = d.rename(tmp_path / ("exported-" + d.name))
            result = validate(moved)
            assert result["ttft_p99_ms"] == pytest.approx(40)
            assert type(result["ttft_p99_ns_x100"]) is int
            assert result["ttft_p99_ns_x100"] == 4_000_000_000
            assert len(result["replay"].records) == 787
            assert (result["start_unix_s"], result["end_unix_s"]) == (100.6, 131.1)
            rigs.add(result["rig_sha256"])
    assert len(rigs) == 1


@pytest.mark.parametrize("traced", [False, True])
@pytest.mark.parametrize("which", ["before", "after"])
def test_one_nanosecond_scrape_crossing_fails_even_with_bracketed_unix(kit, traced, which):
    d, collect, validate = kit.prepare(traced=traced)
    collect()
    m = json.loads((d / "capture.json").read_bytes())
    window = report.read_run(d / "capture")["replay"]["diagnostics"]["replay_window"]
    before = which == "before"
    edge = window["start_ns" if before else "end_ns"]
    anchor = m["scrapes"][f"metrics-{which}.txt"]["end" if before else "start"]
    anchor.update(unix_ns=edge + 90_000_000_000, monotonic_ns=edge)
    report.write_json(d / "capture.json", m)
    validate()  # Equality is bracketed.
    anchor["monotonic_ns"] += 1 if before else -1
    report.write_json(d / "capture.json", m)
    with pytest.raises(tc.CaptureError, match="monotonic replay window"):
        validate()


@pytest.mark.parametrize(
    ("traced", "low", "high", "hundredths_from_bound"),
    [
        (False, 239_999_999, 240_000_006, -2),
        (True, 240_000_000, 240_000_000, 0),
        (True, 240_000_000, 240_000_001, 14),
    ],
)
def test_exact_linear_rank_straddles_overhead_bound(
    kit, monkeypatch, traced, low, high, hundredths_from_bound
):
    _, collect, validate = kit.prepare(traced=traced)
    ordinary = cli.replay

    async def change_tail(*args, **kwargs):
        rr = await ordinary(*args, **kwargs)
        di = rr.diagnostics
        start = di["replay_window"]["start_ns"]
        for i, r in enumerate(rr.records):
            # Eight high durations among 787 unsorted requests: p99 rank 778 + 14/100.
            r.ttft_ns = low if i % 100 else high
            first = r.launch_ns + r.ttft_ns
            r.first_token_s = (first - start) / 1e9
            r.chunk_times_s = [r.first_token_s]
            r.finished_s = (first - start + 1_000_000) / 1e9
            if traced:
                di["trace_window"]["requests"][i]["first_content_ns"] = first
        return rr

    monkeypatch.setattr(cli, "replay", change_tail)
    collect()
    v = validate()
    # Relative to the 40 ms baseline; rounding to integer ns loses *both* crossings.
    assert v["ttft_p99_ns_x100"] - 40_000_000 * 100 == 200_000_000 * 100 + hundredths_from_bound
    assert v["ttft_p99_ms"] == v["ttft_p99_ns_x100"] / 100_000_000


def test_complete_on_slot_evidence_uses_all_three_real_reducers(kit, tmp_path, monkeypatch):
    """Inject ordinary synthetic events, not a model or a precomputed phase verdict."""
    from slogate import trace_evidence as te
    from slogate import trace_requests as tr
    from slogate import trace_trial as trial

    s = trial.schedule()[1]
    d, collect, validate = kit.prepare(s.arm, True, slot=s.name)
    original_replay = cli.replay
    tag = digest([PLAN, s.name])
    domain = digest("test")
    core_id, api_id = 57, 43
    workers = d / "worker"

    def write_lines(name, header, rows):
        bound = {"kind": "header", "schema_version": 1, "clock_domain": domain, "slot": tag}
        (workers / name).write_text(
            "".join(json.dumps(row) + "\n" for row in [{**bound, **header}, *rows]),
            encoding="utf-8",
        )

    async def replay(work, config, *, client_timing):
        rr = await original_replay(work, config, client_timing=client_timing)
        w = rr.diagnostics["trace_window"]
        start = w["start_ns"]

        def bracket(ns):
            return {
                "before_ns": ns - 1,
                "after_ns": ns + 1,
                "unix_ns": 90_000_000_000 + ns,
                "perf_ns": ns,
            }

        w.update(
            start_calibration=bracket(start),
            end_calibration=bracket(w["end_ns"]),
            lead_ns=0,
            dropped=0,
            requests=[],
        )
        core, api, send = [], [], []
        for i, r in enumerate(rr.records, 1):
            c = tr.ClientObservation.create(w, r.id)
            c.observe_id(f"chatcmpl-{c.header_id()}")
            c.launch_ns = launch = r.launch_ns
            c.first_content_ns = first = launch + r.ttft_ns
            w["requests"].append(c.private_row())
            internal = digest(["synthetic", i])
            core.append(
                {
                    "seq": i,
                    "internal": internal,
                    "before_ns": launch + 1,
                    "after_ns": launch + 3,
                    "queued_ns": launch + 2,
                }
            )
            api.append(
                {
                    "seq": i,
                    "internal": internal,
                    "external": c.external,
                    "tag": c.tag,
                    "queued_ns": launch + 2,
                    "scheduled_ns": launch + 4,
                    "core_output_ns": first - 3,
                    "api_observed_ns": first - 2,
                }
            )
            send.append({"seq": i, "tag": c.tag, "external": c.external, "send_ns": first - 1})
        for role, rows, pid in (
            ("core", core, core_id),
            ("api", api, api_id),
            ("send", send, api_id),
        ):
            write_lines(f"requests-{role}-{pid}.jsonl", {"pid": pid, "role": role}, rows)
        # A two-token prefill and then one decode visit per request: 79 batches x 2
        # nonoverlapping steps, exactly 787 x 2 request-visits (last batch has seven).
        steps = []
        for i in range(0, len(rr.records), 10):
            batch = rr.records[i : i + 10]
            launch = batch[0].launch_ns
            assert all(r.launch_ns == launch for r in batch)
            for tokens, host_start, mode in (
                (2 * len(batch), launch + 1_000_000, "PIECEWISE"),
                (len(batch), launch + 50_000_000, "FULL"),
            ):
                step_id = len(steps) // 2 + 1
                steps.append(
                    {
                        "kind": "step",
                        "step_id": step_id,
                        "host_start_ns": host_start,
                        "host_end_ns": host_start + 1_000_000,
                        "ok": True,
                        "scheduled_requests": len(batch),
                        "scheduled_tokens": tokens,
                        "graph_mode": mode,
                        "padded_tokens": next(n for n in graph_capture.BASE_SIZES if n >= tokens),
                        "cuda_status": "pending",
                    }
                )
                steps.append(
                    {"kind": "cuda", "step_id": step_id, "status": "ready", "cuda_elapsed_s": 0.001}
                )
        steps[0]["compilation_config"] = {
            "mode": "VLLM_COMPILE",
            "cudagraph_mode": "FULL_AND_PIECEWISE",
            "cudagraph_capture_sizes": list(graph_capture.BASE_SIZES),
        }
        write_lines(
            f"steps-{core_id}.jsonl",
            {"pid": core_id, "monotonic_ns": start - 2, "unix_ns": 90_000_000_000 + start - 2},
            [*steps, {"kind": "close", "slot": tag, "last_step_id": 158}],
        )
        return rr

    monkeypatch.setattr(cli, "replay", replay)
    counts = iter([2, 2 + len(kit.w.requests)])

    def get(*args, **kwargs):
        n = next(counts)
        ident = f'model_name="{kit.w.model}",engine="0"'
        lines = [
            f'vllm:request_success_total{{{ident},finished_reason="{f}"}} '
            f"{n if f == 'length' else 0}"
            for f in te._FINISH
        ]
        for metric in te._PHASES.values():
            lines.extend([f"{metric}_sum{{{ident}}} {n * 0.1}", f"{metric}_count{{{ident}}} {n}"])
            lines.extend(f'{metric}_bucket{{{ident},le="{edge}"}} {n}' for edge in te._BOUNDS)
        return SimpleNamespace(
            status_code=200,
            headers={"content-type": "text/plain"},
            content="\n".join(lines).encode(),
        )

    monkeypatch.setattr(tc.httpx, "get", get)
    collect()
    assert validate()["ttft_p99_ms"] == pytest.approx(40)
    monkeypatch.setattr(trial.trace_supervisor, "check_shutdown", lambda *_, **__: None)
    report.write_json(
        d / "writers.json",
        {
            f.name: trial.writer_prefix(
                f, digest([api_id, "instance"]) if f.stem.endswith(f"-{api_id}") else digest("test")
            )
            for f in workers.iterdir()
        },
    )
    kroot = tmp_path / "frozen"
    target = kroot / "slots" / s.name
    target.parent.mkdir(parents=True)
    d.rename(target)
    k = trial.Kit(kroot, PLAN, 0, kit.w, kit.configs)
    observed = trial.analyze(k, s)
    assert (
        observed["requests"]["requests"] == observed["metric_phases"]["queue"]["count_delta"] == 787
    )
    assert observed["worker"]["coverage"]["ready_cuda_steps"] == 158
    assert (
        sum(row["scheduled_requests"] * row["steps"] for row in observed["worker"]["strata"])
        == 1574
    )
    assert observed["requests"]["asgi_first_content_send"] == "observed"
    assert sum(observed["requests"]["at_ttft_p99_ms"].values()) == pytest.approx(40)
    (target / "worker" / f"requests-send-{api_id}.jsonl").unlink()
    with pytest.raises(ValueError, match="writer"):
        trial.analyze(k, s)


def test_release_report_rejects_transplanted_off_sample_even_with_matching_hashes(kit, tmp_path):
    root = tmp_path / "ab"
    pin_sha = paired_plan.freeze(
        root,
        kit.w,
        kind="vllm",
        baseline=kit.configs["A"],
        candidate=kit.configs["B"],
        pairs=1,
        block_pairs=1,
        margin_ms=2000,
        ceiling_ms=None,
        warmup_requests=2,
    )
    slot = "pair-001-A"
    d, capture, _ = kit.prepare(plan=pin_sha, slot=slot)
    capture()
    target = root / slot
    shutil.copytree(d / "capture", target)
    report.write_json(
        target / "seal.json",
        {
            "plan_sha256": pin_sha,
            "slot": slot,
            "run_sha256": file_digest(target / report.RUN_FILE),
            "records_sha256": file_digest(target / report.RECORDS_FILE),
        },
    )
    rejected = paired_gate.evaluate(root)
    assert rejected["verdict"] == "invalid_measurement"
    assert any("does not belong" in msg for msg in rejected["invalid_reasons"])


@pytest.mark.parametrize(
    "file",
    [
        "engine.json",
        "sut-info.json",
        "metrics-after.txt",
        "capture/run.json",
        "capture/records.json.gz",
    ],
)
def test_immutable_capture_input_substitution(kit, file):
    d, capture, validate = kit.prepare()
    capture()
    with (d / file).open("ab") as stream:
        stream.write(b"\n")
    with pytest.raises(tc.CaptureError, match="hash mismatch"):
        validate()


@pytest.mark.parametrize(
    "case",
    [
        "arm",
        "traced",
        "trace_slot",
        "trace_dir",
        "instance",
        "startup",
        "rig",
        "epoch",
        "trace_window",
        "common_clock",
        "joined_clock",
        "joined_first",
        "gc",
        "summary",
    ],
)
def test_manifest_and_semantic_checks_not_just_compressed_file_hashes(kit, graph_log, case):
    d, capture, validate = kit.prepare("B", True)
    capture()
    path = d / "capture.json"
    m = json.loads(path.read_bytes())
    if case in {"arm", "traced", "trace_slot"}:
        m[case] = {"arm": "A", "traced": False, "trace_slot": "a" * 64}[case]
    elif case == "trace_dir":
        for state in ("before", "after"):
            m[state]["trace_dir"] += "-foreign"
    elif case == "instance":
        m["after"]["instance_sha256"] = digest("replacement")
    elif case == "startup":
        (d / "server.log").write_bytes(graph_log("A"))
    elif case == "rig":
        m["rig_sha256"] = digest("other")
    elif case == "epoch":
        m["scrapes"]["metrics-before.txt"]["end"]["unix_ns"] += 5_000_000_000
    else:
        name = "capture/run.json"
        doc = json.loads((d / name).read_bytes())
        di = doc["replay"]["diagnostics"]
        if case == "trace_window":
            del di["trace_window"]
        elif case == "common_clock":
            di["replay_window"]["end_clock_domain"] = "0" * 64
        elif case == "joined_clock":
            di["trace_window"]["start_ns"] += 1
        elif case == "joined_first":
            di["trace_window"]["requests"][123]["first_content_ns"] += 1
        elif case == "gc":
            di["gc"]["dropped"] = 1
        else:
            doc["metrics"]["ttft_s"]["p99"] = 1.0
        report.write_json(d / name, doc)
        m["artifacts"][name] = file_digest(d / name)
    report.write_json(path, m)
    with pytest.raises(tc.CaptureError):
        validate()


@pytest.mark.parametrize(
    "field,value",
    [
        ("id", "replacement"),
        ("scheduled_s", 0.5),
        ("headers_s", None),
        ("headers_s", 20),
        ("chunk_times_s", [0.041, 0.040]),
        ("chunk_tokens", [None]),
        ("first_token_s", 1.0),
        ("finished_s", 60),
        ("success", False),
        ("output_tokens", 4),
        ("finish_reason", "stop"),
        ("terminal_usage", 1),
        ("launch_ns", 10_601_000_001),
        ("ttft_ns", 40_000_001),
        ("ttft_ns", -1),
        ("ttft_ns", 40_000_000.0),
    ],
)
def test_fixed_layout_success_and_complete_ordered_timings(kit, field, value):
    d, capture, validate = kit.prepare()
    capture()
    path = d / "capture.json"
    manifest = json.loads(path.read_bytes())
    name = "capture/records.json.gz"
    records = report.read_records(d / "capture")
    records[0][field] = value
    if field == "chunk_times_s":
        records[0]["chunk_tokens"] = [1, 1]
    (d / name).write_bytes(gzip.compress(json.dumps(records).encode()))
    manifest["artifacts"][name] = file_digest(d / name)
    report.write_json(path, manifest)
    with pytest.raises(tc.CaptureError):
        validate()


def test_unknown_probe_or_wrong_mode_does_not_send_requests(kit):
    d, capture, _ = kit.prepare()
    path = d / "sut-info.json"
    sut = json.loads(path.read_bytes())
    report.write_json(path, {**sut, "worker_step_trace_requested": True})
    with pytest.raises(tc.CaptureError, match="probe"):
        capture()
    report.write_json(path, sut)
    (d / "worker").mkdir()
    with pytest.raises(tc.CaptureError, match="OFF"):
        capture()
    assert not kit.events


def test_bad_scrape_does_not_publish_body_error_or_success(kit, monkeypatch):
    d, capture, _ = kit.prepare()

    def broken(*args, **kwargs):
        raise ValueError(KEY)

    monkeypatch.setattr(tc.httpx, "get", broken)
    with pytest.raises(tc.CaptureError, match="/metrics scrape failed") as info:
        capture()
    assert KEY not in str(info.value)
    assert kit.events == [("warm", 2, None)]
    assert not (d / "capture.json").exists()


def test_postlaunch_probe_or_nonstandard_gc_stops_before_warmup(kit, monkeypatch):
    _, capture, _ = kit.prepare()
    with monkeypatch.context() as m:
        m.setattr(
            tc,
            "_prelaunch_probes",
            lambda *_: {
                "mtime_ns": [50, 180],
                "last_change_ns": 200,
                "launch_latest_unix_ns": 100,
            },
        )
        with pytest.raises(tc.CaptureError, match="before listener launch"):
            capture()
    runtime = tc._client_runtime()
    monkeypatch.setattr(tc, "_client_runtime", lambda: {**runtime, "gc_enabled": False})
    with pytest.raises(tc.CaptureError, match="normal GC"):
        capture()
    assert not kit.events


def test_replaced_listener_is_not_published(kit, monkeypatch):
    d, capture, _ = kit.prepare("A", True)
    real = tc._observe
    instances = iter([digest("first"), digest("replacement")])
    monkeypatch.setattr(
        tc,
        "_observe",
        lambda *args: {
            **real(*args),
            "instance_sha256": next(instances),
        },
    )
    with pytest.raises(tc.CaptureError, match=r"listener.*changed"):
        capture()
    assert (d / "capture/run.json").is_file() and not (d / "capture.json").exists()


def test_baseline_must_match_reservation_before_warmup_and_after_replay(kit, monkeypatch):
    d, capture, validate = kit.prepare()
    runtime = tc._client_runtime()
    report.write_json(d / "begin.json", {"client_runtime_sha256": "0" * 64})
    with pytest.raises(tc.CaptureError, match="pre-reservation"):
        capture()
    assert not kit.events
    report.write_json(d / "begin.json", {"client_runtime_sha256": digest(runtime)})
    samples = iter((runtime, {**runtime, "gc_frozen": runtime["gc_frozen"] + 1}))
    monkeypatch.setattr(tc, "_client_runtime", lambda: next(samples))
    with pytest.raises(tc.CaptureError, match="permanent generation"):
        capture()
    assert (d / "capture" / "run.json").is_file()
    assert not (d / "capture.json").exists()
    with pytest.raises(tc.CaptureError):
        validate()


@pytest.mark.parametrize(
    "bad", ["missing-baseline", "changed-final", "unbound-begin", "old-schema"]
)
def test_offline_client_evidence_never_uses_the_reader_interpreter(kit, monkeypatch, bad):
    d, capture, validate = kit.prepare()
    capture()
    monkeypatch.setattr(tc, "_client_runtime", lambda: pytest.fail("offline re-probe"))
    validate()
    path = d / "capture.json"
    manifest = json.loads(path.read_bytes())
    if bad == "missing-baseline":
        del manifest["client_runtime"]["gc_baseline"]
    elif bad == "changed-final":
        manifest["client_runtime_after"]["gc_baseline"]["samples"][0]["gc_frozen"] += 1
    elif bad == "unbound-begin":
        report.write_json(d / "begin.json", {"client_runtime_sha256": "0" * 64})
    else:
        manifest["schema"] = "slogate-trace-diagnostic-slot-v1"
    report.write_json(path, manifest)
    with pytest.raises(tc.CaptureError):
        validate()


def test_engine_metadata_probe_requires_installed_matching_plugin(tmp_path, monkeypatch):
    exe = tmp_path / "engine" / "bin" / "python"
    exe.parent.mkdir(parents=True)
    exe.write_bytes(b"engine-double")
    monkeypatch.setenv("ENGINE_PYTHON", str(exe))
    config = json.loads(BASE.read_bytes())
    prefix = Path(tc.__file__).parent
    observed = {
        "executable": str(exe),
        "prefix": str(exe.parents[1]),
        "base": str(tmp_path),
        "cwd": str(Path.cwd()),
        "entries": [tc._ENTRY],
        "slogate": tc.__version__,
        "python": "3.12.3",
        "sources": [
            file_digest(prefix / name)
            for name in (
                "vllm_plugin.py",
                "step_trace.py",
                "trace_requests.py",
            )
        ],
        "paths": ["private path"],
        "packages": [["slogate", tc.__version__]],
        **config["engine"]["expect"],
    }

    def run(argv, **kwargs):
        assert argv[:3] == [str(exe), "-B", "-c"]
        compile(argv[3], "<metadata probe>", "exec")
        return SimpleNamespace(stdout=json.dumps(observed).encode())

    monkeypatch.setattr(tc.subprocess, "run", run)
    assert tc._engine_install(config)["executable_sha256"] == file_digest(exe)
    observed["entries"] = []
    with pytest.raises(tc.CaptureError, match="matching installed"):
        tc._engine_install(config)
