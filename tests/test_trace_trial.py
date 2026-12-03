"""Staged diagnostic protocol tests; fixture outcomes are invented, never GPU results."""

import importlib
import json
from contextlib import nullcontext
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from slogate import trace_capture as capture
from slogate import trace_trial as trial
from slogate import workload
from slogate.paired_plan import digest

ROOT = Path(__file__).resolve().parents[1]
PIN = "a" * 64


@pytest.fixture
def protocol(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    cmd = importlib.import_module("trace_kit")
    w = workload.Workload(
        "fixture",
        "Qwen/Qwen3-4B-Instruct-2507",
        30.0,
        tuple(workload.Request(str(i), float(i) / 30, 4, 4, "test") for i in range(787)),
    )
    monkeypatch.setattr(capture, "WORKLOAD_SHA256", w.digest)
    wp = workload.save(w, tmp_path / "source.json.gz")
    base = json.loads(cmd.BASE.read_bytes())
    configs = {"A": base, "B": cmd.candidates(base)["small-graphs"]}
    dest = tmp_path / "kit"
    pin = trial.prepare(dest, wp, configs)
    return cmd, trial.Kit.open(dest, pin)


def test_frozen_recipe_read_only_move_and_no_cross_mode(protocol, tmp_path, capsys):
    cli, kit = protocol
    names = [s.name for s in trial.schedule()]
    assert len(set(names)) == len(names) == 36
    assert names[:4] == [
        "overhead-A-01-A-off",
        "overhead-A-01-A-on",
        "overhead-A-02-A-on",
        "overhead-A-02-A-off",
    ]
    assert names[12] == "overhead-B-01-B-off" and names[24:28] == [
        "compare-01-A-on",
        "compare-01-B-on",
        "compare-02-B-on",
        "compare-02-A-on",
    ]
    inputs = {p.relative_to(kit.root) for p in kit.root.rglob("*") if p.is_file()}
    assert inputs == {Path(f) for f in ("plan.json", trial.WORK, *trial.CONFIGS.values())}
    for s in trial.schedule():
        preview = cli.describe(kit, s)
        assert ("--compilation-config" in preview["server_module_argv"]) == (s.arm == "B")
        assert ("--middleware" in preview["server_module_argv"]) == s.traced
        assert "--enforce-eager" not in preview["server_module_argv"]
        if s.traced:
            assert preview["set_env"]["SLOGATE_TRACE_SLOT"] == digest([kit.pin, s.name])
        else:
            assert preview["set_env"] == {}
    target = kit.root.rename(tmp_path / "moved")
    flags = [str(target), "--plan-sha256", kit.pin]
    assert cli.main(["preview", *flags, "--slot", names[0]]) == 0
    assert json.loads(capsys.readouterr().out)["scope"] == "preview_only_no_launch"
    assert cli.main(["preview", *flags, "--slot", names[24]]) == 1
    assert cli.main(["report", *flags]) == 4
    empty = json.loads(capsys.readouterr().out)
    assert empty["comparison"] is None and empty["sealed_slots"] == 0 and empty["overhead"] == {}
    assert not list((target / "slots").iterdir())
    assert cli.main(["preview", str(target), "--plan-sha256", "0" * 64, "--slot", names[0]]) == 1
    (target / "small-graphs.json").write_bytes(b"{}")
    assert cli.main(["report", *flags]) == 1


@pytest.mark.parametrize(
    "deltas,expected",
    [
        ([-199.99, 199.99, 0, 0, 0, 0], "equivalent"),
        ([200] * 6, "inconclusive"),
        ([-200] * 6, "inconclusive"),
        ([-201, 0, 0, 0, 0, 0], "inconclusive"),
        ([201] * 6, "material_interference"),
        ([-201] * 6, "material_interference"),
    ],
)
def test_two_sided_overhead_bounds(deltas, expected):
    r = trial.equivalence([round(d * trial.UNITS_PER_MS) for d in deltas])
    assert r["status"] == expected and r["lower_ms"] == min(deltas) and r["upper_ms"] == max(deltas)
    assert r["nominal_coverage"] == 0.96875
    with pytest.raises(ValueError):
        trial.equivalence(deltas[:-1])


@pytest.fixture
def staged(protocol, monkeypatch):
    _, kit = protocol
    order = trial.schedule()
    position = {s.name: i for i, s in enumerate(order)}
    settings = {"A": 15, "B": -4, "rig": "c" * 64}

    def summary(k, s, *, at_seal=False):
        i = position[s.name]
        start = k.frozen_ns / 1e9 + 10 + 2 * i
        r = {
            "rig_sha256": settings["rig"],
            "instance": digest([k.pin, s.name]),
            "ttft_p99_ms": 1000
            + (10 if s.arm == "B" else 0)
            + (settings[s.arm] if s.traced else 0),
            "start_unix_s": start,
            "end_unix_s": start + 1,
            "metric_phases": {"queue": {"mean_s": 0.1}, "prefill": {"mean_s": 0.05}},
        }
        if s.traced:
            r.update(
                requests={"at_ttft_p99_ms": {"example": r["ttft_p99_ms"]}},
                worker={
                    "usable": True,
                    "strata": [{"scheduled_tokens": 10, "scheduled_requests": 2}],
                },
            )
        r["ttft_p99_ns_x100"] = round(r["ttft_p99_ms"] * trial.UNITS_PER_MS)
        return r

    monkeypatch.setattr(trial, "analyze", summary)

    def do(s):
        s, p = trial.next_slot(kit, s.name, reserved=False)
        trial.reserve(kit, s, p, PIN, client_runtime_sha256=PIN)
        d = kit.directory(s)
        (d / "capture").mkdir()
        for n in (
            "record.started",
            "engine.json",
            "sut-info.json",
            "server.log",
            "metrics-before.txt",
            "metrics-after.txt",
            "capture.json",
            "capture/run.json",
            "capture/records.json.gz",
            "writers.json",
            *trial.trace_supervisor.RECEIPTS,
        ):
            (d / n).write_bytes(b"fixture")
        s, p = trial.next_slot(kit, s.name, reserved=True)
        return trial.seal(kit, s, p)

    return kit, order, settings, do


def test_both_arms_qualify_before_new_traced_pairs(staged):
    kit, order, _, do = staged
    for s in order[:12]:
        do(s)
    first = trial.report(kit)
    assert first["overhead"]["A"]["on_minus_off_ms"] == [15] * 6 and "B" not in first["overhead"]
    with pytest.raises(ValueError):
        trial.next_slot(kit, order[24].name, reserved=False)
    for s in order[12:24]:
        do(s)
    second = trial.report(kit)
    assert second["comparison"] is None and second["next_slot"] == order[24].name
    assert second["overhead"]["B"]["on_minus_off_ms"] == [-4] * 6
    for s in order[24:]:
        do(s)
    r = trial.report(kit)
    assert r["status"] == "diagnostic_complete" and r["sealed_slots"] == 36
    assert [p["ttft_p99_b_minus_a_ms"] for p in r["comparison"]] == [-9] * 6
    assert all(p["request_phase_b_minus_a_ms"]["example"] == -9 for p in r["comparison"])
    assert r["scope"] == "diagnostic_only"
    with pytest.raises(ValueError):
        do(order[0])
    (kit.directory(order[2]) / "metrics-before.txt").write_bytes(b"changed")
    assert trial.report(kit)["status"] == "invalid_evidence"


@pytest.mark.parametrize("arm,shift,n", [("A", 200, 12), ("B", -250, 24)])
def test_blocked_controls_do_not_unlock_next_phase(staged, arm, shift, n):
    kit, order, settings, do = staged
    settings[arm] = shift
    for s in order[:n]:
        do(s)
    result = trial.report(kit)
    assert result["status"] == "overhead_not_qualified" and result["comparison"] is None
    assert result["overhead"][arm]["status"] != "equivalent"
    with pytest.raises(ValueError, match="did not qualify"):
        do(order[n])
    assert not kit.directory(order[n]).exists()


def test_stage_transition_rechecks_raw_evidence(staged):
    kit, order, _, do = staged
    for s in order[:12]:
        do(s)
    (kit.directory(order[4]) / "server.log").write_bytes(b"changed after seal")
    with pytest.raises(ValueError, match="payloads"):
        do(order[12])
    assert not kit.directory(order[12]).exists()


def test_unfinished_and_failed_slot_cannot_be_replaced(protocol, monkeypatch):
    _, kit = protocol
    s = trial.schedule()[0]
    _, p = trial.next_slot(kit, s.name, reserved=False)
    trial.reserve(kit, s, p, PIN, client_runtime_sha256=PIN)
    assert trial.report(kit)["status"] == "unsealed"
    with pytest.raises(ValueError):
        trial.next_slot(kit, trial.schedule()[1].name, reserved=False)

    def reject(*_, **__):
        raise capture.CaptureError("test rejection")

    monkeypatch.setattr(capture, "capture_slot", reject)
    with pytest.raises(capture.CaptureError):
        trial.record(kit, s, 123)
    assert trial.report(kit)["status"] == "invalid_evidence"
    with pytest.raises(FileExistsError):
        trial.record(kit, s, 123)


def test_changed_rig_cannot_finish_a_pair(staged):
    kit, order, settings, do = staged
    do(order[0])
    settings["rig"] = "d" * 64
    with pytest.raises(ValueError, match="different rig"):
        do(order[1])
    assert trial.report(kit)["status"] == "invalid_evidence"


def test_preflight_is_cpu_only_and_begin_rejects_before_reserving(protocol, monkeypatch, capsys):
    cli, kit = protocol
    args = [str(kit.root), "--plan-sha256", kit.pin]
    monkeypatch.setattr(cli, "idle", lambda: pytest.fail("queried GPU/port"))
    monkeypatch.setattr(capture, "client_preflight", lambda: {"evidence": "test"})
    assert cli.main(["client-preflight", *args]) == 0
    receipt = json.loads(capsys.readouterr().out)
    assert receipt == {
        "scope": "client_only_no_reservation",
        "plan_sha256": kit.pin,
        "client_runtime": {"evidence": "test"},
        "client_runtime_sha256": digest({"evidence": "test"}),
    }

    def reject():
        raise capture.CaptureError("test preflight rejected")

    monkeypatch.setattr(capture, "client_preflight", reject)
    monkeypatch.setattr(cli, "bounded", lambda *_: nullcontext(0))
    assert (
        cli.main(
            [
                "begin",
                *args,
                "--slot",
                trial.schedule()[0].name,
                "--window",
                "unused",
                "--window-sha256",
                PIN,
            ]
        )
        == 1
    )
    assert "test preflight rejected" in capsys.readouterr().err
    assert not list((kit.root / "slots").iterdir())


def test_preflight_identity_is_fixed_across_slots(staged):
    kit, order, _, do = staged
    do(order[0])
    s, p = trial.next_slot(kit, order[1].name, reserved=False)
    with pytest.raises(ValueError, match="first reservation"):
        trial.reserve(kit, s, p, PIN, client_runtime_sha256="b" * 64)
    assert not kit.directory(s).exists()


def test_legacy_plan_cannot_be_upgraded_in_place(protocol):
    _, kit = protocol
    path = kit.root / "plan.json"
    old = trial.read_json(path)
    assert (
        old["schema"] == trial.SCHEMA
        and old["policy"]["client_gc_reference"]["clean_startups"] == 3
    )
    old["schema"] = "small-graphs-trace-diagnostic-v1"
    del old["policy"]["client_gc_reference"]
    path.write_text(json.dumps(old), encoding="utf-8")
    data = path.read_bytes()
    with pytest.raises(ValueError, match="original release"):
        trial.Kit.open(kit.root, trial.file_digest(path))
    assert path.read_bytes() == data and not list((kit.root / "slots").iterdir())


def test_live_prefix_is_immutable_but_delayed_cuda_and_footer_may_append(tmp_path):
    p = tmp_path / "steps-1.jsonl"
    prefix = b'{"kind":"header"}\n{"kind":"step","step_id":1}\n'
    p.write_bytes(prefix)
    pin = trial.writer_prefix(p, PIN)
    p.write_bytes(prefix + b'{"kind":"cuda","step_id":1}\n{"kind":"close","slot":"unit"}\n')
    assert trial.writer_prefix(p, PIN, prior=pin, at_seal=True) == pin
    with p.open("ab") as f:
        f.write(b'{"kind":"step","step_id":2}\n')
    with pytest.raises(ValueError, match="unexpected writes"):
        trial.writer_prefix(p, PIN, prior=pin)
    p.write_bytes(prefix.replace(b'"step_id":1', b'"step_id":9'))
    assert trial.writer_prefix(p, PIN, prior=pin) != pin
    p.write_bytes(prefix[:-3])
    with pytest.raises(ValueError, match="truncated"):
        trial.writer_prefix(p, PIN, prior=pin)
    other = tmp_path / "requests-api-1.jsonl"
    other.write_bytes(prefix)
    old = trial.writer_prefix(other, PIN)
    with other.open("ab") as f:
        f.write(b'{"kind":"cuda"}\n')
    with pytest.raises(ValueError, match="unexpected writes"):
        trial.writer_prefix(other, PIN, prior=old)


def test_overhead_boundary_uses_integer_interpolated_nanoseconds():
    bound = 200 * trial.UNITS_PER_MS
    for sign in (-1, 1):
        assert trial.equivalence([0] * 5 + [sign * bound])["status"] == "inconclusive"
        assert trial.equivalence([0] * 5 + [sign * (bound - 1)])["status"] == "equivalent"
    with pytest.raises(ValueError):
        trial.equivalence([199.99999999999818] * 6)


def test_window_is_scoped_new_and_keeps_recovery_time(protocol):
    cli, kit = protocol
    now = datetime.fromtimestamp(kit.frozen_ns / 1e9, UTC).replace(microsecond=0) + timedelta(
        seconds=5
    )

    def stamp(dt):
        return dt.strftime("%Y-%m-%dT%H:%M:%SZ")

    doc = {
        "schema": "trace-kit-window-v1",
        "plan_sha256": kit.pin,
        "phase": "overhead-A",
        "pod": "unit",
        "approved_utc": stamp(now),
        "ssh_until_utc": stamp(now + timedelta(minutes=10)),
        "budget_until_utc": stamp(now + timedelta(minutes=20)),
    }
    assert cli.allowance(doc, kit, "overhead-A", "unit", now) == 420
    for key, other in (
        ("phase", "compare"),
        ("pod", "wrong"),
        ("plan_sha256", "0" * 64),
        ("approved_utc", "2020-01-01T00:00:00Z"),
        ("ssh_until_utc", stamp(now + timedelta(seconds=179))),
    ):
        with pytest.raises(ValueError):
            cli.allowance({**doc, key: other}, kit, "overhead-A", "unit", now)
