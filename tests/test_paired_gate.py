from __future__ import annotations

import csv
import gzip
import json
import runpy
import subprocess
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import pytest

from slogate import cli, workload
from slogate.cli import main
from slogate.fidelity import FidelityPolicy, assess
from slogate.metrics import summarize
from slogate.paired_gate import evaluate, record
from slogate.paired_plan import digest, file_digest, freeze, load_plan, local_url, pin, slots
from slogate.replay import ReplayResult, RequestRecord
from slogate.report import (
    RECORDS_FILE,
    RUN_FILE,
    read_records,
    read_run,
    redact_url,
    write_json,
    write_run,
)


def load():
    return workload.Workload("unit", "fake", 1.0, (workload.Request("q", 0.0, 1, 2, "hi"),))


def identity(ttft: float):
    return {"version": "slogate-fake-engine test", "profile": {"model": "fake", "ttft_s": ttft}}


def experiment(path, **overrides):
    opts = dict(
        kind="fake",
        baseline=identity(0.02),
        candidate=identity(0.08),
        pairs=6,
        block_pairs=1,
        margin_ms=10,
        ceiling_ms=None,
        warmup_requests=1,
    )
    freeze(path, load(), **(opts | overrides))
    return path


def seal(root, name, plan_hash):
    d = root / name
    write_json(
        d / "seal.json",
        {
            "slot": name,
            "plan_sha256": plan_hash,
            "run_sha256": file_digest(d / RUN_FILE),
            "records_sha256": file_digest(d / RECORDS_FILE),
        },
    )


def samples(plan, hash_, differences, *, bad_fidelity=None, failure=None):
    w = load()
    for i, (name, arm) in enumerate(slots(plan)[: 2 * len(differences)]):
        ttft = 0.020 if arm == "A" else 0.020 + differences[i // 2] / 1000
        err = "HTTP503" if failure == name else None
        rec = RequestRecord(
            "q",
            0,
            launched_s=0.001,
            headers_s=0.002,
            first_token_s=None if err else 0.001 + ttft,
            finished_s=0.5,
            status=503 if err else 200,
            output_tokens=None if err else 2,
            chunk_times_s=[] if err else [0.001 + ttft, 0.49],
            chunk_tokens=[] if err else [1, 1],
            success=err is None,
            error=err,
        )
        rr = ReplayResult(
            w.name,
            w.digest,
            w.model,
            w.duration_s,
            plan["frozen_unix_s"] + 1 + 2 * i,
            1.001,
            [rec],
            False,
            {
                "event_loop_lag_s": {"n": 50, "max": 0.06 if name == bad_fidelity else 0.002},
                "gc": {"collections": 0, "dropped": 0, "pause_max": None},
            },
        )
        meta = {
            "label": f"{hash_}/{name}",
            "base_url": "http://127.0.0.1:8000",
            "workload": w.summary(),
            "sut_info": None,
            "server": {"models": {"data": [{"id": "fake"}]}, "version": plan["arms"][arm]},
            "replay_config": plan["replay_config"],
            "fidelity_policy": FidelityPolicy().to_dict(),
            "slo": {"ttft_s": None, "tpot_s": None},
        }
        yield name, rr, meta


def populate(root, differences, *, bad_fidelity=None, failure=None):
    plan, hash_ = load_plan(root)
    for name, rr, meta in samples(
        plan, hash_, differences, bad_fidelity=bad_fidelity, failure=failure
    ):
        write_run(root / name, rr, metrics=summarize(rr), fidelity=assess(rr).to_dict(), meta=meta)
        seal(root, name, hash_)


@pytest.mark.parametrize(
    ("delta", "status"), [([1] * 6, "pass"), ([30] * 6, "fail"), ([0, 30] * 3, "inconclusive")]
)
def test_frozen_paired_controls_and_recompute(tmp_path, delta, status):
    root = experiment(tmp_path / "experiment")
    populate(root, delta)
    r = evaluate(root)
    assert r["verdict"] == status and r["paired_deltas_ms"] == pytest.approx(delta)
    assert r["scope"] == "performance_only" and r["correctness"] == "not_evaluated_here"
    assert r["candidate_absolute_slo"]["status"] == "not_configured"
    code = main(["ab", "report", str(root)])
    assert code == {"pass": 0, "fail": 2, "inconclusive": 4}[status]
    assert json.loads((root / "gate.json").read_bytes()) == r
    assert status in (root / "gate.md").read_text(encoding="utf-8")


@pytest.mark.parametrize(
    "differences,source_verdict", [([1] * 6, "pass"), ([30] * 6, "fail"), ([1, 2], "inconclusive")]
)
def test_phase_cli_reads_the_seals_without_changing_the_gate(
    tmp_path, capsys, differences, source_verdict
):
    root = experiment(tmp_path / "ab", pairs=len(differences))
    populate(root, differences)
    write_json(root / "gate.json", {"verdict": "not the source of truth"})
    before = {p.relative_to(root): file_digest(p) for p in root.rglob("*") if p.is_file()}
    args = ["ab", "phases", str(root), "--plan-sha256", load_plan(root)[1]]
    assert main(args) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["scope"] == "client_timing_diagnostic_only"
    assert result["source_gate_verdict"] == source_verdict
    assert [r["delta_ttft_p99_ms"] for r in result["pairs"]] == pytest.approx(differences)
    assert main([*args, "--format", "csv"]) == 0
    rows = list(csv.DictReader(capsys.readouterr().out.splitlines()))
    assert [int(r["pair"]) for r in rows] == list(range(1, len(differences) + 1))
    for r, diff in zip(rows, differences, strict=True):
        assert r["a_launch_to_headers_ms"] == r["b_launch_to_headers_ms"] == "1.000"
        assert r["delta_launch_to_headers_ms"] == "0.000"
        assert r["delta_headers_to_first_token_ms"] == r["delta_ttft_p99_ms"] == f"{diff:.3f}"
    assert {p.relative_to(root): file_digest(p) for p in root.rglob("*") if p.is_file()} == before


@pytest.mark.parametrize(
    "fault", ["wrong-pin", "partial", "tamper", "bad-headers", "failed-request"]
)
def test_phase_cli_does_not_publish_partial_or_unverified_rows(tmp_path, capsys, fault):
    root = experiment(tmp_path / "ab")
    populate(
        root,
        [1] * (5 if fault == "partial" else 6),
        failure="pair-006-B" if fault == "failed-request" else None,
    )
    _, pin = load_plan(root)
    d = root / "pair-006-B"
    if fault == "tamper":
        (d / RECORDS_FILE).write_bytes(b"not the sealed data")
    if fault == "bad-headers":
        records = read_records(d)
        records[0]["headers_s"] = None
        (d / RECORDS_FILE).write_bytes(gzip.compress(json.dumps(records).encode()))
        seal(root, d.name, pin)
        assert evaluate(root)["verdict"] == "pass"  # No phase requirement in the release gate.
    rc = main(
        ["ab", "phases", str(root), "--plan-sha256", "0" * 64 if fault == "wrong-pin" else pin]
    )
    output = capsys.readouterr()
    assert rc == (1 if fault == "wrong-pin" else 4) and not output.out
    assert "diagnostic" in output.err


def test_explained_report_observes_the_same_verdict_and_seals_once(tmp_path, capsys, monkeypatch):
    from slogate import report as artifacts

    root = experiment(tmp_path / "ab")
    populate(root, [2, 3, 4, 5, 6, 7])
    args = ["ab", "report", str(root)]
    assert main(args) == 0
    default_text = capsys.readouterr().out
    default_json = (root / "gate.json").read_bytes()
    default_md = (root / "gate.md").read_bytes()
    assert "**Location:**" not in default_text

    reads = Mock(wraps=artifacts._read_bytes)
    monkeypatch.setattr(artifacts, "_read_bytes", reads)
    assert main([*args, "--explain", "--plan-sha256", load_plan(root)[1]]) == 0
    output = capsys.readouterr().out
    assert [call.args for call in reads.call_args_list if call.args[0].name == RECORDS_FILE] == [
        (
            root / name / RECORDS_FILE,
            json.loads((root / name / "seal.json").read_bytes())["records_sha256"],
        )
        for name, _ in slots(load_plan(root)[0])
    ]
    assert "**Decision:** PASS" in output and "+4.50 ms" in output
    assert "interval [+2.00, +7.00] ms" in output and "margin +10 ms" in output
    assert "matches supplied digest" in output
    assert "headers to first visible token: +2.00 to +7.00 ms (6/6 increased)" in output
    assert "**Root cause:** Unknown" in output and output.index("**Location:**") < output.index(
        "| Slot"
    )
    assert (root / "gate.md").read_text(encoding="utf-8").rstrip() == output.rstrip()
    assert (root / "gate.json").read_bytes() == default_json

    previous = (root / "gate.md").read_bytes()
    other_pin = load_plan(experiment(tmp_path / "different-trial"))[1]
    assert main([*args, "--explain", "--plan-sha256", other_pin]) == 1
    wrong_pin = capsys.readouterr()
    assert not wrong_pin.out and "plan pin" in wrong_pin.err
    assert (root / "gate.md").read_bytes() == previous
    assert (root / "gate.json").read_bytes() == default_json
    assert main(args) == 0
    assert capsys.readouterr().out == default_text and (root / "gate.md").read_bytes() == default_md


@pytest.mark.parametrize(
    "fault,code",
    [("missing-headers", 0), ("candidate-failure", 2), ("broken-seal", 3), ("missing-pair", 4)],
)
def test_explanation_fails_closed_without_changing_gate_exit(tmp_path, capsys, fault, code):
    root = experiment(tmp_path / "ab")
    populate(
        root,
        [1] * (5 if fault == "missing-pair" else 6),
        failure="pair-006-B" if fault == "candidate-failure" else None,
    )
    d = root / "pair-006-B"
    if fault in ("missing-headers", "broken-seal"):
        records = read_records(d)
        records[0]["headers_s"] = None if fault == "missing-headers" else 0.0015
        (d / RECORDS_FILE).write_bytes(gzip.compress(json.dumps(records).encode()))
        if fault == "missing-headers":
            seal(root, d.name, load_plan(root)[1])
    args = ["ab", "report", str(root)]
    assert main(args) == code
    capsys.readouterr()
    expected = (root / "gate.json").read_bytes()
    assert main([*args, "--explain"]) == code
    text = capsys.readouterr().out
    assert "**Location:** Unavailable" in text and "**Root cause:** Unknown" in text
    assert "no independent pin supplied" in text
    assert "headers to first visible token:" not in text
    assert (root / "gate.json").read_bytes() == expected


def test_explanation_uses_gate_block_estimate_even_without_finite_bounds(tmp_path, capsys):
    root = experiment(tmp_path / "ab", block_pairs=2)
    populate(root, [0, 100, 1, 1, 10, 10])  # Block means: 50, 1, 10; raw pair median: 5.5.
    assert main(["ab", "report", str(root), "--explain"]) == 4
    text = capsys.readouterr().out
    assert "**Decision:** INCONCLUSIVE" in text and "+10.00 ms" in text
    assert "no finite paired interval" in text and "Unavailable" not in text


@pytest.mark.parametrize("delta, code", [(9.99999, 0), (10.00001, 2)])
def test_explained_interval_remains_on_the_deciding_side_after_formatting(
    tmp_path, capsys, delta, code
):
    root = experiment(tmp_path / "ab", margin_ms=10)
    populate(root, [delta] * 6)
    assert main(["ab", "report", str(root), "--explain"]) == code
    decision = next(
        line for line in capsys.readouterr().out.splitlines() if "**Decision:**" in line
    )
    bounds = decision.split("interval [")[1].split("]")[0]
    lo, hi = map(float, bounds.split(", "))
    assert hi < 10 if code == 0 else lo > 10


def test_no_retroactive_pairing_optional_stopping_or_flag_changes(tmp_path):
    root = experiment(tmp_path / "e")
    with pytest.raises(FileExistsError):
        experiment(root)
    populate(root, [3] * 5)
    r = evaluate(root)
    assert r["verdict"] == "inconclusive" and r["relative"]["verdict"] == "not_evaluated"
    assert r["missing_slots"] == ["pair-006-A", "pair-006-B"]
    envelope = json.loads((root / "plan.json").read_bytes())
    envelope["plan"]["margin_ms"] = 500
    write_json(root / "plan.json", envelope)
    assert main(["ab", "report", str(root)]) == 1


def test_candidate_failure_is_a_record_exit_not_an_early_trial_verdict(tmp_path, monkeypatch):
    root = experiment(tmp_path / "e", ceiling_ms=100)
    plan, hash_ = load_plan(root)
    work = workload.save(load(), tmp_path / "work.json")
    pair = list(samples(plan, hash_, [1], failure="pair-001-B"))
    # Double only server I/O; record still writes the measured counts, fidelity and seals.
    monkeypatch.setattr(cli, "wait_ready", lambda *_: None)
    monkeypatch.setattr(
        cli, "probe_server", Mock(side_effect=[meta["server"] for _, _, meta in pair])
    )
    monkeypatch.setattr(cli, "warmup", AsyncMock(return_value=1))
    monkeypatch.setattr(cli, "replay", AsyncMock(side_effect=[rr for _, rr, _ in pair]))
    for arm, code in [("A", 0), ("B", 2)]:
        assert record(root, arm, "http://127.0.0.1:8000", work, None, None) == code

    report = evaluate(root)
    assert report["missing_slots"] == [name for name, _ in slots(plan)[2:]]
    assert [(r["slot"], r["requests_failed"]) for r in report["runs"]] == [
        ("pair-001-A", 0),
        ("pair-001-B", 1),
    ]
    assert not report["invalid_reasons"]
    assert report["verdict"] == "inconclusive"
    assert report["candidate_failed_requests"] is None
    assert not report["paired_deltas_ms"] and report["relative"]["verdict"] == "not_evaluated"
    assert report["candidate_absolute_slo"]["status"] == "unverified"
    assert main(["ab", "report", str(root)]) == 4
    assert "| pair-001-B | n/a | 1 |" in (root / "gate.md").read_text(encoding="utf-8")

    (root / "pair-002-A").mkdir()  # An unfinished generic reservation outranks incompleteness.
    assert main(["ab", "report", str(root)]) == 3


@pytest.mark.parametrize(
    ("failure", "bad", "expect"),
    [
        ("pair-003-B", None, "fail"),
        ("pair-003-A", None, "invalid_measurement"),
        (None, "pair-002-B", "invalid_measurement"),
    ],
)
def test_failed_requests_and_fidelity_are_not_omitted(tmp_path, failure, bad, expect):
    root = experiment(tmp_path / "e")
    populate(root, [1] * 6, bad_fidelity=bad, failure=failure)
    r = evaluate(root)
    assert r["verdict"] == expect and r["relative"]["verdict"] == "not_evaluated"
    assert len(r["runs"]) == 12
    if failure == "pair-003-B":
        assert r["candidate_failed_requests"] == 1 and not r["paired_deltas_ms"]
        assert main(["ab", "report", str(root)]) == 2
    else:
        assert r["invalid_reasons"]


def test_absolute_ceiling_is_independent_of_relative_effect(tmp_path, capsys):
    root = experiment(tmp_path / "e", ceiling_ms=19.999992)
    populate(root, [0] * 6)
    r = evaluate(root)
    assert r["relative"]["verdict"] == "pass"
    assert r["candidate_absolute_slo"]["status"] == "fail" and r["verdict"] == "fail"
    assert main(["ab", "report", str(root), "--explain"]) == 2
    text = capsys.readouterr().out
    decision = next(line for line in text.splitlines() if "**Decision:**" in line)
    assert decision.startswith("- **Decision:** FAIL:")
    assert "relative margin +10 ms: PASS" in decision
    assert "absolute B ceiling 19.999992 ms: FAIL" in decision
    assert "**Location:** Unavailable" not in text


@pytest.mark.parametrize(
    "deltas,ceiling,exit_code,slot",
    [
        ([0, 0, 1.000003, 0, 0, 0], 21.000001, 2, "pair-003-B"),
        ([-5, -5, -5, -5, -5, -4], 18, 0, "pair-006-B"),
    ],
)
def test_explain_shows_the_deciding_candidate_run_not_the_median_or_baseline(
    tmp_path, capsys, deltas, ceiling, exit_code, slot
):
    root = experiment(tmp_path / "ab", ceiling_ms=ceiling)
    populate(root, deltas)
    assert main(["ab", "report", str(root), "--explain"]) == exit_code
    decision = next(
        line for line in capsys.readouterr().out.splitlines() if "**Decision:**" in line
    )
    assert "relative margin +10 ms: PASS" in decision
    value, witness = decision.split("highest B p99: ")[1].split(" ms in ")
    assert witness.startswith(slot + ")")
    assert (float(value) > ceiling) == (exit_code == 2)


def test_extra_unplanned_slots_are_not_silently_ignored(tmp_path):
    root = experiment(tmp_path / "e", pairs=1)
    populate(root, [1])
    (root / "pair-002-A").mkdir()
    result = evaluate(root)
    assert result["verdict"] == "invalid_measurement"
    assert result["invalid_reasons"] == ["unplanned slots present: pair-002-A"]


def test_cli_records_and_seals_real_loopback_streams(tmp_path, fake_engine):
    from slogate import __version__
    from slogate.fake_engine import EngineProfile

    w = workload.save(load(), tmp_path / "load.json")
    profile = EngineProfile(model="fake", ttft_s=0.02, jitter=0)
    url = fake_engine(**profile.to_dict())
    expected = tmp_path / "pin.json"
    write_json(
        expected, {"version": f"slogate-fake-engine {__version__}", "profile": profile.to_dict()}
    )
    root = tmp_path / "ab"
    assert (
        main(
            [
                "ab",
                "init",
                "--out",
                str(root),
                "--kind",
                "fake",
                "--baseline",
                str(expected),
                "--candidate",
                str(expected),
                "--workload",
                str(w),
                "--margin-ms",
                "10",
                "--pairs",
                "1",
                "--warmup-requests",
                "1",
            ]
        )
        == 0
    )
    for arm in ("A", "B"):
        rc = main(
            ["ab", "record", str(root), "--arm", arm, "--base-url", url, "--workload", str(w)]
        )
        run_dir = root / f"pair-001-{arm}"
        doc = read_run(run_dir)
        assert rc == (0 if doc["fidelity"]["valid"] else 3)
        assert doc["metrics"]["requests"]["succeeded"] == 1
        assert doc["meta"]["label"] == f"{load_plan(root)[1]}/{run_dir.name}"
        seal_doc = json.loads((run_dir / "seal.json").read_bytes())
        assert seal_doc["records_sha256"] == file_digest(run_dir / RECORDS_FILE)


@pytest.mark.parametrize(
    "flaw",
    [
        "tamper",
        "host",
        "profile",
        "clock",
        "workload",
        "summary",
        "diagnostics",
        "limit",
        "record_artifact",
    ],
)
def test_invalid_or_noncomparable_evidence_cannot_pass(tmp_path, flaw):
    root = experiment(tmp_path / "e", pairs=2)
    populate(root, [1, 1])
    name = "pair-002-B"
    d = root / name
    doc = read_run(d)
    if flaw == "record_artifact":
        (d / RECORDS_FILE).unlink()
    else:
        if flaw == "tamper":
            doc["meta"]["label"] = "different experiment"
        if flaw == "host":
            doc["client"]["host_id"] = "another host"
        if flaw == "profile":
            doc["meta"]["server"]["version"] = identity(0.99)
        if flaw == "clock":
            doc["replay"]["started_unix_s"] -= 2
        if flaw == "workload":
            doc["meta"]["workload"]["digest"] = "0" * 64
        if flaw == "summary":
            doc["metrics"]["ttft_s"]["p99"] = 0.01
        if flaw == "diagnostics":
            del doc["replay"]["diagnostics"]["event_loop_lag_s"]
        if flaw == "limit":
            doc["meta"]["fidelity_policy"]["max_launch_lag_s"] = 0.99
        write_json(d / RUN_FILE, doc)
        if flaw != "tamper":
            seal(root, name, load_plan(root)[1])  # Producer error, not a broken hash.
    assert evaluate(root)["verdict"] == "invalid_measurement"
    assert main(["ab", "report", str(root)]) == 3


def test_record_refuses_wrong_arm_or_unfinished_slot_without_contacting_server(tmp_path):
    root = experiment(tmp_path / "e")
    w = workload.save(load(), tmp_path / "work.json")
    with pytest.raises(ValueError, match="requires arm A"):
        record(root, "B", "http://127.0.0.1", w, None, None)
    (root / "pair-001-A").mkdir()
    with pytest.raises(ValueError, match="unfinished"):
        record(root, "B", "http://127.0.0.1", w, None, None)
    assert evaluate(root)["verdict"] == "invalid_measurement"
    with pytest.raises(ValueError, match="literal loopback"):
        local_url("https://outside.invalid/v1")
    ipv6 = redact_url("http://[::1]:8000")
    assert ipv6 == "http://[::1]:8000"
    local_url(ipv6)


def test_vllm_plan_only_allows_one_same_model_configuration_change(tmp_path):
    path = (
        Path(__file__).resolve().parents[1]
        / "configs"
        / "sut"
        / "vllm-0.30.0_qwen3-4b-instruct-2507_rtx4090.json"
    )
    base = json.loads(path.read_bytes())
    w = workload.Workload("w", base["model"]["id"], 1, load().requests)
    opts = dict(
        kind="vllm",
        baseline=base,
        pairs=6,
        block_pairs=1,
        margin_ms=10,
        ceiling_ms=None,
        warmup_requests=1,
    )
    candidate = dict(base, serve_args=base["serve_args"] + ["--enforce-eager"])
    freeze(tmp_path / "one", w, candidate=candidate, **opts)
    assert load_plan(tmp_path / "one")[0]["change"] == ["--enforce-eager"]
    candidate["serve_args"] = candidate["serve_args"] + ["--other=1"]
    with pytest.raises(ValueError, match="one configuration"):
        freeze(tmp_path / "two", w, candidate=candidate, **opts)
    with pytest.raises(ValueError, match="duplicate"):
        pin("vllm", dict(base, serve_args=["--foo=1", "--foo", "2"]))


def test_gpu_trial_recipes_are_one_change_from_the_pinned_baseline():
    script = Path(__file__).resolve().parents[1] / "scripts" / "week3_candidates.py"
    recipe = runpy.run_path(str(script))
    base = json.loads(recipe["BASE"].read_bytes())
    original = pin("vllm", base)
    variants = recipe["candidates"](base)
    assert set(variants) == {"eager", "small-graphs", "small-budget"}
    checks = {
        "eager": ("--enforce-eager", []),
        "small-graphs": ("--compilation-config", ['{"cudagraph_capture_sizes":[1,2,4,8]}']),
        "small-budget": ("--max-num-batched-tokens", ["512"]),
    }
    for name, (changed, value) in checks.items():
        new = pin("vllm", variants[name])
        assert new == {**original, "flags": {**original["flags"], changed: value}}
    assert original["flags"]["--max-num-batched-tokens"] == ["2048"]
    assert pin("vllm", base) == original  # Materialization doesn't mutate the control.


@pytest.mark.parametrize(
    "control,flaw,expected_exit,matched",
    [
        ("unchanged", None, 0, True),
        ("delayed", None, 2, True),
        ("delayed", "request-error", 2, False),
        ("delayed", "pre-header", 2, False),
        ("delayed", "plain-report", 2, False),
        ("unchanged", "wrong-pin", 1, False),
        ("unchanged", "partial-file", 0, False),
        ("unchanged", "extra-lf", 0, False),
        ("unchanged", "line-endings", 0, False),
        ("unchanged", "invalid-load", 3, False),
        ("unchanged", "incomplete", 4, False),
    ],
)
def test_ci_example_requires_the_correct_report_exit_and_latency_signal(
    tmp_path, monkeypatch, control, flaw, expected_exit, matched
):
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    monkeypatch.syspath_prepend(str(scripts))
    check = runpy.run_path(str(scripts / "paired_demo.py"))["check_ci_case"]
    root = experiment(tmp_path / control)
    pin = load_plan(root)[1]
    write_json(tmp_path / "plan-pins.json", {control: pin})
    populate(
        root,
        [60 if control == "delayed" else 0] * (5 if flaw == "incomplete" else 6),
        failure="pair-001-B" if flaw == "request-error" else None,
        bad_fidelity="pair-006-B" if flaw == "invalid-load" else None,
    )
    if flaw == "pre-header":
        # The gate still exits 2, but one pair's extra wait is before headers.
        slot = root / "pair-006-B"
        rows = read_records(slot)
        rows[0]["headers_s"] += 0.059
        (slot / RECORDS_FILE).write_bytes(gzip.compress(json.dumps(rows).encode()))
        seal(root, slot.name, pin)
    if flaw == "wrong-pin":
        # A perfectly good old gate.json cannot rescue an error from the current CLI invocation.
        assert main(["ab", "report", str(root)]) == 0
        pin = load_plan(experiment(tmp_path / "another-trial"))[1]
    if flaw == "plain-report":
        run = subprocess.run

        def omit_explanation(argv, **kwargs):
            return run([token for token in argv if token != "--explain"], **kwargs)

        monkeypatch.setattr(subprocess, "run", omit_explanation)
    if flaw in ("partial-file", "extra-lf", "line-endings"):
        run = subprocess.run

        def change_after_rendering(argv, **kwargs):
            proc = run(argv, **kwargs)
            path = root / "gate.md"
            data = path.read_bytes()
            if flaw == "partial-file":
                data = data[: data.index(b"| Slot")]
            elif flaw == "extra-lf":
                data += b"\n"
            elif b"\r\n" in data:
                data = data.replace(b"\r\n", b"\n")
            else:
                data = data.replace(b"\n", b"\r\n")
            path.write_bytes(data)
            return proc

        monkeypatch.setattr(subprocess, "run", change_after_rendering)
    result = check(root, pin, "pass" if control == "unchanged" else "fail")
    assert result["matched"] is matched and result["report_exit"] == expected_exit
    if flaw == "pre-header":
        assert result["relative_verdict"] == "regression" and result["phase_pairs"] == 6
        assert result["headers_to_first_token_delta_range_ms"][0] == pytest.approx(1)
    elif flaw == "request-error":
        assert result["relative_verdict"] == "not_evaluated"
    write_json(tmp_path / "scorecard.json", {"cases": [result]})
    render = runpy.run_path(str(scripts / "ci_gate_summary.py"))["summary"]
    summary = render(tmp_path, "success" if matched else "failure")
    assert f"Actual report exit: `{expected_exit}`" in summary
    if flaw in ("plain-report", "wrong-pin", "partial-file", "extra-lf", "line-endings"):
        assert "report_md_sha256" not in result and "# Performance only:" not in summary
        assert "Report unavailable/unverified" in summary
    else:
        assert result["report_md_sha256"] == file_digest(root / "gate.md")
        assert (root / "gate.md").read_text(encoding="utf-8") in summary


def test_job_summary_rejects_a_changed_report_and_missing_or_ambiguous_receipts(tmp_path):
    render = runpy.run_path(
        str(Path(__file__).resolve().parents[1] / "scripts/ci_gate_summary.py")
    )["summary"]
    case = tmp_path / "unchanged"
    case.mkdir()
    path = case / "gate.md"
    pin = "a" * 64
    body = (
        "# Performance only: pass\n\n"
        f"- **Decision:** PASS: Plan `{pin[:12]}` (matches supplied digest).\n"
        "- **Location:** Reported phases.\n- **Root cause:** Unknown.\n\nORIGINAL_REPORT\n"
    )
    path.write_text(body, encoding="utf-8")
    row = dict(
        case=case.name,
        report_exit=0,
        matched=True,
        observed="pass",
        plan_sha256=pin,
        report_md_sha256=file_digest(path),
    )
    write_json(tmp_path / "plan-pins.json", {case.name: pin})
    write_json(tmp_path / "scorecard.json", {"cases": [row]})
    assert "ORIGINAL_REPORT" in render(tmp_path, "success")
    # Same visible prefix, different full case pin. A valid file digest alone is not its identity.
    for rows in (
        [],
        [row, row],
        [row | {"report_exit": 1}],
        [row | {"plan_sha256": pin[:12] + "b" * 52}],
        [{k: v for k, v in row.items() if k != "plan_sha256"}],
    ):
        write_json(tmp_path / "scorecard.json", {"cases": rows})
        result = render(tmp_path, "failure")
        assert "Report unavailable/unverified" in result and "ORIGINAL_REPORT" not in result
    write_json(tmp_path / "scorecard.json", {"cases": [row]})
    path.write_text(body + "UNVERIFIED PLACEHOLDER\n", encoding="utf-8")
    assert "UNVERIFIED PLACEHOLDER" not in render(tmp_path, "failure")
    path.write_text(body, encoding="utf-8")
    (tmp_path / "plan-pins.json").unlink()
    assert "ORIGINAL_REPORT" not in render(tmp_path, "failure")


def test_legacy_demo_report_cannot_overwrite_ci_exit_evidence(tmp_path, monkeypatch):
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    monkeypatch.syspath_prepend(str(scripts))
    score = runpy.run_path(str(scripts / "paired_demo.py"))["score"]
    write_json(tmp_path / "controls.json", {"mode": "ci-example", "cases": {}})
    (tmp_path / "scorecard.json").write_bytes(b"original CI outcome")
    assert score(tmp_path) != 0
    assert (tmp_path / "scorecard.json").read_bytes() == b"original CI outcome"


def test_slo_demo_freezes_before_serving_and_does_not_hardcode_failure(tmp_path, monkeypatch):
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    monkeypatch.syspath_prepend(str(scripts))
    example = runpy.run_path(str(scripts / "paired_demo.py"))["slo_example"]
    out = tmp_path / "slo"

    @contextmanager
    def stub_engine(profile, *, tcp_nodelay):
        plan, pin = load_plan(out / "ab")
        assert json.loads((out / "plan-pins.json").read_bytes()) == {"ab": pin}
        assert plan["arms"]["A"] == plan["arms"]["B"] and profile.ttft_s == 1.2
        assert plan["candidate_ceiling_ms"] == 1000 and plan["margin_ms"] == 10
        yield "http://127.0.0.1:1"

    monkeypatch.setitem(example.__globals__, "local_engine", stub_engine)
    monkeypatch.setitem(example.__globals__, "record_pairs", lambda *_: None)
    assert example(out) == 4  # No measured pairs: the real report is inconclusive, not FAIL.
    result = json.loads((out / "ab/gate.json").read_bytes())
    assert result["candidate_absolute_slo"]["status"] == "unverified"
    with pytest.raises(FileExistsError):
        example(out)


@pytest.mark.parametrize(
    "flaw",
    [
        None,
        "different_gpu",
        "missing_device",
        "changed_server",
        "tracing",
        "invariant_server",
        "missing_mode",
    ],
)
def test_offline_vllm_report_requires_attested_same_device(tmp_path, flaw):
    sut_dir = Path(__file__).resolve().parents[1] / "configs" / "sut"
    base = json.loads(next(sut_dir.glob("*.json")).read_bytes())
    base["model"]["id"] = load().model
    root = experiment(tmp_path / "e", kind="vllm", baseline=base, candidate=base)
    populate(root, [1] * 6)
    plan, hash_ = load_plan(root)
    for name, arm in slots(plan):
        bad = name == "pair-003-B"
        device = {
            "device_id": ("1" if bad and flaw == "different_gpu" else "a") * 64,
            "name": "RTX 4090",
            "driver_version": "unit-test",
        }
        doc = read_run(root / name)
        doc["meta"]["sut_info"] = {
            "config": base,
            "engine": base["engine"]["expect"],
            "host": {"gpus": [device]},
            "worker_step_trace_requested": bool(bad and flaw == "tracing"),
        }
        doc["meta"]["server"]["version"] = {"version": "0.30.0"}
        live = {
            "instance_sha256": "b" * 64,
            "device_id": device["device_id"],
            "pin_sha256": digest(plan["arms"][arm]),
            "VLLM_BATCH_INVARIANT": "1" if bad and flaw == "invariant_server" else "0",
            "worker_trace": "off",
        }
        if bad and flaw == "missing_mode":
            del live["VLLM_BATCH_INVARIANT"]
        if bad and flaw == "missing_device":
            del device["device_id"]
        write_json(root / name / RUN_FILE, doc)
        seal(root, name, hash_)
        p = root / name / "seal.json"
        evidence = json.loads(p.read_bytes())
        evidence["vllm_listener"] = {
            "before": live,
            "after": None if bad and flaw == "changed_server" else live,
        }
        write_json(p, evidence)
    # A pinned wrapper retains its operation marker even after the capture is sealed.
    op = root / "operations" / "pair-003-B"
    op.mkdir(parents=True)
    (op / "record.started").touch()
    assert evaluate(root)["verdict"] == ("pass" if flaw is None else "invalid_measurement")


@pytest.mark.parametrize("wrong_a", [True, False])
def test_graph_trial_checks_startup_before_replay_and_binds_it_to_the_seal(
    tmp_path, monkeypatch, graph_log, wrong_a
):
    from slogate import graph_capture, paired_gate

    base = json.loads(
        next((Path(__file__).resolve().parents[1] / "configs/sut").glob("*.json")).read_bytes()
    )
    base["model"]["id"] = load().model
    cand = {**base, "serve_args": [*base["serve_args"], graph_capture.FLAG, graph_capture.VALUE]}
    root = experiment(
        tmp_path / "g", kind="vllm", baseline=base, candidate=cand, verify_graph_startup=True
    )
    plan, sha = load_plan(root)
    fake = {name: (rr, meta) for name, rr, meta in samples(plan, sha, [1] * 6)}
    device = {"name": "RTX 4090", "driver_version": "mock", "device_id": "a" * 64}
    monkeypatch.setattr(
        paired_gate,
        "verify_server",
        lambda pid, url, pin_, device: {
            "instance_sha256": "b" * 64,
            "pin_sha256": digest(pin_),
            "device_id": device["device_id"],
            "VLLM_BATCH_INVARIANT": "0",
            "worker_trace": "off",
        },
    )
    parse = graph_capture.startup_evidence
    seen = []

    def bound(log, arm, *, pid=None):
        if pid is not None:
            assert pid == 123
        return parse(log, arm)

    def replay(args, w, capture, label):
        name = label.split("/")[-1]
        seen.append(name)
        rr, meta = fake[name]
        meta["sut_info"] = json.loads(Path(args.sut_info).read_bytes())
        meta["server"]["version"] = {"version": "0.30.0"}
        m, f = summarize(rr), assess(rr)
        write_run(capture, rr, metrics=m, fidelity=f.to_dict(), meta=meta)
        return m, f

    monkeypatch.setattr(graph_capture, "startup_evidence", bound)
    monkeypatch.setattr(cli, "run_once", replay)
    wp = workload.save(load(), tmp_path / "work.json")
    for name, arm in slots(plan):
        op = root / "operations" / name
        op.mkdir(parents=True)
        log = op / "server.log"
        log.write_bytes(graph_log("B" if wrong_a else arm))
        sut = op / "sut-info.json"
        cfg = base if arm == "A" else cand
        write_json(
            sut,
            {
                "config": cfg,
                "engine": cfg["engine"]["expect"],
                "host": {"gpus": [device]},
                "worker_step_trace_requested": False,
            },
        )
        rc = record(root, arm, "http://127.0.0.1:8000", wp, sut, None, server_pid=123)
        if wrong_a:
            assert rc == 3 and not seen and evaluate(root)["verdict"] == "invalid_measurement"
            return
        assert rc == 0
    assert len(seen) == 12 and evaluate(root)["verdict"] == "pass"
    log.write_bytes(b"new startup\n" + log.read_bytes())
    assert evaluate(root)["verdict"] == "invalid_measurement"
