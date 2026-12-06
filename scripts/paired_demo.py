"""Local known-answer controls for the performance gate. No model download or GPU."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

from cpu_pressure import local_engine

from slogate import __version__, workload
from slogate.fake_engine import EngineProfile
from slogate.paired_gate import BAD_EVIDENCE, EXIT, evaluate, markdown, record
from slogate.paired_plan import freeze
from slogate.report import write_json
from slogate.ttft_phases import describe_location, diagnose

MARGIN_MS = 10
PAIRS = 6


def identity(profile: EngineProfile) -> dict:
    return {"version": f"slogate-fake-engine {__version__}", "profile": profile.to_dict()}


def example_workload() -> workload.Workload:
    return workload.synthetic(
        name="ttft-control",
        duration_s=1.5,
        rate_rps=18,
        input_tokens=[32, 64],
        max_tokens=4,
        seed=20261123,
    )


def record_pairs(directory: Path, work: Path, baseline: str, candidate: str, pairs: int) -> None:
    for _ in range(pairs):
        record(directory, "A", baseline, work, None, None)
        record(directory, "B", candidate, work, None, None)


def collect(root: Path, *, ci_example: bool = False) -> dict[str, str]:
    root.mkdir(parents=True, exist_ok=False)
    w = example_workload()
    work = workload.save(w, root / "workload.json")
    a = EngineProfile(ttft_s=0.025, itl_s=0.002, jitter=0.0, seed=7)
    b = replace(a, ttft_s=0.085)
    cases = [
        ("unchanged", a, PAIRS, "pass"),
        ("delayed", b, PAIRS, "fail"),
    ]
    if not ci_example:
        cases.extend(
            [("underpowered", b, 2, "inconclusive"), ("wrong-arm", b, 1, "invalid_measurement")]
        )
    # Freeze every expectation and margin before contacting either server.
    controls = {
        "scope": "CPU fake engine, not vLLM calibration",
        "practical_margin_ms": MARGIN_MS,
        "cases": {name: expected for name, _, _, expected in cases},
    }
    if ci_example:
        controls["mode"] = "ci-example"
        controls["server_tcp_nodelay"] = True
        controls["delayed_phase_expectation"] = (
            "Each pair: abs(launch-to-headers B-A) < margin, headers-to-first-token B-A > margin."
        )
    write_json(root / "controls.json", controls)
    pins = {}
    for name, profile, pairs, _ in cases:
        pins[name] = freeze(
            root / name,
            w,
            kind="fake",
            baseline=identity(a),
            candidate=identity(profile),
            pairs=pairs,
            block_pairs=1,
            margin_ms=MARGIN_MS,
            ceiling_ms=None,
            warmup_requests=1,
        )
    if ci_example:
        write_json(root / "plan-pins.json", pins)
    with (
        local_engine(a, tcp_nodelay=ci_example) as url_a,
        local_engine(b, tcp_nodelay=ci_example) as url_b,
    ):
        for name, profile, pairs, _ in cases:
            # The last control intentionally supplies the wrong pinned profile.
            endpoint = url_b if profile != a and name != "wrong-arm" else url_a
            record_pairs(root / name, work, url_a, endpoint, pairs)
    return pins


def score(root: Path) -> int:
    controls = json.loads((root / "controls.json").read_bytes())
    if controls.get("mode") == "ci-example":
        print(
            "The CI example retains the actual report exits in scorecard.json. "
            "Read the two gate.md files, or re-run ab report --explain on a copy "
            "with the digest from plan-pins.json; --report-only is for the four-control demo.",
            file=sys.stderr,
        )
        return 1
    scores = []
    for name, expected in controls["cases"].items():
        directory = root / name
        result = evaluate(directory)
        write_json(directory / "gate.json", result)
        (directory / "gate.md").write_text(markdown(result), encoding="utf-8")
        relative = result["relative"]
        scores.append(
            {
                "case": name,
                "expected": expected,
                "observed": result["verdict"],
                "exit_code": EXIT[result["verdict"]],
                "recorded_runs": len(result["runs"]),
                "interval_ms": [relative.get("lower_ms"), relative.get("upper_ms")],
                "reasons": result["invalid_reasons"],
            }
        )
        print(f"{name}: expected {expected}, observed {result['verdict']}", flush=True)
    w = workload.load(root / "workload.json")
    write_json(root / "scorecard.json", {"requests_per_run": len(w.requests), "cases": scores})
    return 0 if all(c["observed"] == c["expected"] for c in scores) else 1


def run_report(
    directory: Path, plan_pin: str, *, capture: bool = False
) -> subprocess.CompletedProcess[str]:
    args = [
        sys.executable,
        "-m",
        "slogate",
        "ab",
        "report",
        str(directory),
        "--explain",
        "--plan-sha256",
        plan_pin,
    ]
    return subprocess.run(
        args,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE if capture else None,
        text=True,
        check=False,
    )


def check_ci_case(directory: Path, plan_pin: str, expected: str) -> dict[str, Any]:
    """Use the CLI's actual exit; a request failure also returns 2 but isn't our control."""
    print(f"\n{directory.name}: expecting {expected.upper()} from the product gate", flush=True)
    proc = run_report(directory, plan_pin, capture=True)
    print(proc.stdout, end="", flush=True)
    code = proc.returncode
    row = dict(
        case=directory.name,
        plan_sha256=plan_pin,
        expected=expected,
        expected_report_exit=EXIT[expected],
        report_exit=code,
        matched=False,
    )
    if code not in EXIT.values():
        return row | {"reason": "Report command did not return a performance verdict."}
    try:
        gate = json.loads((directory / "gate.json").read_bytes())
        body = (directory / "gate.md").read_bytes()
        text = body.decode("utf-8").replace("\r\n", "\n")
        lines = text.splitlines()
        # A stale file can have the right heading. Bind the complete artifact to this invocation
        # before deciding whether the teaching control matched; genuine negative verdicts count.
        if not (
            gate["plan_sha256"] == plan_pin
            and EXIT.get(gate["verdict"]) == code
            and text.endswith("\n")
            and proc.stdout in (text, text + "\n")
            and lines[0] == f"# Performance only: {gate['verdict']}"
            and any(
                line.startswith(f"- **Decision:** {gate['verdict'].upper().replace('_', ' ')}:")
                and line.endswith(f"Plan `{plan_pin[:12]}` (matches supplied digest).")
                for line in lines
            )
            and any(line.startswith("- **Location:** ") for line in lines)
            and any(line.startswith("- **Root cause:** Unknown.") for line in lines)
        ):
            return row | {
                "reason": "No complete explained gate.md matching this report invocation."
            }
        row["report_md_sha256"] = hashlib.sha256(body).hexdigest()
        relative = gate["relative"]["verdict"]
        row.update(
            observed=gate["verdict"],
            relative_verdict=relative,
            gate_reason=gate["reason"],
            recorded_runs=len(gate["runs"]),
        )
        if not (
            code == EXIT[expected]
            and gate["verdict"] == expected
            and gate["candidate_failed_requests"] == 0
            and gate["candidate_absolute_slo"]["status"] == "not_configured"
            and relative == ("regression" if expected == "fail" else "pass")
        ):
            return row | {
                "reason": "Report exit or verdict did not match the expected latency control."
            }
        # Check the localization from sealed records, not from Markdown or a rounded gate estimate.
        diagnostic = diagnose(directory, plan_sha256=plan_pin)
        phases = diagnostic["pairs"]
        if len(phases) != PAIRS or diagnostic["source_gate_verdict"] != gate["verdict"]:
            return row | {"reason": "The verified phase evidence does not match the complete gate."}
        pre = [p["delta_launch_to_headers_ms"] for p in phases]
        post = [p["delta_headers_to_first_token_ms"] for p in phases]
        row.update(
            phase_pairs=len(phases),
            launch_to_headers_delta_range_ms=[min(pre), max(pre)],
            headers_to_first_token_delta_range_ms=[min(post), max(post)],
        )
        if expected == "fail" and not (max(map(abs, pre)) < MARGIN_MS < min(post)):
            return row | {"reason": "The post-header delay was not isolated in every pair."}
        if f"- **Location:** {describe_location(phases)}" not in lines:
            return row | {
                "reason": "The explained gate.md does not describe this verified control."
            }
    except BAD_EVIDENCE as exc:
        return row | {"reason": f"Report or verified phase evidence unavailable: {exc}"}
    return row | {"matched": True}


def ci_example(root: Path) -> int:
    pins = collect(root, ci_example=True)
    scores = [
        check_ci_case(root / name, pins[name], status)
        for name, status in (("unchanged", "pass"), ("delayed", "fail"))
    ]
    matched = all(row["matched"] for row in scores)
    write_json(
        root / "scorecard.json",
        {
            "scope": "CPU known-answer demo, not a deployment verdict",
            "matched": matched,
            "cases": scores,
        },
    )
    for row in scores:
        print(
            f"{row['case']}: report exit {row['report_exit']} "
            f"(expected {row['expected_report_exit']}); "
            f"{'matched' if row['matched'] else row['reason']}",
            flush=True,
        )
    return 0 if matched else 1


def slo_example(root: Path) -> int:
    """An unchanged service can miss an absolute objective. Propagate the real gate exit."""
    root.mkdir(parents=True, exist_ok=False)
    w = example_workload()
    work = workload.save(w, root / "workload.json")
    profile = EngineProfile(ttft_s=1.2, itl_s=0.002, jitter=0.0, seed=7)
    directory = root / "ab"
    pin = freeze(
        directory,
        w,
        kind="fake",
        baseline=identity(profile),
        candidate=identity(profile),
        pairs=PAIRS,
        block_pairs=1,
        margin_ms=MARGIN_MS,
        ceiling_ms=1000,
        warmup_requests=1,
    )
    write_json(root / "plan-pins.json", {"ab": pin})
    print(
        "Teaching policy only: same 1.2 s fake engine for A and B; "
        f"relative margin +{MARGIN_MS} ms, absolute B p99 ceiling 1000 ms.",
        flush=True,
    )
    with local_engine(profile, tcp_nodelay=True) as endpoint:
        record_pairs(directory, work, endpoint, endpoint, PAIRS)
    return run_report(directory, pin).returncode


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out", type=Path, required=True, help="new directory (existing for --report-only)"
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--collect-only", action="store_true")
    mode.add_argument("--report-only", action="store_true")
    mode.add_argument(
        "--ci-example",
        action="store_true",
        help="collect and check two CPU controls using the real ab report --explain CLI",
    )
    mode.add_argument(
        "--slo-example",
        action="store_true",
        help="show an unchanged but too-slow CPU control; return the real gate exit (expected 2)",
    )
    args = parser.parse_args()
    if args.slo_example:
        return slo_example(args.out)
    if args.ci_example:
        return ci_example(args.out)
    if not args.report_only:
        collect(args.out)
    return 0 if args.collect_only else score(args.out)


if __name__ == "__main__":
    raise SystemExit(main())
