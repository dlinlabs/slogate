"""Split run-level TTFT p99 at the client-observed response headers, without running a SUT."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from operator import itemgetter
from pathlib import Path
from statistics import mean
from typing import Any

from .paired_gate import BAD_EVIDENCE, evaluate
from .replay import RequestRecord


class Unavailable(ValueError):
    """The evidence cannot support this diagnostic; never substitute a zero or a partial row."""


@dataclass(frozen=True)
class Split:
    launch_to_headers_ms: float
    headers_to_first_token_ms: float

    @property
    def total_ms(self) -> float:
        return self.launch_to_headers_ms + self.headers_to_first_token_ms


def split_p99(records: Sequence[RequestRecord]) -> Split:
    """Interpolate both phases at the ranks defining total TTFT p99, never at their own p99s."""
    if not records:
        raise Unavailable("empty request population")
    times: list[tuple[float, float, float]] = []
    for r in records:
        launch, headers, first = r.launched_s, r.headers_s, r.first_token_s
        if (
            r.success is not True
            or launch is None
            or headers is None
            or first is None
            or not all(type(t) in (int, float) for t in (launch, headers, first))
            or not 0 <= launch <= headers <= first <= sys.float_info.max
        ):
            raise Unavailable(
                "need successful requests with ordered launch, headers and first-token timestamps"
            )
        times.append((first - launch, headers - launch, first - headers))
    times.sort(key=itemgetter(0))
    lower, remainder = divmod(99 * (len(times) - 1), 100)

    def components(rank: int) -> tuple[float, float]:
        # Equal TTFTs have no unique phase allocation. Give each tied request equal weight.
        tied = [row for row in times if row[0] == times[rank][0]]
        return mean(row[1] for row in tied), mean(row[2] for row in tied)

    lo = components(lower)
    hi = components(lower + 1) if remainder else lo
    weight = remainder / 100
    result = Split(
        1000 * (lo[0] + weight * (hi[0] - lo[0])),
        1000 * (lo[1] + weight * (hi[1] - lo[1])),
    )
    if not math.isfinite(result.total_ms):
        raise Unavailable("TTFT cannot be represented in milliseconds")
    return result


def diagnose(root: Path, *, plan_sha256: str) -> dict[str, Any]:
    """Summarize complete comparable pairs without trusting or overwriting saved reports."""
    if not plan_sha256:
        raise ValueError("the independently saved AB plan SHA-256 is required")
    splits: dict[str, Split] = {}
    errors: list[str] = []

    def collect(slot: str, records: Sequence[RequestRecord]) -> None:
        try:
            splits[slot] = split_p99(records)
        except Unavailable as exc:
            errors.append(f"{slot}: {exc}")

    gate = evaluate(root, expected_plan_sha256=plan_sha256, on_records=collect)
    if gate["invalid_reasons"]:
        raise Unavailable("invalid or noncomparable sealed evidence; see the performance report")
    if (
        not gate["paired_deltas_ms"]
        or gate["missing_slots"]
        or gate["candidate_failed_requests"] != 0
    ):
        raise Unavailable("need all planned pairs with no failed requests")
    if errors:
        raise Unavailable("; ".join(errors))

    rows = []
    runs = gate["runs"]
    for i, (a, b, delta) in enumerate(
        zip(runs[::2], runs[1::2], gate["paired_deltas_ms"], strict=True), start=1
    ):
        left, right = splits[a["slot"]], splits[b["slot"]]
        pre = right.launch_to_headers_ms - left.launch_to_headers_ms
        post = right.headers_to_first_token_ms - left.headers_to_first_token_ms
        for value, reference in (
            (left.total_ms, a["ttft_p99_ms"]),
            (right.total_ms, b["ttft_p99_ms"]),
            (pre + post, delta),
        ):
            if not math.isclose(value, reference, rel_tol=1e-12, abs_tol=1e-6):
                raise Unavailable(
                    f"pair {i}: client phases do not reconcile with the verified TTFT p99"
                )
        rows.append(
            {
                "pair": i,
                "a_launch_to_headers_ms": left.launch_to_headers_ms,
                "b_launch_to_headers_ms": right.launch_to_headers_ms,
                "delta_launch_to_headers_ms": pre,
                "a_headers_to_first_token_ms": left.headers_to_first_token_ms,
                "b_headers_to_first_token_ms": right.headers_to_first_token_ms,
                "delta_headers_to_first_token_ms": post,
                "delta_ttft_p99_ms": delta,
            }
        )
    return {
        "schema": "paired-ttft-phases-v1",
        "scope": "client_timing_diagnostic_only",
        "method": "linear-p99-rank-by-total-ttft-average-exact-ties",
        "source_plan_sha256": gate["plan_sha256"],
        "source_gate_verdict": gate["verdict"],
        "source_gate_estimate_ms": gate["relative"]["estimate_ms"],
        "pairs": rows,
    }


def command(args: argparse.Namespace) -> int:
    try:
        result = diagnose(args.directory, plan_sha256=args.plan_sha256)
    except Unavailable as exc:
        print(f"TTFT phase diagnostic unavailable: {exc}", file=sys.stderr)
        return 4
    except BAD_EVIDENCE as exc:
        print(f"TTFT phase diagnostic error: {exc}", file=sys.stderr)
        return 1
    if args.format == "csv":
        rows = result["pairs"]
        writer = csv.DictWriter(sys.stdout, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: v if k == "pair" else f"{v:.3f}" for k, v in row.items()})
    else:
        print(json.dumps(result, indent=2, allow_nan=False))
    return 0


def add_parser(commands: argparse._SubParsersAction) -> None:
    sub = commands.add_parser("phases", help="offline diagnostic: split TTFT p99 at HTTP headers")
    sub.add_argument("directory", type=Path, help="completed, sealed AB directory")
    sub.add_argument("--plan-sha256", required=True, help="independently retained AB plan digest")
    sub.add_argument("--format", choices=("json", "csv"), default="json", help="output on stdout")
    sub.set_defaults(handler=command)
