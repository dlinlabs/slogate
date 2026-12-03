import json
from pathlib import Path

import pytest

from slogate.trace_evidence import compare_worker_summaries, metrics_delta, worker_summary

SLOT = "f1" * 32
CLOCK = "a2" * 32
HEADER = {
    "kind": "header",
    "pid": 17,
    "schema_version": 1,
    "monotonic_ns": 10,
    "unix_ns": 999999,
    "slot": SLOT,
    "clock_domain": CLOCK,
}


def step(i=1, start=100, end=200, **changes):
    return {
        "kind": "step",
        "step_id": i,
        "host_start_ns": start,
        "host_end_ns": end,
        "ok": True,
        "cuda_status": "pending",
        "scheduled_tokens": 9,
        "scheduled_requests": 2,
        "padded_tokens": 16,
        "graph_mode": "FULL",
        "runner": "v1",
        "schedule_key": None,
        "attention_backends": None,
        **changes,
    }


def cuda(i=1, elapsed=0.25, status="ready"):
    return {"kind": "cuda", "step_id": i, "status": status, "cuda_elapsed_s": elapsed}


def write(directory: Path, *rows, header=None):
    directory.mkdir(exist_ok=True)
    path = directory / "steps-17.jsonl"
    records = [HEADER if header is None else header, *rows]
    path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    return path


def summary(directory: Path, **changes):
    args = {"start_ns": 100, "end_ns": 200, "slot": SLOT, "clock_domain": CLOCK, **changes}
    return worker_summary(directory, **args)


def close(last):
    return {"kind": "close", "slot": SLOT, "last_step_id": last}


def test_staged_capture_needs_a_matching_terminal_footer(tmp_path):
    footer = close(1)
    for rows, reason in (
        ([step(), cuda()], "worker_close_missing"),
        ([step(), cuda(), {**footer, "last_step_id": 2}], "invalid_worker_close"),
        ([step(), cuda(), footer, cuda()], "data_after_worker_close"),
    ):
        write(tmp_path, *rows)
        assert summary(tmp_path, require_close=True)["reason"] == reason
    write(tmp_path, step(), cuda(), footer)
    assert summary(tmp_path, require_close=True)["usable"]


@pytest.mark.parametrize("missing", [1, 2, 3])
def test_closed_trace_needs_one_terminal_for_every_pending_step(tmp_path, missing):
    steps = [step(1, 25, 100), step(2, 100, 120), step(3, 200, 220)]
    terminals = [cuda(1, None, "not_ready_at_exit"), cuda(2), cuda(3, None, "unavailable:Error")]
    write(tmp_path, *steps, *[r for r in terminals if r["step_id"] != missing], close(3))
    assert summary(tmp_path, require_close=True)["reason"] == "missing_cuda_terminal"

    write(tmp_path, *steps, *reversed(terminals), close(3))
    result = summary(tmp_path, require_close=True)
    assert result["usable"]
    assert result["coverage"]["cuda_status_counts"] == {"ready": 1}
    assert result["coverage"]["outside_cuda_status_counts"] == {
        "not_ready_at_exit": 1,
        "unavailable": 1,
    }


def test_one_complete_worker_step_cannot_explain_787_fixed_cap_requests(tmp_path):
    write(
        tmp_path,
        step(scheduled_tokens=2048, padded_tokens=2048, graph_mode="NONE"),
        cuda(),
        close(1),
    )
    minimum = 787 * 128
    result = summary(tmp_path, require_close=True, min_request_visits=minimum)
    assert not result["usable"] and result["reason"] == "insufficient_request_visits"
    assert result["coverage"]["measured_request_visits"] == 2
    assert result["coverage"]["min_request_visits"] == minimum


def test_visit_lower_bound_excludes_prompt_tokens_and_outside_steps(tmp_path):
    write(
        tmp_path,
        step(1, 25, 100),
        step(2, 100, 120),
        step(3, 130, 180, scheduled_requests=3),
        step(4, 201, 202),
        *[cuda(i) for i in range(1, 5)],
        close(4),
    )
    for floor in (4, 5, 6):
        result = summary(tmp_path, require_close=True, min_request_visits=floor)
        assert result["usable"] is (floor <= 5)
        assert result["coverage"]["measured_request_visits"] == 5
        assert result["coverage"]["measured_scheduled_tokens"] == 18


@pytest.mark.parametrize(
    ("sizes", "mode", "tokens", "pad", "reason"),
    [
        ([1, 2, 4, 8], "FULL", 9, 16, "unsupported_graph_size"),  # B cannot replay FULL16.
        ((1, 2, 4, 8), "PIECEWISE", 5, 6, "unsupported_graph_size"),  # Below max but absent.
        ((1, 2, 4, 8), "NONE", 7, 8, "padded_none_dispatch"),
        ((1, 2, 4, 8), "NONE", 8, 8, None),  # A captured size is not proof of graph dispatch.
        ((1, 2, 4, 8), "NONE", 9, 9, None),
        ([1, 2, 4, 8], "PIECEWISE", 5, 8, None),
        ((1, 2, 4, 8, 16), "FULL", 9, 16, None),
    ],
)
def test_dispatch_must_agree_with_the_pinned_sizes(tmp_path, sizes, mode, tokens, pad, reason):
    write(tmp_path, step(scheduled_tokens=tokens, padded_tokens=pad, graph_mode=mode), cuda())
    result = summary(tmp_path, capture_sizes=sizes)
    assert result.get("reason") == reason
    assert result["usable"] is (reason is None)


@pytest.mark.parametrize("args", [{"capture_sizes": [1, 2, 4, 8, 16]}, {"require_close": True}])
def test_strict_dispatch_requires_known_padding(tmp_path, args):
    write(tmp_path, step(padded_tokens=None), cuda(), close(1))
    assert summary(tmp_path, **args)["reason"] == "unknown_padding"


@pytest.mark.parametrize("minimum", [False, 0, -1, 1.0, "1"])
def test_invalid_visit_floor_does_not_disable_gate(tmp_path, minimum):
    write(tmp_path, step(), cuda())
    assert summary(tmp_path, min_request_visits=minimum)["reason"] == "invalid_min_request_visits"


@pytest.mark.parametrize(
    "sizes",
    [[], (2, 1), [1, 1], {1, 2}, "16", range(1, 3), [True], [0], [-1], [1.0], [float("inf")]],
)
def test_pin_must_be_a_nonempty_strictly_increasing_list_or_tuple_of_ints(tmp_path, sizes):
    write(tmp_path, step(), cuda())
    assert summary(tmp_path, capture_sizes=sizes)["reason"] == "invalid_capture_sizes"


def test_window_counts_and_deferred_current_stream_join(tmp_path):
    # Warmup ends at the left edge, post-window step begins at the right edge.
    # Even though the worker flushes events later, the two middle host rows match.
    write(
        tmp_path,
        step(1, 21, 100, ok=False, cuda_status="unavailable", graph_mode=None),
        step(2, 100, 140),
        step(3, 141, 200, graph_mode="NONE", padded_tokens=9),
        step(4, 200, 201),
        cuda(3, 0),
        cuda(2, 0.5),
    )
    result = summary(tmp_path)
    assert result["usable"] and not result["issues"]
    assert result["coverage"] == {
        "total_steps": 4,
        "before_window_steps": 1,
        "after_window_steps": 1,
        "spill_steps": 0,
        "measured_steps": 2,
        "failed_steps": 0,
        "above_8_steps": 2,
        "unknown_mode_steps": 0,
        "unknown_padding_steps": 0,
        "ready_cuda_steps": 2,
        "cuda_status_counts": {"ready": 2},
        "outside_failed_steps": 1,
        "outside_nonready_steps": 2,
    }
    (shape,) = result["strata"]
    assert (shape["scheduled_tokens"], shape["scheduled_requests"], shape["above_8"]) == (
        9,
        2,
        True,
    )
    assert shape["host_step_s"]["mean"] == pytest.approx((40 + 59) / 2e9)
    assert shape["cuda_ready_s"] == {"n": 2, "mean": 0.25, "median": 0.25}
    assert shape["graph_mode_counts"] == {"FULL": 1, "NONE": 1}
    none, full = shape["dispatch"]
    assert (none["graph_mode"], none["padded_tokens"], none["cuda_ready_s"]["mean"]) == (
        "NONE",
        9,
        0,
    )
    assert (full["graph_mode"], full["padded_tokens"], full["cuda_ready_s"]["mean"]) == (
        "FULL",
        16,
        0.5,
    )
    public = json.dumps(result, allow_nan=False)
    assert SLOT not in public and CLOCK not in public and "schedule_key" not in public


def test_window_spill_is_neither_clipped_nor_treated_as_coverage(tmp_path):
    write(tmp_path, step(1, 99, 101), step(2, 110, 150), step(3, 199, 215), cuda(2))
    result = summary(tmp_path)
    assert not result["usable"] and result["reason"] == "steps_cross_window"
    assert result["coverage"]["spill_steps"] == 2 and result["coverage"]["measured_steps"] == 1
    assert result["strata"][0]["host_step_s"] == {"n": 1, "mean": 40e-9, "median": 40e-9}
    write(tmp_path, step(1, 90, 201), cuda())
    assert summary(tmp_path)["issues"] == ["no_contained_steps", "steps_cross_window"]


def test_terminal_order_not_identity_and_null_padding_not_guessed(tmp_path):
    write(
        tmp_path,
        cuda(2, 0.75),
        step(1, 100, 100),
        step(2, 200, 200, padded_tokens=None),
        cuda(1, 0.5),
    )
    result = summary(tmp_path)
    (shape,) = result["strata"]
    assert result["usable"] and result["coverage"]["unknown_padding_steps"] == 1
    assert shape["host_step_s"] == {"n": 2, "mean": 0.0, "median": 0.0}
    assert [(s["padded_tokens"], s["cuda_ready_s"]["mean"]) for s in shape["dispatch"]] == [
        (None, 0.75),
        (16, 0.5),
    ]


@pytest.mark.parametrize(
    ("status", "term", "reported"),
    [
        ("pending", [], "missing_terminal"),
        ("pending", [cuda(2, None, "not_ready_at_exit")], "not_ready_at_exit"),
        ("pending", [cuda(2, None, "unavailable:RuntimeError")], "unavailable"),
        ("queue_full", [], "queue_full"),
        ("unavailable:TypeError", [], "unavailable"),
    ],
)
def test_one_ready_event_does_not_establish_coverage(tmp_path, status, term, reported):
    write(
        tmp_path,
        step(1, 100, 110),
        cuda(1, 0.75),
        step(2, 120, 130, scheduled_tokens=8, cuda_status=status),
        *term,
    )
    result = summary(tmp_path)
    assert result["reason"] == "incomplete_cuda" and not result["usable"]
    assert result["coverage"]["cuda_status_counts"] == {"ready": 1, reported: 1}
    first, second = result["strata"]
    assert first["host_step_s"]["n"] == 1 and not first["above_8"]
    assert first["cuda_ready_s"] == {"n": 0, "mean": None, "median": None}
    assert second["cuda_ready_s"]["mean"] == 0.75
    assert not compare_worker_summaries(result, result)["usable"]


@pytest.mark.parametrize("mode", [None, "FULL_AND_PIECEWISE", "FALLBACK:private", "unknown", 0])
def test_unknown_dispatch_is_not_observed_eager(tmp_path, mode):
    write(tmp_path, step(graph_mode=mode), cuda())
    result = summary(tmp_path)
    assert not result["usable"] and result["reason"] == "unknown_graph_mode"
    assert result["strata"][0]["dispatch"][0]["graph_mode"] is None
    assert result["strata"][0]["graph_mode_counts"] == {"unknown": 1}
    assert result["coverage"]["unknown_mode_steps"] == 1 and "private" not in json.dumps(result)


def test_failed_host_step_not_duration_evidence_even_if_ready(tmp_path):
    write(tmp_path, step(ok=False), cuda())
    result = summary(tmp_path)
    assert not result["usable"] and result["reason"] == "failed_measured_steps"
    assert result["coverage"]["failed_steps"] == result["coverage"]["ready_cuda_steps"] == 1
    assert result["strata"] == []


@pytest.mark.parametrize(
    ("rows", "reason"),
    [
        ([step(2)], "step_id_sequence"),
        ([step(), step()], "step_id_sequence"),
        ([step(), step(2, 199, 202)], "invalid_host_interval"),
        ([step(start=9)], "invalid_host_interval"),  # Before this worker's clock anchor.
        ([step(end=99)], "invalid_host_interval"),
        ([step(ok=1)], "invalid_step_outcome"),
        ([step(slot="0" * 64)], "worker_identity_mismatch"),
        ([step(scheduled_requests=True)], "invalid_scheduled_work"),
        ([step(scheduled_requests=0)], "invalid_scheduled_work"),
        ([step(scheduled_tokens=1)], "invalid_scheduled_work"),
        ([step(padded_tokens=8)], "invalid_padding"),
        ([step(padded_tokens=16.0)], "invalid_padding"),
        ([step(), cuda(2)], "orphan_cuda_terminal"),
        ([step(), cuda(), cuda()], "duplicate_cuda_terminal"),
        ([step(cuda_status="unavailable"), cuda()], "conflicting_cuda_terminal"),
        ([step(cuda_status="ready"), cuda()], "invalid_cuda_status"),
        ([step(), cuda(elapsed=True)], "invalid_cuda_duration"),
        ([step(), cuda(elapsed=-0.1)], "invalid_cuda_duration"),
        ([step(), cuda(elapsed=float("nan"))], "invalid_cuda_duration"),
        ([step(), cuda(elapsed=None)], "invalid_cuda_duration"),
        ([step(), cuda(status="not_ready_at_exit")], "invalid_cuda_terminal"),
        ([step(), cuda(elapsed=None, status="private")], "invalid_cuda_terminal"),
        ([step(), {"kind": "header", "step_id": 1}], "unexpected_record"),
    ],
)
def test_bad_structure_never_publishes_partial_strata(tmp_path, rows, reason):
    write(tmp_path, *rows)
    result = summary(tmp_path)
    assert result == {
        "usable": False,
        "reason": reason,
        "issues": [reason],
        "coverage": None,
        "strata": [],
    }


def test_supporting_identity_and_single_worker(tmp_path):
    assert summary(tmp_path)["reason"] == "expected_one_worker_file"
    write(tmp_path, step(), cuda(), header={k: v for k, v in HEADER.items() if k != "slot"})
    assert summary(tmp_path)["reason"] == "worker_identity_mismatch"
    for key, value in (("slot", "8" * 64), ("clock_domain", "0" * 64), ("clock_domain", None)):
        write(tmp_path, step(), cuda(), header={**HEADER, key: value})
        assert summary(tmp_path)["reason"] == "worker_identity_mismatch"
    write(tmp_path, step(), cuda(), header={**HEADER, "schema_version": True})
    assert summary(tmp_path)["reason"] == "invalid_worker_header"
    file = write(tmp_path, step(), cuda(), header={**HEADER, "pid": 2})
    assert summary(tmp_path)["reason"] == "invalid_worker_header"
    file.write_text('{"kind":"header","kind":"header"}\n', encoding="utf-8")
    assert summary(tmp_path)["reason"] == "duplicate_json_field"
    write(tmp_path, step())
    (tmp_path / "steps-18.jsonl").write_text(json.dumps(cuda()) + "\n", encoding="utf-8")
    assert summary(tmp_path)["reason"] == "expected_one_worker_file"


@pytest.mark.parametrize(
    "args",
    [
        {"start_ns": True},
        {"end_ns": 100},
        {"start_ns": -1},
        {"clock_domain": "g" * 64},
        {"slot": "abcdef"},
        {"require_close": 0},
    ],
)
def test_invalid_window_or_bindings(tmp_path, args):
    write(tmp_path, step(), cuda())
    assert not summary(tmp_path, **args)["usable"]


def test_compare_common_scheduled_shapes_not_just_token_bucket_or_same_mode(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    write(
        a,
        step(1, 100, 110),
        step(2, 110, 120, graph_mode="PIECEWISE"),
        step(3, 120, 130, scheduled_requests=3),
        cuda(1),
        cuda(2),
        cuda(3),
    )
    write(b, step(graph_mode="NONE", padded_tokens=9), cuda())
    left, right = summary(a), summary(b)
    result = compare_worker_summaries(left, right)
    assert result["usable"] and result["common_above_8"] == 1
    (common,) = result["common"]
    assert common["a"]["steps"] == 2 and common["b"]["steps"] == 1
    assert [s["graph_mode"] for s in common["a"]["dispatch"]] == ["FULL", "PIECEWISE"]
    assert common["b"]["dispatch"][0]["graph_mode"] == "NONE"
    assert result["only_a"][0]["scheduled_requests"] == 3 and not result["only_b"]
    write(b, step(scheduled_requests=4), cuda())
    absent = compare_worker_summaries(left, summary(b))
    assert absent["reason"] == "no_common_scheduled_shape" and not absent["usable"]
    assert not absent["common"] and len(absent["only_a"]) == 2 and len(absent["only_b"]) == 1
    write(a, step(scheduled_tokens=8), cuda())
    write(b, step(scheduled_tokens=8), cuda())
    small = compare_worker_summaries(summary(a), summary(b))
    assert small["usable"] and small["common_above_8"] == 0


# Synthetic classic exposition with the v0.30.0 request_latency bucket family.
BOUNDS = (
    0.3,
    0.5,
    0.8,
    1.0,
    1.5,
    2.0,
    2.5,
    5.0,
    10.0,
    15.0,
    20.0,
    30.0,
    40.0,
    50.0,
    60.0,
    120.0,
    240.0,
    480.0,
    960.0,
    1920.0,
    7680.0,
    float("inf"),
)
MODEL = r"private,\"model\\with\nescapes}"
IDENTITY = f'engine="0",model_name="{MODEL}"'
QUEUE = "vllm:request_queue_time_seconds"
PREFILL = "vllm:request_prefill_time_seconds"
SUCCESS = "vllm:request_success_total"


def scrape(after=False, *, markers=False):
    finished = {
        "length": 3 if after else 1,
        "stop": 2 if after else 1,
        "error": 0,
        "abort": 0,
        "repetition": 0,
    }
    return exposition(
        finished,
        [
            (QUEUE, [0.25, 0.4] + ([0.2, 0.7, 1.1] if after else [])),
            (PREFILL, [1.0, 2.0] + ([1.5, 2.0, 2.5] if after else [])),
        ],
        markers=markers,
    )


def exposition(finished, phases, *, markers=False):
    lines = ["# HELP other ignored", f"# TYPE {SUCCESS} counter", "vllm:other 42"]
    for reason, n in finished.items():
        labels = f'{IDENTITY},finished_reason="{reason}"'
        lines.append(f"{SUCCESS}{{{labels}}} {n}.0")
        if markers:
            lines.append(f"vllm:request_success_created{{{labels}}} 1234")
    for base, observations in phases:
        lines.extend(
            [
                f"# TYPE {base} histogram",
                f"{base}_sum{{{IDENTITY}}} {sum(observations)}",
                f"{base}_count{{{IDENTITY}}} {len(observations)}.0",
            ]
        )
        for bound in BOUNDS:
            label = "+Inf" if bound == float("inf") else str(bound)
            n = sum(obs <= bound for obs in observations)
            lines.append(f'{base}_bucket{{le="{label}",{IDENTITY}}} {n}.0')
        if markers:
            lines.append(f"{base}_created{{{IDENTITY}}} 1234")
    if markers:
        lines.append("process_start_time_seconds 1234")
    return "\n".join(lines)


def fixed_cap_scrape(n, *, counts=None, non_length=None):
    counts = counts or {}
    finished = dict.fromkeys(("stop", "abort", "error", "repetition"), 0)
    finished["length"] = counts.get(SUCCESS, n)
    if non_length:
        finished["length"] -= 1
        finished[non_length] = 1
    phases = [(base, [0.25] * counts.get(base, n)) for base in (QUEUE, PREFILL)]
    return exposition(finished, phases).replace(MODEL, "fixed-cap")


def strict_delta(before, after, **overrides):
    args = {"expected_requests": 787, "expected_warmups": 2, "expected_model": "fixed-cap"}
    return metrics_delta(before, after, **(args | overrides))


def test_strict_metrics_reconcile_both_endpoints_without_rank_statistics():
    before, after = fixed_cap_scrape(2), fixed_cap_scrape(789)
    after += '\nvllm:time_to_first_token_seconds{quantile="0.95"} 9999'
    result = strict_delta(before, after)
    assert result["usable"]
    assert result["request_success_before"] == 2 and result["request_success_delta"] == 787
    for phase in result["phases"].values():
        assert phase["count_before"] == 2 and phase["count_delta"] == 787
        assert phase["mean_s"] == 0.25
        assert "p95" not in phase and "p99" not in phase
    assert strict_delta(before, fixed_cap_scrape(788))["reason"] == "population_mismatch"


@pytest.mark.parametrize("observed", [0, 3])
@pytest.mark.parametrize("families", [(SUCCESS,), (QUEUE,), (PREFILL,), (SUCCESS, QUEUE, PREFILL)])
def test_strict_metrics_reject_missing_or_extra_warmups_even_if_delta_is_787(families, observed):
    before = fixed_cap_scrape(2, counts=dict.fromkeys(families, observed))
    after = fixed_cap_scrape(789, counts=dict.fromkeys(families, observed + 787))
    assert strict_delta(before, after) == {"usable": False, "reason": "warmup_population_mismatch"}


@pytest.mark.parametrize("reason", ["stop", "repetition", "abort", "error"])
@pytest.mark.parametrize("warmup", [True, False])
def test_strict_fixed_cap_counts_only_length_completions(reason, warmup):
    before = fixed_cap_scrape(2, non_length=reason if warmup else None)
    after = fixed_cap_scrape(789, non_length=reason)
    assert strict_delta(before, after)["reason"] == (
        "non_length_warmups" if warmup else "non_length_requests"
    )


@pytest.mark.parametrize("value", [False, -1, 2.0, "2"])
def test_expected_warmups_requires_a_nonnegative_integer(value):
    assert strict_delta("", "", expected_warmups=value)["reason"] == "invalid_expected_warmups"


def test_explicit_zero_warmup_expectation_is_not_an_opt_out():
    assert strict_delta(fixed_cap_scrape(0), fixed_cap_scrape(787), expected_warmups=0)["usable"]
    result = strict_delta(fixed_cap_scrape(2), fixed_cap_scrape(789), expected_warmups=0)
    assert result["reason"] == "warmup_population_mismatch"


def test_strict_metrics_must_be_for_the_expected_model_even_when_the_two_scrapes_agree():
    result = strict_delta(fixed_cap_scrape(2), fixed_cap_scrape(789), expected_model="private-alt")
    assert result == {"usable": False, "reason": "unexpected_model_or_engine"}


@pytest.mark.parametrize("markers", [False, True])
def test_delta_of_complete_aggregate_counters_not_an_average_of_scrapes(markers):
    before, after = scrape(markers=markers), scrape(True, markers=markers)
    # Textual label/line order is irrelevant; escaped commas/quotes are data.
    after = "\n".join(reversed(after.splitlines())).replace(
        IDENTITY, f'model_name="{MODEL}",engine="0"'
    )
    result = metrics_delta(before, after, expected_requests=3)
    assert result["usable"] and result["request_success_delta"] == 3
    queue, prefill = result["phases"]["queue"], result["phases"]["prefill"]
    assert queue["count_delta"] == prefill["count_delta"] == 3
    assert queue["sum_s_delta"] == pytest.approx(2.0) and queue["mean_s"] == pytest.approx(2 / 3)
    assert prefill["sum_s_delta"] == 6 and prefill["mean_s"] == 2
    assert queue["buckets"][0] == {"le_s": 0.3, "cumulative_count_delta": 1}
    assert prefill["buckets"][0] == {"le_s": 0.3, "cumulative_count_delta": 0}
    assert queue["buckets"][-1] == {"le_s": "+Inf", "cumulative_count_delta": 3}
    public = json.dumps(result, allow_nan=False)
    assert all(key not in public for key in ("private", "model_name", "finished_reason", "engine"))


def change_sample(text, prefix, value):
    matches = [line for line in text.splitlines() if line.startswith(prefix)]
    (line,) = matches
    return text.replace(line, line.rsplit(" ", 1)[0] + " " + value)


def test_counter_reset_not_masked_by_growth_in_another_finish_reason():
    after = scrape(True)
    after = change_sample(after, f'{SUCCESS}{{{IDENTITY},finished_reason="length"', "5")
    after = change_sample(after, f'{SUCCESS}{{{IDENTITY},finished_reason="stop"', "0")
    assert metrics_delta(scrape(), after, expected_requests=3) == {
        "usable": False,
        "reason": "counter_reset",
    }


@pytest.mark.parametrize(
    ("prefix", "value", "reason"),
    [
        (QUEUE + "_sum{", "0", "counter_reset"),
        (PREFILL + "_count{", "4", "inconsistent_buckets"),
        (PREFILL + "_sum{", "NaN", "invalid_sample_value"),
        (PREFILL + "_sum{", "1e-10000", "invalid_sample_value"),
        (PREFILL + "_sum{", "100", "sum_outside_buckets"),
        (QUEUE + "_count{", "+Inf", "invalid_sample_value"),
        (QUEUE + "_count{", "5.00000000000000001", "invalid_count"),
        (QUEUE + "_count{", "9007199254740993", "invalid_count"),
        (QUEUE + '_bucket{le="0.3"', "0", "counter_reset"),
        (QUEUE + '_bucket{le="0.5"', "2", "inconsistent_buckets"),  # Non-cumulative delta only.
        (QUEUE + '_bucket{le="+Inf"', "6", "inconsistent_buckets"),
        (PREFILL + "_created{", "1235", "reset_marker_changed"),
        ("process_start_time_seconds ", "2000", "reset_marker_changed"),
    ],
)
def test_malformed_reset_or_inconsistent_metrics(prefix, value, reason):
    before = scrape(markers=True)
    after = change_sample(scrape(True, markers=True), prefix, value)
    assert metrics_delta(before, after, expected_requests=3) == {"usable": False, "reason": reason}


def test_population_in_each_phase_not_just_count_of_one_metric():
    before, after = scrape(), scrape(True)
    assert metrics_delta(before, after, expected_requests=4)["reason"] == "population_mismatch"
    assert metrics_delta(before, after, expected_requests=True)["reason"] == "invalid_population"
    bad = change_sample(after, f'{SUCCESS}{{{IDENTITY},finished_reason="stop"', "1")
    bad = change_sample(bad, f'{SUCCESS}{{{IDENTITY},finished_reason="error"', "1")
    assert metrics_delta(before, bad, expected_requests=3)["reason"] == "unsuccessful_requests"
    # One histogram accumulated fewer requests. It is internally consistent, but incomplete.
    bad = "\n".join(
        line.rsplit(" ", 1)[0] + " 4"
        if line.startswith(PREFILL + "_") and line.endswith(" 5.0")
        else line
        for line in after.splitlines()
    )
    bad = change_sample(bad, PREFILL + "_sum{", "6.5")  # Remove the 2.5-second observation.
    assert metrics_delta(before, bad, expected_requests=3)["reason"] == "population_mismatch"


def test_labels_and_bucket_schema_fail_closed_without_reporting_raw_identity():
    before, after = scrape(), scrape(True)
    count = f"{QUEUE}_count{{{IDENTITY}}} 5.0"
    for bad in (
        after.replace('engine="0"', 'engine="1"'),  # Same counters on a different worker.
        after.replace(MODEL, "private-other-model"),
        after + "\n" + count.replace(MODEL, "private-other-model"),
        after + "\n" + count,
        after.replace(count, count.replace(IDENTITY, IDENTITY + ',engine="0"')),
        after.replace(count, count.replace(IDENTITY, IDENTITY + ',foreign="private"')),
        after.replace(count, count.replace(IDENTITY, 'engine="0"')),
        after.replace(count, count.replace(IDENTITY, 'engine="0",nonlabel')),
        after.replace(count, ""),
        after.replace('le="0.3"', 'le="0.31"'),
        after.replace(f"# TYPE {QUEUE} histogram", f"# TYPE {QUEUE} gauge"),
    ):
        result = metrics_delta(before, bad, expected_requests=3)
        assert not result["usable"] and "reason" in result and "phases" not in result
        assert "private" not in json.dumps(result)
    # Both snapshots lost the exact same line(s); equal series sets alone do not suffice.
    for missing, reason in [
        ('le="5.0"', "incomplete_histogram"),
        ('le="+Inf"', "incomplete_histogram"),
        ('finished_reason="length"', "incomplete_finish_series"),
    ]:
        snapshots = [
            "\n".join(line for line in s.splitlines() if missing not in line)
            for s in (before, after)
        ]
        assert metrics_delta(*snapshots, expected_requests=3)["reason"] == reason
