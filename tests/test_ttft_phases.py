import math

import numpy as np
import pytest

from slogate.replay import RequestRecord
from slogate.ttft_phases import Unavailable, describe_location, split_p99


def sample(launch: float, headers: float | None, first: float) -> RequestRecord:
    return RequestRecord(
        "unused", 0.0, launched_s=launch, headers_s=headers, first_token_s=first, success=True
    )


def test_same_ranks_not_sum_of_marginal_p99s():
    # One request is slow before headers; the other is slow after headers.
    left, right = sample(0, 0.080, 0.090), sample(0, 0, 0.100)
    phases = split_p99([left, right])
    assert phases.launch_to_headers_ms == pytest.approx(0.8)
    assert phases.headers_to_first_token_ms == pytest.approx(99.1)
    assert phases.total_ms == pytest.approx(float(np.percentile([90.0, 100.0], 99)))
    assert phases.total_ms != pytest.approx(
        np.percentile([80, 0], 99) + np.percentile([10, 100], 99)
    )


def test_exact_ttft_ties_have_order_independent_allocation():
    # Both top-ranked requests have the same total TTFT but opposite phase splits.
    records = [sample(0, 0.125, 0.25), sample(0, 0.25, 1.0), sample(0, 1.0, 1.0)]
    phases = split_p99(records)
    assert phases == split_p99(list(reversed(records)))
    assert phases.launch_to_headers_ms == 625.0 and phases.headers_to_first_token_ms == 375.0
    assert phases.total_ms == 1000.0


@pytest.mark.parametrize("n", [1, 101, 787])
def test_linear_rank_and_nonzero_launch(n):
    records = [sample(i, i + 0.25, i + 0.5 + i) for i in range(n)]
    phases = split_p99(records)
    assert phases.launch_to_headers_ms == 250.0
    assert phases.total_ms == pytest.approx(1000 * np.percentile([0.5 + i for i in range(n)], 99))


@pytest.mark.parametrize(
    "headers", [None, -1.0, 0.001, 3.0, math.nan, math.inf, 10**400, False, "not a timestamp"]
)
def test_incomplete_or_unordered_clocks_are_not_silently_excluded(headers):
    with pytest.raises(Unavailable, match="timestamps"):
        split_p99([sample(0.25, headers, 0.75), sample(0, 15, 20)])


def test_no_split_for_empty_population_or_failed_request():
    with pytest.raises(Unavailable, match="empty"):
        split_p99([])
    record = sample(0, 0.25, 1.0)
    record.success = False
    with pytest.raises(Unavailable, match="successful"):
        split_p99([record])
    with pytest.raises(Unavailable, match="milliseconds"):
        split_p99([sample(0, 1, 1e308)])


def phase_changes(before, after):
    return dict(
        delta_launch_to_headers_ms=before,
        delta_headers_to_first_token_ms=after,
        delta_ttft_p99_ms=before + after,
    )


def test_location_discloses_both_shifts_even_when_they_almost_cancel():
    location = describe_location([phase_changes(3050, -2950), phase_changes(3120, -3000)])
    assert "launch to headers: +3050.00 to +3120.00 ms (2/2 increased)" in location
    assert "headers to first visible token: -3000.00 to -2950.00 ms (2/2 decreased)" in location


def test_location_counts_all_pairs_at_the_precision_of_the_displayed_ranges():
    rows = [phase_changes(pre, -3) for pre in (-0.004, 0.004, -1, 2)]
    location = describe_location(rows)
    assert "-1.00 to +2.00 ms (1/4 increased, 1/4 decreased, 2/4 rounded to zero)" in location
    assert "-3.00 ms (4/4 decreased)" in location
    assert describe_location([phase_changes(10.0001, 10)]) == describe_location(
        [phase_changes(10, 10.0001)]
    )
    # The net can round to +0.01 ms even though neither component shows a change at 0.01 ms.
    assert describe_location([phase_changes(0.004, 0.004)]).count("1/1 rounded to zero") == 2
