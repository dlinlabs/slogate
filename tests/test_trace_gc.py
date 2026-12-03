"""GC policy controls. No test needs a GPU, server, or a change to the test runner's GC."""

import subprocess
import sys
from pathlib import Path

import pytest

from slogate import trace_capture as tc
from slogate import trace_gc


def fixture_runtime(count: int) -> dict:
    gc = {
        "gc_frozen": count,
        "gc_enabled": True,
        "gc_debug": 0,
        "gc_threshold": [700, 10, 10],
        "profiled": False,
    }
    build = "a" * 64
    return {
        **gc,
        "build_sha256": build,
        "implementation": "cpython",
        "platform": "linux",
        "python": "3.12.3",
        "clock_domain": "b" * 64,
        "path_sha256": "c" * 64,
        "versions": {"aiohttp": "3.14.5", "httpx": "0.28.1", "numpy": "2.5.5", "slogate": "x"},
        "gc_baseline": {
            "policy": trace_gc.POLICY,
            "samples": [{**gc, "isolated_no_site": True, "build_sha256": build} for _ in range(3)],
        },
    }


@pytest.mark.parametrize("count", [0, 375, 619])
def test_live_count_must_equal_independent_build_reference_not_a_pinned_number(count):
    r = fixture_runtime(count)
    tc._check_client(r)
    for different in (count + 1, count - 1):
        with pytest.raises(tc.CaptureError, match="permanent generation"):
            tc._check_client({**r, "gc_frozen": different})


@pytest.mark.parametrize(
    "key,value",
    [("gc_enabled", False), ("gc_debug", 1), ("gc_threshold", [700, 10, 11]), ("profiled", True)],
)
def test_both_measured_and_clean_runtime_must_keep_normal_gc(key, value):
    r = fixture_runtime(375)
    with pytest.raises(tc.CaptureError):
        tc._check_client({**r, key: value})
    r["gc_baseline"]["samples"][1][key] = value
    with pytest.raises(tc.CaptureError, match="permanent generation"):
        tc._check_client(r)


@pytest.mark.parametrize(
    "fault",
    [
        "absent",
        "old",
        "too-few",
        "unstable",
        "other-build",
        "invalid-build",
        "site",
        "bool",
        "negative",
    ],
)
def test_incomplete_or_incomparable_clean_samples_do_not_qualify(fault):
    r = fixture_runtime(375)
    ref = r["gc_baseline"]
    if fault == "absent":
        del r["gc_baseline"]
    elif fault == "old":
        ref["policy"] = "other"
    elif fault == "too-few":
        ref["samples"].pop()
    elif fault == "unstable":
        ref["samples"][0]["gc_frozen"] += 1
    elif fault == "other-build":
        ref["samples"][1]["build_sha256"] = "b" * 64
    elif fault == "invalid-build":
        r["build_sha256"] = ref["samples"][0]["build_sha256"] = ""
    elif fault == "site":
        ref["samples"][1]["isolated_no_site"] = False
    elif fault == "bool":
        r = fixture_runtime(True)
    else:
        r = fixture_runtime(-1)
    with pytest.raises(tc.CaptureError, match="permanent generation"):
        tc._check_client(r)


@pytest.mark.skipif(
    sys.platform != "linux" or sys.version_info[:3] != (3, 12, 3),
    reason="the live CPU witness is specifically for the pinned Linux interpreter",
)
def test_real_clean_interpreter_matches_without_mutating_the_client(monkeypatch):
    original = trace_gc.gc_state()
    real = subprocess.run
    calls = []

    def observed(argv, **kwargs):
        assert argv[:4] == [sys.executable, "-I", "-S", "-B"]
        assert Path(argv[4]).samefile(trace_gc.__file__) and len(argv) == 5
        assert kwargs["env"] == {} and kwargs["cwd"] == "/" and kwargs["timeout"] > 0
        assert kwargs["stdin"] == subprocess.DEVNULL and kwargs["check"]
        calls.append(tuple(argv))
        return real(argv, **kwargs)

    monkeypatch.setattr(subprocess, "run", observed)
    baseline = trace_gc.reference()
    assert len(calls) == 3 and trace_gc.gc_state() == original
    assert trace_gc.matches_reference(
        {**original, "build_sha256": trace_gc.build_sha256(), "gc_baseline": baseline}
    )


@pytest.mark.parametrize("failure", ["timeout", "exit", "bad-json"])
def test_clean_subprocess_failure_has_no_zero_or_current_heap_fallback(monkeypatch, failure):
    monkeypatch.setattr(trace_gc.sys, "platform", "linux")
    monkeypatch.setattr(trace_gc.sys, "version_info", (3, 12, 3))

    def broken(*args, **kwargs):
        if failure == "timeout":
            raise subprocess.TimeoutExpired("probe", 10)
        if failure == "exit":
            raise subprocess.CalledProcessError(1, ["probe"])
        return subprocess.CompletedProcess(args, 0, stdout=b"not JSON")

    monkeypatch.setattr(subprocess, "run", broken)
    with pytest.raises(ValueError, match="isolated clean client"):
        trace_gc.reference()
