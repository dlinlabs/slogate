"""Startup evidence for the single-GPU vLLM 0.30.0 small-graphs trial, not a step trace."""

import hashlib
import json
import re
from pathlib import Path

FLAG = "--compilation-config"
SMALL_SIZES = (1, 2, 4, 8)
BASE_SIZES = (1, 2, 4, 8, 16, 24, 32, 40, 48, 56, 64)
VALUE = json.dumps({"cudagraph_capture_sizes": SMALL_SIZES}, separators=(",", ":"))
POLICY = "qwen3-4090-graph-startup-v1"
_INIT = b"Initializing a V1 LLM engine (v0.30.0) with config: "
_READY = b"Application startup complete."
_KV = b"GPU KV cache size:"
_WARMED = b"init engine (profile, create kv cache, warmup model) took "
_FINISH = b"Graph capturing finished in "
_PROGRESS = re.compile(
    rb"Capturing CUDA graphs \((PIECEWISE|FULL)\):\s*100%\|[^\r\n]*?\|\s*(\d+)/(\d+)"
)


def startup_evidence(log: Path, arm: str, *, pid: int | None = None) -> dict:
    """Read a bounded startup prefix; live callers must supply the verified API listener PID."""
    if arm not in ("A", "B"):
        raise ValueError("unknown graph trial arm")
    expected = BASE_SIZES if arm == "A" else SMALL_SIZES
    try:
        if not log.is_file() or log.is_symlink():
            raise ValueError("graph startup evidence needs a regular slot log")
        if pid is not None and not Path(f"/proc/{pid}/fd/1").samefile(log):
            raise ValueError("graph startup log is not the live API listener's stdout")
        with log.open("rb") as handle:
            raw = handle.read(2 * 1024 * 1024)
    except OSError as exc:
        raise ValueError("graph startup evidence is unreadable") from exc

    prefix, ready, _ = raw.partition(_READY)
    if not ready or prefix.count(_INIT) != 1:
        raise ValueError("expected one pinned engine initialization and completed startup")
    clean = re.sub(rb"\x1b\[[0-9;]*m", b"", prefix)
    _, init, trace = clean.partition(_INIT)
    config, _, rest = trace.partition(b"\n")
    if not init or not re.search(rb"\benforce_eager=False\b", config):
        raise ValueError("engine did not report the non-eager configuration")
    _, sep, compilation = config.partition(b"compilation_config=")
    if not sep or not compilation.startswith(b"{'mode': <CompilationMode.VLLM_COMPILE:"):
        raise ValueError("engine did not report VLLM_COMPILE")
    if not re.search(rb"'cudagraph_mode': <CUDAGraphMode\.FULL_AND_PIECEWISE:", compilation):
        raise ValueError("engine did not report FULL_AND_PIECEWISE")
    size = re.findall(rb"'cudagraph_capture_sizes': (\[[\d, ]*\])", compilation)
    cap = re.findall(rb"'max_cudagraph_capture_size': (\d+)\b", compilation)
    if (
        len(size) != 1
        or tuple(json.loads(size[0])) != expected
        or cap != [str(max(expected)).encode()]
    ):
        raise ValueError(f"unexpected resolved capture sizes or maximum for {arm}")

    # Memory profiling can also finish a capture. Require the serving phase after KV allocation.
    _, kv, serving = rest.rpartition(_KV)
    serving, warmed, _ = serving.partition(_WARMED)
    if not kv or not warmed:
        raise ValueError("missing serving KV allocation or warmup completion")
    blocks = serving.split(_FINISH)
    if len(blocks) < 2 or b"Capturing CUDA graphs (" in blocks[-1]:
        raise ValueError("missing or unfinished final graph capture")
    completed = {(mode, int(n), int(total)) for mode, n, total in _PROGRESS.findall(blocks[-2])}
    count = len(expected)
    full = {n for mode, n, total in completed if mode == b"FULL" and n == total and 0 < n <= count}
    if len(completed) != 2 or len(full) != 1 or (b"PIECEWISE", count, count) not in completed:
        raise ValueError("final PIECEWISE/FULL graph capture counts not verified")
    return {
        "policy": POLICY,
        "sizes": list(expected),
        "max_size": max(expected),
        "compilation_mode": "VLLM_COMPILE",
        "graph_mode": "FULL_AND_PIECEWISE",
        "piecewise_descriptors": len(expected),
        "full_descriptors": full.pop(),
        "startup_prefix_sha256": hashlib.sha256(prefix + ready).hexdigest(),
    }
