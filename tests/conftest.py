from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import ExitStack

import pytest

from slogate.fake_engine import EngineProfile, FakeEngine, serve_in_thread


@pytest.fixture
def fake_engine() -> Iterator[Callable[..., str]]:
    """Start fake engines on free ports; every engine stops when the test ends."""
    with ExitStack() as stack:

        def start(**profile: object) -> str:
            engine = FakeEngine(EngineProfile(**profile))  # type: ignore[arg-type]
            return stack.enter_context(serve_in_thread(engine))

        yield start


@pytest.fixture
def graph_log() -> Callable[[str], bytes]:
    def render(arm: str) -> bytes:
        sizes = [1, 2, 4, 8] if arm == "B" else [1, 2, 4, 8, 16, 24, 32, 40, 48, 56, 64]
        n, full = len(sizes), min(7, len(sizes))
        return (
            "Initializing a V1 LLM engine (v0.30.0) with config: enforce_eager=False, "
            "compilation_config={'mode': <CompilationMode.VLLM_COMPILE: 3>, "
            "'cudagraph_mode': <CUDAGraphMode.FULL_AND_PIECEWISE: (2, 1)>, "
            f"'cudagraph_capture_sizes': {sizes}, 'max_cudagraph_capture_size': {max(sizes)}}}\n"
            "GPU KV cache size: 89,504 tokens\n"
            f"Capturing CUDA graphs (PIECEWISE): 100%|====| {n}/{n} [00:00]\r"
            f"Capturing CUDA graphs (FULL): 100%|====| {full}/{full} [00:00]\n"
            "Graph capturing finished in 1 secs, took 0.07 GiB\n"
            "init engine (profile, create kv cache, warmup model) took 25 s\n"
            "Application startup complete.\n"
        ).encode()

    return render
