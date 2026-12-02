import subprocess
import sys

import pytest

from slogate.graph_capture import startup_evidence


@pytest.mark.parametrize("arm, maximum, count", [("A", 64, 11), ("B", 8, 4)])
def test_valid_startup_checks_final_capture_not_request_logs(
    tmp_path, graph_log, arm, maximum, count
):
    log = tmp_path / "server.log"
    data = graph_log(arm)
    log.write_bytes(data)
    result = startup_evidence(log, arm)
    assert (result["max_size"], result["piecewise_descriptors"]) == (maximum, count)
    assert result["graph_mode"] == "FULL_AND_PIECEWISE"
    log.write_bytes(data + b"requests completed\n")
    assert startup_evidence(log, arm) == result
    with pytest.raises(ValueError, match="capture sizes"):
        startup_evidence(log, "A" if arm == "B" else "B")


@pytest.mark.parametrize(
    "old,new",
    [
        (b"Initializing a V1 LLM engine", b"non-default args"),
        (b"Application startup complete.", b""),
        (b"enforce_eager=False", b"enforce_eager=True"),
        (b"VLLM_COMPILE", b"NONE"),
        (b"FULL_AND_PIECEWISE", b"PIECEWISE"),
        (b"[1, 2, 4, 8]", b"[1, 2, 8]"),
        (b"'max_cudagraph_capture_size': 8", b"'max_cudagraph_capture_size': 64"),
        (b"4/4", b"3/4"),
        (b"Capturing CUDA graphs (FULL)", b"skipped"),
        (b"GPU KV cache size:", b"memory profiling only:"),
        (b"init engine (profile, create kv cache, warmup model) took", b""),
        (b"Graph capturing finished in", b"capture skipped"),
        (
            b"init engine (",
            b"Capturing CUDA graphs (FULL): 0%\ninit engine (",
        ),
        # An earlier memory-profiling capture does not certify an empty final capture.
        (
            b"init engine (",
            b"Graph capturing finished in 0 secs\ninit engine (",
        ),
    ],
)
def test_incomplete_or_mismatched_startup_is_not_evidence(tmp_path, graph_log, old, new):
    log = tmp_path / "server.log"
    data = graph_log("B")
    assert old in data
    log.write_bytes(data.replace(old, new))
    with pytest.raises(ValueError):
        startup_evidence(log, "B")


@pytest.mark.skipif(sys.platform != "linux", reason="live stdout binding uses Linux procfs")
def test_live_log_must_belong_to_pid_even_when_bytes_match(tmp_path, graph_log):
    log = tmp_path / "server.log"
    copy = tmp_path / "different.log"
    copy.write_bytes(graph_log("B"))
    log.write_bytes(copy.read_bytes())
    with (
        log.open("ab") as stdout,
        subprocess.Popen(
            [sys.executable, "-I", "-B", "-c", "import sys; sys.stdin.read(1)"],
            stdin=subprocess.PIPE,
            stdout=stdout,
        ) as proc,
    ):
        try:
            assert startup_evidence(log, "B", pid=proc.pid)["sizes"] == [1, 2, 4, 8]
            with pytest.raises(ValueError, match="stdout"):
                startup_evidence(copy, "B", pid=proc.pid)
        finally:
            proc.communicate(b"x", timeout=10)
