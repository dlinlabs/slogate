"""Read-only attestation for the Linux, single-GPU, localhost vLLM reference launcher."""

from __future__ import annotations

import hashlib
import os
import re
import socket
import struct
import subprocess
import sys
from pathlib import Path
from urllib.parse import urlsplit

from .paired_plan import digest, local_url, require, serve_flags

ISOLATED_PYTHON = ("-I", "-B")
_API_MODULE = ("-m", "vllm.entrypoints.openai.api_server")
CORRECTNESS_LAUNCHER = (*ISOLATED_PYTHON, *_API_MODULE)
TRACE_MIDDLEWARE = "slogate.trace_requests.TraceMiddleware"


def listener_inodes(process: Path, address: str, port: int) -> set[str]:
    ipv6 = ":" in address
    packed = socket.inet_pton(socket.AF_INET6 if ipv6 else socket.AF_INET, address)
    words = struct.unpack("=4I" if ipv6 else "=I", packed)
    endpoint = "".join(f"{w:08X}" for w in words) + f":{port:04X}"
    sockets = set()
    for row in (process / "net" / ("tcp6" if ipv6 else "tcp")).read_text().splitlines()[1:]:
        fields = row.split()
        if len(fields) >= 10 and fields[1].upper() == endpoint and fields[3] == "0A":
            sockets.add(f"socket:[{fields[9]}]")
    return sockets


def process_instance(pid: int) -> str:
    started = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[19]
    return digest([pid, started])


def _listener_flags(argv: list[str], *, batch_invariant: bool) -> dict[str, list[str]]:
    launcher = CORRECTNESS_LAUNCHER if batch_invariant else _API_MODULE
    start = 1 + len(launcher)
    require(tuple(argv[1:start]) == launcher, "unsupported vLLM module launcher for this run")
    return serve_flags(argv[start:])


def _listener(
    pid: int, url: str, expected: dict, *, batch_invariant: bool
) -> tuple[Path, str, list[str], set[str]]:
    local_url(url)
    require(
        sys.platform == "linux" and type(pid) is int and pid > 0,
        "vLLM needs its live Linux API server PID",
    )
    parts = urlsplit(url)
    host, port = parts.hostname, parts.port
    if parts.scheme != "http" or host is None or port is None:
        raise ValueError("vLLM requires the explicit HTTP loopback port")
    proc = Path(f"/proc/{pid}")
    require(
        (proc / "ns/net").samefile("/proc/self/ns/net"),
        "API server and client must share the measured loopback network namespace",
    )
    # PID + kernel start tick detects replacement even if the numeric PID gets reused.
    instance = process_instance(pid)
    listeners = listener_inodes(proc, host, port)
    found = False
    for fd in (proc / "fd").iterdir():
        try:
            if os.readlink(fd) in listeners:
                found = True
                break
        except FileNotFoundError:
            continue  # A transient request socket can close during enumeration.
    require(found, "declared process does not own the measured listener")
    argv = [os.fsdecode(v) for v in (proc / "cmdline").read_bytes().split(b"\0") if v]
    model, rev = expected["model"]["id"], expected["model"]["revision"]
    fixed = {
        "--model": [model],
        "--revision": [rev],
        "--tokenizer-revision": [rev],
        "--host": [host],
        "--port": [str(port)],
    }
    require(
        _listener_flags(argv, batch_invariant=batch_invariant) == expected["flags"] | fixed,
        "live vLLM launch options differ from pinned arm",
    )
    return proc, instance, argv, listeners


def _device(declared_device: dict) -> str:
    gpu = (
        subprocess.run(
            ["nvidia-smi", "--query-gpu=uuid,driver_version", "--format=csv,noheader"],
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
        )
        .stdout.strip()
        .splitlines()
    )
    require(len(gpu) == 1, "expected one visible GPU on the SUT host")
    uuid, sep, driver = gpu[0].partition(",")
    device = hashlib.sha256(uuid.strip().encode()).hexdigest()
    require(
        bool(sep)
        and uuid.startswith("GPU-")
        and declared_device["device_id"] == device
        and declared_device["driver_version"] == driver.strip(),
        "live GPU or driver differs from SUT manifest",
    )
    return device


def verify_server(
    pid: int, url: str, expected: dict, declared_device: dict, *, batch_invariant: bool = False
) -> dict[str, str]:
    proc, instance, _, _ = _listener(pid, url, expected, batch_invariant=batch_invariant)
    # Release/correctness have no opt-in to a traced server.
    switches = {}
    for item in (proc / "environ").read_bytes().split(b"\0"):
        key, _, value = item.partition(b"=")
        if key in (b"VLLM_BATCH_INVARIANT", b"SLOGATE_TRACE_DIR"):
            switches[key] = value
    require(
        switches.get(b"VLLM_BATCH_INVARIANT", b"0") == (b"1" if batch_invariant else b"0"),
        "API server batch-invariance mode does not match this run",
    )
    require(not switches.get(b"SLOGATE_TRACE_DIR"), "worker trace enabled on the API server")
    device = _device(declared_device)
    require(process_instance(pid) == instance, "API server PID changed")
    return {
        "instance_sha256": instance,
        "pin_sha256": digest(expected),
        "device_id": device,
        "VLLM_BATCH_INVARIANT": "1" if batch_invariant else "0",
        "worker_trace": "off",
    }


# Only non-secret, rig-relevant settings may go into a comparison digest. Never hash
# the API key (or serialize the process environment/argv, even on failure).
DIAGNOSTIC_RIG_ENV = {
    "PATH",
    "HOME",
    "HF_HOME",
    "HF_HUB_OFFLINE",
    "ENGINE_PYTHON",
    "CLIENT_PYTHON",
    "VIRTUAL_ENV",
    "VLLM_BATCH_INVARIANT",
    "PYTHONNOUSERSITE",
    "LD_LIBRARY_PATH",
    "CUDA_HOME",
    "CUDA_PATH",
    "CPATH",
    "LIBRARY_PATH",
    "LANG",
    "LC_CTYPE",
    "LC_ALL",
}
_RUNTIME_PREFIXES = (
    "VLLM_",
    "SLOGATE_",
    "PYTHON",
    "PYTORCH_",
    "CUDA_",
    "NCCL_",
    "TORCH_",
    "TRITON_",
    "LD_",
    "OMP_",
    "OPENBLAS_",
    "MKL_",
)


def _gpu_owners(proc: Path, pid: int) -> list[str]:
    """Reject concurrent unrelated GPU clients; never start/stop one to get a clean sample."""
    rows = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
        check=True,
        capture_output=True,
        text=True,
        timeout=5,
    ).stdout.splitlines()
    require(bool(rows) and all(r.strip().isdigit() for r in rows), "GPU process list unverified")
    instances = []
    for row in rows:
        child = int(row)
        instance = process_instance(child)
        seen: set[int] = set()
        parent = child
        while parent != pid:
            require(parent > 1 and parent not in seen, "GPU process not owned by the listener")
            seen.add(parent)
            parent = int(
                (proc.parent / str(parent) / "stat").read_bytes().rsplit(b")", 1)[1].split()[1]
            )
        require(process_instance(child) == instance, "GPU process changed during attestation")
        instances.append(instance)
    return sorted(set(instances))


def verify_diagnostic_server(
    pid: int,
    url: str,
    expected: dict,
    declared_device: dict,
    *,
    trace_directory: Path | None,
    trace_slot: str | None,
) -> dict:
    """Attest the already-running diagnostic listener, not a release or correctness sample."""
    traced = trace_directory is not None
    flags = expected["flags"]
    if traced:
        flags = {**flags, "--middleware": [TRACE_MIDDLEWARE]}
    try:
        proc, instance, argv, sockets = _listener(
            pid, url, {**expected, "flags": flags}, batch_invariant=False
        )
    except ValueError:
        # A malformed flag name need not be safe to repeat.
        raise ValueError("diagnostic listener or pinned launch options not verified") from None
    require(
        len(sockets) == 1 and proc.stat().st_uid == os.getuid(),
        "diagnostic listener is not unique or is not owned by this operator",
    )
    exe = os.environ.get("ENGINE_PYTHON", "")
    require(
        Path(exe).is_absolute()
        and argv[0] == exe
        and (proc / "exe").samefile(exe)
        and (proc / "cwd").samefile(Path.cwd()),
        "diagnostic engine executable, venv path or working directory mismatch",
    )
    env: dict[str, str] = {}
    for item in (proc / "environ").read_bytes().split(b"\0"):
        if item:
            k, sep, v = os.fsdecode(item).partition("=")
            require(bool(sep) and k not in env, "ambiguous diagnostic engine environment")
            env[k] = v
    key = os.environ.get("VLLM_API_KEY", "")
    require(
        bool(key) and all("!" <= c <= "~" for c in key) and env.get("VLLM_API_KEY") == key,
        "diagnostic engine auth environment mismatch",
    )
    switches = {"SLOGATE_TRACE_DIR", "SLOGATE_TRACE_SLOT"}
    allowed = DIAGNOSTIC_RIG_ENV | switches | {"VLLM_API_KEY"}
    require(
        all(k in allowed for k in env.keys() | os.environ.keys() if k.startswith(_RUNTIME_PREFIXES))
        and all(env.get(k) == os.environ.get(k) for k in DIAGNOSTIC_RIG_ENV)
        and env.get("VLLM_BATCH_INVARIANT") == "0"
        and env.get("PYTHONNOUSERSITE") == env.get("HF_HUB_OFFLINE") == "1",
        "diagnostic engine environment does not match the offline, unprofiled rig",
    )
    if trace_directory is None:
        require(
            trace_slot is None and not switches & (env.keys() | os.environ.keys()),
            "OFF needs absent trace switches",
        )
    else:
        require(
            trace_directory.is_dir()
            and trace_directory.resolve() == trace_directory
            and isinstance(trace_slot, str)
            and re.fullmatch("[0-9a-f]{64}", trace_slot) is not None
            and env.get("SLOGATE_TRACE_DIR") == str(trace_directory)
            and env.get("SLOGATE_TRACE_SLOT") == trace_slot
            and (
                not switches & os.environ.keys()
                or all(os.environ.get(k) == env[k] for k in switches)
            ),
            "ON needs this slot's absolute worker directory and exact trace tag",
        )
    device = _device(declared_device)
    owners = _gpu_owners(proc, pid)
    require(process_instance(pid) == instance, "diagnostic API server PID changed")
    return {
        "instance_sha256": instance,
        "listener_sha256": digest(sorted(sockets)),
        "pin_sha256": digest(expected),
        "device_id": device,
        "gpu_process_instances": owners,
        "env_sha256": digest({k: env.get(k) for k in DIAGNOSTIC_RIG_ENV}),
        "VLLM_BATCH_INVARIANT": "0",
        "worker_trace": "on" if traced else "off",
        "middleware": TRACE_MIDDLEWARE if traced else None,
        "trace_dir": str(trace_directory) if traced else None,
        "trace_slot": trace_slot,
    }
