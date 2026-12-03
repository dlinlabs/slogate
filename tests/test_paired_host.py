from __future__ import annotations

import hashlib
import os
import runpy
import socket
import subprocess
import sys
import sysconfig
import venv
from pathlib import Path
from types import SimpleNamespace

import pytest

from slogate import paired_host
from slogate.paired_host import _listener_flags, verify_server
from slogate.paired_plan import digest


def test_collect_host_emits_fingerprint_not_raw_gpu_uuid(monkeypatch):
    collect = runpy.run_path(
        str(Path(__file__).resolve().parents[1] / "scripts/gpu/collect_host.py")
    )
    row = "GPU-unit-id,RTX 4090,595,24564,2600,10000,450,4,16"
    monkeypatch.setattr(subprocess, "run", lambda *args, **kwargs: SimpleNamespace(stdout=row))
    (device,) = collect["gpus"]()
    assert device["name"] == "RTX 4090"
    assert device["device_id"] == hashlib.sha256(b"GPU-unit-id").hexdigest()
    assert "GPU-unit-id" not in device.values()


@pytest.mark.parametrize(
    ("switches", "invariant", "accepted"),
    [
        ([], False, True),
        (["-I", "-B"], True, True),
        ([], True, False),
        (["-B"], True, False),
        (["-I", "-B"], False, False),
    ],
)
def test_listener_requires_the_launcher_for_this_mode(switches, invariant, accepted):
    argv = [
        "engine-python",
        *switches,
        "-m",
        "vllm.entrypoints.openai.api_server",
        "--port",
        "8000",
    ]
    if accepted:
        assert _listener_flags(argv, batch_invariant=invariant) == {"--port": ["8000"]}
    else:
        with pytest.raises(ValueError, match="module launcher"):
            _listener_flags(argv, batch_invariant=invariant)


@pytest.fixture
def diagnostic_proc(tmp_path, monkeypatch):
    """procfs double; no process, listening socket or GPU is started."""
    proc = tmp_path / "process"
    proc.mkdir()
    cwd = proc / "cwd"
    cwd.mkdir()
    monkeypatch.chdir(cwd)
    exe = tmp_path / "engine-python"
    exe.touch()
    (proc / "exe").hardlink_to(exe)
    worker = tmp_path / "worker"
    worker.mkdir()
    key = "do-not-echo-this-key"
    for k in paired_host.DIAGNOSTIC_RIG_ENV | {
        k for k in os.environ if k.startswith(paired_host._RUNTIME_PREFIXES)
    }:
        monkeypatch.delenv(k, raising=False)
    env = {
        "VLLM_API_KEY": key,
        "ENGINE_PYTHON": str(exe),
        "HF_HUB_OFFLINE": "1",
        "PYTHONNOUSERSITE": "1",
        "VLLM_BATCH_INVARIANT": "0",
    }
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    monkeypatch.setattr(os, "getuid", lambda: proc.stat().st_uid, raising=False)
    monkeypatch.setattr(paired_host, "process_instance", lambda pid: digest(pid))
    monkeypatch.setattr(paired_host, "_device", lambda device: device["device_id"])
    monkeypatch.setattr(paired_host, "_gpu_owners", lambda proc, pid: [digest(22)])
    url = "http://127.0.0.1:8000"
    expected, device = {"flags": {}}, {"device_id": digest("gpu")}
    tag = digest("slot")

    def verify(on=False, switches=None, api_key=key, argv0=exe, release=False, invariant=False):
        argv_flags = {"--middleware": [paired_host.TRACE_MIDDLEWARE]} if on else {}

        def listener(pid, where, wanted, *, batch_invariant):
            assert where == url and batch_invariant == invariant
            # Ask _listener only to fake PID/fd/argv discovery, not to ignore the launch flags.
            if wanted["flags"] != argv_flags:
                raise ValueError("unexpected module flags")
            return proc, digest(pid), [str(argv0)], {"socket:[123]"}

        monkeypatch.setattr(paired_host, "_listener", listener)
        if switches is None:
            switches = {"SLOGATE_TRACE_SLOT": tag, "SLOGATE_TRACE_DIR": str(worker)} if on else {}
        settings = {**env, **switches, "VLLM_API_KEY": api_key}
        (proc / "environ").write_bytes(
            b"".join(os.fsencode(f"{k}={v}") + b"\0" for k, v in settings.items())
        )
        if release:
            return verify_server(11, url, expected, device, batch_invariant=invariant)
        return paired_host.verify_diagnostic_server(
            11,
            url,
            expected,
            device,
            trace_directory=worker if on else None,
            trace_slot=tag if on else None,
        )

    return verify, worker, tag, key


def test_diagnostic_listener_demands_exact_mode_and_secret_free_rig(diagnostic_proc):
    verify, worker, tag, key = diagnostic_proc
    off, on = verify(), verify(on=True)
    assert off["worker_trace"] == "off" and off["trace_slot"] is off["trace_dir"] is None
    assert on["worker_trace"] == "on" and on["trace_slot"] == tag and on["trace_dir"] == str(worker)
    assert off["env_sha256"] == on["env_sha256"] and key not in repr(on)
    assert off["pin_sha256"] == on["pin_sha256"] == digest({"flags": {}})
    for bad in [
        {"SLOGATE_TRACE_SLOT": ""},
        {"SLOGATE_TRACE_DIR": ""},
        {"SLOGATE_TRACE_SLOT": tag},
        {"SLOGATE_TRACE_DIR": str(worker)},
    ]:
        with pytest.raises(ValueError, match="OFF"):
            verify(switches=bad)
    for bad in [
        {},
        {"SLOGATE_TRACE_DIR": str(worker)},
        {"SLOGATE_TRACE_SLOT": tag},
        {"SLOGATE_TRACE_SLOT": digest("foreign"), "SLOGATE_TRACE_DIR": str(worker)},
        {"SLOGATE_TRACE_SLOT": tag, "SLOGATE_TRACE_DIR": str(worker.parent)},
    ]:
        with pytest.raises(ValueError, match="ON"):
            verify(on=True, switches=bad)
    with pytest.raises(ValueError, match="auth environment") as problem:
        verify(api_key="different")
    assert key not in str(problem.value) and "different" not in str(problem.value)
    with pytest.raises(ValueError, match="environment"):
        verify(switches={"VLLM_PLUGINS": ""})
    with pytest.raises(ValueError, match="venv path"):
        verify(argv0=worker.parent / "other-venv")


@pytest.mark.parametrize("invariant", [False, True])
def test_release_and_correctness_reject_traced_server(diagnostic_proc, invariant):
    verify, worker, tag, _ = diagnostic_proc
    with pytest.raises(ValueError, match="worker trace enabled"):
        verify(
            release=True,
            invariant=invariant,
            switches={
                "VLLM_BATCH_INVARIANT": "1" if invariant else "0",
                "SLOGATE_TRACE_DIR": str(worker),
                "SLOGATE_TRACE_SLOT": tag,
            },
        )


def test_gpu_clients_must_belong_to_listener(tmp_path, monkeypatch):
    child = tmp_path / "22"
    child.mkdir()
    status = child / "stat"
    monkeypatch.setattr(subprocess, "run", lambda *args, **kwargs: SimpleNamespace(stdout="22\n"))
    monkeypatch.setattr(paired_host, "process_instance", lambda pid: digest(pid))
    for ppid in (1, 22, 55):
        status.write_text(f"22 (vllm worker) S {ppid}")
        if ppid == 55:
            assert paired_host._gpu_owners(tmp_path / "55", 55) == [digest(22)]
        else:
            with pytest.raises(ValueError, match="not owned"):
                paired_host._gpu_owners(tmp_path / "55", 55)


@pytest.mark.skipif(sys.platform != "linux", reason="reference launcher uses Linux procfs")
@pytest.mark.parametrize("invariant", [False, True])
@pytest.mark.parametrize("wrong_env", [False, True])
def test_live_listener_argv_and_device(tmp_path, monkeypatch, invariant, wrong_env):
    # A test double owns a real loopback listener with the reference launcher's argv.
    python, lib = sys.executable, tmp_path
    if invariant:
        # Isolated Python deliberately cannot load the stub from cwd/PYTHONPATH.
        env = tmp_path / "engine"
        # Keep relocatable CPython's shared library next to the original executable.
        venv.EnvBuilder(with_pip=False, symlinks=True).create(env)
        python = str(env / "bin/python")
        lib = Path(sysconfig.get_path("purelib", "venv", {"base": str(env), "platbase": str(env)}))
    package = lib / "vllm" / "entrypoints" / "openai"
    package.mkdir(parents=True)
    for directory in (package, package.parent, package.parent.parent):
        (directory / "__init__.py").touch()
    (package / "api_server.py").write_text(
        "import sys\nprint('ready', flush=True)\nsys.stdin.read()\n", encoding="utf-8"
    )
    uuid = "GPU-test"
    device = {"device_id": hashlib.sha256(uuid.encode()).hexdigest(), "driver_version": "600"}
    expected = {"model": {"id": "m", "revision": "r"}, "flags": {"--enforce-eager": []}}
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: SimpleNamespace(stdout=f"{uuid}, 600\n"))
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        sock.listen(1)
        port = sock.getsockname()[1]
        url = f"http://127.0.0.1:{port}"
        proc = subprocess.Popen(
            [
                python,
                *(["-I", "-B"] if invariant else []),
                "-m",
                "vllm.entrypoints.openai.api_server",
                "--model",
                "m",
                "--revision",
                "r",
                "--tokenizer-revision",
                "r",
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
                "--enforce-eager",
            ],
            cwd=tmp_path,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            pass_fds=(sock.fileno(),),
            env={
                **os.environ,
                "PYTHONPATH": str(tmp_path),
                "SLOGATE_TRACE_DIR": "",
                "VLLM_BATCH_INVARIANT": "1" if invariant != wrong_env else "0",
            },
        )
        try:
            assert proc.stdout is not None and proc.stdout.readline().strip() == "ready"

            def verify(pin=expected, gpu=device):
                return verify_server(proc.pid, url, pin, gpu, batch_invariant=invariant)

            if wrong_env:
                with pytest.raises(ValueError, match="batch-invariance mode"):
                    verify()
                return
            assert verify()["pin_sha256"] == digest(expected)
            with pytest.raises(ValueError, match="module launcher"):
                verify_server(proc.pid, url, expected, device, batch_invariant=not invariant)
            with pytest.raises(ValueError, match="launch options"):
                verify(dict(expected, flags={}))
            with pytest.raises(ValueError, match="GPU or driver"):
                verify(gpu=dict(device, driver_version="other"))
            with monkeypatch.context() as m:
                m.setattr(Path, "samefile", lambda *_: False)
                with pytest.raises(ValueError, match="network namespace"):
                    verify()
        finally:
            proc.communicate(timeout=5)
    assert not Path(f"/proc/{proc.pid}").exists()
