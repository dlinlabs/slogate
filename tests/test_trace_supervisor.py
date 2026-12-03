"""Foreground supervisor tests with a deterministic direct child, no listener or GPU."""

import json
import os
import signal
import subprocess
import sys
from pathlib import Path

import pytest

from slogate import trace_supervisor as sup
from slogate.paired_plan import digest

PIN, SLOT, PID = "a" * 64, "overhead-A-01-A-off", 4521
ARGS = [
    sys.executable,
    "-m",
    "vllm.entrypoints.openai.api_server",
    "--host",
    "127.0.0.1",
    "--port",
    "8000",
    "--model",
    "unused;literal",
]
CLEAN = (
    b"\x1b[32m(APIServer pid=4521)\x1b[0m INFO:     Shutting down\n"
    b"(APIServer pid=4521) INFO:     Application shutdown complete.\n"
)


def write(path, obj):
    path.write_text(json.dumps(obj), encoding="utf-8")
    path.chmod(0o600)


def read(path):
    return json.loads(path.read_bytes())


class Rig:
    pid = PID

    def __init__(self, root):
        self.d = root / SLOT
        self.d.mkdir(mode=0o700)
        write(
            self.d / "begin.json",
            {
                "assignment": {"plan_sha256": PIN, "assignment": {"name": SLOT, "traced": False}},
                "window_sha256": "b" * 64,
            },
        )
        for n in ("engine.json", "sut-info.json"):
            write(self.d / n, {})
        self.elapsed = self.jump = 0.0
        self.returncode = None
        self.on_term = 0
        self.tail = CLEAN
        self.calls = []
        self.waits = []
        self.signals = []
        self.actions = []

    def spawn(self, argv, **kwargs):
        assert argv == ARGS and kwargs["shell"] is False
        assert kwargs["stdin"] == subprocess.DEVNULL and kwargs["stderr"] == subprocess.STDOUT
        assert kwargs["cwd"] == Path.cwd() and kwargs["start_new_session"]
        self.calls.append(argv)
        self.log = kwargs["stdout"]
        self.log.write(b"startup\n")
        self.log.flush()
        return self

    def open_pidfd(self, pid):
        assert self.calls and pid == self.pid
        self.fd = os.dup(self.log.fileno())
        return self.fd

    def send(self, fd, sig):
        assert fd == self.fd and self.returncode is None
        self.signals.append(sig)
        if sig == signal.SIGTERM:
            self.log.write(self.tail)
            self.log.flush()
            self.returncode = self.on_term
        else:
            assert sig == signal.SIGKILL
            self.returncode = -sig

    def poll(self):
        return self.returncode

    def wait(self, timeout):
        self.waits.append(timeout)
        if self.returncode is None:
            raise subprocess.TimeoutExpired("owned fixture", timeout)
        return self.returncode

    def time(self):
        return 1_700_000_000 + self.elapsed + self.jump

    def time_ns(self):
        return int(self.time() * 1e9)

    def monotonic(self):
        return self.elapsed

    def sleep(self, secs):
        self.elapsed += secs
        if self.actions:
            self.actions.pop(0)()

    def record(self):
        launch = read(self.d / sup.LAUNCH)
        (self.d / "record.started").touch(exist_ok=False)
        self.capture = {
            "plan_sha256": PIN,
            "slot": SLOT,
            "before": {k: launch[k] for k in ("pid", "instance_sha256")},
        }
        write(self.d / "capture.json", self.capture)
        write(self.d / "writers.json", {})

    def stop(self):
        sup.request_stop(self.d, plan_sha256=PIN, slot=SLOT)

    def check(self):
        sup.check_shutdown(self.d, plan_sha256=PIN, slot=SLOT, capture=self.capture)

    def run(self, *actions, budget=90):
        self.actions.extend(actions)
        code = sup.supervise(
            self.d, argv=ARGS, plan_sha256=PIN, slot=SLOT, stop_by_unix_s=self.time() + budget
        )
        self.end = read(self.d / sup.SHUTDOWN)
        assert code == (0 if self.end["status"] == "orderly" else 1)
        return self.end["status"]


@pytest.fixture
def rig(tmp_path, monkeypatch):
    r = Rig(tmp_path)
    monkeypatch.setenv("ENGINE_PYTHON", ARGS[0])
    monkeypatch.setenv("VLLM_API_KEY", "fixture-not-a-credential")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setattr(sup, "_runtime", lambda: None)
    if os.name != "posix":  # Live privacy checks require Unix uid/mode; offline checks do not.
        monkeypatch.setattr(sup, "_private", lambda _: None)
    monkeypatch.setattr(sup, "time", r)
    monkeypatch.setattr(subprocess, "Popen", r.spawn)
    monkeypatch.setattr(os, "pidfd_open", r.open_pidfd, raising=False)
    monkeypatch.setattr(signal, "pidfd_send_signal", r.send, raising=False)
    monkeypatch.setattr(signal, "SIGKILL", 9, raising=False)
    monkeypatch.setattr(sup, "process_instance", lambda pid: digest([pid, "start tick"]))
    return r


@pytest.mark.parametrize("rc", [0, -signal.SIGTERM])
def test_orderly_after_record_only(rig, monkeypatch, rc):
    r = rig
    r.on_term = rc

    def request():
        assert not r.signals  # capture completion alone did not disturb the API/worker
        r.stop()
        with pytest.raises(FileExistsError):
            r.stop()
        assert not r.signals  # request_stop never signals, even with a valid record

    assert r.run(r.record, request) == "orderly"
    assert r.signals == [signal.SIGTERM] and r.end["returncode"] == rc
    assert r.end["log_offset"] == len(b"startup\n") and r.end["forced"] is False
    assert read(r.d / sup.LAUNCH)["argv_sha256"] == digest(ARGS)
    for name in sup.RECEIPTS:
        raw = (r.d / name).read_bytes()
        assert b"fixture-not-a-credential" not in raw and b"unused;literal" not in raw
        if os.name == "posix":
            assert (r.d / name).stat().st_mode & 0o077 == 0
    assert not list(r.d.glob("*.part"))
    monkeypatch.setattr(sup, "process_instance", lambda _: pytest.fail("offline PID lookup"))
    r.check()
    with pytest.raises(ValueError):
        sup.check_shutdown(
            r.d,
            plan_sha256=PIN,
            slot=SLOT,
            capture={**r.capture, "before": {"pid": PID, "instance_sha256": PIN}},
        )


@pytest.mark.parametrize("rc", [0, 7, -signal.SIGTERM])
def test_crash_after_record_beats_a_racing_stop_marker(rig, rc):
    def crash():
        rig.record()
        rig.log.write(CLEAN)
        rig.log.flush()
        rig.returncode = rc
        rig.stop()

    assert rig.run(crash) == "unexpected_exit"
    assert rig.end["returncode"] == rc and not rig.signals and rig.end["signal"] is None
    with pytest.raises(ValueError):
        rig.check()


@pytest.mark.parametrize(
    ("rc", "tail"),
    [
        (-9, CLEAN),
        (143, CLEAN),
        (1, CLEAN),
        (0, b""),
        (0, b"INFO:     Application shutdown complete.\n"),
        (0, CLEAN.replace(b"4521", b"4321")),
        (0, b"ERROR: shutdown timeout\n" + CLEAN),
    ],
)
def test_text_and_wait_status_are_both_necessary(rig, rc, tail):
    rig.on_term, rig.tail = rc, tail

    def old_messages():
        rig.log.write(CLEAN)  # a complete older shutdown cannot count
        rig.log.flush()

    assert rig.run(rig.record, old_messages, rig.stop) == "error"
    with pytest.raises(ValueError):
        rig.check()


@pytest.mark.parametrize(
    "file",
    [
        "begin.json",
        sup.LAUNCH,
        sup.STOP,
        "capture.json",
        "writers.json",
        "server.log",
    ],
)
def test_offline_binds_exact_file_bytes(rig, file):
    assert rig.run(rig.record, rig.stop) == "orderly"
    with (rig.d / file).open("ab") as f:
        f.write(b" ")
    with pytest.raises(ValueError):
        rig.check()


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("forced", True),
        ("returncode", 143),
        ("returncode", False),
        ("status", "budget_stop"),
        ("signal", "SIGKILL"),
        ("log_offset", 0),
        ("signal_unix_ns", 1),
        ("wait_unix_ns", 10**19),
        ("stop_sha256", PIN),
    ],
)
def test_offline_checks_receipt_semantics(rig, key, value):
    assert rig.run(rig.record, rig.stop) == "orderly"
    write(rig.d / sup.SHUTDOWN, {**rig.end, key: value})
    with pytest.raises(ValueError):
        rig.check()


def test_missing_writers_or_wrong_instance_cannot_authorize_stop(rig):
    def bad_record():
        rig.record()
        (rig.d / "writers.json").unlink()
        with pytest.raises(FileNotFoundError):
            rig.stop()
        write(rig.d / "writers.json", {})
        rig.capture["before"]["instance_sha256"] = PIN
        write(rig.d / "capture.json", rig.capture)
        with pytest.raises(ValueError):
            rig.stop()
        assert not (rig.d / sup.STOP).exists() and not rig.signals
        write(rig.d / "invalid.json", {})

    assert rig.run(bad_record) == "error"
    assert rig.signals == [signal.SIGTERM] and rig.end["signal"] is None


def test_tampered_pid_is_not_a_signal_target(rig):
    def replace_launch():
        rig.stop()
        launch = read(rig.d / sup.LAUNCH)
        write(rig.d / sup.LAUNCH, {**launch, "pid": 9876})

    assert rig.run(rig.record, replace_launch) == "error"
    assert rig.signals == [signal.SIGTERM]  # Rig.send accepts only the created child's pidfd
    assert rig.end["stop_sha256"] is None


@pytest.mark.parametrize("trigger", ["budget", "clock_back", "clock_forward", "SIGINT", "SIGTERM"])
def test_fault_cleanup_is_bounded_and_never_qualifies(rig, trigger):
    rig.on_term = None
    sig = getattr(signal, trigger, None)
    original = signal.getsignal(sig) if sig is not None else None

    def fault():
        if sig is not None:
            signal.getsignal(sig)(sig, None)
        elif trigger.startswith("clock_"):
            rig.jump = 3600 if trigger == "clock_forward" else -3600

    assert rig.run(fault, budget=0.25) == ("interrupted" if sig is not None else "budget_stop")
    assert rig.signals == [signal.SIGTERM, 9] and rig.waits == [sup._CLEANUP, sup._CLEANUP]
    assert rig.end["forced"] and rig.end["returncode"] == -9 and rig.end["stop_sha256"] is None
    assert rig.elapsed <= 0.26
    if sig is not None:
        assert signal.getsignal(sig) == original


@pytest.mark.parametrize(("budget", "status"), [(2, "stop_timeout"), (0.25, "budget_stop")])
def test_grace_does_not_extend_window(rig, monkeypatch, budget, status):
    rig.on_term = None
    monkeypatch.setattr(sup, "_GRACE", 0.4)
    assert rig.run(rig.record, rig.stop, budget=budget) == status
    assert rig.signals == [signal.SIGTERM, 9] and rig.end["forced"]
    with pytest.raises(ValueError):
        rig.check()


@pytest.mark.parametrize("name", ["server.log", sup.LAUNCH, sup.STOP, "record.started", "worker"])
def test_no_launch_or_clobber_in_stale_slot(rig, name):
    (rig.d / name).write_bytes(b"retain me")
    with pytest.raises(ValueError):
        rig.run()
    assert not rig.calls and (rig.d / name).read_bytes() == b"retain me"


@pytest.mark.parametrize("budget", [float("inf"), float("nan"), 0, -1])
def test_bad_deadline_never_launches(rig, budget):
    with pytest.raises(ValueError):
        rig.run(budget=budget)
    assert not rig.calls and not (rig.d / "server.log").exists()


def test_wrong_reservation_never_launches(rig):
    begin = read(rig.d / "begin.json")
    begin["assignment"]["plan_sha256"] = "c" * 64
    write(rig.d / "begin.json", begin)
    with pytest.raises(ValueError):
        rig.run()
    assert not rig.calls


def test_traced_slot_refuses_old_worker_output(rig):
    begin = read(rig.d / "begin.json")
    begin["assignment"]["assignment"]["traced"] = True
    write(rig.d / "begin.json", begin)
    worker = rig.d / "worker"
    worker.mkdir(mode=0o700)
    (worker / "old.jsonl").touch()
    with pytest.raises(ValueError):
        rig.run()
    assert not rig.calls


def test_pidfd_setup_failure_still_reaps_just_spawned_child(rig, monkeypatch):
    def failed_open(_):
        raise OSError("pidfd unavailable")

    def direct_signal(sig):
        assert sig == signal.SIGTERM
        rig.returncode = -sig

    monkeypatch.setattr(os, "pidfd_open", failed_open)
    monkeypatch.setattr(rig, "send_signal", direct_signal, raising=False)
    assert rig.run() == "error"
    assert rig.waits == [sup._CLEANUP] and rig.end["returncode"] == -signal.SIGTERM
    assert not (rig.d / sup.LAUNCH).exists()


def test_unreapable_child_is_not_an_orderly_exit(rig, monkeypatch):
    def ignore(fd, sig):
        assert fd == rig.fd
        rig.signals.append(sig)

    monkeypatch.setattr(signal, "pidfd_send_signal", ignore)
    assert rig.run(budget=0.25) == "error"
    assert rig.signals == [signal.SIGTERM, 9] and rig.waits == [sup._CLEANUP, sup._CLEANUP]
    assert rig.end["forced"] and rig.end["returncode"] is None
