"""Prepare and inspect an isolated graph tracing experiment; only authorized serve launches vLLM."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import signal
import subprocess
import sys
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

from slogate import trace_capture, trace_supervisor
from slogate import trace_trial as trial
from slogate.paired_host import DIAGNOSTIC_RIG_ENV, TRACE_MIDDLEWARE, process_instance
from slogate.paired_plan import digest, require

if __package__:
    from .prepare_small_budget import engine_args, gpu_pids, query
    from .week3_candidates import BASE, candidates
else:
    if sys.flags.safe_path:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
    from prepare_small_budget import engine_args, gpu_pids, query
    from week3_candidates import BASE, candidates


def describe(kit: trial.Kit, s: trial.Slot) -> dict:
    directory = kit.directory(s)
    switches = ["SLOGATE_TRACE_DIR", "SLOGATE_TRACE_SLOT"]
    return {
        "scope": "preview_only_no_launch",
        "phase": s.phase,
        "slot": s.name,
        "arm": s.arm,
        "traced": s.traced,
        "slot_directory": str(directory),
        "working_directory": str(Path.cwd()),
        "config_file": str(kit.root / trial.CONFIGS[s.arm]),
        "server_module_argv": engine_args(kit.configs[s.arm])
        + (["--middleware", TRACE_MIDDLEWARE] if s.traced else []),
        "set_env": dict(
            zip(switches, (str(directory / "worker"), digest([kit.pin, s.name])), strict=True)
        )
        if s.traced
        else {},
        "unset_env": [] if s.traced else switches,
        "fixed_env": {"VLLM_BATCH_INVARIANT": "0", "HF_HUB_OFFLINE": "1", "PYTHONNOUSERSITE": "1"},
    }


def allowance(doc: dict, kit: trial.Kit, phase: str, pod: str | None, now: datetime) -> float:
    require(
        doc.keys()
        == {
            "schema",
            "plan_sha256",
            "phase",
            "pod",
            "approved_utc",
            "ssh_until_utc",
            "budget_until_utc",
        }
        and doc["schema"] == "trace-kit-window-v1"
        and bool(pod)
        and doc["pod"] == pod
        and doc["plan_sha256"] == kit.pin
        and doc["phase"] == phase,
        "window is not approved for this plan, host and phase",
    )
    dates = []
    for key in ("approved_utc", "ssh_until_utc", "budget_until_utc"):
        text = doc[key]
        require(
            isinstance(text, str) and re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ", text),
            "strict UTC window timestamps required",
        )
        dates.append(datetime.fromisoformat(text))
    require(
        kit.frozen_ns // 10**9 <= int(dates[0].timestamp()) and dates[0] <= now,
        "need a new approval after this kit was frozen",
    )
    secs = (min(dates[1:]) - now).total_seconds() - 180
    require(secs >= 1, "window expired or needed for recovery")
    return secs


class Deadline(Exception):
    pass


@contextmanager
def bounded(path: Path, expected: str, kit: trial.Kit, s: trial.Slot):
    require(
        sys.platform == "linux" and path.is_file() and not path.is_symlink(),
        "live operations require a private Linux host and approved window",
    )
    raw = path.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == expected, "approved window hash mismatch")
    now = datetime.now(UTC)
    secs = allowance(json.loads(raw), kit, s.phase, os.environ.get("RUNPOD_POD_ID"), now)

    def expired(*_):
        raise Deadline("diagnostic window spent; export evidence and stop experiment processes")

    old = signal.signal(signal.SIGALRM, expired)
    signal.setitimer(signal.ITIMER_REAL, secs)
    previous_mask = os.umask(0o077)
    try:
        yield now.timestamp() + secs
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old)
        os.umask(previous_mask)


def idle() -> None:
    require(
        not gpu_pids() and not query("ss", "-H", "-ltn", "sport = :8000").strip(),
        "need exclusive idle GPU and loopback port",
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    commands = parser.add_subparsers(dest="action", required=True)
    start = commands.add_parser("prepare", help="local only: freeze a new kit")
    start.add_argument("--out", type=Path, required=True)
    start.add_argument("--workload", type=Path, required=True)
    for action in (
        "client-preflight",
        "preview",
        "begin",
        "serve",
        "record",
        "stop",
        "seal",
        "report",
    ):
        cmd = commands.add_parser(action)
        cmd.add_argument("kit", type=Path)
        cmd.add_argument("--plan-sha256", required=True)
        if action not in ("client-preflight", "report"):
            cmd.add_argument("--slot", required=True)
        if action in ("begin", "serve", "record", "stop", "seal"):
            cmd.add_argument("--window", type=Path, required=True)
            cmd.add_argument("--window-sha256", required=True)
        if action == "record":
            cmd.add_argument("--server-pid", type=int, required=True)
    args = parser.parse_args(argv)
    try:
        if args.action == "prepare":
            base = json.loads(BASE.read_bytes())
            pin = trial.prepare(
                args.out, args.workload, {"A": base, "B": candidates(base)["small-graphs"]}
            )
            result = {"plan_file_sha256": pin, "slots": len(trial.schedule()), "gpu_runs": 0}
        else:
            kit = trial.Kit.open(args.kit, args.plan_sha256)
            if args.action == "client-preflight":
                runtime = trace_capture.client_preflight()
                print(
                    json.dumps(
                        {
                            "scope": "client_only_no_reservation",
                            "plan_sha256": kit.pin,
                            "client_runtime_sha256": digest(runtime),
                            "client_runtime": runtime,
                        },
                        indent=2,
                        sort_keys=True,
                    )
                )
                return 0
            if args.action == "report":
                result = trial.report(kit)
                print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
                return {"diagnostic_complete": 0, "invalid_evidence": 3}.get(result["status"], 4)
            # Do any potentially expensive revalidation for a live operation inside its timer.
            slot = next((s for s in trial.schedule() if s.name == args.slot), None)
            require(slot is not None, "unknown slot")
            assert slot is not None
            if args.action == "preview":
                s, _ = trial.next_slot(kit, args.slot, reserved=False)
                result = describe(kit, s)
            else:
                with bounded(args.window, args.window_sha256, kit, slot) as deadline:
                    s, p = trial.next_slot(kit, args.slot, reserved=args.action != "begin")
                    if args.action == "begin":
                        client_pin = digest(trace_capture.client_preflight())
                        idle()
                        trial.reserve(
                            kit, s, p, args.window_sha256, client_runtime_sha256=client_pin
                        )
                        result = describe(kit, s)
                    else:
                        require(
                            p.windows.get(s.phase) == args.window_sha256,
                            "approved phase window differs from reservation",
                        )
                        d = kit.directory(s)
                        if args.action == "serve":
                            idle()
                            settings = describe(kit, s)
                            allowed = (
                                DIAGNOSTIC_RIG_ENV
                                | {
                                    "_",
                                    "SHLVL",
                                    "PWD",
                                    "OLDPWD",
                                    "TERM",
                                    "RUNPOD_POD_ID",
                                    "VLLM_API_KEY",
                                }
                                | set(settings["set_env"])
                            )
                            require(
                                not (os.environ.keys() - allowed),
                                "launch in a clean operator environment",
                            )
                            require(
                                all(
                                    os.environ.get(k) == v
                                    for k, v in (
                                        settings["fixed_env"] | settings["set_env"]
                                    ).items()
                                )
                                and not (set(settings["unset_env"]) & os.environ.keys()),
                                "launch environment disagrees with the frozen trace assignment",
                            )
                            argv = [os.environ["ENGINE_PYTHON"], *settings["server_module_argv"]]
                            return trace_supervisor.supervise(
                                d,
                                argv=argv,
                                plan_sha256=kit.pin,
                                slot=s.name,
                                stop_by_unix_s=deadline - 10,
                            )
                        if args.action == "record":
                            launch = trial.read_json(d / trace_supervisor.LAUNCH)
                            require(
                                launch["pid"] == args.server_pid
                                and launch["instance_sha256"] == process_instance(args.server_pid),
                                "listener is not the supervised server for this slot",
                            )
                            trial.record(kit, s, args.server_pid)
                            result = {"slot": s.name, "status": "recorded_not_sealed"}
                        elif args.action == "stop":
                            trace_supervisor.request_stop(d, plan_sha256=kit.pin, slot=s.name)
                            result = {
                                "slot": s.name,
                                "status": "owned_stop_requested_not_confirmed",
                            }
                        else:
                            idle()
                            m = trial.read_json(kit.directory(s) / "capture.json")
                            pid = m["after"]["pid"]
                            try:
                                instance = process_instance(pid)
                            except FileNotFoundError:
                                instance = None
                            require(
                                instance != m["after"]["instance_sha256"],
                                "owned listener still running",
                            )
                            result = {"slot": s.name, "seal_sha256": trial.seal(kit, s, p)}
        print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
        return 0
    except (
        ValueError,
        TypeError,
        KeyError,
        OSError,
        EOFError,
        OverflowError,
        subprocess.SubprocessError,
        Deadline,
    ) as exc:
        print(f"trace-kit: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
