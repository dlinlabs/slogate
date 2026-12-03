"""Clean reference for the diagnostic client's CPython permanent generation (CPU only)."""

import gc
import sys

POLICY = "same-build-isolated-startup-v1"
SAMPLES = 3


def gc_state() -> dict:
    return {
        "gc_frozen": gc.get_freeze_count(),
        "gc_enabled": gc.isenabled(),
        "gc_threshold": list(gc.get_threshold()),
        "gc_debug": gc.get_debug(),
        "profiled": sys.getprofile() is not None or sys.gettrace() is not None,
    }


def build_sha256() -> str:
    # A venv executable may be a small launcher. Bind the mapped libpython too.
    # Import the inspection machinery only after the clean child sampled its GC.
    import hashlib
    import json
    import os
    import re
    import sysconfig
    from pathlib import Path

    if sys.platform != "linux" or sys.implementation.name != "cpython":
        raise ValueError("client GC baseline requires Linux CPython")
    name = f"libpython{sys.version_info.major}.{sys.version_info.minor}{sys.abiflags}.so"
    libraries = set()
    for row in Path("/proc/self/maps").read_bytes().splitlines():
        fields = row.split(maxsplit=5)
        if len(fields) != 6 or b"x" not in fields[1]:
            continue
        path = Path(os.fsdecode(fields[5]))
        if not re.fullmatch(re.escape(name) + r"(?:\.\d+)*(?: \(deleted\))?", path.name):
            continue
        major, minor = (int(n, 16) for n in fields[3].split(b":"))
        with path.open("rb") as lib:
            st = os.fstat(lib.fileno())
            if (st.st_dev, st.st_ino) != (os.makedev(major, minor), int(fields[4])):
                raise ValueError("cannot identify the mapped Python runtime")
            libraries.add(hashlib.file_digest(lib, "sha256").hexdigest())
    if sysconfig.get_config_var("Py_ENABLE_SHARED") and len(libraries) != 1:
        raise ValueError("cannot identify a unique shared Python runtime")
    with Path("/proc/self/exe").open("rb") as exe:
        image = hashlib.file_digest(exe, "sha256").hexdigest()
    parts = [sys.version, sys.implementation.cache_tag, sys.abiflags, image, sorted(libraries)]
    return hashlib.sha256(json.dumps(parts, separators=(",", ":")).encode()).hexdigest()


def reference() -> dict:
    import json
    import subprocess
    from pathlib import Path

    if sys.platform != "linux" or sys.version_info[:3] != (3, 12, 3):
        raise ValueError("client GC baseline requires Linux CPython 3.12.3")
    command = [sys.executable, "-I", "-S", "-B", str(Path(__file__).resolve(strict=True))]
    samples = []
    for _ in range(SAMPLES):
        try:
            proc = subprocess.run(
                command,
                cwd="/",
                env={},
                stdin=subprocess.DEVNULL,
                capture_output=True,
                check=True,
                timeout=10,
            )
            samples.append(json.loads(proc.stdout))
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            raise ValueError("could not obtain an isolated clean client GC sample") from exc
    return {"policy": POLICY, "samples": samples}


def matches_reference(runtime: dict) -> bool:
    import re

    build = runtime.get("build_sha256")
    count = runtime.get("gc_frozen")
    baseline = runtime.get("gc_baseline")
    if not (
        isinstance(build, str)
        and re.fullmatch("[0-9a-f]{64}", build)
        and type(count) is int
        and count >= 0
        and isinstance(baseline, dict)
        and baseline.get("policy") == POLICY
    ):
        return False
    samples = baseline.get("samples")
    if not isinstance(samples, list) or len(samples) != SAMPLES:
        return False
    return all(
        isinstance(s, dict)
        and s.get("isolated_no_site") is True
        and s.get("build_sha256") == build
        and type(s.get("gc_frozen")) is int
        and s["gc_frozen"] == count
        and s.get("gc_enabled") is True
        and s.get("gc_threshold") == [700, 10, 10]
        and type(s.get("gc_debug")) is int
        and s["gc_debug"] == 0
        and s.get("profiled") is False
        for s in samples
    )


if __name__ == "__main__":
    if not (
        sys.flags.isolated
        and sys.flags.no_site
        and sys.flags.dont_write_bytecode
        and "site" not in sys.modules
        and sys.version_info[:3] == (3, 12, 3)
    ):
        raise SystemExit("use the isolated no-site CPython 3.12.3 probe")
    sample = gc_state()  # Only gc, sys and the stdlib bootstrap have run.
    sample.update(isolated_no_site=True, build_sha256=build_sha256())
    import json

    print(json.dumps(sample))
