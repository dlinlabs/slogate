"""Render this CI attempt's report receipts without depending on a successful package install."""

import hashlib
import json
import re
import sys
from pathlib import Path

VERDICTS = {0: "pass", 2: "fail", 3: "invalid_measurement", 4: "inconclusive"}
UNVERIFIED = "Report unavailable/unverified for this attempt."


def is_explained_report(lines: list[str], verdict: str, pin: str) -> bool:
    return (
        bool(lines)
        and lines[0] == f"# Performance only: {verdict}"
        and any(
            line.startswith(f"- **Decision:** {verdict.upper().replace('_', ' ')}:")
            and line.endswith(f"Plan `{pin[:12]}` (matches supplied digest).")
            for line in lines
        )
        and any(line.startswith("- **Location:** ") for line in lines)
        and any(line.startswith("- **Root cause:** Unknown.") for line in lines)
    )


def read_object(path: Path) -> dict:
    try:
        if path.is_file() and not path.is_symlink():
            doc = json.loads(path.read_bytes())
            if isinstance(doc, dict):
                return doc
    except (OSError, ValueError):
        pass
    return {}


def verified_report(path: Path, row: dict, plan_pin: object) -> str:
    verdict = VERDICTS.get(row["report_exit"])
    digest = row.get("report_md_sha256")
    if not (
        verdict
        and row.get("observed") == verdict
        and isinstance(digest, str)
        and isinstance(plan_pin, str)
        and re.fullmatch(r"[a-f0-9]{64}", plan_pin)
        and row.get("plan_sha256") == plan_pin
    ):
        return UNVERIFIED
    try:
        if path.is_symlink() or not path.is_file():
            return UNVERIFIED
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() == digest:
            text = data.decode("utf-8")
            if is_explained_report(text.splitlines(), verdict, plan_pin):
                # Normalize for display only after verifying bytes.
                return text.replace("\r\n", "\n")
    except (OSError, UnicodeError):
        pass
    return UNVERIFIED


def summary(directory: Path, outcome: str) -> str:
    lines = [
        "## CPU gate example",
        "",
        f"Demo command: **{outcome}**.",
        "",
        "Demo success requires unchanged PASS (0) and delayed relative TTFT FAIL (2).",
        "The delayed control intentionally fails the product gate; it is not a deployment pass.",
    ]
    pins = read_object(directory / "plan-pins.json")
    cases = read_object(directory / "scorecard.json").get("cases")
    if not isinstance(cases, list):
        cases = []
    for name in ("unchanged", "delayed"):
        lines.extend(["", f"### {name}", ""])
        rows = [r for r in cases if isinstance(r, dict) and r.get("case") == name]
        if (
            len(rows) != 1
            or type(rows[0].get("report_exit")) is not int
            or type(rows[0].get("matched")) is not bool
        ):
            lines.extend(
                [
                    "Exit and matched status unavailable (missing or invalid scorecard).",
                    "",
                    UNVERIFIED,
                ]
            )
            continue
        row = rows[0]
        matched = str(row["matched"]).lower()
        lines.extend(
            [
                f"Actual report exit: `{row['report_exit']}`; matched: `{matched}`.",
                "",
                verified_report(directory / name / "gate.md", row, pins.get(name)),
            ]
        )
    return "\n".join(lines)


if __name__ == "__main__":
    print(summary(Path(sys.argv[1]), sys.argv[2]))
