"""Render this CI attempt's report receipts without depending on a successful package install."""

import hashlib
import json
import sys
from pathlib import Path

VERDICTS = {0: "pass", 2: "fail", 3: "invalid_measurement", 4: "inconclusive"}
UNVERIFIED = "Report unavailable/unverified for this attempt."


def verified_report(path: Path, row: dict) -> str:
    verdict = VERDICTS.get(row["report_exit"])
    digest = row.get("report_md_sha256")
    if not verdict or row.get("observed") != verdict or not isinstance(digest, str):
        return UNVERIFIED
    try:
        if path.is_symlink() or not path.is_file():
            return UNVERIFIED
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() == digest:
            text = data.decode("utf-8")
            if text.partition("\n")[0].rstrip("\r") == f"# Performance only: {verdict}":
                return text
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
    try:
        cases = json.loads((directory / "scorecard.json").read_bytes())["cases"]
    except (OSError, ValueError, KeyError, TypeError):
        cases = []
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
                verified_report(directory / name / "gate.md", row),
            ]
        )
    return "\n".join(lines)


if __name__ == "__main__":
    print(summary(Path(sys.argv[1]), sys.argv[2]))
