"""Prepare the pinned capture-size trial locally; previewing a slot never starts vLLM."""

import sys
from pathlib import Path

if __package__:
    from .prepare_small_budget import main as _run_trial
else:
    if sys.flags.safe_path:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
    from prepare_small_budget import main as _run_trial


def main(argv: list[str] | None = None) -> int:
    return _run_trial(argv, candidate="small-graphs")


if __name__ == "__main__":
    raise SystemExit(main())
