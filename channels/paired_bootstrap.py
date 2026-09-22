#!/usr/bin/env python3
"""Deprecated paired comparison entry point.

Use ``evaluation/paired_compare.py``. The canonical implementation
requires identical evaluation IDs and matching data/protocol hashes before it
computes paired skill-clustered bootstrap intervals. This legacy entry point
used to intersect IDs silently and did not verify those invariants.
"""
from __future__ import annotations

import sys
from pathlib import Path


def main() -> None:
    canonical = Path(__file__).resolve().parents[1] / "evaluation" / "paired_compare.py"
    raise SystemExit(
        "channels/paired_bootstrap.py is disabled because it cannot establish a "
        "valid paired comparison. Run:\n"
        f"  {sys.executable} {canonical} "
        "--control <control-run-dir> --treatment <treatment-run-dir> "
        "--output <report.json>"
    )


if __name__ == "__main__":
    main()
