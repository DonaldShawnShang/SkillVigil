#!/usr/bin/env python3
"""Print the saved checkpoint with the lowest recorded calibration loss."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


def select_checkpoint(directory: Path) -> Path:
    states = list(directory.glob("checkpoint-*/trainer_state.json"))
    if (directory / "trainer_state.json").is_file():
        states.append(directory / "trainer_state.json")
    candidates: dict[int, float] = {}
    for state in states:
        history = json.loads(state.read_text(encoding="utf-8")).get("log_history", [])
        for entry in history:
            if "eval_loss" not in entry or "step" not in entry:
                continue
            step, loss = int(entry["step"]), float(entry["eval_loss"])
            if not math.isfinite(loss):
                continue
            if step in candidates and candidates[step] != loss:
                raise ValueError(f"Conflicting calibration losses for step {step}")
            candidates[step] = loss
    if not candidates:
        raise ValueError("No finite calibration loss found in trainer_state.json")
    step = min(candidates, key=lambda item: (candidates[item], item))
    checkpoint = directory / f"checkpoint-{step}"
    if not checkpoint.is_dir():
        raise FileNotFoundError(f"Selected checkpoint is missing: {checkpoint}")
    return checkpoint


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    print(select_checkpoint(args.directory))


if __name__ == "__main__":
    main()
