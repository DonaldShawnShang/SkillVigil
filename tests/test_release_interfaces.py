from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

from pipeline.common import resolve_parent_build_id, schema_matches
from scripts.select_checkpoint import select_checkpoint


ROOT = Path(__file__).resolve().parents[1]


class ReleaseInterfaceTests(unittest.TestCase):
    def test_schema_family_check_rejects_other_record_types(self) -> None:
        self.assertTrue(schema_matches("skillvigil-preflight", "skillvigil-preflight"))
        self.assertFalse(schema_matches("skillvigil-eval-bag", "skillvigil-preflight"))
        self.assertFalse(schema_matches(None, "skillvigil-preflight"))

    def test_parent_build_identity_rejects_conflicting_aliases(self) -> None:
        self.assertEqual(resolve_parent_build_id({"parent_data_build_id": "abc"}), "abc")
        self.assertEqual(resolve_parent_build_id({"v0_data_build_id": "abc"}), "abc")
        with self.assertRaises(ValueError):
            resolve_parent_build_id({"parent_data_build_id": "abc", "v0_data_build_id": "def"})

    def test_checkpoint_selection_uses_calibration_not_latest_step(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for step in (10, 20, 30):
                (root / f"checkpoint-{step}").mkdir()
            (root / "checkpoint-30/trainer_state.json").write_text(json.dumps({
                "log_history": [
                    {"step": 10, "eval_loss": 0.7},
                    {"step": 20, "eval_loss": 0.3},
                    {"step": 30, "eval_loss": 0.5},
                ]
            }))
            self.assertEqual(select_checkpoint(root), root / "checkpoint-20")
            (root / "checkpoint-20").rmdir()
            with self.assertRaises(FileNotFoundError):
                select_checkpoint(root)

    def test_checkpoint_selection_requires_evaluation_evidence(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "trainer_state.json").write_text('{"log_history": []}')
            with self.assertRaises(ValueError):
                select_checkpoint(root)

    def test_training_launcher_routes_tasks_and_preserves_paths(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            capture = root / "capture-python"
            capture.write_text("#!/usr/bin/env python3\nimport json, sys\nprint(json.dumps(sys.argv[1:]))\n")
            capture.chmod(0o755)
            env = {**os.environ, "PYTHON": str(capture),
                   "ARTIFACTS": str(root / "data pack"), "EVIDENCE": str(root / "evidence pack")}
            for setting in ("A", "B", "C"):
                with self.subTest(setting=setting):
                    result = subprocess.run([
                        "bash", str(ROOT / "scripts/train.sh"), setting,
                        "model with spaces", "output with spaces", "--seed", "7",
                    ], env=env, cwd=root, capture_output=True, text=True)
                    self.assertEqual(result.returncode, 0, result.stderr)
                    args = json.loads(result.stdout)
                    expected = "train_sft.py" if setting == "A" else "train_evidence.py"
                    self.assertEqual(Path(args[0]).name, expected)
                    self.assertEqual(args[args.index("--model") + 1], "model with spaces")
                    self.assertEqual(args[args.index("--output") + 1], "output with spaces")
                    self.assertEqual(args.count("--attribution"), 2 if setting == "C" else 0)
                    self.assertEqual(args[-2:], ["--seed", "7"])

    def test_launchers_show_help_without_data_or_dependencies(self) -> None:
        for script in (ROOT / "scripts").glob("*.sh"):
            with self.subTest(script=script.name):
                result = subprocess.run(["bash", str(script), "--help"], capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn("Usage:", result.stdout)


if __name__ == "__main__":
    unittest.main()
