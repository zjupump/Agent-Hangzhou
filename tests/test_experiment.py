"""实验装置：run_id 确定性、manifest 完整、拒绝覆盖。"""

from __future__ import annotations

import json
import csv
import tempfile
import unittest

from agent_hangzhou.engine.experiment import config_hash, run_experiment
from agent_hangzhou.engine.scenarios import build_config


class TestExperiment(unittest.TestCase):
    def test_config_hash_is_order_independent(self) -> None:
        a = build_config("base", steps=3, seed=7)
        b = build_config("base", seed=7, steps=3)
        self.assertEqual(config_hash(a), config_hash(b))

    def test_manifest_and_refuse_overwrite(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            r = run_experiment("base", steps=2, reps=2, seed=7, out_root=tmp)
            data = json.loads(r.manifest_path.read_text(encoding="utf-8"))
            self.assertEqual(data["reps"], 2)
            self.assertEqual(data["seeds"], [7, 8])
            self.assertEqual(len(data["fingerprints"]), 2)
            self.assertEqual(data["dependencies"], [])
            self.assertEqual(data["engine_version"], "v2-correctness-in-progress")
            self.assertEqual(len(data["source_sha256"]), 64)
            with (r.out_dir / "base" / "timeseries.csv").open(encoding="utf-8", newline="") as f:
                header = next(csv.reader(f))
            self.assertEqual(len(header), len(set(header)))
            gc = data["git_commit"]
            self.assertTrue(gc is None or (len(gc) == 40 and all(c in "0123456789abcdef" for c in gc)))
            self.assertTrue((r.out_dir / "base" / "fingerprint.txt").is_file())

            with self.assertRaises(FileExistsError):
                run_experiment("base", steps=2, reps=2, seed=7, out_root=tmp)

    def test_different_seed_different_run_id(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            a = run_experiment("base", steps=2, seed=1, out_root=tmp)
            b = run_experiment("base", steps=2, seed=2, out_root=tmp)
            self.assertNotEqual(a.run_id, b.run_id)
