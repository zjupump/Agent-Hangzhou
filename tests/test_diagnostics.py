"""诊断量必报校验（A08/A10 教训：不变量通过 ≠ 没有 bug）。"""

from __future__ import annotations

import unittest

from agent_hangzhou.core.kernel import InvariantViolation
from agent_hangzhou.engine.diagnostics import (REQUIRED_DIAGNOSTICS,
                                               REQUIRED_KEYS,
                                               assert_diagnostics)
from agent_hangzhou.engine.scenarios import build_config
from agent_hangzhou.engine.runner import run_once


class TestDiagnostics(unittest.TestCase):
    def test_required_categories(self) -> None:
        self.assertEqual(len(REQUIRED_DIAGNOSTICS), 7)
        self.assertIn("market_tightness", dict(REQUIRED_DIAGNOSTICS))
        self.assertIn("structural_mismatch", dict(REQUIRED_DIAGNOSTICS))
        self.assertIn("rejection_reasons", dict(REQUIRED_DIAGNOSTICS))

    def test_every_step_reports_all_diagnostics(self) -> None:
        _, hist = run_once(build_config("base", steps=4, seed=20261204))
        self.assertEqual(len(hist), 4)
        for row in hist:
            assert_diagnostics(row)  # 不抛异常即通过

    def test_missing_key_fails(self) -> None:
        _, hist = run_once(build_config("base", steps=1, seed=20261204))
        broken = dict(hist[0])
        broken.pop("tightness")
        with self.assertRaises(InvariantViolation) as ctx:
            assert_diagnostics(broken)
        self.assertIn("D01", str(ctx.exception))

    def test_non_finite_fails(self) -> None:
        broken = {k: 0.0 for k in REQUIRED_KEYS}
        broken["tightness"] = float("nan")
        with self.assertRaises(InvariantViolation) as ctx:
            assert_diagnostics(broken)
        self.assertIn("非有限", str(ctx.exception))
