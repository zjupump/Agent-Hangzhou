"""必报诊断量清单与校验（Stage 1 / PR 1-8）。

A08 的 12 条不变量全部通过，但 A10 仍发现 8 个实现缺陷——靠的是诊断量：
市场紧度 θ=V/U、结构性错配数、租金触界比例、各拒绝原因计数。
结论：**不变量不是够的，诊断量必须列为必报指标，而不是可选统计。**

本模块不计算诊断量（计算仍在 ``Simulation.metrics()`` 中，避免指纹漂移），
只声明「哪些必须有」并提供校验函数。缺任一诊断量即测试失败。
"""

from __future__ import annotations

import math
from typing import Dict, Tuple

from ..core.kernel import InvariantViolation

# 七类必报诊断量：类别 → 指标键。全部来自 A08 已有输出，Stage 1 未新增字段。
REQUIRED_DIAGNOSTICS: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("market_tightness", ("tightness", "open_jobs")),
    ("structural_mismatch", ("diag_structural_mismatch",)),
    ("rent_bound", ("rent_touch_bound_share",)),
    ("rejection_reasons", ("diag_reject_aspiration", "diag_reject_switch", "diag_reject_wage")),
    ("relocation", ("diag_move_requests", "diag_move_failed",
                    "diag_reloc_trigger", "diag_reloc_gain_fail")),
    ("screening", ("diag_screen_n", "diag_screen_score_sum")),
    ("flow", ("entries", "exits", "switch_rate", "move_rate")),
)

REQUIRED_KEYS: Tuple[str, ...] = tuple(
    key for _, keys in REQUIRED_DIAGNOSTICS for key in keys
)


def assert_diagnostics(metrics: Dict[str, float]) -> None:
    """校验必报诊断量齐全且为有限数；缺失或 NaN/inf 直接抛错。"""
    for category, keys in REQUIRED_DIAGNOSTICS:
        for key in keys:
            if key not in metrics:
                raise InvariantViolation(
                    f"[D01] 必报诊断量缺失：{category}/{key}"
                )
            value = metrics[key]
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise InvariantViolation(
                    f"[D01] 诊断量不是数值：{category}/{key} = {value!r}"
                )
            if not math.isfinite(float(value)):
                raise InvariantViolation(
                    f"[D01] 诊断量非有限：{category}/{key} = {value!r}"
                )
