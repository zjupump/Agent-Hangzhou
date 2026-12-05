from __future__ import annotations
"""单位换算、确定性派生种子、不变量异常与断言入口。

Stage 1 行为保持抽取：A08 ``mvp_loop.py`` L58–L95，逐字复制，不改语义。
禁止在此引入第三方依赖或内置 ``hash()``。
"""
import hashlib

# ============================================================================

COMMUTE_MAX_MIN = 180.0          # I6：通勤时间硬上界（分钟）
DEFAULT_UNIT_AREA_M2 = 60.0      # 「整套租金」的面积假设（必须显式声明）


def rent_per_m2_to_unit(rent_per_m2: float, area_m2: float = DEFAULT_UNIT_AREA_M2) -> float:
    """元/㎡/月 → 元/月（整套）。"""
    if rent_per_m2 <= 0 or area_m2 <= 0:
        raise ValueError("rent_per_m2 and area_m2 must be positive")
    return rent_per_m2 * area_m2


def annual_to_monthly(amount: float) -> float:
    """元/年 → 元/月。"""
    return amount / 12.0


def derive_seed(seed: int, *keys) -> int:
    """确定性派生种子。不用内置 hash()（受 PYTHONHASHSEED 影响）。"""
    raw = repr((seed, keys)).encode("utf-8")
    return int(hashlib.sha256(raw).hexdigest()[:12], 16)


class InvariantViolation(AssertionError):
    """不变量被破坏。仿真必须终止，不允许静默继续。"""


def check(cond: bool, code: str, msg: str) -> None:
    if not cond:
        raise InvariantViolation(f"[{code}] {msg}")


# ============================================================================
# 1. 配置（字段与 parameters.csv 一一对应）
# ============================================================================


