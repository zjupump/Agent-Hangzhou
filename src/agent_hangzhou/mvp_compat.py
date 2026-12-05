"""A08 ``mvp_loop`` 的兼容层：让研究目录的 41 项测试原样跑在新引擎上。

Stage 1 的等价性证据之一是「同一份测试文件，不改断言、不改用例，只换 import 目标」。
本模块把新包按 ``mvp_loop`` 的模块级命名空间重新导出，冻结的
``research/.../test_invariants.py`` 通过 ``sys.modules['mvp_loop']`` 注入后即可运行。

**禁止**在此修复任何旧测试暴露的问题：Stage 1 只证明「没改坏」，修复留到 Stage 2。
"""

from .core.config import Config
from .core.kernel import (COMMUTE_MAX_MIN, DEFAULT_UNIT_AREA_M2,
                          InvariantViolation, annual_to_monthly, check,
                          derive_seed, rent_per_m2_to_unit)
from .core.types import (ALLOWED_TRANSITIONS, FIRM_STATES, LABOR_STATES, Firm,
                         Job, Offer, Talent)
from .engine.runner import run_once, write_outputs
from .engine.scenarios import SCENARIOS, build_config
from .engine.simulation import Simulation
from .mechanisms.choices import (commute_penalty, effective_rent, gumbel_top_k,
                                 home_utility, job_utility, match_score,
                                 screen_score, sigmoid, softmax)
from .mechanisms.matching import blocking_pair_share, deferred_acceptance

__all__ = [
    "Config", "Simulation", "SCENARIOS", "ALLOWED_TRANSITIONS", "FIRM_STATES",
    "LABOR_STATES", "COMMUTE_MAX_MIN", "DEFAULT_UNIT_AREA_M2",
    "InvariantViolation", "Firm", "Job", "Offer", "Talent", "check",
    "derive_seed", "annual_to_monthly", "rent_per_m2_to_unit",
    "commute_penalty", "effective_rent", "gumbel_top_k", "home_utility",
    "job_utility", "match_score", "screen_score", "sigmoid", "softmax",
    "blocking_pair_share", "deferred_acceptance", "build_config", "run_once",
    "write_outputs",
]
