"""Agent-Hangzhou：杭州城市空间背景下的人才—企业—环境多智能体仿真平台。

当前阶段
--------
Stage 0（仓库治理）与 Stage 1（A08 ``mvp_loop`` 行为保持迁移）已完成。
主入口 ``python -m agent_hangzhou run --scenario base --steps 36`` 在**仅标准库**
环境下可运行；研究目录中的 ``mvp_loop.py`` 保留为 v1 行为参照物。

依赖方向（由 ``scripts/check_imports.py`` 强制，禁止下层 import 上层）
----------------------------------------------------------------------
``core`` → ``dataio`` → ``env`` → ``agents`` → ``mechanisms`` → ``engine`` → ``viz`` → ``cli``

``legacy/`` 是重构前的历史代码，**未接入主链路**，详见 ``legacy/README.md``。

边界声明
--------
本项目当前使用**合成城市与示例参数**：不预测杭州未来，不构成政策建议。
仿真结果的层级见 ``README.md``：程序正确性 / 模型合理性 / 实证有效性 / 政策因果识别。
"""

from .core.config import Config
from .core.kernel import (COMMUTE_MAX_MIN, InvariantViolation, annual_to_monthly,
                          check, derive_seed, rent_per_m2_to_unit)
from .core.types import (ALLOWED_TRANSITIONS, FIRM_STATES, LABOR_STATES, Firm,
                         Job, Offer, Talent)
from .engine.runner import run_once, write_outputs
from .engine.scenarios import SCENARIOS, build_config
from .engine.simulation import Simulation
from .env.spatial import City, Zone
from .mechanisms.choices import (commute_penalty, effective_rent, gumbel_top_k,
                                 home_utility, job_utility, match_score,
                                 screen_score, sigmoid, softmax)
from .mechanisms.matching import blocking_pair_share, deferred_acceptance

__version__ = "0.1.0"

__all__ = [
    "Config", "Simulation", "SCENARIOS", "ALLOWED_TRANSITIONS", "FIRM_STATES",
    "LABOR_STATES", "COMMUTE_MAX_MIN", "InvariantViolation", "City", "Zone",
    "Firm", "Job", "Offer", "Talent", "check", "derive_seed",
    "annual_to_monthly", "rent_per_m2_to_unit", "commute_penalty",
    "effective_rent", "gumbel_top_k", "home_utility", "job_utility",
    "match_score", "screen_score", "sigmoid", "softmax",
    "blocking_pair_share", "deferred_acceptance", "build_config", "run_once",
    "write_outputs",
]
