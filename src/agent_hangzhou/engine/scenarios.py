from __future__ import annotations
"""8 个情景的覆盖项与构建入口。

Stage 1 行为保持抽取：A08 ``mvp_loop.py`` L221–L236、L1824–L1833。
"""
from typing import Dict

from ..core.config import Config

SCENARIOS: Dict[str, Dict] = {
    "base": {},
    "no_rent_feedback": {"rent_feedback": False},
    "full_info": {"job_visibility": 999, "home_sample_k": 999},
    "no_job_dynamics": {"job_dynamics": False},
    "low_friction": {"kappa_screen": 20.0, "tau_screen": 0.15, "screen_cap": 50},
    "high_inertia": {"switch_cost0": 0.45, "move_cost0": 0.35, "gamma_inertia": 0.45},
    "no_heterogeneity": {"heterogeneity": False, "sigma_beta": 0.0},
    "da_matching": {"matching": "da"},
}


# ============================================================================
# 2. 环境
# ============================================================================



def build_config(scenario: str, **overrides) -> Config:
    cfg = Config()
    if scenario not in SCENARIOS:
        raise SystemExit(f"unknown scenario '{scenario}'. choices: {sorted(SCENARIOS)}")
    for k, v in SCENARIOS[scenario].items():
        setattr(cfg, k, v)
    for k, v in overrides.items():
        if v is not None:
            if not hasattr(cfg, k):
                raise ValueError(f"unknown configuration field: {k}")
            setattr(cfg, k, v)
    return cfg
