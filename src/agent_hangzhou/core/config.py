from __future__ import annotations
"""仿真配置（字段名与 A08 parameters.csv 一一对应）。

Stage 1 行为保持抽取：A08 ``mvp_loop.py`` L96–L218。
注意：此时 Config 仍是 dataclass 内联默认值；PR 1-4 才会迁到 TOML，
迁移前后必须逐字段比对默认值。
"""
from dataclasses import dataclass, fields
import math
from typing import Tuple

@dataclass
class Config:
    # --- 规模 ---
    n_talents: int = 600
    n_firms: int = 40
    n_zones: int = 8
    steps: int = 36
    seed: int = 20261204
    burn_in: int = 6               # 前若干步视为冷启动，不计入汇总

    # --- 归一化基准（只影响系数可解释性，不影响选择概率）---
    w0: float = 10000.0            # 城市工资基准 元/月
    r0: float = 2500.0             # 城市租金基准 元/月

    # --- 人才偏好（均值）---
    beta_w: float = 1.00
    beta_m: float = 1.00
    beta_t: float = 0.55
    beta_r: float = 0.45
    beta_l: float = 0.15
    beta_q: float = 0.20
    beta_a: float = 0.40
    beta_p: float = 0.00           # 同群偏好（MVP 关闭）
    beta_d: float = 0.30
    gamma_inertia: float = 0.12    # 现状偏好
    mu: float = 1.00               # 选择一致性
    sigma_beta: float = 0.25       # 偏好异质性

    # --- 通勤 ---
    tolerance_mean: float = 45.0
    tolerance_sd: float = 10.0
    kappa_commute: float = 1.00
    max_commute_mult: float = 2.0
    commute_speed_kmh: float = 22.0     # 门到门速度（含换乘）
    access_min: float = 6.0             # 接驳固定时间
    river_penalty_min: float = 8.0      # 跨「江」附加时间（合成设定）

    # --- 求职 ---
    job_visibility: int = 12
    info_noise_sd: float = 0.8       # 岗位可见性的感知噪声（信息不完全）
    apply_budget: int = 3
    lambda_search: float = 0.12         # 在职搜索基础率
    kappa_dissat: float = 1.50
    rho_res: float = 0.95
    delta_res: float = 0.03
    p_seek0: float = 0.55               # 失业者转入求职的基础概率
    p_seek1: float = 0.10               # 随失业月数的增量
    switch_cost0: float = 0.08
    switch_cost1: float = 0.004
    eta_aspiration: float = 0.05
    tau_dissat: float = 0.10
    g_skill: float = 0.002

    # --- 迁居 ---
    alpha_rent: float = 0.35
    p_move0: float = 0.005
    lambda_tenure: float = 0.03
    move_cost0: float = 0.02
    move_cost1: float = 0.002
    home_sample_k: int = 8

    # --- 匹配 ---
    sigma_over: float = 0.30
    sigma_under: float = 0.20
    delta_tag: float = 0.25

    # --- 企业 ---
    theta_m: float = 0.55
    theta_e: float = 0.15
    theta_w: float = 0.20
    theta_d: float = 0.10
    theta_x: float = 0.10
    tau_screen: float = 0.38
    kappa_screen: float = 6.0
    screen_cap: int = 5
    offers_per_job: int = 3        # 每岗位每期最多 offer 数（对冲拒绝率）
    phi_wage: float = 1.00
    kappa_wage: float = 0.90
    eta_wage: float = 0.10
    phi_target_fill: float = 0.60
    wage_clip_low: float = 0.6
    wage_clip_high: float = 1.6
    g_expand: float = 0.06
    delta_contract: float = 0.08
    size_max_mult: float = 3.0
    theta_expand_margin: float = 0.15
    m_expand: int = 3
    m_contract: int = 3
    m_exit: int = 12
    productivity_mean: float = 14500.0
    productivity_sd: float = 0.25
    office_rent_factor: float = 0.6
    hire_cost_ratio: float = 0.30
    job_slack: float = 1.25 
    junior_job_share: float = 0.20   # 初级（低门槛）岗位占比
          # 初始岗位数 / 人才数

    # --- 环境 ---
    lambda_rent: float = 0.15
    eps_rent: float = 1.50
    rent_clip_low: float = 0.5
    rent_clip_high: float = 2.5
    beta_access: float = 0.60
    omega_attr: Tuple[float, float, float, float] = (0.4, 0.3, 0.2, 0.1)
    mu_inflow: float = 1.0

    # --- 流入流出 ---
    inflow_per_month: int = 3
    p_out0: float = 0.004
    beta_out: float = 0.50
    p_out_unemp: float = 0.004

    # --- 政策（情景开关）---
    subsidy_bachelor: float = 0.0      # 应届本科生活补贴（元，一次性）
    subsidy_master: float = 0.0
    subsidy_doctor: float = 0.0
    rent_subsidy_year: float = 0.0     # 租房补贴（元/年）

    # --- 开关（消融用）---
    rent_feedback: bool = True
    job_dynamics: bool = True
    matching: str = "sequential"       # sequential（MVP）/ da（延迟接受，用于对照）
    heterogeneity: bool = True


def validate_config(cfg: Config) -> None:
    """Reject malformed values before constructing a simulation."""
    defaults = Config()
    for item in fields(cfg):
        value, default = getattr(cfg, item.name), getattr(defaults, item.name)
        if isinstance(default, bool):
            if type(value) is not bool:
                raise ValueError(f"{item.name} must be a boolean")
        elif isinstance(default, int):
            if type(value) is not int:
                raise ValueError(f"{item.name} must be an integer")
        elif isinstance(default, float):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"{item.name} must be a finite number")
    for name in ("n_talents", "n_firms", "steps"):
        if getattr(cfg, name) < 1:
            raise ValueError(f"{name} must be >= 1")
    if cfg.n_zones < 2 or cfg.n_zones % 2:
        raise ValueError("n_zones must be an even integer >= 2")
    for name in ("burn_in", "job_visibility", "apply_budget", "home_sample_k", "screen_cap",
                 "offers_per_job", "inflow_per_month"):
        if getattr(cfg, name) < 0:
            raise ValueError(f"{name} must be >= 0")
    for name in ("w0", "r0", "commute_speed_kmh", "sigma_over", "sigma_under", "size_max_mult"):
        if getattr(cfg, name) <= 0:
            raise ValueError(f"{name} must be > 0")
    if cfg.job_slack < 0:
        raise ValueError("job_slack must be >= 0")
    for name in ("p_move0", "p_seek0", "p_out0", "p_out_unemp", "junior_job_share"):
        if not 0 <= getattr(cfg, name) <= 1:
            raise ValueError(f"{name} must be between 0 and 1")
    if cfg.matching not in ("sequential", "da"):
        raise ValueError("matching must be 'sequential' or 'da'")
    if not isinstance(cfg.omega_attr, (tuple, list)) or len(cfg.omega_attr) != 4 or any(
        isinstance(x, bool) or not isinstance(x, (float, int)) or not math.isfinite(x) for x in cfg.omega_attr
    ):
        raise ValueError("omega_attr must contain four finite numbers")
