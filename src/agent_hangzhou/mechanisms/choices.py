from __future__ import annotations
"""选择机制纯函数：通勤惩罚、匹配得分、效用、筛选、采样。

从 A08 原型迁移；v2 筛选噪声按交互独立派生。
"""
import math
import random
from typing import Dict, List, Optional, Sequence, Tuple

from ..core.config import Config
from ..core.kernel import derive_seed
from ..core.types import Firm, Job, Talent

def commute_penalty(t_min: float, tolerance_min: float, kappa: float) -> float:
    """M1.3：线性时间成本 + 超阈值软惩罚。单位：小时当量。"""
    return t_min / 60.0 + kappa * max(0.0, t_min - tolerance_min) / 60.0


def match_score(i: Talent, j: Job, cfg: Config) -> float:
    """M3：非对称高斯相似度 + 学历硬门槛 + 专业标签惩罚。"""
    if i.education < j.edu_req:
        return 0.0
    gap = i.skill - j.skill_req
    sigma = cfg.sigma_over if gap >= 0 else cfg.sigma_under
    m = math.exp(-(gap ** 2) / (2.0 * sigma ** 2))
    if j.tag_req is not None and j.tag_req != i.skill_tag:
        m *= (1.0 - cfg.delta_tag)
    return m


def sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def softmax(scores: Sequence[float], mu: float) -> List[float]:
    """数值稳定的 softmax；返回和为 1 的概率（I10）。"""
    if not scores:
        return []
    mx = max(scores)
    exps = [math.exp(mu * (s - mx)) for s in scores]
    total = sum(exps)
    if total <= 0 or not math.isfinite(total):
        n = len(scores)
        return [1.0 / n] * n
    probs = [e / total for e in exps]
    s = sum(probs)
    return [p / s for p in probs]


def gumbel_top_k(probs: Sequence[float], k: int, rng: random.Random) -> List[int]:
    """按概率无放回抽 k 个（Gumbel-top-k）。输入必须来自已排序的候选列表。"""
    if not probs or k <= 0:
        return []
    keys = []
    for idx, p in enumerate(probs):
        u = min(1.0 - 1e-12, max(1e-12, rng.random()))
        g = -math.log(-math.log(u))
        keys.append((math.log(max(p, 1e-300)) + g, -idx, idx))
    keys.sort(reverse=True)
    return [idx for _, _, idx in keys[:min(k, len(keys))]]


def effective_rent(i: Talent, j: Job, sim: "Simulation") -> float:
    """M1.2：预期居住成本。不可达返回 +inf（该岗位不可行）。"""
    cfg, env = sim.cfg, sim.city
    snap = env.snapshot
    if env.t(i.home_zone, j.zone_id) <= i.tolerance_min:
        return snap["rent"][i.home_zone]           # 不必搬家 → 租金项在岗位间被约掉
    best = math.inf
    for h in env.zone_ids:
        if env.t(h, j.zone_id) > i.tolerance_min:
            continue
        if snap["rent"][h] > i.alpha_rent * j.wage:
            continue
        if len(env.zones[h].occupants) >= env.zones[h].housing_capacity:
            continue
        best = min(best, snap["rent"][h])
    return best


def job_utility(i: Talent, j: Job, sim: "Simulation") -> float:
    """M1：岗位效用（给定当前居住地）。"""
    cfg, env = sim.cfg, sim.city
    snap = env.snapshot
    tt = env.t(i.home_zone, j.zone_id)
    if tt > i.max_commute_min:
        return -math.inf
    rent = effective_rent(i, j, sim)
    if not math.isfinite(rent):
        return -math.inf
    m = match_score(i, j, cfg)
    firm = sim.firms[j.firm_id]
    return (
        i.beta_w * math.log(j.wage / cfg.w0)
        + i.beta_m * m
        - i.beta_t * commute_penalty(tt, i.tolerance_min, i.kappa_commute)
        - i.beta_r * math.log(rent / cfg.r0)
        + i.beta_l * math.log(1.0 + snap["jobs"][j.zone_id])
        + i.beta_q * firm.quality
    )


def home_utility(i: Talent, h: str, sim: "Simulation") -> float:
    """M2：居住分区效用（给定工作地）。"""
    cfg, env = sim.cfg, sim.city
    snap = env.snapshot
    work_zone = sim.work_zone_of(i)
    tt = env.t(h, work_zone) if work_zone else 0.0
    v = (
        -i.beta_r * math.log(snap["rent"][h] / cfg.r0)
        - i.beta_t * commute_penalty(tt, i.tolerance_min, i.kappa_commute)
        + i.beta_a * env.zones[h].amenity
        + i.beta_p * snap["peer"][h]
        - i.beta_d * (env.d(h, i.home_zone) / env.diameter_km)
    )
    if h == i.home_zone:
        v += cfg.gamma_inertia
    return v


def screen_score(i: Talent, j: Job, f: Firm, sim: "Simulation",
                 deterministic: bool = False) -> float:
    """M4.1：企业侧候选人评分。

    deterministic=True 时随机项取 U(0,1) 的均值 0.5；否则按交互派生。
    两种模式都不消耗人才的行为随机源。
    """
    cfg, env = sim.cfg, sim.city
    m = match_score(i, j, cfg)
    exp_term = min(1.0, i.experience_months / 60.0)
    ask = i.reservation_wage if i.wage <= 0 else i.wage
    wage_gap = max(0.0, (ask - j.wage) / j.wage)
    tt = env.t(i.home_zone, j.zone_id)
    # Each firm/job/talent interaction has its own random draw.  Calling this
    # score does not advance the talent's behavioural random stream.
    xi = 0.5 if deterministic else random.Random(
        derive_seed(cfg.seed, "screen", sim.t, f.firm_id, j.job_id, i.uid)
    ).random()
    return (
        cfg.theta_m * m
        + cfg.theta_e * exp_term
        - cfg.theta_w * wage_gap
        - cfg.theta_d * commute_penalty(tt, i.tolerance_min, i.kappa_commute)
        + cfg.theta_x * xi
    )


# ============================================================================
# 5. 仿真主体
# ============================================================================


