from __future__ import annotations
"""Agent / 岗位 / 企业 / Offer 的数据结构与合法状态转移表。

Stage 1 行为保持抽取：A08 ``mvp_loop.py`` L347–L488，字段名一字未改。
"""
import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

LABOR_STATES = ("EMPLOYED", "CONSIDERING", "UNEMPLOYED", "SEEKING", "EXITED")
FIRM_STATES = ("STABLE", "RECRUITING", "EXPANDING", "CONTRACTING", "EXITED")

ALLOWED_TRANSITIONS = {
    "EMPLOYED": {"CONSIDERING", "UNEMPLOYED", "EXITED"},
    "CONSIDERING": {"EMPLOYED", "UNEMPLOYED", "EXITED"},
    "UNEMPLOYED": {"SEEKING", "EXITED"},
    "SEEKING": {"EMPLOYED", "UNEMPLOYED", "EXITED"},
    "EXITED": set(),
}


@dataclass
class Offer:
    job_id: str
    firm_id: str
    wage: float
    score: float
    issued_month: int


@dataclass
class Talent:
    uid: str
    cohort_month: int
    education: int               # 1 专科 2 本科 3 硕士 4 博士
    skill_tag: str
    skill: float
    origin_zone: str
    # 偏好（异质）
    beta_w: float
    beta_m: float
    beta_t: float
    beta_r: float
    beta_l: float
    beta_q: float
    beta_a: float
    beta_p: float
    beta_d: float
    mu: float
    kappa_commute: float
    tolerance_min: float
    max_commute_min: float
    alpha_rent: float
    job_visibility: int
    apply_budget: int
    rho_res: float
    delta_res: float
    eta_aspiration: float
    # 动态状态
    labor_state: str = "SEEKING"
    home_state: str = "STAY"
    home_zone: str = ""
    firm_id: Optional[str] = None
    job_id: Optional[str] = None
    wage: float = 0.0
    last_wage: float = 0.0
    reservation_wage: float = 0.0
    aspiration: float = 0.0
    experience_months: int = 0
    unemp_months: int = 0
    tenure_home: int = 0
    tenure_job: int = 0
    move_count: int = 0
    job_count: int = 0
    applications: List[str] = field(default_factory=list)
    offers: List[Offer] = field(default_factory=list)
    exit_reason: Optional[str] = None
    # 派生
    commute_min: float = 0.0
    rent_paid: float = 0.0
    utility_current: float = 0.0
    match_score: float = 0.0
    rng: random.Random = field(default_factory=lambda: random.Random(0))

    @property
    def rent_burden(self) -> float:
        base = self.wage if self.wage > 0 else self.reservation_wage
        return self.rent_paid / base if base > 0 else 0.0


@dataclass
class Job:
    job_id: str
    firm_id: str
    zone_id: str
    wage: float
    wage_base: float
    skill_req: float
    edu_req: int
    tag_req: Optional[str]
    occupant: Optional[str] = None
    is_open: bool = True
    opened_month: int = 0
    applicants: List[str] = field(default_factory=list)
    offers_out: List[str] = field(default_factory=list)

    @property
    def vacancy(self) -> int:
        return 1 if (self.is_open and self.occupant is None) else 0


@dataclass
class Firm:
    firm_id: str
    sector: str
    zone_id: str
    founded_month: int
    productivity: float
    size_max: int
    quality: float
    skill_req_base: float
    state: str = "STABLE"
    size: int = 0
    capacity: int = 0
    jobs: Dict[str, Job] = field(default_factory=dict)
    profit: float = 0.0
    profit_margin: float = 0.0
    loss_streak: int = 0
    profit_streak: int = 0
    vacancy_streak: int = 0
    zero_vacancy_streak: int = 0
    fill_rate: float = 0.0
    hires_this_period: int = 0
    layoffs_this_period: int = 0
    vacancies_at_start: int = 0
    employees: set = field(default_factory=set)

    @property
    def vacancies(self) -> int:
        return self.capacity - self.size

    def open_jobs(self) -> List[Job]:
        return [j for j in sorted(self.jobs.values(), key=lambda x: x.job_id)
                if j.is_open and j.occupant is None]


# ============================================================================
# 4. 效用、匹配与选择（对应 formula_manual M1–M4、M8）
# ============================================================================


