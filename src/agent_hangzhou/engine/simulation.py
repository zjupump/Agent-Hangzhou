from __future__ import annotations
"""仿真主体：Phase 编排、状态转移、指标、不变量与指纹。

从 A08 原型迁移；v2 起包含正确性修复，行为与历史 v1 不再一致。
"""
import hashlib
import json
import math
import random
from typing import Dict, List, Optional, Sequence, Tuple

from ..core.config import Config, validate_config
from ..core.kernel import (COMMUTE_MAX_MIN, InvariantViolation, check,
                           derive_seed)
from ..core.types import (ALLOWED_TRANSITIONS, LABOR_STATES, Firm, Job, Offer,
                          Talent)
from ..env.spatial import City
from ..mechanisms.choices import (commute_penalty, effective_rent,
                                  gumbel_top_k, home_utility, job_utility,
                                  match_score, screen_score, sigmoid, softmax)
from ..mechanisms.matching import deferred_acceptance
from .invariants import assert_invariants

class Simulation:
    def __init__(self, cfg: Config):
        validate_config(cfg)
        if any(getattr(cfg, name) != 0 for name in
               ("subsidy_bachelor", "subsidy_master", "subsidy_doctor", "rent_subsidy_year")):
            raise ValueError("Subsidy fields are not implemented; non-zero values are not supported")
        self.cfg = cfg
        self.rng = random.Random(cfg.seed)
        self.city = City(cfg, random.Random(derive_seed(cfg.seed, "city")))
        self.t: int = 0
        self.talents: Dict[str, Talent] = {}
        self.active: set = set()
        self.firms: Dict[str, Firm] = {}
        self.jobs: Dict[str, Job] = {}
        self.move_requests: List[Tuple[str, str]] = []
        self.accept_requests: List[Tuple[str, str]] = []
        self.entries = 0
        self.exits = 0
        self.pop_initial = 0
        self.switches_this_period = 0
        self.moves_this_period = 0
        self.diag: Dict[str, int] = {}
        self.reset_diag()
        self._uid_counter = 0
        self._build_firms()
        self._build_talents()
        self.pop_initial = len(self.active)
        self.refresh_derived()
        self.snapshot()
        self.refresh_derived()
        # 初始化抱负：等于当前效用（避免冷启动时全员「不满意」）
        for i in self.talents.values():
            i.aspiration = i.utility_current
        self.assert_invariants()

    # ------------------------------------------------------------------ 初始化
    def reset_diag(self) -> None:
        self.diag = {"seekers": 0, "applications": 0, "offers": 0, "accept": 0,
                     "reject_wage": 0, "reject_aspiration": 0, "reject_switch": 0,
                     "move_requests": 0, "move_failed": 0, "layoffs": 0,
                     "reloc_trigger": 0, "reloc_candidates": 0, "reloc_chose_other": 0,
                     "reloc_gain_fail": 0, "jobs_with_applicants": 0,
                     "screen_score_sum": 0.0, "screen_n": 0,
                     "trigger_shock": 0, "trigger_dissat": 0,
                     "trigger_commute": 0, "trigger_rent": 0}

    def _next_uid(self) -> str:
        self._uid_counter += 1
        return f"T{self._uid_counter:06d}"

    def _next_job_id(self, firm: Firm) -> str:
        # Closed jobs remain in firm.jobs, so the per-firm sequence is never reused.
        return f"J{firm.firm_id}-{len(firm.jobs) + 1:07d}"

    def _build_firms(self) -> None:
        cfg, env = self.cfg, self.city
        rng = random.Random(derive_seed(cfg.seed, "firms"))
        tags = ["GIS", "AI", "SWE", "FIN", "MFG", "OTH"]
        total_jobs = int(cfg.n_talents * cfg.job_slack)
        firm_ids = [f"F{k + 1:05d}" for k in range(cfg.n_firms)]
        # Largest remainder apportions the exact requested total across firms.
        weights = [math.exp(-env.d(env.zone_ids[k % len(env.zone_ids)],
                                   env.zone_ids[0]) / 7.0) for k in range(cfg.n_firms)]
        shares = [total_jobs * w / sum(weights) for w in weights]
        allocations = [math.floor(share) for share in shares]
        for k in sorted(range(cfg.n_firms), key=lambda k: (-(shares[k] - allocations[k]), k))[:total_jobs - sum(allocations)]:
            allocations[k] += 1
        for k, fid in enumerate(firm_ids):
            zid = env.zone_ids[k % len(env.zone_ids)]
            n_jobs = allocations[k]
            prod = cfg.productivity_mean * math.exp(rng.gauss(0.0, cfg.productivity_sd))
            skill_req_base = rng.uniform(0.30, 0.80)
            firm = Firm(
                firm_id=fid,
                sector=tags[k % len(tags)],
                zone_id=zid,
                founded_month=0,
                productivity=prod,
                size_max=max(4, int(n_jobs * cfg.size_max_mult)),
                quality=rng.uniform(0.2, 0.9),
                skill_req_base=skill_req_base,
                capacity=n_jobs,
            )
            for _ in range(n_jobs):
                self._add_job(firm, rng, month=0)
            self.firms[fid] = firm

    def _add_job(self, firm: Firm, rng: random.Random, month: int) -> Job:
        cfg = self.cfg
        # 门槛覆盖性规则：每个企业的第一个岗位与约 20% 的岗位为「初级岗位」，
        # 保证专科/本科层级始终有可申请岗位（否则低学历群体被结构性排除，
        # 无论行为参数如何都永久失业；见 test_cases.md TC-E02）。
        if len(firm.jobs) == 0 or rng.random() < cfg.junior_job_share:
            skill_req = rng.uniform(0.22, 0.40)
        else:
            skill_req = min(0.95, max(0.10, firm.skill_req_base + rng.gauss(0.0, 0.08)))
        # 门槛分位点按「岗位门槛分布 ≈ 人才学历分布」标定（见 test_cases.md 的结构性错配用例）
        if skill_req < 0.385:
            edu_req = 1          # 专科可申请（否则低学历群体被结构性排除）
        elif skill_req < 0.55:
            edu_req = 2
        elif skill_req < 0.74:
            edu_req = 3
        else:
            edu_req = 4
        tag_req = firm.sector if rng.random() < 0.7 else None
        wage_base = cfg.w0 * cfg.phi_wage * (0.75 + cfg.kappa_wage * skill_req) \
            * math.exp(rng.gauss(0.0, 0.18))
        job = Job(
            job_id=self._next_job_id(firm),
            firm_id=firm.firm_id,
            zone_id=firm.zone_id,
            wage=wage_base,
            wage_base=wage_base,
            skill_req=skill_req,
            edu_req=edu_req,
            tag_req=tag_req,
            is_open=True,
            opened_month=month,
        )
        firm.jobs[job.job_id] = job
        self.jobs[job.job_id] = job
        firm.capacity = sum(j.is_open or j.occupant is not None for j in firm.jobs.values())
        return job

    def _build_talents(self) -> None:
        cfg, env = self.cfg, self.city
        rng = random.Random(derive_seed(cfg.seed, "talents"))
        tags = ["GIS", "AI", "SWE", "FIN", "MFG", "OTH"]
        edu_weights = [0.15, 0.32, 0.38, 0.15]
        for _ in range(cfg.n_talents):
            uid = self._next_uid()
            edu = rng.choices([1, 2, 3, 4], weights=edu_weights)[0]
            self.talents[uid] = self._make_talent(uid, edu, rng.choice(tags),
                                                 origin_zone=self._sample_zone_by_capacity(rng),
                                                 rng=random.Random(derive_seed(cfg.seed, "talent", uid)))
            self.city.zones[self.talents[uid].home_zone].occupants.add(uid)
        # 初始化匹配：学历—门槛同序贪心（不经过筛选规则，仅为避免冷启动的人为错配）
        # 说明：若按随机顺序贪心，高学历者会先占掉低门槛岗位，留下高门槛岗位给低学历者，
        #       产生「初始化造成的结构性失业」，且无法通过任何参数修复。
        jobs_by_req = sorted(self.jobs.values(), key=lambda j: (-j.edu_req, j.job_id))
        talents_by_edu = sorted(self.talents.values(), key=lambda i: (-i.education, i.uid))
        for i in talents_by_edu:
            for j in jobs_by_req:
                if j.occupant is not None:
                    continue
                if i.education < j.edu_req:
                    continue
                f = self.firms[j.firm_id]
                if f.size >= f.capacity:
                    continue
                j.occupant = i.uid
                j.is_open = False
                f.employees.add(i.uid)
                f.size = len(f.employees)
                i.firm_id = f.firm_id
                i.job_id = j.job_id
                i.wage = j.wage
                i.last_wage = j.wage
                i.labor_state = "EMPLOYED"
                i.tenure_job = rng.randint(0, 24)
                break
        for i in self.talents.values():
            self.active.add(i.uid)
            self.city.zones[i.home_zone].occupants.add(i.uid)
            i.reservation_wage = cfg.w0 * 0.6 if i.wage <= 0 else cfg.rho_res * i.wage

    def _make_talent(self, uid: str, edu: int, tag: str, origin_zone: str,
                     rng: random.Random) -> Talent:
        cfg = self.cfg
        sb = cfg.sigma_beta if cfg.heterogeneity else 0.0

        def het(mean: float) -> float:
            return mean * math.exp(rng.gauss(0.0, sb)) if sb > 0 else mean

        tol = min(90.0, max(15.0, rng.gauss(cfg.tolerance_mean, cfg.tolerance_sd)))
        exp_months = rng.randint(0, 120)
        skill = min(1.0, max(0.0, 0.35 + 0.12 * (edu - 1) + 0.004 * exp_months
                             + rng.gauss(0.0, 0.08)))
        return Talent(
            uid=uid, cohort_month=self.t, education=edu, skill_tag=tag, skill=skill,
            origin_zone=origin_zone,
            beta_w=het(cfg.beta_w), beta_m=het(cfg.beta_m), beta_t=het(cfg.beta_t),
            beta_r=het(cfg.beta_r), beta_l=het(cfg.beta_l), beta_q=het(cfg.beta_q),
            beta_a=het(cfg.beta_a), beta_p=het(cfg.beta_p), beta_d=het(cfg.beta_d),
            mu=cfg.mu, kappa_commute=cfg.kappa_commute,
            tolerance_min=tol, max_commute_min=min(COMMUTE_MAX_MIN, tol * cfg.max_commute_mult),
            alpha_rent=cfg.alpha_rent,
            job_visibility=cfg.job_visibility, apply_budget=cfg.apply_budget,
            rho_res=cfg.rho_res, delta_res=cfg.delta_res, eta_aspiration=cfg.eta_aspiration,
            home_zone=origin_zone,
            reservation_wage=cfg.w0 * 0.6,
            experience_months=exp_months,
            rng=rng,
        )

    def _sample_zone_by_capacity(self, rng: random.Random) -> str:
        env = self.city
        free = {z: env.zones[z].housing_capacity - len(env.zones[z].occupants)
                for z in env.zone_ids}
        total = sum(max(0, v) for v in free.values())
        if total <= 0:
            raise ValueError("Not enough housing capacity for the initial population")
        r = rng.random() * total
        acc = 0.0
        for z in env.zone_ids:
            acc += max(0, free[z])
            if r < acc:
                return z
        return env.zone_ids[-1]

    # ------------------------------------------------------------------ 派生量
    def work_zone_of(self, i: Talent) -> Optional[str]:
        if i.job_id is not None:
            return self.jobs[i.job_id].zone_id
        return None

    def refresh_derived(self) -> None:
        env = self.city
        for uid in sorted(self.active):
            i = self.talents[uid]
            wz = self.work_zone_of(i)
            i.commute_min = env.t(i.home_zone, wz) if wz else 0.0
            i.rent_paid = env.zones[i.home_zone].rent
            if i.job_id is not None:
                i.match_score = match_score(i, self.jobs[i.job_id], self.cfg)
            else:
                i.match_score = 0.0
            i.utility_current = self.utility_current(i)

    def utility_current(self, i: Talent) -> float:
        """现状效用：在职用实际工资/通勤/租金；失业用「无工作」效用。"""
        cfg, env = self.cfg, self.city
        snap = env.snapshot if env.snapshot else None
        rent = snap["rent"][i.home_zone] if snap else env.zones[i.home_zone].rent
        jobs_z = snap["jobs"][i.home_zone] if snap else env.zones[i.home_zone].jobs_count
        if i.job_id is not None:
            j = self.jobs[i.job_id]
            m = match_score(i, j, cfg)
            wz = j.zone_id
            tt = env.t(i.home_zone, wz)
            return (
                i.beta_w * math.log(i.wage / cfg.w0)
                + i.beta_m * m
                - i.beta_t * commute_penalty(tt, i.tolerance_min, i.kappa_commute)
                - i.beta_r * math.log(rent / cfg.r0)
                + i.beta_l * math.log(1.0 + snap["jobs"][wz] if snap else 1.0)
                + i.beta_q * self.firms[j.firm_id].quality
            )
        return (
            -i.beta_r * math.log(rent / cfg.r0)
            + i.beta_a * env.zones[i.home_zone].amenity
            + i.beta_l * math.log(1.0 + jobs_z)
        )

    # ------------------------------------------------------------------ Phase 0
    def snapshot(self) -> None:
        env = self.city
        jobs = {z: 0 for z in env.zone_ids}
        open_jobs = {z: 0 for z in env.zone_ids}
        talent = {z: 0 for z in env.zone_ids}
        firms = {z: 0 for z in env.zone_ids}
        for j in self.jobs.values():
            jobs[j.zone_id] += 1
            if j.is_open and j.occupant is None:
                open_jobs[j.zone_id] += 1
        for uid in self.active:
            talent[self.talents[uid].home_zone] += 1
        for f in self.firms.values():
            if f.state != "EXITED":
                firms[f.zone_id] += 1
        env.snapshot = {
            "rent": {z: env.zones[z].rent for z in env.zone_ids},
            "jobs": jobs,
            "open_jobs": open_jobs,
            "talent": talent,
            "firms": firms,
            "access": {z: env.zones[z].accessibility for z in env.zone_ids},
            "attr": {z: env.zones[z].attractiveness for z in env.zone_ids},
            "peer": {z: env.zones[z].peer_share for z in env.zone_ids},
        }

    # ------------------------------------------------------------------ Phase 2
    def firm_phase(self) -> None:
        cfg = self.cfg
        for fid in sorted(self.firms):
            f = self.firms[fid]
            rng = random.Random(derive_seed(cfg.seed, "firm_phase", self.t, fid))
            if f.state == "EXITED":
                continue
            f.vacancies_at_start = f.vacancies
            # R-17 状态评估（带滞回）
            f.loss_streak = f.loss_streak + 1 if f.profit_margin < 0 else 0
            f.profit_streak = f.profit_streak + 1 if f.profit_margin > cfg.theta_expand_margin else 0
            if f.vacancies > 0:
                f.vacancy_streak += 1
                f.zero_vacancy_streak = 0
            else:
                f.zero_vacancy_streak += 1
                f.vacancy_streak = 0

            if f.state != "CONTRACTING" and f.loss_streak >= cfg.m_contract:
                f.state = "CONTRACTING"
            elif f.state == "CONTRACTING" and f.loss_streak >= cfg.m_exit:
                self._exit_firm(f)
                continue
            elif f.state == "CONTRACTING" and f.profit_streak >= 2:
                f.state = "STABLE"
            elif f.state in ("STABLE", "RECRUITING") and f.profit_streak >= cfg.m_expand:
                f.state = "EXPANDING"
            elif f.state == "EXPANDING" and (f.size >= f.size_max or f.profit_margin <= 0):
                f.state = "STABLE"
            elif f.state == "RECRUITING" and f.zero_vacancy_streak >= 2:
                f.state = "STABLE"
            elif f.state == "STABLE" and f.vacancies > 0:
                f.state = "RECRUITING"

            if not cfg.job_dynamics:
                continue

            # R-18 岗位增减
            # 关键：STABLE/RECRUITING 必须保留现有空缺（空缺是招聘的前提）。
            # 若按 target = size 计算，稳定企业每期都会把空缺全部关闭，市场会冻结。
            if f.state == "CONTRACTING":
                target = math.ceil(f.size * (1.0 - cfg.delta_contract))
            else:
                g = cfg.g_expand if f.state == "EXPANDING" else 0.0
                target = max(f.capacity, math.ceil(f.size * (1.0 + g)))
            target = min(target, f.size_max)
            if target > f.capacity:
                for _ in range(target - f.capacity):
                    self._add_job(f, rng, month=self.t)
            elif target < f.capacity:
                self._close_jobs(f, f.capacity - target)
            if f.size > target:
                self._layoff(f, f.size - target)

    def _close_jobs(self, f: Firm, n: int) -> None:
        """先关闭空岗位；不足部分由裁员处理（裁员在调用方完成）。"""
        closed = 0
        for j in sorted(f.jobs.values(), key=lambda x: x.job_id):
            if closed >= n:
                break
            if j.occupant is None and j.is_open:
                j.is_open = False
                closed += 1
        f.capacity = sum(j.is_open or j.occupant is not None for j in f.jobs.values())

    def _layoff(self, f: Firm, n: int) -> None:
        """R-20：确定性裁员名单（技能差距降序 + uid 升序）。"""
        if n <= 0:
            return
        cands = []
        for uid in f.employees:
            i = self.talents[uid]
            j = self.jobs[i.job_id]
            cands.append((-abs(i.skill - j.skill_req), uid))
        cands.sort()
        for _, uid in cands[:n]:
            self._release_job(self.talents[uid])
            f.layoffs_this_period += 1
            self.diag["layoffs"] += 1
        f.size = len(f.employees)
        # 关闭被裁者腾出的岗位
        self._close_jobs(f, min(n, sum(1 for j in f.jobs.values() if j.occupant is None and j.is_open)))

    def _release_job(self, i: Talent) -> None:
        if i.job_id is None:
            return
        j = self.jobs[i.job_id]
        j.occupant = None
        j.is_open = True
        f = self.firms[j.firm_id]
        f.employees.discard(i.uid)
        f.size = len(f.employees)
        i.last_wage = i.wage
        i.wage = 0.0
        i.firm_id = None
        i.job_id = None
        i.tenure_job = 0
        i.unemp_months = 0
        i.match_score = 0.0
        self._transition(i, "UNEMPLOYED", "R-20/R-22")

    def _exit_firm(self, f: Firm) -> None:
        for uid in sorted(f.employees):
            self._release_job(self.talents[uid])
        for j in f.jobs.values():
            j.is_open = False
            j.occupant = None
        f.state = "EXITED"
        f.size = 0
        f.capacity = 0

    def _transition(self, i: Talent, new_state: str, rule: str) -> None:
        if new_state not in ALLOWED_TRANSITIONS[i.labor_state]:
            raise InvariantViolation(
                f"[I4] illegal transition {i.uid}: {i.labor_state} -> {new_state} by {rule}")
        i.labor_state = new_state

    # ------------------------------------------------------------------ Phase 3
    def talent_search_phase(self) -> None:
        cfg, env = self.cfg, self.city
        for uid in sorted(self.active):
            i = self.talents[uid]
            # R-09 / R-10 状态更新
            if i.labor_state == "EMPLOYED":
                p = min(1.0, cfg.lambda_search * (1.0 + cfg.kappa_dissat
                                                 * max(0.0, i.aspiration - i.utility_current)))
                if i.rng.random() < p:
                    self._transition(i, "CONSIDERING", "R-09")
            elif i.labor_state == "UNEMPLOYED":
                p = min(1.0, cfg.p_seek0 + cfg.p_seek1 * i.unemp_months)
                if i.rng.random() < p:
                    self._transition(i, "SEEKING", "R-10")

            # R-02 ~ R-04 求职
            if i.labor_state in ("SEEKING", "CONSIDERING"):
                self.diag["seekers"] += 1
                cands = self._feasible_jobs(i)
                if cands:
                    visible = self._sample_visible(i, cands)
                    if visible:
                        scores = [job_utility(i, j, self) for j in visible]
                        probs = softmax(scores, i.mu)
                        check(abs(sum(probs) - 1.0) < 1e-6, "I10",
                              f"softmax sum != 1 for {i.uid}")
                        picks = gumbel_top_k(probs, i.apply_budget, i.rng)
                        for idx in picks:
                            j = visible[idx]
                            if j.job_id in i.applications:
                                continue                       # I11
                            i.applications.append(j.job_id)
                            j.applicants.append(i.uid)
                            self.diag["applications"] += 1
            elif i.labor_state == "UNEMPLOYED":
                i.unemp_months += 1

            # R-12 ~ R-14 迁居决策：logit 抽样 + 搬迁门槛（formula_manual M2）
            trigger = self._trigger_relocation(i)
            if trigger is not None:
                self.diag["reloc_trigger"] += 1
                self.diag[f"trigger_{trigger}"] = self.diag.get(f"trigger_{trigger}", 0) + 1
                i.home_state = "HOME_SEARCH"
                cands_h = self._feasible_homes(i)
                if cands_h:
                    self.diag["reloc_candidates"] += len(cands_h)
                    vals = [home_utility(i, h, self) for h in cands_h]
                    probs = softmax(vals, i.mu)
                    check(abs(sum(probs) - 1.0) < 1e-6, "I10",
                          f"home softmax sum != 1 for {i.uid}")
                    pick = gumbel_top_k(probs, 1, i.rng)[0]
                    chosen_h = cands_h[pick]
                    cur_v = home_utility(i, i.home_zone, self)
                    if chosen_h != i.home_zone:
                        self.diag["reloc_chose_other"] += 1
                        gain = vals[pick] - cur_v
                        # 外生冲击（租约到期）下必须重新选址，不设效用门槛；
                        # 其余触发类型需超过搬迁门槛（避免「稍有改善就搬」）
                        if trigger == "shock" or gain > self._move_cost(i):
                            self.move_requests.append((i.uid, chosen_h))
                            self.diag["move_requests"] += 1
                        else:
                            self.diag["reloc_gain_fail"] += 1

    def _feasible_jobs(self, i: Talent) -> List[Job]:
        env = self.city
        out = []
        for jid in sorted(self.jobs):
            j = self.jobs[jid]
            if not (j.is_open and j.occupant is None):
                continue
            if i.education < j.edu_req:
                continue
            if j.wage < i.reservation_wage:
                continue
            if env.t(i.home_zone, j.zone_id) > i.max_commute_min:
                continue
            out.append(j)
        return out

    def _sample_visible(self, i: Talent, cands: List[Job]) -> List[Job]:
        """R-03：有限理性抽样。权重 = 可达性 × 距离衰减。"""
        env = self.city
        cfg = self.cfg
        snap = env.snapshot
        k = min(i.job_visibility, len(cands))
        if k <= 0:
            return []
        if k >= len(cands):
            return cands
        weights = []
        for j in cands:
            tt = env.t(i.home_zone, j.zone_id)
            acc = snap["access"][j.zone_id]
            # 感知噪声：每个 Agent 对「哪些岗位更容易被看到」有 idiosyncratic 判断
            info_noise = math.exp(i.rng.gauss(0.0, cfg.info_noise_sd))
            weights.append(max(1e-9, (acc + 1.0) ** 0.5 * math.exp(-0.5 * tt / 60.0)
                               * info_noise))
        chosen = i.rng.choices(cands, weights=weights, k=k)
        # 去重并保持稳定顺序
        seen = set()
        out = []
        for j in sorted(chosen, key=lambda x: x.job_id):
            if j.job_id not in seen:
                seen.add(j.job_id)
                out.append(j)
        return out

    def _trigger_relocation(self, i: Talent) -> Optional[str]:
        """R-12：返回触发类型；None 表示本期不进入选址。

        shock   —— 外生搬家冲击（租约到期等）：必须重新选址，不设效用门槛
        dissat  —— 不满意：需超过搬迁门槛才搬
        commute —— 通勤超容忍：需超过搬迁门槛才搬
        rent    —— 租金负担超限：需超过搬迁门槛才搬
        """
        cfg = self.cfg
        if i.rng.random() < cfg.p_move0 * math.exp(-cfg.lambda_tenure * i.tenure_home):
            return "shock"
        if i.utility_current < i.aspiration - cfg.tau_dissat:
            return "dissat"
        if i.commute_min > i.tolerance_min:
            return "commute"
        if i.rent_burden > i.alpha_rent:
            return "rent"
        return None

    def _feasible_homes(self, i: Talent) -> List[str]:
        """R-13：预算硬约束 + 容量 + 距离加权抽样（现状分区必含）。"""
        cfg, env = self.cfg, self.city
        snap = env.snapshot
        budget = i.alpha_rent * (i.wage if i.wage > 0 else i.reservation_wage)
        feasible = []
        for h in env.zone_ids:
            if h == i.home_zone:
                feasible.append(h)          # 现状分区永远在（预算约束只筛备选）
                continue
            if snap["rent"][h] > budget:
                continue
            if len(env.zones[h].occupants) >= env.zones[h].housing_capacity:
                continue
            feasible.append(h)
        if not feasible:
            return []
        k = min(cfg.home_sample_k, len(feasible))
        if k >= len(feasible):
            out = feasible
        else:
            weights = [math.exp(-1.5 * env.d(h, i.home_zone) / env.diameter_km)
                       * (snap["access"][h] + 1.0) for h in feasible]
            chosen = i.rng.choices(feasible, weights=weights, k=k)
            out = sorted(set(chosen), key=str)
        if i.home_zone not in out:
            out = [i.home_zone] + out
        return sorted(set(out))

    def _move_cost(self, i: Talent) -> float:
        cfg = self.cfg
        return cfg.move_cost0 + cfg.move_cost1 * min(i.tenure_home, 60)

    def _switch_cost(self, i: Talent) -> float:
        cfg = self.cfg
        return cfg.switch_cost0 + cfg.switch_cost1 * min(i.tenure_job, 60)

    # ------------------------------------------------------------------ Phase 4
    def firm_screen_phase(self) -> None:
        cfg = self.cfg
        for fid in sorted(self.firms):
            f = self.firms[fid]
            if f.state == "EXITED":
                continue
            offers_firm = 0
            for j in sorted(f.jobs.values(), key=lambda x: x.job_id):
                if not (j.is_open and j.occupant is None):
                    continue
                if not j.applicants:
                    continue
                self.diag["jobs_with_applicants"] += 1
                scored = []
                for uid in sorted(j.applicants):
                    i = self.talents[uid]
                    sc = screen_score(i, j, f, self)
                    self.diag["screen_score_sum"] += sc
                    self.diag["screen_n"] += 1
                    scored.append((sc, uid))
                scored.sort(key=lambda x: (-x[0], x[1]))          # 确定性破平局
                n = min(cfg.offers_per_job, cfg.screen_cap, len(scored))
                made = 0
                for s, uid in scored:
                    if made >= n:
                        break
                    if offers_firm >= f.vacancies:
                        break                                       # I12：企业层面不超空缺
                    p = sigmoid(cfg.kappa_screen * (s - cfg.tau_screen))
                    offer_rng = random.Random(derive_seed(cfg.seed, "offer", self.t, fid, j.job_id, uid))
                    if offer_rng.random() < p:
                        j.offers_out.append(uid)
                        self.talents[uid].offers.append(
                            Offer(j.job_id, f.firm_id, j.wage, s, self.t))
                        self.diag["offers"] += 1
                        made += 1
                        offers_firm += 1
                check(offers_firm <= f.vacancies, "I12",
                      f"firm {fid} offers {offers_firm} > vacancies {f.vacancies}")

    # ------------------------------------------------------- Phase 4/5 替代：DA
    def da_phase(self) -> None:
        """延迟接受机制（对照实验用）。

        与顺序机制 A 的差异（必须在报告中声明）：
          1. 只有 SEEKING 状态的失业者参与，在职搜索被关闭（switch_rate 恒为 0）；
          2. 不设考虑集抽样与投递预算，求职者对全部可行岗位排序；
          3. 一次性出清，无摩擦、无拒绝时滞。
        匹配结果写入 accept_requests，由 settle_phase 统一提交（仍受 I1/I2/I3 保护）。
        """
        seekers = [uid for uid in sorted(self.active)
                   if self.talents[uid].labor_state == "SEEKING"]
        if not seekers:
            return
        matched = deferred_acceptance(self, seekers)
        for uid, job_id in sorted(matched.items()):
            self.accept_requests.append((uid, job_id))
            self.diag["accept"] += 1
        self.diag["offers"] += len(matched)
        self.diag["jobs_with_applicants"] = len(set(matched.values()))

    # ------------------------------------------------------------------ Phase 5
    def talent_offer_phase(self) -> None:
        for uid in sorted(self.active):
            i = self.talents[uid]
            if not i.offers:
                continue
            scored = []
            for of in i.offers:
                j = self.jobs[of.job_id]
                u = job_utility(i, j, self)
                if math.isfinite(u):
                    scored.append((u, j))
            if not scored:
                continue
            scored.sort(key=lambda x: (-x[0], x[1].job_id))
            u_best, j_best = scored[0]
            accept = False
            if i.labor_state == "SEEKING":                       # R-06
                if j_best.wage < i.reservation_wage:
                    self.diag["reject_wage"] += 1
                elif u_best < i.aspiration:
                    self.diag["reject_aspiration"] += 1
                else:
                    accept = True
            elif i.labor_state == "CONSIDERING":                 # R-07
                if (u_best - i.utility_current) > self._switch_cost(i):
                    accept = True
                else:
                    self.diag["reject_switch"] += 1
            if accept:
                self.accept_requests.append((i.uid, j_best.job_id))
                self.diag["accept"] += 1

    # ------------------------------------------------------------------ Phase 6
    def settle_phase(self) -> None:
        # --- R-11 匹配结算：先校验、后提交 ---
        for uid, job_id in sorted(self.accept_requests):
            i = self.talents[uid]
            j = self.jobs[job_id]
            f = self.firms[j.firm_id]
            if i.labor_state not in ("SEEKING", "CONSIDERING"):
                continue                                        # I4 防御：状态不允许接受
            if j.occupant is not None:
                continue                                        # I1 防御
            if f.state == "EXITED" or f.size >= f.capacity:
                continue                                        # I2 防御
            old_job = i.job_id
            old_firm = i.firm_id
            if old_job is not None:
                self._release_job_for_switch(i)                 # 跳槽：先释放旧岗位
            j.occupant = uid
            j.is_open = False
            f.employees.add(uid)
            f.size = len(f.employees)
            f.hires_this_period += 1
            i.firm_id = f.firm_id
            i.job_id = j.job_id
            i.wage = j.wage
            i.last_wage = j.wage
            i.tenure_job = 0
            i.unemp_months = 0
            i.job_count += 1
            if old_job is not None:
                self.switches_this_period += 1
            self._transition(i, "EMPLOYED", "R-11")
            del old_firm  # 保留变量名以便调试

        # --- 清理 offer / 申请 ---
        for j in self.jobs.values():
            j.applicants = []
            j.offers_out = []
        for i in self.talents.values():
            i.applications = []
            i.offers = []

        # --- R-15 迁居容量清算 ---
        reqs = []
        for uid, h_new in self.move_requests:
            i = self.talents[uid]
            bid = i.alpha_rent * (i.wage if i.wage > 0 else i.reservation_wage)
            reqs.append((-bid, uid, h_new))
        reqs.sort()
        for _, uid, h_new in reqs:
            i = self.talents[uid]
            z_new = self.city.zones[h_new]
            if len(z_new.occupants) >= z_new.housing_capacity:
                i.home_state = "SEARCH_FAILED"                   # I5
                self.diag["move_failed"] += 1
                continue
            self.city.zones[i.home_zone].occupants.discard(uid)
            z_new.occupants.add(uid)
            i.home_zone = h_new
            i.tenure_home = 0
            i.move_count += 1
            i.home_state = "MOVED"
            self.moves_this_period += 1
        self.move_requests = []
        self.accept_requests = []

        # --- R-16 通勤更新 ---
        self.refresh_derived()

    def _release_job_for_switch(self, i: Talent) -> None:
        j = self.jobs[i.job_id]
        j.occupant = None
        j.is_open = True
        f = self.firms[j.firm_id]
        f.employees.discard(i.uid)
        f.size = len(f.employees)
        i.firm_id = None
        i.job_id = None
        # 注意：labor_state 保持 CONSIDERING，随后在结算里转为 EMPLOYED

    # ------------------------------------------------------------------ Phase 7
    def env_update_phase(self) -> None:
        cfg, env = self.cfg, self.city
        # R-24 汇总
        for z in env.zone_ids:
            env.zones[z].jobs_count = sum(1 for j in self.jobs.values() if j.zone_id == z)
            env.zones[z].open_jobs_count = sum(
                1 for j in self.jobs.values()
                if j.zone_id == z and j.is_open and j.occupant is None)
            env.zones[z].talent_count = sum(
                1 for uid in self.active if self.talents[uid].home_zone == z)
            env.zones[z].firm_count = sum(
                1 for f in self.firms.values() if f.zone_id == z and f.state != "EXITED")
            hi = sum(1 for uid in env.zones[z].occupants
                     if self.talents[uid].education >= 3)
            env.zones[z].peer_share = hi / len(env.zones[z].occupants) if env.zones[z].occupants else 0.0

        # R-25 租金（有界松弛）
        if cfg.rent_feedback:
            occ_bar = sum(z.occupancy for z in env.zones.values()) / len(env.zones)
            occ_bar = max(1e-6, occ_bar)
            for zid in env.zone_ids:
                z = env.zones[zid]
                r_tgt = z.base_rent * (1.0 + cfg.eps_rent * (z.occupancy / occ_bar - 1.0))
                r_tgt = min(cfg.rent_clip_high * z.base_rent,
                            max(cfg.rent_clip_low * z.base_rent, r_tgt))
                z.rent = z.rent + cfg.lambda_rent * (r_tgt - z.rent)
                check(z.rent > 0, "I6", f"zone {zid} rent <= 0")

        # R-26 可达性与吸引力
        for zid in env.zone_ids:
            acc = 0.0
            for z2 in env.zone_ids:
                acc += env.zones[z2].jobs_count * math.exp(
                    -cfg.beta_access * env.t(zid, z2) / 60.0)
            env.zones[zid].accessibility = acc
        accs = [env.zones[z].accessibility for z in env.zone_ids]
        rents = [math.log(env.zones[z].rent) for z in env.zone_ids]
        amens = [env.zones[z].amenity for z in env.zone_ids]
        peers = [env.zones[z].peer_share for z in env.zone_ids]

        def zscore(vals: List[float]) -> List[float]:
            m = sum(vals) / len(vals)
            sd = math.sqrt(sum((v - m) ** 2 for v in vals) / len(vals)) or 1.0
            return [(v - m) / sd for v in vals]

        za, zr, zm, zp = zscore(accs), zscore(rents), zscore(amens), zscore(peers)
        w1, w2, w3, w4 = cfg.omega_attr
        for k, zid in enumerate(env.zone_ids):
            env.zones[zid].attractiveness = w1 * za[k] + w2 * zm[k] - w3 * zr[k] + w4 * zp[k]

        # R-21 利润 + R-19 工资调整
        for fid in sorted(self.firms):
            f = self.firms[fid]
            if f.state == "EXITED":
                continue
            wage_sum = 0.0
            output = 0.0
            for uid in sorted(f.employees):
                i = self.talents[uid]
                wage_sum += i.wage
                output += f.productivity * (0.6 + 0.8 * i.match_score)
            office_rent = env.zones[f.zone_id].base_rent * cfg.office_rent_factor
            hire_cost = cfg.hire_cost_ratio * (wage_sum / f.size if f.size else cfg.w0) \
                * f.hires_this_period
            f.profit = output - wage_sum - office_rent - hire_cost
            f.profit_margin = f.profit / wage_sum if wage_sum > 0 else 0.0
            f.fill_rate = (f.hires_this_period / f.vacancies_at_start
                           if f.vacancies_at_start > 0 else 0.0)
            for j in sorted(f.jobs.values(), key=lambda x: x.job_id):
                if j.is_open and j.occupant is None:
                    new_w = j.wage * (1.0 + cfg.eta_wage * (f.fill_rate - cfg.phi_target_fill))
                    j.wage = min(cfg.wage_clip_high * j.wage_base,
                                 max(cfg.wage_clip_low * j.wage_base, new_w))
                    check(j.wage > 0, "I6", f"job {j.job_id} wage <= 0")
            f.hires_this_period = 0
            f.layoffs_this_period = 0

    # ------------------------------------------------------------------ Phase 8
    def learning_phase(self) -> None:
        cfg = self.cfg
        for uid in sorted(self.active):
            i = self.talents[uid]
            u = i.utility_current
            i.aspiration = (1.0 - cfg.eta_aspiration) * i.aspiration + cfg.eta_aspiration * u
            ref = i.last_wage if i.last_wage > 0 else cfg.w0 * 0.6
            i.reservation_wage = i.rho_res * ref * (1.0 - i.delta_res) ** i.unemp_months
            if i.labor_state in ("EMPLOYED", "CONSIDERING"):
                i.experience_months += 1
                i.tenure_job += 1
                i.skill = min(1.0, i.skill + cfg.g_skill * (1.0 - i.skill))
            i.tenure_home += 1
            if i.labor_state == "SEEKING":
                self._transition(i, "UNEMPLOYED", "R-06/T12")
            elif i.labor_state == "CONSIDERING":
                self._transition(i, "EMPLOYED", "R-07/T5")
            i.home_state = "STAY"

    # ------------------------------------------------------------------ Phase 9
    def flow_phase(self) -> None:
        cfg, env = self.cfg, self.city
        rng = random.Random(derive_seed(cfg.seed, "flow", self.t))
        # R-30 流入（只落入仍有空余容量的分区；若无则本步不注入）
        n_in = cfg.inflow_per_month
        free_zones = [z for z in env.zone_ids
                      if len(env.zones[z].occupants) < env.zones[z].housing_capacity]
        if free_zones:
            attrs = [env.zones[z].attractiveness for z in free_zones]
            probs = softmax(attrs, cfg.mu_inflow)
            for _ in range(n_in):
                uid = self._next_uid()
                zid = free_zones[gumbel_top_k(probs, 1, rng)[0]]
                if len(env.zones[zid].occupants) >= env.zones[zid].housing_capacity:
                    continue                      # I5 防御：容量已满则本步不注入
                edu = rng.choices([1, 2, 3, 4], weights=[0.15, 0.32, 0.38, 0.15])[0]
                tag = rng.choice(["GIS", "AI", "SWE", "FIN", "MFG", "OTH"])
                i = self._make_talent(uid, edu, tag, origin_zone=zid,
                                      rng=random.Random(derive_seed(cfg.seed, "talent", uid)))
                self.talents[uid] = i
                self.active.add(uid)
                env.zones[zid].occupants.add(uid)
                self.entries += 1
                i.last_wage = 0.0
                i.reservation_wage = cfg.w0 * 0.6

        # R-31 迁出
        if self.active:
            u_bar = sum(self.talents[u].utility_current for u in sorted(self.active)) / len(self.active)
        else:
            u_bar = 0.0
        for uid in sorted(self.active):
            i = self.talents[uid]
            p = min(1.0, max(0.0, cfg.p_out0 * math.exp(-cfg.beta_out * (i.utility_current - u_bar))))
            if i.labor_state in ("UNEMPLOYED", "SEEKING"):
                p = min(1.0, p + cfg.p_out_unemp)
            if i.rng.random() < p:
                if i.job_id is not None:
                    self._release_job(i)
                env.zones[i.home_zone].occupants.discard(uid)
                i.exit_reason = "unemployment_out" if i.labor_state in ("UNEMPLOYED", "SEEKING") \
                    else "low_utility"
                self._transition(i, "EXITED", "R-31")
                self.active.discard(uid)
                self.exits += 1

    # ------------------------------------------------------------------ Phase 10
    def assert_invariants(self) -> None:
        assert_invariants(self)

    def metrics(self) -> Dict[str, float]:
        env = self.city
        act = [self.talents[u] for u in sorted(self.active)]
        employed = [i for i in act if i.labor_state in ("EMPLOYED", "CONSIDERING")]
        commutes = [i.commute_min for i in employed]
        n_emp = len(employed)
        rents = [env.zones[z].rent for z in env.zone_ids]
        core = env.zones[env.zone_ids[0]].rent
        periph = env.zones[env.zone_ids[-1]].rent
        cap_total = sum(f.capacity for f in self.firms.values())
        size_total = sum(f.size for f in self.firms.values())
        touch = sum(1 for z in env.zone_ids
                    if env.zones[z].rent_ratio <= self.cfg.rent_clip_low + 1e-9
                    or env.zones[z].rent_ratio >= self.cfg.rent_clip_high - 1e-9)
        return {
            "t": self.t,
            "pop": len(act),
            "employment_rate": n_emp / len(act) if act else 0.0,
            "unemployment_rate": 1.0 - (n_emp / len(act) if act else 0.0),
            "mean_commute_min": (sum(commutes) / n_emp) if n_emp else 0.0,
            "commute_45_share": (sum(1 for c in commutes if c <= 45.0) / n_emp) if n_emp else 0.0,
            "mean_rent": sum(rents) / len(rents),
            "rent_core_periphery": core / periph if periph else 0.0,
            "rent_touch_bound_share": touch / len(env.zone_ids),
            "vacancy_rate": (cap_total - size_total) / cap_total if cap_total else 0.0,
            "mean_match": (sum(i.match_score for i in employed) / n_emp) if n_emp else 0.0,
            "mean_utility": (sum(i.utility_current for i in act) / len(act)) if act else 0.0,
            "switch_rate": self.switches_this_period / len(act) if act else 0.0,
            "move_rate": self.moves_this_period / len(act) if act else 0.0,
            "entries": self.entries,
            "exits": self.exits,
            "firms_active": sum(1 for f in self.firms.values() if f.state != "EXITED"),
            "firms_exit": sum(1 for f in self.firms.values() if f.state == "EXITED"),
            "firms_expanding": sum(1 for f in self.firms.values() if f.state == "EXPANDING"),
            "firms_contracting": sum(1 for f in self.firms.values() if f.state == "CONTRACTING"),
            **{f"diag_{k}": v for k, v in sorted(self.diag.items())},
            # 市场紧度 θ = V/U（Petrongolo & Pissarides 口径）：空缺岗位数 / 求职人数
            "tightness": (sum(1 for j in self.jobs.values() if j.is_open and j.occupant is None)
                          / max(1, sum(1 for u in self.active
                                       if self.talents[u].labor_state in ("SEEKING", "UNEMPLOYED")))),
            "open_jobs": sum(1 for j in self.jobs.values() if j.is_open and j.occupant is None),
            # 结构性错配：求职者学历低于所有开放岗位的最低门槛 → 无论参数如何都失业
            "diag_structural_mismatch": self._structural_mismatch(),
        }

    def _structural_mismatch(self) -> int:
        open_reqs = [j.edu_req for j in self.jobs.values()
                     if j.is_open and j.occupant is None]
        if not open_reqs:
            return 0
        min_req = min(open_reqs)
        return sum(1 for uid in self.active
                   if self.talents[uid].labor_state in ("SEEKING", "UNEMPLOYED")
                   and self.talents[uid].education < min_req)

    def fingerprint(self) -> str:
        rows = []
        for uid in sorted(self.talents):
            i = self.talents[uid]
            rows.append((uid, i.labor_state, i.home_zone, i.firm_id or "", i.job_id or "",
                         round(i.wage, 6), round(i.skill, 6)))
        for fid in sorted(self.firms):
            f = self.firms[fid]
            rows.append((fid, f.state, f.size, f.capacity, round(f.profit, 6)))
        for zid in self.city.zone_ids:
            z = self.city.zones[zid]
            rows.append((zid, round(z.rent, 6), len(z.occupants)))
        return hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()

    # ------------------------------------------------------------------ 主循环
    def step(self) -> None:
        self.snapshot()                 # Phase 0
        self.firm_phase()               # Phase 2（Phase 1 政策已在配置中生效）
        self.talent_search_phase()      # Phase 3
        if self.cfg.matching == "da":
            self.da_phase()             # Phase 4/5（替代）：延迟接受
        else:
            self.firm_screen_phase()    # Phase 4
            self.talent_offer_phase()   # Phase 5
        self.settle_phase()             # Phase 6
        self.env_update_phase()         # Phase 7
        self.learning_phase()           # Phase 8
        self.flow_phase()               # Phase 9
        self.assert_invariants()        # Phase 10
        self.t += 1

    def run(self) -> List[Dict[str, float]]:
        hist = []
        for _ in range(self.cfg.steps):
            self.switches_this_period = 0
            self.moves_this_period = 0
            self.reset_diag()
            self.step()
            hist.append(self.metrics())
        return hist
