from __future__ import annotations
"""稳定性诊断与延迟接受（DA）匹配机制。

Stage 1 行为保持抽取：A08 ``mvp_loop.py`` L1693–L1816。
"""
import math
from typing import TYPE_CHECKING, Dict, List, Optional, Sequence

from .choices import job_utility, screen_score

if TYPE_CHECKING:  # 运行时避免与 engine.simulation 形成环
    from ..engine.simulation import Simulation

def blocking_pair_share(sim: Simulation) -> float:
    """R-35：当前匹配中的阻塞对比例。

    阻塞对 (i, j) 的定义（双边偏好同时满足）：
      人才侧：i 对 j 的效用严格高于当前岗位，且学历达标、工资不低于保留工资
              （即 i 确实「更想去 j」且「去得了」）；
      企业侧：若 j 空缺 → 企业显然更想要 i 而不是「没人」；
              若 j 已被 k 占用 → 要求 screen_score(i,j,f) > screen_score(k,j,f)。

    **口径声明**（引用此数必须一并说明）：
      1. 人才侧用**严格偏好**（效用更高），不扣除跳槽成本 c_switch ——
         跳槽成本是摩擦，不是偏好；扣除它会低估理论上的不稳定程度。
      2. 企业侧用**确定性** screen_score（随机项取均值），因此不消耗 agent 随机源，
         诊断调用不破坏 I7。
      3. 只统计**开放**岗位（is_open）。已关闭岗位不构成阻塞对。
      4. 这是**静态**指标：它衡量「当前状态下未被利用的潜在匹配」，
         高值说明摩擦确实在阻止匹配发生，但**不等于**机制 A「有 bug」。
         顺序机制本来就不保证稳定。
    """
    matched = [(u, sim.talents[u].job_id) for u in sorted(sim.active)
               if sim.talents[u].job_id is not None]
    if not matched:
        return 0.0
    blocking = 0
    for uid, cur_job in matched:
        i = sim.talents[uid]
        u_cur = job_utility(i, sim.jobs[cur_job], sim)
        for jid in sorted(sim.jobs):
            if jid == cur_job:
                continue
            j = sim.jobs[jid]
            if not j.is_open:
                continue
            if j.occupant == uid:
                continue
            # --- 人才侧 ---
            if i.education < j.edu_req:
                continue
            if j.wage < i.reservation_wage:
                continue
            u_new = job_utility(i, j, sim)
            if not math.isfinite(u_new) or u_new <= u_cur:
                continue
            # --- 企业侧 ---
            f = sim.firms[j.firm_id]
            if f.state == "EXITED":
                continue
            if j.occupant is None:
                pass                                   # 空缺：企业更想要 i 而非「没人」
            else:
                k = sim.talents[j.occupant]
                if screen_score(i, j, f, sim, deterministic=True) <= \
                   screen_score(k, j, f, sim, deterministic=True):
                    continue                           # 企业不偏好 i 于现任 k
            blocking += 1
            break                                      # 每个在岗人才计一次
    return blocking / len(matched)


def deferred_acceptance(sim: Simulation, participants: Optional[Sequence[str]] = None) -> Dict[str, str]:
    """企业提议的延迟接受（Gale–Shapley）。返回 {uid: job_id}。

    偏好序：
      企业侧：screen_score 降序（并列按 uid 升序）
      人才侧：job_utility 降序（并列按 job_id 升序）
    participants=None 时对全部活跃人才计算（诊断用）；DA 机制模式下只传求职者。
    """
    cfg = sim.cfg
    open_jobs = [j for j in sorted(sim.jobs.values(), key=lambda x: x.job_id)
                 if j.is_open and j.occupant is None]
    pool = sorted(sim.active) if participants is None else sorted(participants)
    # 人才对开放岗位的偏好
    prefs_i: Dict[str, List[str]] = {}
    for uid in pool:
        i = sim.talents[uid]
        scored = []
        for j in open_jobs:
            if i.education < j.edu_req:
                continue
            u = job_utility(i, j, sim)
            if math.isfinite(u):
                scored.append((-u, j.job_id))
        scored.sort()
        prefs_i[uid] = [jid for _, jid in scored]
    # 企业对候选人的偏好（每个岗位一个排序）
    prefs_j: Dict[str, List[str]] = {}
    for j in open_jobs:
        f = sim.firms[j.firm_id]
        scored = []
        for uid in pool:
            i = sim.talents[uid]
            if i.education < j.edu_req:
                continue
            scored.append((-screen_score(i, j, f, sim, deterministic=True), uid))
        scored.sort()
        prefs_j[j.job_id] = [uid for _, uid in scored]

    # 企业提议（firm-proposing deferred acceptance）
    from collections import deque
    next_ptr = {jid: 0 for jid in prefs_j}
    held: Dict[str, str] = {}      # job_id -> uid
    holder: Dict[str, str] = {}    # uid -> job_id
    free = deque(sorted(prefs_j))
    while free:
        jid = free.popleft()
        cands = prefs_j[jid]
        while next_ptr[jid] < len(cands):
            uid = cands[next_ptr[jid]]
            next_ptr[jid] += 1
            if jid not in prefs_i.get(uid, ()):      # 候选人不接受该岗位
                continue
            cur = holder.get(uid)
            if cur is None:
                held[jid] = uid
                holder[uid] = jid
                break
            if prefs_i[uid].index(jid) < prefs_i[uid].index(cur):
                del held[cur]                        # 候选人放弃原岗位
                free.append(cur)
                held[jid] = uid
                holder[uid] = jid
                break
            # 否则拒绝该提议，继续向下一位候选人提议
    return {uid: jid for jid, uid in held.items()}
