"""不变量 I1–I10 的集中实现（Stage 1 / PR 1-8）。

在初始化完成和每步结束时调用；v2 增加了有效岗位容量的核查。
"""
from __future__ import annotations

import math
from typing import TYPE_CHECKING, Dict

from ..core.kernel import COMMUTE_MAX_MIN, check
from ..core.types import LABOR_STATES

if TYPE_CHECKING:
    from .simulation import Simulation

def assert_invariants(sim: "Simulation") -> None:
        env = sim.city
        # I1 岗位唯一占用
        seen = {}
        for jid in sorted(sim.jobs):
            j = sim.jobs[jid]
            if j.occupant is not None:
                check(j.occupant in sim.talents, "I1", f"job {jid} occupant not found")
                check(sim.talents[j.occupant].job_id == jid, "I1",
                      f"job {jid} occupant {j.occupant} points elsewhere")
                check(not j.is_open, "I1", f"job {jid} occupied but open")
        for uid in sorted(sim.active):
            i = sim.talents[uid]
            if i.job_id is not None:
                check(i.job_id not in seen, "I1", f"job {i.job_id} double-occupied")
                seen[i.job_id] = uid

        # I2 / I9 企业容量与空缺
        for fid in sorted(sim.firms):
            f = sim.firms[fid]
            occupied = sum(1 for j in f.jobs.values() if j.occupant is not None)
            check(f.size == occupied, "I2", f"firm {fid} size {f.size} != occupied {occupied}")
            usable = sum(j.is_open or j.occupant is not None for j in f.jobs.values())
            check(f.capacity == usable, "I2", f"firm {fid} capacity {f.capacity} != usable jobs {usable}")
            check(f.size <= f.capacity, "I2", f"firm {fid} size > capacity")
            check(len(f.employees) == f.size, "I2", f"firm {fid} employees != size")
            check(f.capacity - f.size >= 0, "I9", f"firm {fid} negative vacancies")

        # I3 双向一致
        for uid in sorted(sim.active):
            i = sim.talents[uid]
            if i.firm_id is None:
                check(i.job_id is None and i.wage == 0.0, "I3",
                      f"{uid} unemployed but has job/wage")
            else:
                f = sim.firms[i.firm_id]
                check(uid in f.employees, "I3", f"{uid} not in firm {f.firm_id} employees")
                check(sim.jobs[i.job_id].occupant == uid, "I3",
                      f"{uid} job occupant mismatch")

        # I4 状态合法
        for uid in sorted(sim.talents):
            i = sim.talents[uid]
            check(i.labor_state in LABOR_STATES, "I4", f"{uid} bad state {i.labor_state}")
            if i.labor_state in ("EMPLOYED", "CONSIDERING"):
                check(i.firm_id is not None and i.wage > 0, "I4",
                      f"{uid} {i.labor_state} without employer/wage")
            if i.labor_state in ("UNEMPLOYED", "SEEKING"):
                check(i.firm_id is None and i.wage == 0.0, "I4",
                      f"{uid} {i.labor_state} with employer/wage")
            if i.labor_state == "EXITED":
                check(uid not in sim.active, "I4", f"{uid} EXITED but active")

        # I5 迁移合法
        home_count: Dict[str, int] = {z: 0 for z in env.zone_ids}
        for uid in sorted(sim.active):
            i = sim.talents[uid]
            check(i.home_zone in env.zones, "I5", f"{uid} bad home {i.home_zone}")
            home_count[i.home_zone] += 1
        for zid in env.zone_ids:
            z = env.zones[zid]
            check(len(z.occupants) == home_count[zid], "I5",
                  f"zone {zid} occupants {len(z.occupants)} != talents {home_count[zid]}")
            check(len(z.occupants) <= z.housing_capacity, "I5",
                  f"zone {zid} over capacity")

        # I6 单位与取值域
        for uid in sorted(sim.active):
            i = sim.talents[uid]
            check(0.0 <= i.commute_min <= COMMUTE_MAX_MIN, "I6", f"{uid} commute {i.commute_min}")
            check(0.0 <= i.skill <= 1.0, "I6", f"{uid} skill {i.skill}")
            check(env.zones[i.home_zone].rent > 0, "I6", f"{uid} rent <= 0")
            check(math.isfinite(i.utility_current), "I10", f"{uid} utility not finite")
            check(math.isfinite(i.aspiration), "I10", f"{uid} aspiration not finite")
        for jid in sorted(sim.jobs):
            check(sim.jobs[jid].wage > 0, "I6", f"job {jid} wage <= 0")

        # I8 人口守恒
        check(len(sim.active) == sim.pop_initial + sim.entries - sim.exits, "I8",
              f"pop {len(sim.active)} != {sim.pop_initial}+{sim.entries}-{sim.exits}")

    # ------------------------------------------------------------------ 指标
