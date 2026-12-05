from __future__ import annotations
"""单次运行与结果写出。

Stage 1 行为保持抽取：A08 ``mvp_loop.py`` L1836–L1904。
"""
import csv
import math
from pathlib import Path
from typing import Dict, List, Tuple

from ..core.config import Config
from .simulation import Simulation

def run_once(cfg: Config) -> Tuple[Simulation, List[Dict[str, float]]]:
    sim = Simulation(cfg)
    hist = sim.run()
    return sim, hist


def write_outputs(out: Path, rows: List[Dict], sims: List[Simulation],
                  scenario: str, cfg: Config) -> None:
    out.mkdir(parents=True, exist_ok=True)
    keys: List[str] = []
    for r in rows:
        for k in r:
            if k not in ("scenario", "seed", "rep") and k not in keys:
                keys.append(k)
    with (out / "timeseries.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["scenario", "seed", "rep"] + keys)
        w.writeheader()
        for r in rows:
            w.writerow({"scenario": scenario, "seed": r.get("seed", cfg.seed),
                        "rep": r.get("rep", 0), **{k: round(r[k], 6) if isinstance(r[k], float)
                                                    else r[k] for k in keys}})
    # 汇总（去掉 burn-in）
    metric_keys = [k for k in keys if k not in ("t", "seed", "rep", "entries", "exits")]
    last = [r for r in rows if r["t"] >= cfg.burn_in]
    with (out / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["metric", "mean", "sd", "n"])
        for k in metric_keys:
            vals = [r[k] for r in last if isinstance(r[k], (int, float))]
            if not vals:
                continue
            m = sum(vals) / len(vals)
            sd = math.sqrt(sum((v - m) ** 2 for v in vals) / len(vals)) if len(vals) > 1 else 0.0
            w.writerow([k, round(m, 6), round(sd, 6), len(vals)])
    # 终态
    if sims:
        sim = sims[-1]
        with (out / "agents_final.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["uid", "labor_state", "home_zone", "firm_id", "job_id", "wage",
                        "skill", "education", "commute_min", "rent_paid", "utility_current",
                        "tenure_home", "tenure_job", "move_count", "job_count"])
            for uid in sorted(sim.talents):
                i = sim.talents[uid]
                w.writerow([i.uid, i.labor_state, i.home_zone, i.firm_id or "", i.job_id or "",
                            round(i.wage, 2), round(i.skill, 4), i.education,
                            round(i.commute_min, 2), round(i.rent_paid, 2),
                            round(i.utility_current, 4), i.tenure_home, i.tenure_job,
                            i.move_count, i.job_count])
        with (out / "firms_final.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["firm_id", "state", "size", "capacity", "zone_id", "profit_margin",
                        "loss_streak", "profit_streak"])
            for fid in sorted(sim.firms):
                fm = sim.firms[fid]
                w.writerow([fm.firm_id, fm.state, fm.size, fm.capacity, fm.zone_id,
                            round(fm.profit_margin, 4), fm.loss_streak, fm.profit_streak])
        with (out / "zones_final.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["zone_id", "rent", "base_rent", "rent_ratio", "occupants",
                        "capacity", "jobs", "open_jobs", "talent", "firms",
                        "accessibility", "attractiveness"])
            for zid in sim.city.zone_ids:
                z = sim.city.zones[zid]
                w.writerow([zid, round(z.rent, 2), round(z.base_rent, 2),
                            round(z.rent_ratio, 4), len(z.occupants), z.housing_capacity,
                            z.jobs_count, z.open_jobs_count, z.talent_count, z.firm_count,
                            round(z.accessibility, 3), round(z.attractiveness, 4)])
        (out / "fingerprint.txt").write_text(sim.fingerprint() + "\n", encoding="utf-8")
