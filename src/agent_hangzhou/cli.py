from __future__ import annotations
"""标准库命令行入口。

Stage 1 行为保持抽取：A08 ``mvp_loop.py`` L1907–L1961。
"""
import argparse
import math
from pathlib import Path
from typing import Dict

from .engine.runner import run_once, write_outputs
from .engine.scenarios import SCENARIOS, build_config
from .engine.simulation import Simulation
from .mechanisms.matching import blocking_pair_share, deferred_acceptance

def main() -> None:
    ap = argparse.ArgumentParser(description="Agent-Hangzhou MVP closed loop (stdlib only)")
    ap.add_argument("--scenario", default="base", choices=sorted(SCENARIOS))
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--talents", type=int, default=None)
    ap.add_argument("--firms", type=int, default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--reps", type=int, default=1, help="不同种子的重复次数")
    ap.add_argument("--out", type=str, default="results")
    ap.add_argument("--diagnostics", action="store_true", help="输出阻塞对等诊断")
    args = ap.parse_args()

    base_cfg = build_config(args.scenario, steps=args.steps, n_talents=args.talents,
                            n_firms=args.firms, seed=args.seed)
    rows: List[Dict] = []
    sims: List[Simulation] = []
    prints: List[str] = []
    for rep in range(args.reps):
        cfg = build_config(args.scenario, steps=args.steps, n_talents=args.talents,
                           n_firms=args.firms,
                           seed=(base_cfg.seed + rep) if args.reps > 1 else base_cfg.seed)
        sim, hist = run_once(cfg)
        for r in hist:
            r["seed"] = cfg.seed
            r["rep"] = rep
        rows.extend(hist)
        sims.append(sim)
        prints.append(f"  rep={rep} seed={cfg.seed} fingerprint={sim.fingerprint()[:16]} "
                      f"pop={len(sim.active)} emp={hist[-1]['employment_rate']:.3f} "
                      f"commute45={hist[-1]['commute_45_share']:.3f}")

    write_outputs(Path(args.out), rows, sims, args.scenario, base_cfg)

    print(f"[ok] scenario={args.scenario} reps={args.reps} steps={base_cfg.steps} "
          f"-> {Path(args.out).resolve()}")
    for p in prints:
        print(p)
    last = [r for r in rows if r["t"] >= base_cfg.burn_in]
    if not last:
        # Stage 1 harness 修复：A08 原实现在 steps <= burn_in 时会 ZeroDivisionError。
        # 只影响 CLI 汇总打印，不改仿真、指标或指纹；记入 CHANGELOG。
        print(f"  [warn] steps={base_cfg.steps} <= burn_in={base_cfg.burn_in}，"
              "无可用于汇总的期次，跳过均值输出")
    for k in ("employment_rate", "mean_commute_min", "commute_45_share", "mean_rent",
              "rent_core_periphery", "vacancy_rate", "switch_rate", "move_rate", "mean_match"):
        vals = [r[k] for r in last]
        if not vals:
            continue
        m = sum(vals) / len(vals)
        sd = math.sqrt(sum((v - m) ** 2 for v in vals) / len(vals)) if len(vals) > 1 else 0.0
        print(f"  {k:>22}: {m:10.4f}  (sd {sd:.4f}, n={len(vals)})")

    if args.diagnostics:
        sim = sims[-1]
        bp = blocking_pair_share(sim)
        print(f"  blocking_pair_share   : {bp:.4f}  (对照：延迟接受理论值为 0)")
        da = deferred_acceptance(sim)
        print(f"  DA matched count      : {len(da)}  (当前匹配 {sum(1 for u in sim.active if sim.talents[u].job_id)})")


if __name__ == "__main__":
    main()
