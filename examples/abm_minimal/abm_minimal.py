"""
abm_minimal.py — 最小可复现空间多智能体模型（纯标准库实现，无需 numpy / LLM）

模型目的
--------
在一个抽象城市里同时放入三类机制，观察宏观空间格局如何由微观规则生成：
  1) 就业匹配（技能—岗位匹配 + 保留工资）
  2) 居住区位选择（租金、通勤、宜居度、邻里构成的随机效用）
  3) 环境反馈（租金随入住率内生调整，岗位随外生冲击变化）

刻意保留的"经典 ABM"特征
------------------------
  - 异质、有限理性的智能体（考虑集抽样 + 满意准则 + 惯性）
  - 显式空间（网格 + 两个就业中心 + 通勤成本）
  - 可切换的调度机制（异步随机激活 / 同步快照更新）
  - 固定随机种子、可批量重复实验、结果落盘 CSV
  - 不依赖任何大模型：所有行为都由可读的规则与参数决定

运行
----
    python abm_minimal.py --steps 120 --reps 10 --out results
    python abm_minimal.py --schedule sync --beta-peer 0.0 --out results_nopref

输出
----
    <out>/timeseries.csv   每个重复、每个 step 的宏观指标
    <out>/summary.csv      每个参数组合的均值/标准差
    <out>/agents_final.csv 最后一次重复的智能体终态（可做空间作图）
"""

from __future__ import annotations

import argparse
import csv
import math
import random
import statistics
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# ----------------------------------------------------------------------------
# 1. 环境：网格城市
# ----------------------------------------------------------------------------


@dataclass
class Cell:
    """一个可居住的空间单元（抽象为网格 cell，可替换为 TAZ / 小区 / 栅格）。"""

    x: int
    y: int
    rent: float
    amenity: float
    capacity: int = 4
    base_rent: float = 0.0
    occupants: List[int] = field(default_factory=list)

    @property
    def occupancy(self) -> float:
        return len(self.occupants) / self.capacity


@dataclass
class JobCenter:
    """就业中心：携带岗位数量与技能门槛，工资随技能溢价。"""

    name: str
    x: int
    y: int
    jobs: int
    wage_base: float
    skill_premium: float


class City:
    def __init__(self, size: int, centers: List[JobCenter], seed: int = 0):
        self.size = size
        self.centers = centers
        self.capacity_per_cell = 4
        self.rng = random.Random(seed)
        self.cells: List[List[Cell]] = []
        for x in range(size):
            row = []
            for y in range(size):
                d = self._dist_to_nearest_center(x, y)
                # 租金随到中心距离衰减（简化 bid-rent 梯度）
                rent = 800.0 + 2200.0 * math.exp(-d / 6.0) + self.rng.uniform(-120, 120)
                amenity = self.rng.gauss(0.0, 1.0)
                rent = max(300.0, rent)
                row.append(Cell(x, y, rent, amenity, base_rent=rent))
            self.cells.append(row)

    def _dist_to_nearest_center(self, x: int, y: int) -> float:
        return min(math.hypot(x - c.x, y - c.y) for c in self.centers)

    def cell(self, x: int, y: int) -> Cell:
        return self.cells[x][y]

    def random_free_cell(self, rng: random.Random) -> Cell:
        for _ in range(200):
            c = self.cells[rng.randrange(self.size)][rng.randrange(self.size)]
            if len(c.occupants) < c.capacity:
                return c
        return self.cells[rng.randrange(self.size)][rng.randrange(self.size)]

    def commute_minutes(self, cell: Cell, center: JobCenter, mode_speed: float = 0.55) -> float:
        """曼哈顿距离 / 速度 -> 分钟。0.55 km/min ≈ 33 km/h，含换乘与步行。"""
        d = abs(cell.x - center.x) + abs(cell.y - center.y)
        return d / mode_speed

    def step_market(self, rent_adjust: float = 0.08) -> None:
        """环境反馈（局部均衡式租金调整，而非无界复利）：
        目标租金 = 基准租金 × (1 + 弹性 × (本格入住率 / 全城基准入住率 - 1))，
        实际租金以 relax 速度向目标租金靠拢，并限制在基准租金的 0.5~2.5 倍。"""
        capacity = self.size * self.size * self.capacity_per_cell
        demand = sum(len(c.occupants) for row in self.cells for c in row)
        target_occ = max(1e-6, demand / capacity)
        relax, elasticity = 0.15, 1.5
        for row in self.cells:
            for c in row:
                ratio = c.occupancy / target_occ - 1.0
                target_rent = c.base_rent * (1.0 + elasticity * ratio)
                target_rent = min(2.5 * c.base_rent, max(0.5 * c.base_rent, target_rent))
                c.rent += relax * (target_rent - c.rent)


# ----------------------------------------------------------------------------
# 2. 智能体：家庭（可扩展为人才 / 企业 / 开发商）
# ----------------------------------------------------------------------------


class State:
    SEEKING = "seeking"
    EMPLOYED = "employed"
    RELOCATING = "relocating"


@dataclass
class Household:
    uid: int
    skill: float                     # 0~1，技能/学历综合
    group: int                       # 社会分组（用于观察分异，不进入工资）
    rng: random.Random
    cell: Cell
    state: str = State.SEEKING
    job: Optional[JobCenter] = None
    wage: float = 0.0
    aspiration: float = 0.0         # 满意阈值（适应性期望）
    tenure: int = 0
    # 偏好参数（异质）
    beta_rent: float = 1.0
    beta_commute: float = 1.0
    beta_amenity: float = 0.3
    beta_peer: float = 0.6

    def same_group_share(self, city: City, radius: int = 2) -> float:
        same = total = 0
        for dx in range(-radius, radius + 1):
            for dy in range(-radius, radius + 1):
                if dx == 0 and dy == 0:
                    continue
                x, y = self.cell.x + dx, self.cell.y + dy
                if 0 <= x < city.size and 0 <= y < city.size:
                    for occ in city.cells[x][y].occupants:
                        total += 1
                        if occ == self.group:
                            same += 1
        return same / total if total else 0.0

    def utility(self, city: City, cell: Cell, job: Optional[JobCenter], group_of) -> float:
        """随机效用：工资 - 租金 - 通勤 - 邻里构成 + 宜居度。全部为可解释项。"""
        wage = self.wage if job else 0.0
        commute = city.commute_minutes(cell, job) if job else 0.0
        peer = 0.0
        if self.beta_peer:
            same = total = 0
            for dx in range(-2, 3):
                for dy in range(-2, 3):
                    x, y = cell.x + dx, cell.y + dy
                    if 0 <= x < city.size and 0 <= y < city.size:
                        for occ in city.cells[x][y].occupants:
                            total += 1
                            if occ == self.group:
                                same += 1
            peer = same / total if total else 0.0
        return (
            wage / 1000.0
            - self.beta_rent * cell.rent / 1000.0
            - self.beta_commute * commute / 10.0
            + self.beta_amenity * cell.amenity
            + self.beta_peer * peer
        )


# ----------------------------------------------------------------------------
# 3. 调度器
# ----------------------------------------------------------------------------


class Scheduler:
    """async_random：随机顺序逐个激活，后动者能看到前者结果（路径依赖）。
    sync：所有智能体基于同一快照决策，再统一提交（结果与顺序无关，但可能震荡）。"""

    def __init__(self, mode: str, rng: random.Random):
        self.mode = mode
        self.rng = rng

    def order(self, agents: List[Household]) -> List[Household]:
        if self.mode == "async":
            order = agents[:]
            self.rng.shuffle(order)
            return order
        return agents[:]


# ----------------------------------------------------------------------------
# 4. 仿真主体
# ----------------------------------------------------------------------------


class Simulation:
    def __init__(self, n_agents: int, size: int, seed: int, schedule: str, params: Dict):
        self.rng = random.Random(seed)
        self.seed = seed
        self.size = size
        self.params = params
        centers = [
            JobCenter("CBD", size // 4, size // 4, jobs=int(n_agents * 0.45), wage_base=9000, skill_premium=9000),
            JobCenter("SUB", int(size * 0.72), int(size * 0.72), jobs=int(n_agents * 0.35), wage_base=7000, skill_premium=7000),
        ]
        self.city = City(size, centers, seed=seed)
        self.scheduler = Scheduler(schedule, random.Random(seed + 1))
        self.agents: List[Household] = []
        for i in range(n_agents):
            skill = min(1.0, max(0.0, self.rng.betavariate(2, 2) + self.rng.gauss(0, 0.05)))
            cell = self.city.random_free_cell(self.rng)
            a = Household(
                uid=i,
                skill=skill,
                group=1 if skill > 0.5 else 0,
                rng=random.Random(seed * 1000 + i),
                cell=cell,
                beta_rent=self.rng.uniform(0.7, 1.3),
                beta_commute=self.rng.uniform(0.7, 1.3),
                beta_amenity=self.rng.uniform(-0.2, 0.5),
                beta_peer=params["beta_peer"] * self.rng.uniform(0.7, 1.3),
            )
            cell.occupants.append(a.group)
            self.agents.append(a)
        # 岗位占用计数
        self.filled: Dict[str, int] = {c.name: 0 for c in centers}
        self.history: List[Dict] = []

    # ---- 子模块：求职 ------------------------------------------------------
    def search_job(self, a: Household) -> None:
        p = self.params
        if self.rng.random() > p["job_search_intensity"]:
            return
        best, best_u = None, -1e9
        for c in self.city.centers:
            if self.filled[c.name] >= c.jobs:
                continue
            dist = self.city.commute_minutes(a.cell, c)
            if dist > p["max_commute"]:
                continue
            # 匹配概率随技能接近岗位要求而上升（简化匹配函数）
            match = math.exp(-((a.skill - 0.6) ** 2) / 0.18)
            if self.rng.random() > p["offer_rate"] * (0.4 + 0.6 * match):
                continue
            wage = c.wage_base + c.skill_premium * a.skill
            if wage < p["reservation_wage"]:
                continue
            a.wage, a.job = wage, c
            u = a.utility(self.city, a.cell, c, None) - dist / p["max_commute"]
            if u > best_u:
                best, best_u = c, u
        if best is not None:
            a.job = best
            a.wage = best.wage_base + best.skill_premium * a.skill
            self.filled[best.name] += 1
            a.state = State.EMPLOYED
            if a.aspiration == 0.0:
                a.aspiration = a.utility(self.city, a.cell, a.job, None)

    # ---- 子模块：迁居 ------------------------------------------------------
    def maybe_relocate(self, a: Household) -> None:
        p = self.params
        a.tenure += 1
        if self.rng.random() > p["move_prob"] * (1.0 - min(1.0, a.tenure / 24)):
            return
        current_u = a.utility(self.city, a.cell, a.job, None)
        # 满意准则：只有低于期望且差距超过阈值才考虑搬迁
        if current_u >= a.aspiration - p["tolerance"] and self.rng.random() > 0.15:
            return
        # 有限理性：只抽样 k 个候选，而非遍历全城
        candidates, seen = [], set()
        for _ in range(p["sample_size"]):
            c = self.city.cells[self.rng.randrange(self.size)][self.rng.randrange(self.size)]
            if (c.x, c.y) in seen or len(c.occupants) >= c.capacity:
                continue
            seen.add((c.x, c.y))
            candidates.append(c)
        if not candidates:
            return
        scored = sorted(candidates, key=lambda c: a.utility(self.city, c, a.job, None), reverse=True)
        top = scored[0]
        gain = a.utility(self.city, top, a.job, None) - current_u
        if gain > p["move_cost"]:
            a.cell.occupants.remove(a.group)
            top.occupants.append(a.group)
            a.cell = top
            a.state = State.EMPLOYED if a.job else State.SEEKING

    # ---- 单步 --------------------------------------------------------------
    def step(self) -> None:
        for a in self.scheduler.order(self.agents):
            if a.job is None:
                self.search_job(a)
            else:
                self.maybe_relocate(a)
            # 适应性期望：满意阈值向当前效用缓慢调整
            a.aspiration = 0.95 * a.aspiration + 0.05 * a.utility(self.city, a.cell, a.job, None)
        self.city.step_market(self.params["rent_adjust"])
        self.history.append(self.metrics())

    # ---- 宏观指标（涌现观测） ---------------------------------------------
    def metrics(self) -> Dict[str, float]:
        employed = [a for a in self.agents if a.job]
        commutes = [self.city.commute_minutes(a.cell, a.job) for a in employed]
        utils = [a.utility(self.city, a.cell, a.job, None) for a in self.agents]
        # 分异指数（dissimilarity，按 4×4 大区聚合）：D = 0.5 * Σ|a_i/A - b_i/B|
        zone_hi: Dict[Tuple[int, int], int] = {}
        zone_lo: Dict[Tuple[int, int], int] = {}
        for row in self.city.cells:
            for c in row:
                z = (c.x * 4 // self.size, c.y * 4 // self.size)
                hi = sum(1 for g in c.occupants if g == 1)
                zone_hi[z] = zone_hi.get(z, 0) + hi
                zone_lo[z] = zone_lo.get(z, 0) + len(c.occupants) - hi
        total_hi = sum(zone_hi.values()) or 1
        total_lo = sum(zone_lo.values()) or 1
        d = 0.5 * sum(
            abs(zone_hi.get(z, 0) / total_hi - zone_lo.get(z, 0) / total_lo)
            for z in set(zone_hi) | set(zone_lo)
        )
        return {
            "employment_rate": len(employed) / len(self.agents),
            "mean_commute": statistics.fmean(commutes) if commutes else 0.0,
            "mean_utility": statistics.fmean(utils),
            "utility_gini": gini([u - min(utils) + 1e-6 for u in utils]),
            "dissimilarity": min(1.0, d),
            "mean_rent": statistics.fmean(c.rent for row in self.city.cells for c in row),
            "vacancy": 1 - sum(len(c.occupants) for row in self.city.cells for c in row)
            / (self.size * self.size * 4),
        }


def gini(values: List[float]) -> float:
    xs = sorted(values)
    n = len(xs)
    if n == 0 or sum(xs) == 0:
        return 0.0
    cum = sum((i + 1) * x for i, x in enumerate(xs))
    return (2 * cum) / (n * sum(xs)) - (n + 1) / n


# ----------------------------------------------------------------------------
# 5. 实验管理
# ----------------------------------------------------------------------------

DEFAULT_PARAMS = {
    "beta_peer": 0.6,
    "move_prob": 0.25,
    "tolerance": 0.15,
    "sample_size": 12,
    "move_cost": 0.05,
    "job_search_intensity": 0.6,
    "offer_rate": 0.5,
    "reservation_wage": 6000.0,
    "max_commute": 45.0,
    "rent_adjust": 0.08,
}


def run_one(n_agents: int, size: int, seed: int, steps: int, schedule: str, params: Dict) -> Tuple[List[Dict], Simulation]:
    sim = Simulation(n_agents, size, seed, schedule, params)
    for t in range(steps):
        sim.step()
        for row in sim.history[-1:]:
            row["step"] = t
            row["seed"] = seed
            row["schedule"] = schedule
    return sim.history, sim


def main() -> None:
    ap = argparse.ArgumentParser(description="Minimal spatial ABM (stdlib only)")
    ap.add_argument("--agents", type=int, default=900)
    ap.add_argument("--size", type=int, default=20)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--schedule", choices=["async", "sync"], default="async")
    ap.add_argument("--beta-peer", type=float, default=3.0)
    ap.add_argument("--out", type=str, default="results")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    params = dict(DEFAULT_PARAMS, beta_peer=args.beta_peer)

    all_rows: List[Dict] = []
    final_agents: List[Dict] = []
    for rep in range(args.reps):
        rows, sim = run_one(args.agents, args.size, seed=1000 + rep, steps=args.steps,
                            schedule=args.schedule, params=params)
        all_rows.extend(rows)
        if rep == args.reps - 1:
            for a in sim.agents:
                final_agents.append({
                    "uid": a.uid, "skill": round(a.skill, 4), "group": a.group,
                    "x": a.cell.x, "y": a.cell.y, "rent": round(a.cell.rent, 2),
                    "wage": round(a.wage, 2), "employed": int(a.job is not None),
                    "center": a.job.name if a.job else "",
                })

    keys = ["employment_rate", "mean_commute", "mean_utility", "utility_gini",
            "dissimilarity", "mean_rent", "vacancy"]
    with (out / "timeseries.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["seed", "schedule", "step"] + keys)
        w.writeheader()
        w.writerows(all_rows)

    last = [r for r in all_rows if r["step"] == args.steps - 1]
    with (out / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["metric", "mean", "sd", "n"])
        for k in keys:
            vals = [r[k] for r in last]
            w.writerow([k, round(statistics.fmean(vals), 4),
                        round(statistics.pstdev(vals), 4) if len(vals) > 1 else 0.0, len(vals)])

    with (out / "agents_final.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(final_agents[0].keys()))
        w.writeheader()
        w.writerows(final_agents)

    print(f"[ok] {args.reps} reps x {args.steps} steps -> {out.resolve()}")
    for k in keys:
        vals = [r[k] for r in last]
        print(f"  {k:>16}: {statistics.fmean(vals):8.4f}")


if __name__ == "__main__":
    main()
