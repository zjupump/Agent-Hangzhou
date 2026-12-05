"""
Agent-Hangzhou · 人才空间选择模型工具箱（纯标准库实现，无第三方依赖）
=====================================================================

本模块给出专项研究《城市经济学、人才流动与空间选择模型》配套的可运行实现，
覆盖三级复杂度：

    L0  deterministic / satisficing       —— 规则型，无估计，用于 MVP 冒烟测试
    L1  MNL / Nested Logit / Gravity       —— 可估计，参数可解释
    L2  Mixed Logit + Job Search            —— 偏好异质 + 搜索摩擦

约定
----
* 效用单位：抽象 util。工资取对数、通勤以小时计、租金取对数。
* 时间价值 VOT = |beta_commute| / beta_lnwage × 小时工资，量纲 元/小时。
  这是本工具箱唯一的"可读性锚点"，把估计系数翻译成政策语言。
* 所有随机过程接受显式 seed，保证可复现（与 src/agents/base_agent.py 的 seed 语义一致）。

依赖：csv / json / math / random —— 均属标准库。
"""

from __future__ import annotations

import csv
import math
import random
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

# ----------------------------------------------------------------------------
# 0. 数据与个体
# ----------------------------------------------------------------------------

FEATURES = ["ln_wage_h", "ln_rent", "commute_h", "amenity", "ln_jobs", "match"]
FEATURE_LABELS = {
    "ln_wage_h": "ln(小时工资)",
    "ln_rent": "ln(月租金)",
    "commute_h": "单程通勤(小时)",
    "amenity": "公共服务/宜居指数",
    "ln_jobs": "ln(岗位密度)",
    "match": "技能匹配度",
}

NUMERIC_COLS = (
    "x_km", "y_km", "pop_wan", "rent_yuan_m2", "commute_min",
    "jobs_k", "wage_index", "amenity", "innovation", "school_quality",
)


def read_zones(path: str) -> List[Dict[str, object]]:
    """读取分区属性表，数值列自动转 float。"""
    zones: List[Dict[str, object]] = []
    with open(path, "r", encoding="utf-8-sig", newline="") as fh:
        for row in csv.DictReader(fh):
            rec: Dict[str, object] = {"zone_id": row["zone_id"], "name": row["name"], "ring": row["ring"]}
            for key in NUMERIC_COLS:
                rec[key] = float(row[key])
            zones.append(rec)
    return zones


def distance_matrix(zones: Sequence[Dict[str, object]], detour: float = 1.25) -> List[List[float]]:
    """用平面坐标算直线距离，再乘绕行系数近似路网距离（km）。"""
    n = len(zones)
    d = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            dx = float(zones[i]["x_km"]) - float(zones[j]["x_km"])
            dy = float(zones[i]["y_km"]) - float(zones[j]["y_km"])
            d[i][j] = max(math.hypot(dx, dy) * detour, 0.5)
    return d


@dataclass
class AgentType:
    """一类同质人才。真实系统中每个人都应是独立个体，这里只做类型层描述。"""

    name: str
    base_monthly_wage: float   # 元/月，税前
    hours_per_month: float     # 折算小时工资
    match: Dict[str, float]    # zone_id -> 技能匹配度 [0,1]
    weight: float = 1.0


@dataclass
class Individual:
    """个体层异质性。

    没有这一层，同类人才的特征向量完全相同，离散选择模型的参数不可识别——
    这是本项目在第一次跑通 MNL 时踩到的坑，务必保留这一层。
    """

    type_index: int
    wage_mult: float = 1.0     # 个人能力溢价，对数正态
    match_shift: float = 0.0   # 专业细分带来的匹配度偏移
    label: str = ""


def make_population(agents: Sequence[AgentType], n_per_type: int, rng: random.Random) -> List[Individual]:
    pop: List[Individual] = []
    for idx, ag in enumerate(agents):
        for k in range(n_per_type):
            pop.append(Individual(
                type_index=idx,
                wage_mult=math.exp(rng.gauss(-0.5 * 0.15 ** 2, 0.15)),
                match_shift=rng.gauss(0.0, 0.08),
                label=f"{ag.name}#{k:03d}",
            ))
    return pop


def build_features(zone: Dict[str, object], agent: AgentType, ind: Individual) -> List[float]:
    """把"城市属性 × 个体"映射为效用函数的自变量向量。

    这是整个建模工作最需要被反复质询的一步：选哪些变量、怎么变换，
    比后面用什么估计量更重要。
    """
    monthly = float(zone["wage_index"]) * agent.base_monthly_wage * ind.wage_mult
    hourly = monthly / agent.hours_per_month
    rent = float(zone["rent_yuan_m2"]) * 30.0          # 30㎡ 一居室 = 标准居住单位
    match = agent.match.get(str(zone["zone_id"]), 0.5) + ind.match_shift
    return [
        math.log(hourly),
        math.log(rent),
        float(zone["commute_min"]) / 60.0,
        float(zone["amenity"]),
        math.log(1.0 + float(zone["jobs_k"])),
        min(max(match, 0.0), 1.0),
    ]


def build_panel(zones, agents, population: Sequence[Individual]) -> List[List[List[float]]]:
    """X[n][j][k]：每位决策者对全部分区的特征矩阵。"""
    out = []
    for ind in population:
        ag = agents[ind.type_index]
        out.append([build_features(z, ag, ind) for z in zones])
    return out


# ----------------------------------------------------------------------------
# 1. 多项 Logit（MNL）
# ----------------------------------------------------------------------------

def mnl_probs(V: Sequence[float]) -> List[float]:
    """softmax，带最大值平移以保证数值稳定。"""
    m = max(V)
    e = [math.exp(v - m) for v in V]
    s = sum(e)
    return [x / s for x in e]


def simulate_choice(V: Sequence[float], rng: random.Random) -> int:
    """按 softmax 概率抽样（等价于 Gumbel 扰动下的效用最大化）。"""
    p = mnl_probs(V)
    u = rng.random()
    acc = 0.0
    for idx, pi in enumerate(p):
        acc += pi
        if u <= acc:
            return idx
    return len(p) - 1


def mnl_loglike(beta: Sequence[float], X: Sequence[Sequence[Sequence[float]]], y: Sequence[int]) -> float:
    """MNL 对数似然。"""
    ll = 0.0
    for n, alts in enumerate(X):
        V = [sum(b * x for b, x in zip(beta, row)) for row in alts]
        m = max(V)
        denom = sum(math.exp(v - m) for v in V)
        ll += (V[y[n]] - m) - math.log(denom)
    return ll


def fit_mnl(X, y, start: Optional[Sequence[float]] = None,
            max_iter: int = 2000, tol: float = 1e-8) -> Tuple[List[float], float]:
    """Nelder–Mead 极大似然（避免引入 numpy/scipy）。返回 (beta_hat, loglike)。"""
    k = len(X[0][0])
    x0 = list(start) if start else [0.1] * k
    best, best_val = nelder_mead(lambda b: -mnl_loglike(b, X, y), x0, max_iter=max_iter, tol=tol)
    return best, -best_val


def nelder_mead(f: Callable[[Sequence[float]], float], x0: Sequence[float],
                step: float = 0.2, max_iter: int = 2000,
                tol: float = 1e-8) -> Tuple[List[float], float]:
    """标准 Nelder–Mead 单纯形法。返回 (最优点, 最优值)。"""
    n = len(x0)
    simplex = [list(x0)]
    for i in range(n):
        p = list(x0)
        p[i] += step if p[i] == 0 else step * (1 + abs(p[i]))
        simplex.append(p)
    vals = [f(p) for p in simplex]

    for _ in range(max_iter):
        order = sorted(range(n + 1), key=lambda i: vals[i])
        simplex = [simplex[i] for i in order]
        vals = [vals[i] for i in order]
        if abs(vals[-1] - vals[0]) <= tol * (1 + abs(vals[0])):
            break
        centroid = [sum(simplex[i][j] for i in range(n)) / n for j in range(n)]
        xr = [centroid[j] + (centroid[j] - simplex[-1][j]) for j in range(n)]
        fr = f(xr)
        if fr < vals[0]:
            xe = [centroid[j] + 2.0 * (centroid[j] - simplex[-1][j]) for j in range(n)]
            fe = f(xe)
            simplex[-1], vals[-1] = (xe, fe) if fe < fr else (xr, fr)
        elif fr < vals[-2]:
            simplex[-1], vals[-1] = xr, fr
        else:
            xc = [centroid[j] + 0.5 * (simplex[-1][j] - centroid[j]) for j in range(n)]
            fc = f(xc)
            if fc < vals[-1]:
                simplex[-1], vals[-1] = xc, fc
            else:
                for i in range(1, n + 1):
                    simplex[i] = [simplex[0][j] + 0.5 * (simplex[i][j] - simplex[0][j]) for j in range(n)]
                    vals[i] = f(simplex[i])
    best_idx = min(range(n + 1), key=lambda i: vals[i])
    return simplex[best_idx], vals[best_idx]


# ----------------------------------------------------------------------------
# 2. 嵌套 Logit
# ----------------------------------------------------------------------------

def nested_logit_probs(V: Sequence[float], nest_of: Sequence[int],
                       sigma: float) -> List[float]:
    """P_j = P_{j|m} · P_m。

    P_{j|m} = exp(V_j/σ_m) / Σ_{k∈m} exp(V_k/σ_m)
    P_m     = exp(σ_m·IV_m) / Σ_{m'} exp(σ_{m'}·IV_{m'})
    IV_m    = ln Σ_{k∈m} exp(V_k/σ_m)

    σ→1 退化为 MNL；σ<1 表示 nest 内替代强于跨 nest 替代。
    """
    nests: Dict[int, List[int]] = {}
    for j, m in enumerate(nest_of):
        nests.setdefault(m, []).append(j)

    IV: Dict[int, float] = {}
    cond: Dict[int, List[float]] = {}
    for m, idxs in nests.items():
        vals = [V[j] / sigma for j in idxs]
        mx = max(vals)
        denom = sum(math.exp(v - mx) for v in vals)
        IV[m] = mx + math.log(denom)
        cond[m] = [math.exp(v - mx) / denom for v in vals]

    nest_vals = {m: sigma * iv for m, iv in IV.items()}
    mx = max(nest_vals.values())
    denom = sum(math.exp(v - mx) for v in nest_vals.values())
    p_nest = {m: math.exp(v - mx) / denom for m, v in nest_vals.items()}

    probs = [0.0] * len(V)
    for m, idxs in nests.items():
        for pos, j in enumerate(idxs):
            probs[j] = p_nest[m] * cond[m][pos]
    return probs


def nested_logit_loglike(params: Sequence[float], X, y, nest_of: Sequence[int]) -> float:
    """params = [beta..., raw_sigma]，raw_sigma 经 logistic 映射到 (0.01, 0.99)。"""
    beta, raw = params[:-1], params[-1]
    sigma = 1.0 / (1.0 + math.exp(-raw)) * 0.98 + 0.01
    ll = 0.0
    for n, alts in enumerate(X):
        V = [sum(b * x for b, x in zip(beta, row)) for row in alts]
        p = nested_logit_probs(V, nest_of, sigma)
        ll += math.log(max(p[y[n]], 1e-300))
    return ll


# ----------------------------------------------------------------------------
# 3. 混合 Logit（混合 / 随机参数）
# ----------------------------------------------------------------------------

def mixed_logit_loglike(params: Sequence[float], X, y, random_idx: int,
                        draws: Sequence[Sequence[float]], raw_sigma: float) -> float:
    """模拟极大似然（MSL）。随机系数 beta_k ~ N(params[k], σ²)，σ = softplus(raw_sigma)。"""
    sigma = math.log1p(math.exp(raw_sigma))
    ll = 0.0
    for n, alts in enumerate(X):
        acc = 0.0
        for d in draws[n]:
            beta = list(params)
            beta[random_idx] = params[random_idx] + sigma * d
            V = [sum(b * x for b, x in zip(beta, row)) for row in alts]
            acc += mnl_probs(V)[y[n]]
        ll += math.log(max(acc / len(draws), 1e-300))
    return ll


def make_draws(n_agents: int, n_draws: int, seed: int = 7) -> List[List[float]]:
    """为每位决策者生成固定的标准正态抽样（分层抽样降方差）。"""
    rng = random.Random(seed)
    out: List[List[float]] = []
    for _ in range(n_agents):
        base = [(i + rng.random()) / n_draws for i in range(n_draws)]
        rng.shuffle(base)
        out.append([inv_normal(u) for u in base])
    return out


def inv_normal(p: float) -> float:
    """标准正态分位数（Acklam 有理逼近，误差 < 1.2e-9）。"""
    p = min(max(p, 1e-12), 1 - 1e-12)
    a = [-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
         1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00]
    b = [-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
         6.680131188771972e+01, -1.328068155288572e+01]
    c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
         -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00]
    d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00, 3.754408661907416e+00]
    plow, phigh = 0.02425, 1 - 0.02425
    if p < plow:
        q = math.sqrt(-2 * math.log(p))
        return (((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1)
    if p > phigh:
        q = math.sqrt(-2 * math.log(1 - p))
        return -(((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1)
    q = p - 0.5
    r = q * q
    return (((((a[0]*r+a[1])*r+a[2])*r+a[3])*r+a[4])*r+a[5])*q / (((((b[0]*r+b[1])*r+b[2])*r+b[3])*r+b[4])*r+1)


# ----------------------------------------------------------------------------
# 4. 重力模型与辐射模型
# ----------------------------------------------------------------------------

def gravity_flows(origin_mass: Sequence[float], dest_mass: Sequence[float],
                  dist: Sequence[Sequence[float]], beta: float) -> List[List[float]]:
    """T_ij = O_i · [D_j / d_ij^β] / Σ_j[D_j / d_ij^β]。"""
    flows: List[List[float]] = []
    for i, oi in enumerate(origin_mass):
        w = [0.0 if j == i else dest_mass[j] / (dist[i][j] ** beta) for j in range(len(dest_mass))]
        s = sum(w)
        flows.append([oi * x / s for x in w])
    return flows


def fit_gravity(flows, origin_mass, dest_mass, dist) -> Dict[str, float]:
    """对 ln T_ij - ln O_i - ln D_j = a - β ln d_ij 做最小二乘。"""
    xs: List[float] = []
    ys: List[float] = []
    for i in range(len(flows)):
        for j in range(len(flows)):
            if i == j or flows[i][j] <= 0:
                continue
            xs.append(math.log(dist[i][j]))
            ys.append(math.log(flows[i][j]) - math.log(origin_mass[i]) - math.log(dest_mass[j]))
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    cov = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    var = sum((x - mx) ** 2 for x in xs)
    slope = cov / var
    return {"beta_distance": -slope, "const": my - slope * mx, "n_obs": n}


def radiation_flows(origin_mass: Sequence[float], dest_mass: Sequence[float],
                    dist: Sequence[Sequence[float]], density: float = 0.25) -> List[List[float]]:
    """Simini et al. (2012) 辐射模型。

    T_ij ∝ (m_i n_j) / [(m_i + s_ij)(m_i + n_j + s_ij)]，
    s_ij 为以 i 为圆心、d_ij 为半径的圆内人口，用均匀密度近似
    s_ij = density · π · d_ij²（density 单位：万人/km²，杭州全域约 0.25）。
    """
    flows: List[List[float]] = []
    for i, mi in enumerate(origin_mass):
        row: List[float] = []
        for j, nj in enumerate(dest_mass):
            if i == j:
                row.append(0.0)
                continue
            s = density * math.pi * (dist[i][j] ** 2)
            row.append(mi * nj / ((mi + s) * (mi + nj + s)))
        tot = sum(row)
        flows.append([mi * x / tot if tot > 0 else 0.0 for x in row])
    return flows


# ----------------------------------------------------------------------------
# 5. 工作搜索
# ----------------------------------------------------------------------------

def _lognormal_grid(mu: float, sigma: float, n_grid: int,
                    w_lo: float = 1500.0, w_hi: float = 150000.0):
    """在 [w_lo, w_hi] 上按几何间隔取点，返回 (工资网格, 归一化概率)。"""
    grid, probs = [], []
    lo, hi = math.log(w_lo), math.log(w_hi)
    for k in range(n_grid):
        w = math.exp(lo + (hi - lo) * (k + 0.5) / n_grid)
        grid.append(w)
    step = (hi - lo) / n_grid
    for w in grid:
        pdf = (1.0 / (w * sigma * math.sqrt(2 * math.pi))) * math.exp(
            -((math.log(w) - mu) ** 2) / (2 * sigma ** 2))
        probs.append(pdf * w * step)  # 乘 w 完成对数尺度到线性尺度的变换
    s = sum(probs)
    return grid, [p / s for p in probs]


def mccall_finite_horizon(search_cost: float, beta: float, mu: float, sigma: float,
                          horizon: int = 18, n_grid: int = 400) -> Dict[str, object]:
    """有限期 McCall 搜索，逆向归纳。

    记 V_t 为第 t 期开始（尚未就业）的价值，接受工资 w 的价值为 w/(1-β)（永久就业）。
        V_{T+1} = E[w]/(1-β)                      （最后一期必须接受）
        w*_t    = (1-β)·V_{t+1}
        V_t     = -c + β·E[max(w/(1-β), V_{t+1})]
    返回首期保留工资、接受概率与保留工资路径。

    为什么不用无限期公式 c = β/(1-β)·∫(w-w*)dF：在 β=0.995、c=600 的设定下，
    该式要求 w* 落在报价分布的 99.9 分位以上，与实际观察严重不符。
    这正说明"结构模型的结论对贴现因子与搜索成本极其敏感"，不能照搬。
    """
    grid, probs = _lognormal_grid(mu, sigma, n_grid)
    perm = 1.0 / (1.0 - beta)
    V_next = sum(p * w for w, p in zip(grid, probs)) * perm   # 最后一期必须接受

    path: List[float] = []
    for _ in range(horizon, 0, -1):
        w_star = (1.0 - beta) * V_next
        path.append(w_star)
        V_next = -search_cost + beta * sum(
            p * max(w * perm, V_next) for w, p in zip(grid, probs))
    path.reverse()
    w_star_1 = path[0]
    accept = sum(p for w, p in zip(grid, probs) if w >= w_star_1)
    return {
        "reservation_wage": w_star_1,
        "accept_prob": accept,
        "expected_periods": 1.0 / accept if accept > 0 else float("inf"),
        "path": path,
    }


def mccall_stationary(search_cost: float, beta: float, mu: float, sigma: float,
                      n_grid: int = 400) -> float:
    """无限期稳态保留工资，用二分法求解 c = β/(1-β)·∫_{w*}^∞ (w-w*)dF(w)。

    仅用于教学对照：说明同一组原始参数下，无限期假设会把保留工资推到分布右尾。
    """
    grid, probs = _lognormal_grid(mu, sigma, n_grid)

    def gain(w_star: float) -> float:
        return beta / (1 - beta) * sum(p * (w - w_star) for w, p in zip(grid, probs) if w > w_star)

    lo, hi = grid[0], grid[-1]
    for _ in range(60):
        mid = math.sqrt(lo * hi)
        if gain(mid) > search_cost:
            lo = mid
        else:
            hi = mid
    return math.sqrt(lo * hi)


# ----------------------------------------------------------------------------
# 6. 有限理性：满意化
# ----------------------------------------------------------------------------

def satisficing_choice(V: Sequence[float], aspiration: float, rng: random.Random,
                       order: Optional[Sequence[int]] = None) -> int:
    """按随机顺序考察选项，接受第一个效用超过抱负水平者；若都不过关则取最优。

    对应 Simon (1955) / Wolpert (1964) 的"够好即停"，比 argmax 更接近真实迁移决策，
    也是 MVP 阶段最省参数的选择规则。
    """
    idxs = list(order) if order is not None else list(range(len(V)))
    if order is None:
        rng.shuffle(idxs)
    for j in idxs:
        if V[j] >= aspiration:
            return j
    return max(range(len(V)), key=lambda j: V[j])


# ----------------------------------------------------------------------------
# 7. 聚合指标
# ----------------------------------------------------------------------------

def choice_shares(choices: Sequence[int], n_alt: int) -> List[float]:
    counts = [0] * n_alt
    for c in choices:
        counts[c] += 1
    total = max(len(choices), 1)
    return [c / total for c in counts]


def entropy(shares: Sequence[float]) -> float:
    """选择分布的香农熵（nats），用于量化"过度集中"。"""
    return -sum(p * math.log(p) for p in shares if p > 0)


def hhi(shares: Sequence[float]) -> float:
    """赫芬达尔指数，0–1，越大越集中。"""
    return sum(p * p for p in shares)


# ----------------------------------------------------------------------------
# 8. 设计矩阵诊断
# ----------------------------------------------------------------------------

def jacobi_eigenvalues(A: Sequence[Sequence[float]], tol: float = 1e-10,
                       max_sweeps: int = 60) -> List[float]:
    """对称矩阵的 Jacobi 特征值（用于算条件数与主成分方向）。"""
    n = len(A)
    M = [list(row) for row in A]
    for _ in range(max_sweeps):
        off = sum(M[i][j] ** 2 for i in range(n) for j in range(n) if i != j)
        if off < tol:
            break
        for p in range(n - 1):
            for q in range(p + 1, n):
                if abs(M[p][q]) < 1e-14:
                    continue
                theta = (M[q][q] - M[p][p]) / (2 * M[p][q])
                t = (1 if theta >= 0 else -1) / (abs(theta) + math.sqrt(theta * theta + 1))
                c = 1 / math.sqrt(t * t + 1)
                s = t * c
                for k in range(n):
                    mkp, mkq = M[k][p], M[k][q]
                    M[k][p] = c * mkp - s * mkq
                    M[k][q] = s * mkp + c * mkq
                for k in range(n):
                    mpk, mqk = M[p][k], M[q][k]
                    M[p][k] = c * mpk - s * mqk
                    M[q][k] = s * mpk + c * mqk
    return sorted(M[i][i] for i in range(n))


def design_diagnostics(feats: Sequence[Sequence[float]], names: Optional[Sequence[str]] = None) -> Dict[str, object]:
    """报告分区属性矩阵的共线性诊断。

    结论通常很直接：城市分区只有 11 个、属性却有 6 个，且租金/工资/宜居度高度共变，
    想要同时估出 6 个偏好参数是不现实的。这一步必须在估计之前做。
    """
    n, k = len(feats), len(feats[0])
    names = list(names) if names else FEATURES[:k]
    cols = [[row[j] for row in feats] for j in range(k)]
    means = [sum(c) / n for c in cols]
    sds = [math.sqrt(sum((x - m) ** 2 for x in c) / (n - 1)) or 1.0 for c, m in zip(cols, means)]
    z = [[(x - m) / s for x, m, s in zip(row, means, sds)] for row in feats]

    corr = [[sum(z[i][a] * z[i][b] for i in range(n)) / (n - 1) for b in range(k)] for a in range(k)]
    eigs = jacobi_eigenvalues(corr)
    cond = math.sqrt(eigs[-1] / eigs[0]) if eigs[0] > 0 else float("inf")

    pairs = []
    for a in range(k):
        for b in range(a + 1, k):
            pairs.append((names[a], names[b], corr[a][b]))
    pairs.sort(key=lambda t: -abs(t[2]))
    return {"condition_number": cond, "eigenvalues": eigs, "top_correlations": pairs[:4]}


# ---------------------------------------------------------------------------
# 推断：标准误（数值 Hessian）
# ---------------------------------------------------------------------------

def invert_matrix(A: Sequence[Sequence[float]]) -> List[List[float]]:
    """Gauss–Jordan 求逆。奇异时抛 ValueError（这本身就是有用信息）。"""
    n = len(A)
    M = [list(row) + [1.0 if i == j else 0.0 for j in range(n)] for i, row in enumerate(A)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(M[r][col]))
        if abs(M[piv][col]) < 1e-14:
            raise ValueError(f"矩阵奇异（第 {col} 列），参数不可识别")
        M[col], M[piv] = M[piv], M[col]
        d = M[col][col]
        M[col] = [v / d for v in M[col]]
        for r in range(n):
            if r != col and M[r][col] != 0.0:
                f = M[r][col]
                M[r] = [rr - f * cc for rr, cc in zip(M[r], M[col])]
    return [row[n:] for row in M]


def numerical_hessian(f: Callable[[Sequence[float]], float], x: Sequence[float],
                      eps: float = 1e-4) -> List[List[float]]:
    """中心差分 Hessian。"""
    k = len(x)
    H = [[0.0] * k for _ in range(k)]
    for i in range(k):
        for j in range(i, k):
            if i == j:
                xp, xm = list(x), list(x)
                xp[i] += eps
                xm[i] -= eps
                v = (f(xp) - 2.0 * f(x) + f(xm)) / (eps * eps)
            else:
                xpp, xpm, xmp, xmm = list(x), list(x), list(x), list(x)
                xpp[i] += eps; xpp[j] += eps
                xpm[i] += eps; xpm[j] -= eps
                xmp[i] -= eps; xmp[j] += eps
                xmm[i] -= eps; xmm[j] -= eps
                v = (f(xpp) - f(xpm) - f(xmp) + f(xmm)) / (4.0 * eps * eps)
            H[i][j] = H[j][i] = v
    return H


def mnl_std_errors(beta_hat: Sequence[float], X, y) -> List[float]:
    """MNL 参数标准误：SE = sqrt(diag(-H^{-1}))，H 为对数似然的 Hessian。

    这一步不能省。区级数据上很多参数点估计漂移几十个百分点，
    但只要标准误同样大、真值落在区间内，就不能说"估错了"——只能说"信息量不够"。
    """
    f = lambda b: mnl_loglike(b, X, y)
    H = numerical_hessian(f, beta_hat)
    negH = [[-H[i][j] for j in range(len(H))] for i in range(len(H))]
    try:
        cov = invert_matrix(negH)
    except ValueError:
        return [float("inf")] * len(beta_hat)
    return [math.sqrt(max(cov[i][i], 0.0)) for i in range(len(beta_hat))]