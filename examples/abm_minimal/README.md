# 最小空间 ABM 示例（纯标准库）

一个**不依赖任何第三方包**（无 numpy、无 pandas、无 LLM）的空间多智能体模型，用来演示三件事：

1. 温和的微观规则如何生成宏观空间格局（分异、通勤分布、租金梯度）；
2. 调度机制（同步 / 异步）如何系统性影响结果；
3. 一个可复现、可消融、可批量重复的实验流程长什么样。

---

## 运行

```bash
cd examples/abm_minimal

# 默认：900 户、20×20 网格、200 步、5 次重复、异步调度、β_peer=3
python abm_minimal.py

# 关闭同群偏好，作为对照
python abm_minimal.py --beta-peer 0 --out results_nopref

# 切换为同步调度（同参数，做调度不变性检验）
python abm_minimal.py --schedule sync --out results_sync

# 参数说明
python abm_minimal.py --help
```

环境要求：Python ≥ 3.10（本机实测 3.13.18）。

---

## 输出

| 文件 | 内容 |
|---|---|
| `results/timeseries.csv` | 每个重复、每个 step 的全部宏观指标 |
| `results/summary.csv` | 每个指标的均值 / 标准差 / 样本数 |
| `results/agents_final.csv` | 最后一次重复的智能体终态（x, y, rent, wage, group…），可直接拖进 QGIS 或 Excel 做空间作图 |

---

## 实测结果（5 次重复 × 200 步）

| 情景 | 分异指数 D | 平均通勤（min） | 就业率 | 平均租金 |
|---|---|---|---|---|
| β_peer = 0（无同群偏好） | 0.11 | 15.05 | 0.80 | 1843 |
| β_peer = 3（强同群偏好） | 0.34 | 15.97 | 0.80 | 1860 |
| 同步调度（β_peer = 3） | 0.31 | 15.85 | 0.80 | 1861 |

**读法**：只改一个偏好参数，分异指数变成 3 倍，而就业率与通勤几乎不动——这是"温和偏好 → 强烈分异"的干净演示。同步调度把 D 压低约 9%，说明调度语义会系统性偏移估计值。

注意：D 随步数仍在上升（100 步约 0.27），系统尚未完全收敛，引用时必须注明步数。

---

## 模型结构（对应 `behavior_rules.md` 的规则编号）

| 模块 | 实现 | 对应规则 |
|---|---|---|
| 环境：网格 + 双就业中心 + 租金梯度 | `City` / `Cell` / `JobCenter` | — |
| 租金反馈 | `City.step_market()` | MKT-01（松弛 + 截断） |
| 求职 | `Simulation.search_job()` | EMP-01/02/03（可行域、保留工资、匹配概率） |
| 迁居 | `Simulation.maybe_relocate()` | LOC-02/03/04/05（效用、满意+惯性、抽样、搬迁成本） |
| 同群偏好 | `Household.utility()` 的 `beta_peer` 项 | LOC-06 |
| 期望更新 | `aspiration` 指数平滑 | LRN-01 |
| 调度 | `Scheduler`（async 随机置换 / sync 快照） | `scheduling.md` |
| 观测 | `Simulation.metrics()` | 分异 D、通勤、基尼、空置率 |

刻意**没做**的：企业 agent、开发商、网络、生命周期退出、真实地理数据。目的是让机制最小、可读、可拆。

---

## 代码阅读顺序

1. `Cell` / `JobCenter` / `City`（环境与租金）
2. `Household.utility()`（效用的五项，全部可解释）
3. `Simulation.search_job()` / `maybe_relocate()`（两条核心行为）
4. `Simulation.step()`（调度与执行顺序）
5. `Simulation.metrics()`（宏观指标如何从微观聚合）

全文约 430 行，无隐藏依赖。

---

## 可以拿它练什么

- **消融**：把 `beta_peer` 设为 0，看 D 掉到多少；把 `sample_size` 改成 400（全城搜索），看路径依赖是否减弱。
- **调度**：同参数跑 `--schedule sync`，比较时间序列的方差（对应 H3）。
- **尺度**：把 `--size` 从 20 改成 40、agent 数同比放大，看 D 是否随单元变细而上升（MAUP 的直观演示）。
- **参数敏感性**：写个循环扫 `--beta-peer 0 1 2 3 4`，把 `summary.csv` 拼起来画曲线。

---

## 局限（不要拿它下政策结论）

- 空间是抽象网格，不是杭州真实路网；通勤用曼哈顿距离近似。
- 没有企业侧行为，岗位数与工资外生。
- 没有住房供给响应，租金只做局部松弛。
- 未做统计校准，参数为演示取值。
- 单一组群划分（按技能中位数二分），分异指数对分组方式敏感。

要接到真实城市，按 `odd_agent_hangzhou.md` 的路线替换环境层与数据层，行为层可基本保留。