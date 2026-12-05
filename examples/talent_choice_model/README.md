# talent_choice_model — 人才空间选择的决策模型示例

纯 Python 标准库实现（无 numpy / pandas / scipy），可直接运行，用于验证 04 专项（城市经济学与人才流动）的九类决策模型，并提供可抄进主库的公式与代码结构。

---

## 快速开始

```powershell
cd examples\talent_choice_model
$env:PYTHONIOENCODING="utf-8"     # Windows 控制台中文输出需要
python run_demo.py                # 完整版，约 2–3 分钟
python run_demo.py --quick        # 冒烟测试，约 10 秒
```

输出：

- `results/report.md` — 人读的结果报告
- `results/estimates.json` — 机读的完整结果

---

## 做了什么

```
run_demo.py
├── 0. 设计诊断      单点快照 vs 实际样本的共线性对比
├── 1. L0 规则型     argmax vs 满意化（HHI / 熵）
├── 2. L1 第一级     给定居住地选就业地（工资 / 通勤 / 匹配）
├── 3. L1 第二级     给定就业地选居住地（租金 / 通勤 / 宜居度）
├── 4. L1 嵌套       核心 / 近郊 / 外围三层
├── 5. L2 重力       重力模型 vs 辐射模型
├── 6. L2 混合       随机参数 Logit（通勤厌恶异质性）
└── 7. L2 搜索       有限期 vs 无限期 McCall 保留工资
```

---

## 为什么是"两级"而不是"一次选完"

把 11 个分区的 6 个属性放进一个 MNL，先做共线诊断就会发现行不通：

| 诊断口径 | 条件数 | 说明 |
|---|---|---|
| 单点快照（所有人同一居住地） | 10 | 通勤向量人人相同，与工资相关 −0.87、与匹配 −0.76 |
| 实际样本（随机居住地） | 1.3 | 通勤获得替代方案层面的独立变异 |

单点快照下，三组完全不同的参数会给出**同一个**对数似然（−1359.8），即似然面沿一个方向完全平坦。

解决办法是拆成两次条件选择：

```
第一级  给定居住地 h，在 11 个分区中选择就业地 → 识别 工资 / 通勤 / 匹配
第二级  给定就业地 w，选择居住地               → 识别 租金 / 通勤 / 宜居度
```

两级共享同一个通勤偏好，因此互为校验。

---

## 结果摘要

六个参数（每级 3 个）在 900 个决策者/级的合成数据上，真值全部落在 95% 置信区间内：

| 参数 | 真值 | 估计 | SE | 95% CI |
|---|---|---|---|---|
| ln 小时工资 | 0.60 | 0.857 | 0.390 | [0.09, 1.62] |
| 通勤（小时） | −0.55 | −0.521 | 0.048 | [−0.62, −0.43] |
| 技能匹配 | 1.00 | 1.087 | 0.234 | [0.63, 1.55] |
| ln 月租金 | −0.45 | −0.485 | 0.115 | [−0.71, −0.26] |
| 通勤（小时） | −0.60 | −0.588 | 0.044 | [−0.67, −0.50] |
| 宜居度 | 0.70 | 0.926 | 0.344 | [0.25, 1.60] |

**注意工资系数的 SE = 0.39**：点估计偏了 43%，但这不是估计器错，是 11 个分区的数据只提供这么多信息。判断标准应是"真值在不在区间内"，不是"点估计误差多大"。

其他结论：

- 嵌套 Logit：σ 真值 0.55 → 估回 0.557。
- 混合 Logit：σ 真值 0.20 → 估回 0.077，**严重低估，结论是不要估它**（当情景参数扫描）。
- 重力模型：无固定效应的 OLS 把 β=1.45 估成 0.975（低估 33%）。
- 辐射模型：短距高估 1.48 倍、长距低估至 0.28 倍（过度局域化）。
- 满意化：同类型 agent 的 HHI 从 1.00 降到 0.17–0.25，熵从 0 升到 1.39–1.79。
- McCall：有限期（T=18）保留工资 1.55 倍均值、接受概率 0.07；同参数改无限期升到 2.1–2.4 倍。

**这些数字是合成数据的真值，检验的是"估计器对不对"，不是"杭州参数是多少"。**

---

## 文件结构

```
talent_choice_model/
├── README.md
├── choice_models.py                  # 所有模型（约 640 行）
├── run_demo.py                       # 演示流程
├── data/
│   └── hangzhou_zones_demo.csv       # 11 个分区，合成但量级对齐杭州
└── results/
    ├── report.md
    └── estimates.json
```

### choice_models.py 模块索引

| 函数 | 作用 |
|---|---|
| `read_zones` / `distance_matrix` | 数据读取与路网距离（含绕行系数 1.25） |
| `AgentType` / `Individual` / `make_population` | 人才异质性（类型 + 个体乘数） |
| `build_features` / `build_panel` | 特征构造 |
| `mnl_probs` / `mnl_loglike` / `fit_mnl` | MNL |
| `nested_logit_probs` / `nested_logit_loglike` | 嵌套 Logit |
| `mixed_logit_loglike` / `make_draws` / `inv_normal` | 混合 Logit |
| `gravity_flows` / `fit_gravity` / `radiation_flows` | 重力与辐射 |
| `mccall_finite_horizon` / `mccall_stationary` | 保留工资 |
| `satisficing_choice` | 满意化 |
| `design_diagnostics` | 共线性诊断 |
| `numerical_hessian` / `invert_matrix` / `mnl_std_errors` | 标准误 |
| `choice_shares` / `entropy` / `hhi` / `jacobi_eigenvalues` | 分布指标 |

---

## 已知局限

1. **合成数据**。`hangzhou_zones_demo.csv` 的租金、岗位、工资指数是对着杭州量级编的，不是实测。用之前必须替换。
2. **11 个分区分辨率**。工资系数 SE 0.39 已接近这个分辨率的上限。要收窄只能下沉到街道级。
3. **仅标准库**。为了免依赖，优化器是手写 Nelder–Mead，比 scipy 慢但不影响结论。
4. **不考虑均衡**。这是部分均衡的个体选择模型，没有房价的内生反馈。

---

## 与主库的关系

`run_demo.py` 不依赖 `src/`，也不应被 `src/` import——它的数据结构是 CSV 行字典，与主库的 dataclass 不同。正确用法是把公式与循环逻辑搬进 `src/agents/utility.py`（见 `docs/research/04_urban_economics_talent/implementation_notes.md`）。

---

## 相关文档

- `docs/research/04_urban_economics_talent/report.md` — 主报告
- `docs/research/04_urban_economics_talent/formula_manual.md` — 公式手册（本文实现的全部公式在此）
- `docs/research/04_urban_economics_talent/parameter_dictionary.csv` — 参数 A/B/C 分级
- `docs/research/03_classic_abm/` — 上一专项（ABM 方法论与验证）