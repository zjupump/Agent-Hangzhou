# Agent-Hangzhou

一个城市空间多智能体仿真命令行原型：在合成城市中，让人才选择岗位与居住地，企业招聘并调整岗位，观察就业、通勤和住房指标随时间变化。

**边界：城市、人口和参数均为合成或假设值；未以杭州数据校准或验证。输出只用于演示模型机制，不能用于预测杭州或判断政策的现实效果。当前不调用大模型，也没有可运行的地图前端。**

## 示例结果

![合成城市基准情景与关闭租金反馈的对照](examples/showcase/scenario_comparison.svg)

上图来自当前代码的合成示例：200 名人才、16 家企业、18 期、3 个配对种子，曲线为每期跨种子均值。两个情景仅将 `rent_feedback` 设为开启或关闭；这里没有置信区间，不能据此判断现实政策效果。完整逐期数据和每次运行的配置、指纹见 [`examples/showcase/`](examples/showcase/)；这是展示用途的小样本，不是经过校准的研究结果。

运行以下命令可在新目录生成自己的副本（目录必须尚不存在）：

```powershell
python scripts/make_showcase.py runs/my-showcase
```

## 模拟闭环

每个周期，企业根据自身状态调整岗位；人才基于工资、匹配、通勤和住房条件求职或考虑迁居；企业筛选、人才选择并结算匹配与搬迁；城市更新租金和可达性等状态，再记录指标。主体状态及住房、岗位容量等约束在初始化和每期结束时检查。

## 五分钟运行（Windows PowerShell）

需要 Python 3.11 或更高版本，无需第三方库。在本目录打开 PowerShell：

```powershell
$env:PYTHONPATH = "src"
python -m agent_hangzhou scenarios
python -m agent_hangzhou experiment --scenario base --steps 12 --reps 2 --seed 20261204 --out runs
```

终端会显示输出目录及指纹。`manifest.json` 记录配置、种子、Python 版本、源代码哈希、Git 状态和结果指纹；情景子目录包含 `timeseries.csv`（每期指标）、`summary.csv`（预热期后的汇总）及最终人才、企业和分区状态。输出目录非空时会拒绝覆盖；重新运行请更换 `--out` 路径。默认前 6 期为预热期，`--steps` 不超过 6 时汇总表没有数据。

例如运行对照情景：

```powershell
python -m agent_hangzhou experiment --scenario no_rent_feedback --steps 12 --reps 2 --seed 20261204 --out runs
```

这是关闭模型内部租金反馈，与 `base` 的同种子对照；结果只是合成城市中的机制演示。实验的代码、配置和种子须一并保存，不能把数字解释为现实政策影响。

## 验证

```powershell
$env:PYTHONPATH = "src"
python -m unittest discover -s tests -t .
python scripts/verify_repro_v2.py
python scripts/check_imports.py
python scripts/check_zero_deps.py
```

重复性脚本对 8 个情景各运行两次，比较同一 Python 环境中每期指标与终态指纹；这不证明跨 Python 版本或其他平台逐位一致，也不证明模型符合现实。GitHub Actions 配置了测试，但本地通过不代表远程 CI 已运行。

## 模型版本和现状

当前引擎标记为 `v2-correctness-in-progress`。已修复初始化住房容量登记、关闭岗位的容量统计和延迟接受诊断消耗人才随机源；企业筛选和 offer 随机数按交互派生，企业阶段随机数按企业派生，岗位 ID 按企业分配。初始岗位总数按设定比例分配，初始状态也执行不变量检查。



## 资料入口

- `src/agent_hangzhou/`：仿真引擎、合成城市、行为规则、指标与命令行。
- `tests/`：原有模型断言及 v2 修复的回归测试。

代码许可见 `LICENSE`；第三方数据及参考资料应分别核查其许可。
