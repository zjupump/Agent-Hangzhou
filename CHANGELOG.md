# Changelog

所有值得注意的变更都会写在这里。格式参考 Keep a Changelog；
版本号对应**引擎行为版本**，不是功能版本号。

## [v1] — Stage 1 行为保持迁移（2026-12-05）

**行为变化：无。** 同一情景、同一种子的指纹与逐期指标严格相等。
证据见 `docs/migration_v1.md`。

### Added

- `src/agent_hangzhou/` 五层主链路：`core` / `env` / `mechanisms` / `engine` / `cli`。
- `python -m agent_hangzhou {run,scenarios,verify-repro}`，仅标准库即可运行。
- `tests/golden/v1/`：8 个情景的冻结指纹与 `comparison.csv`。
- `scripts/verify_repro.py`：新旧引擎逐期严格比对 + golden 逐字节比对。
- `src/agent_hangzhou/mvp_compat.py`：让 A08 的 41 项测试原样跑在新引擎上。
- `engine/invariants.py`：不变量 I1–I10 集中实现，`Simulation.assert_invariants()` 委托调用。
- `engine/diagnostics.py`：七类必报诊断量清单与缺失/非有限校验。
- `engine/experiment.py`：`run_id`（含 config_hash）、`manifest.json`、批量执行、拒绝覆盖。
- `cli experiment` 子命令与 `scripts/check_params.py`（参数表 ↔ 主库 Config 零漂移）。
- CI `repro` job：每次 push / PR 跑 8 情景 × 1 种子等价性校验；架构 job 增加参数门禁。

### Changed

- `Config` / `Simulation` / `deferred_acceptance` 等从单一脚本迁入分层模块；
  字段名、公式、随机源消费顺序、遍历顺序均未改。
- `README.md` 从「主库不可运行」更新为「可运行且行为保持」，并明确 8 个缺陷仍在。

### Fixed（harness 层，非模型机制）

- `cli.py`：`steps <= burn_in` 时汇总打印不再抛 `ZeroDivisionError`。
  只影响 CLI 摘要；仿真、指标、指纹与结果文件不变。

### Not done（Stage 1 遗留）

- `Config` 未迁到 TOML（但 `check_params.py` 已保证参数表零漂移）。
- registry / logger / evaluation / 数据契约 / CRS 守卫尚未独立成模块。
- Hypothesis 属性测试未引入；`docs/ODD+D.md` 未编写。

> **v2 预告**：Stage 2 修复 A10 的 8 个缺陷时，指纹**必然改变**。
> 届时会新建 `tests/golden/v2/`，并在此写清哪些历史结果失效。

## [Stage 0] — 仓库治理（2026-12-05）

- 新增 `.gitignore` / `LICENSE`（MIT）/ `pyproject.toml`（`dependencies = []`）/ `Makefile`。
- 新增三条门禁：依赖方向、核心链路零第三方依赖、禁止空文件入库。
- 删除 13 个 1 字节占位文件与 3 个桩/失效模块；历史代码隔离到 `legacy/`。
- 13 个专项研究交付（6.9 MB）首次纳入版本控制。
