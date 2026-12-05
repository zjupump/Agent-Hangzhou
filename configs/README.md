# configs/

**当前状态：配置尚未迁到 TOML。**

所有默认值内联在 `src/agent_hangzhou/core/config.py` 的 `Config` dataclass 中；
8 个情景的覆盖项在 `src/agent_hangzhou/engine/scenarios.py` 的 `SCENARIOS` 中。
因此本目录暂时只放这份说明。

为什么不先放一份 YAML/TOML 占位文件：A09 要求 V0 零第三方依赖，若配置靠 PyYAML
解析就自相矛盾；Python 3.11+ 内置 `tomllib` 才是自洽选择。Task 1-4 的 TOML 化
尚未完成，与其放一份会漂移的假配置，不如明确写清现状。

**已落地的替代保障**：`python scripts/check_params.py` 每次 CI 都会比对
`research/08_agent_behavior_models/parameters.csv` 与主库 `Config` 的默认值，
存在漂移即退出码非 0。参数表不会变成「看起来严谨、实际与代码无关」的装饰品。

查看当前情景：

```bash
PYTHONPATH=src python -m agent_hangzhou scenarios
```
