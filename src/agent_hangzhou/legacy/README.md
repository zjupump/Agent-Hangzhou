# legacy/ —— 重构前的历史代码

> **本目录的代码未接入主链路，不参与仿真运行。**
> 保留它们是为了：① 不丢失 git 历史与既有设计意图；② 为 V2（企业生命周期、创业投资、
> 社交网络）提供可复用的数据结构与接口草案。

## 为什么整体搬到这里

Stage 0 把原先散落在 `src/agents/`、`src/environment/`、`src/interaction/`、
`src/simulation/`、`src/configuration.py` 的历史代码集中到 `src/agent_hangzhou/legacy/`，
原因有三条：

1. **让门禁可以一刀切**。`scripts/check_imports.py` 与 `scripts/check_zero_deps.py`
   只需要把 `legacy/` 列入豁免，其余目录就是干净的六层结构。
2. **避免「两套 src 并存」**。新旧代码混在同一个包里，依赖方向检查会失去意义。
3. **明确表态**。这些代码不是「以后要用的模块」，而是「待处置的历史资产」。

## 处置结论（来自 `research/A09_system_architecture/implementation_notes.md` §1.5）

| 文件 | 处置 | 理由 |
|---|---|---|
| `agents/base_agent.py` | 扩展后迁往 `agents/base.py`（Stage 1） | `restore()` 不恢复 `rng`/`memory`；`history` 每步 append 完整 state，长期线性膨胀 |
| `agents/{developer,entrepreneur,investor,student}_agent.py` | V2 改造或正式退役 | 决策全是 argmax（与「统一 logit 抽样」口径冲突）；角色与研究问题所需的人才/企业不对应；`entrepreneur` 调用了不存在的方法，靠 `hasattr` 静默跳过 |
| `environment/base_environment.py` | 改造后迁往 `env/base.py` | 无子类继承；`snapshot()` 不含状态 |
| `environment/city_environment.py` | 重写为薄壳 | 构造即连 PostGIS；`query_accessibility` 语义错误；`step()` 的动态更新从未被调度器调用 |
| `environment/dynamic_environment.py` | 改造后迁往 `env/dynamics.py` | 五个方法全是占位 |
| `environment/gis_utils.py` | 拆分：CRS 部分 → `env/crs_guard.py`，IO → `dataio/` | `convert_crs_wkt` 签名可疑；`point_distance` 未投影 |
| `environment/spatial_units.py` | 迁往 `env/types.py` | 未被任何模块使用，但数据结构可用 |
| `interaction/economy.py` | V2 拆解到 `mechanisms/market/` | `search_jobs` 无通勤/薪资/考虑集；`resolve_market_conflict` 恒返回 `resolved: True`（假实现） |
| `interaction/communication.py` | V2 迁往 `mechanisms/network/` | `broadcast` 只构造消息列表，不实际投递 |
| `simulation/simulator.py` | **重写**为 `engine/scheduler.py` | 不调用 `environment.step()`；无随机置换；无 Phase 语义 |
| `simulation/experiment_manager.py` | **重写**为 `engine/experiment.py` | 依赖 `yaml`；浅合并；无 run_id / manifest / 指纹 / 失败隔离 |
| `configuration.py` | **重写**为 `engine/scenario.py` | 无 schema 校验 |

## 已删除（Stage 0）

| 文件 | 理由 |
|---|---|
| `src/environment/transport_network.py` | 三个核心方法全是桩（`NotImplementedError` / `None` / `0`） |
| `src/environment/ISD_Interface_Specification_Doc.md` | 描述的接口与实际代码不一致（例如声称 `CityEnvironment` 会调用 `TransportNetwork` 与 `DynamicEnvironment`，实际没有） |
| `src/visualization/map_visualization.py` | 空文件 |

## 已降级

| 原路径 | 现路径 | 说明 |
|---|---|---|
| `src/environment/spatial_database.py` | `src/agent_hangzhou/dataio/etl/postgis_export.py` | 依赖 `psycopg2`/PostGIS，逐 feature `INSERT` 无批量无事务，`_load_geojson` 在文件缺失时**静默返回 `{}`**。降级为离线 ETL，不进运行路径 |
| `src/environment/spatial_calculator.py` | `src/agent_hangzhou/env/spatial_calculator.py` | **升级**而非降级：713 行、纯标准库、含 Dijkstra/A*/OD 预计算/缓存/异常体系。Stage 1 会提升为 `env/spatial.py` 并接入主链路 |

## 约定

- **不要**在新代码里 `import agent_hangzhou.legacy.*`；CI 的依赖方向检查会拦截。
- 若某个 legacy 文件在 V2 被正式重写，请**删除**这里的副本，不要留「半接入」状态。
