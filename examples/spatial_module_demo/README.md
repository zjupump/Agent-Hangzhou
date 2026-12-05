# 空间计算模块示例（spatial_module_demo）

## 运行

在 `Agent-Hangzhou-main/` 目录下执行：

```powershell
python examples/spatial_module_demo/demo.py
```

- 仅依赖 Python 标准库，无需安装 GeoPandas / Shapely / NetworkX。
- 示例数据为合成数据：6 个 TAZ、5 个 POI、6 个岗位、6 节点小型路网，坐标围绕杭州城区（EPSG:4326）。

## 演示内容

| 步骤 | 接口 | 演示点 |
|---|---|---|
| 1 | `query_location` | 点位所属分区与本地属性 |
| 2 | `query_neighbors` | 半径 1500 m 内最近 POI，附步行时间 |
| 3 | `query_jobs` | 按分区 + 类别查询技术岗位 |
| 4 | `query_travel_time` | 路网最短路出行时间；二次调用命中缓存 |
| 5 | `query_accessibility` | 累积机会法与重力模型可达性 |
| 6 | `update_agent_location` | Agent 位置登记与前后位置记录 |
| 7 | 预计算接口 | 分区 OD 矩阵与分区可达性快照 |
| 8 | 异常处理 | 越界经纬度、非法点位分别捕获对应异常 |

## 对应文档

- 接口契约：`research/spatial-gis-accessibility/interface_design.md`
- 数据模型：`research/spatial-gis-accessibility/spatial_data_model.md`
- 性能方案：`research/spatial-gis-accessibility/performance_recommendations.md`
