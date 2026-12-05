"""可运行的小型空间计算模块示例。

运行方式（在 Agent-Hangzhou-main 目录下）::

    python examples/spatial_module_demo/demo

仅依赖 Python 标准库，不需要安装 GeoPandas / Shapely / NetworkX。

示例数据为合成数据：6 个 TAZ、若干 POI 与岗位、一张小型路网，
坐标围绕杭州城区（EPSG:4326，经纬度）。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

# 把仓库根目录（Agent-Hangzhou-main/）加入 sys.path，便于直接 import src 包
REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from src.agent_hangzhou.env.spatial_calculator import (  # noqa: E402
    SpatialCalculator,
    Zone,
    SpatialQueryError,
)


# --------------------------------------------------------------------------- #
# 合成数据
# --------------------------------------------------------------------------- #

# 每个分区是一个小矩形多边形 + 质心
ZONES = [
    Zone("taz_01", "西湖文教",
         [(120.100, 30.260), (120.120, 30.260), (120.120, 30.280), (120.100, 30.280)],
         (120.110, 30.270), population=12_000, employment=4_500),
    Zone("taz_02", "武林商圈",
         [(120.120, 30.260), (120.140, 30.260), (120.140, 30.280), (120.120, 30.280)],
         (120.130, 30.270), population=9_800, employment=8_200),
    Zone("taz_03", "钱江新城",
         [(120.140, 30.260), (120.160, 30.260), (120.160, 30.280), (120.140, 30.280)],
         (120.150, 30.270), population=7_600, employment=9_100),
    Zone("taz_04", "滨江高新区",
         [(120.120, 30.240), (120.140, 30.240), (120.140, 30.260), (120.120, 30.260)],
         (120.130, 30.250), population=11_200, employment=7_600),
    Zone("taz_05", "城东新城",
         [(120.160, 30.260), (120.180, 30.260), (120.180, 30.280), (120.160, 30.280)],
         (120.170, 30.270), population=8_400, employment=3_900),
    Zone("taz_06", "拱墅北",
         [(120.100, 30.280), (120.120, 30.280), (120.120, 30.300), (120.100, 30.300)],
         (120.110, 30.290), population=10_500, employment=2_800),
]

POIS = [
    {"id": "poi_hz01", "name": "市民中心", "category": "gov", "position": (120.151, 30.271)},
    {"id": "poi_hz02", "name": "西湖文化广场", "category": "culture", "position": (120.118, 30.274)},
    {"id": "poi_hz03", "name": "浙江大学玉泉", "category": "university", "position": (120.108, 30.277)},
    {"id": "poi_hz04", "name": "滨江区医院", "category": "health", "position": (120.131, 30.251)},
    {"id": "poi_hz05", "name": "火车东站", "category": "transit", "position": (120.172, 30.266)},
]

JOBS = [
    {"id": "job_01", "name": "算法工程师", "category": "tech", "position": (120.150, 30.270),
     "attributes": {"weight": 1.2, "salary_k": 35}},
    {"id": "job_02", "name": "前端开发", "category": "tech", "position": (120.130, 30.250),
     "attributes": {"weight": 1.0, "salary_k": 28}},
    {"id": "job_03", "name": "产品经理", "category": "product", "position": (120.130, 30.270),
     "attributes": {"weight": 1.1, "salary_k": 30}},
    {"id": "job_04", "name": "金融分析师", "category": "finance", "position": (120.130, 30.270),
     "attributes": {"weight": 1.0, "salary_k": 32}},
    {"id": "job_05", "name": "运营专员", "category": "ops", "position": (120.170, 30.270),
     "attributes": {"weight": 0.8, "salary_k": 18}},
    {"id": "job_06", "name": "GIS 工程师", "category": "tech", "position": (120.130, 30.250),
     "attributes": {"weight": 1.1, "salary_k": 26}},
]

# 路网：节点坐标 + 有向边（通行时间 min）
NODES = {
    "n1": (120.110, 30.270),
    "n2": (120.130, 30.270),
    "n3": (120.150, 30.270),
    "n4": (120.170, 30.270),
    "n5": (120.130, 30.250),
    "n6": (120.110, 30.290),
}

EDGES = [
    ("n1", "n2", 6.0), ("n2", "n1", 6.0),
    ("n2", "n3", 7.0), ("n3", "n2", 7.0),
    ("n3", "n4", 5.0), ("n4", "n3", 5.0),
    ("n2", "n5", 8.0), ("n5", "n2", 8.0),
    ("n1", "n6", 7.0), ("n6", "n1", 7.0),
]


def build_calculator() -> SpatialCalculator:
    calc = SpatialCalculator(config={"crs": "EPSG:4326", "cache_size": 1_000})
    for zone in ZONES:
        calc.add_zone(zone)
    calc.add_layer("poi", POIS)
    calc.add_layer("jobs", JOBS)

    for node_id, coord in NODES.items():
        calc.set_node_coord(node_id, coord)
    for u, v, t in EDGES:
        calc.add_network_edge(u, v, t, mode="drive")
    return calc


def main() -> None:
    calc = build_calculator()

    demo_point = (120.112, 30.272)  # 西湖文教附近

    print("=" * 70)
    print("1. query_location —— 点位所属分区与本地属性")
    print("=" * 70)
    print(json.dumps(calc.query_location(demo_point), ensure_ascii=False, indent=2))

    print("=" * 70)
    print("2. query_neighbors —— 周边 POI（半径 1500 m，取 3 个，步行时间）")
    print("=" * 70)
    neighbors = calc.query_neighbors(demo_point, layer="poi", k=3, radius_m=1500.0, mode="walk")
    print(json.dumps(neighbors, ensure_ascii=False, indent=2))

    print("=" * 70)
    print("3. query_jobs —— 按分区查询技术岗位")
    print("=" * 70)
    jobs = calc.query_jobs("taz_04", category="tech")
    print(json.dumps(jobs, ensure_ascii=False, indent=2))

    print("=" * 70)
    print("4. query_travel_time —— 两点出行时间（首次计算）")
    print("=" * 70)
    tt1 = calc.query_travel_time(demo_point, (120.150, 30.270), mode="drive")
    print(json.dumps(tt1, ensure_ascii=False, indent=2))

    print("=" * 70)
    print("4b. query_travel_time —— 同一起终点再次调用（应命中缓存 cached=True）")
    print("=" * 70)
    tt2 = calc.query_travel_time(demo_point, (120.150, 30.270), mode="drive")
    print(json.dumps(tt2, ensure_ascii=False, indent=2))

    print("=" * 70)
    print("5. query_accessibility —— 累积机会法 / 重力模型可达性")
    print("=" * 70)
    cum = calc.query_accessibility(demo_point, mode="walk", cutoff_min=30, method="cumulative_opportunity")
    print("[cumulative_opportunity]", json.dumps(cum, ensure_ascii=False, indent=2))
    grav = calc.query_accessibility(demo_point, mode="walk", method="gravity")
    print("[gravity]", json.dumps(grav, ensure_ascii=False, indent=2))

    print("=" * 70)
    print("6. update_agent_location —— 更新 Agent 位置")
    print("=" * 70)
    moved = calc.update_agent_location("agent_demo_001", (120.130, 30.250))
    print(json.dumps(moved, ensure_ascii=False, indent=2))

    print("=" * 70)
    print("7. 预计算：分区 OD 矩阵与分区可达性快照")
    print("=" * 70)
    od = calc.precompute_zone_od_matrix()
    print("OD 矩阵条目数:", len(od))
    snapshot = calc.precompute_zone_accessibility(mode="walk")
    print("分区可达性快照:", json.dumps(snapshot, ensure_ascii=False, indent=2))

    # 异常处理示例
    print("=" * 70)
    print("8. 异常情况演示")
    print("=" * 70)
    for bad_point in [(200.0, 30.0), None]:
        try:
            calc.query_location(bad_point)
        except SpatialQueryError as exc:
            print(f"捕获 {type(exc).__name__}: {exc}")

    # 简单断言，保证示例结果自洽
    assert tt1["travel_time_min"] is not None
    assert tt2["cached"] is True, "第二次相同查询应命中缓存"
    assert cum["reachable_count"] >= 0
    print("\n全部示例运行通过。")


if __name__ == "__main__":
    main()
