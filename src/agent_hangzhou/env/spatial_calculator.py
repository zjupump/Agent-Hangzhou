# src/environment/spatial_calculator.py
# 轻量空间计算模块（SpatialCalculator）
#
# 职责：
#   - 维护城市空间图层（POI、就业岗位、住房、机构）与交通分析区（TAZ）
#   - 提供位置查询、邻域查询、岗位查询、出行时间查询、可达性查询、Agent 位置更新
#   - 提供缓存与预计算机制，避免每个 Agent 在每个时间步重复全量算路
#
# 设计约束：
#   - 核心算法仅依赖 Python 标准库（heapq、math、dataclasses、typing）；
#     若环境安装了 networkx，可在后续版本切换后端，接口签名保持不变。
#   - 内部存储/对外坐标统一为 EPSG:4326（lon, lat，十进制度）；
#     距离单位为米（m），出行时间单位为分钟（min），速度单位为 km/h。
#   - 所有公开方法对非法输入抛出明确的异常类型，调用方按需捕获。
#
# 与现有模块的关系：
#   - 本模块是 CityEnvironment 的“空间查询底座”，不承载业务规则；
#   - SpatialDatabase 负责持久化（PostGIS/文件），TransportNetwork 负责重型路网引擎；
#     本模块提供离线可测、可缓存的轻量版本，供 MVP 与单元测试使用。

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

# --------------------------------------------------------------------------- #
# 类型别名与异常定义
# --------------------------------------------------------------------------- #

Point = Tuple[float, float]  # (longitude, latitude)，EPSG:4326


class SpatialQueryError(Exception):
    """空间查询基类异常。"""


class UnknownLayerError(SpatialQueryError):
    """请求了未注册的图层。"""


class UnsupportedModeError(SpatialQueryError):
    """请求了不支持的交通方式。"""


class OutOfBoundsError(SpatialQueryError):
    """点位落在研究区边界之外，或无法匹配到任何空间单元。"""


class InvalidPointError(SpatialQueryError):
    """点位坐标非法（缺项、非数值、越界经纬度）。"""


# --------------------------------------------------------------------------- #
# 常量与默认配置
# --------------------------------------------------------------------------- #

EARTH_RADIUS_M = 6_371_000.0

# 各出行模式默认平均速度（km/h），可被 config["speeds_kmh"] 覆盖
DEFAULT_SPEEDS_KMH: Dict[str, float] = {
    "walk": 4.5,
    "bike": 12.0,
    "drive": 30.0,
    "transit": 20.0,
}

VALID_MODES = tuple(DEFAULT_SPEEDS_KMH.keys())


# --------------------------------------------------------------------------- #
# 几何工具（纯函数，便于单元测试）
# --------------------------------------------------------------------------- #

def haversine_m(a: Point, b: Point) -> float:
    """两点（经纬度）之间的大圆距离，单位米。

    注意：这是球面直线距离，不是路网距离；仅用于邻域排序与启发式估计。
    """
    lon1, lat1 = a
    lon2, lat2 = b
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    d_phi = math.radians(lat2 - lat1)
    d_lam = math.radians(lon2 - lon1)
    h = math.sin(d_phi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(d_lam / 2) ** 2
    return 2 * EARTH_RADIUS_M * math.asin(math.sqrt(h))


def _validate_point(point: Point) -> Point:
    if not isinstance(point, (tuple, list)) or len(point) != 2:
        raise InvalidPointError(f"点位必须为 (lon, lat) 二元组，收到: {point!r}")
    lon, lat = point
    if not isinstance(lon, (int, float)) or not isinstance(lat, (int, float)):
        raise InvalidPointError(f"点位坐标必须为数值，收到: {point!r}")
    if not (-180.0 <= lon <= 180.0) or not (-90.0 <= lat <= 90.0):
        raise OutOfBoundsError(f"经纬度超出合法范围: {point!r}")
    return (float(lon), float(lat))


def point_in_polygon(point: Point, polygon: List[Point]) -> bool:
    """射线法判断点是否落在多边形内（经纬度平面近似，适用于小范围研究区）。"""
    x, y = point
    inside = False
    n = len(polygon)
    j = n - 1
    for i in range(n):
        xi, yi = polygon[i]
        xj, yj = polygon[j]
        if ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / (yj - yi + 1e-12) + xi):
            inside = not inside
        j = i
    return inside


# --------------------------------------------------------------------------- #
# 数据记录结构
# --------------------------------------------------------------------------- #

@dataclass
class Zone:
    """交通分析区（TAZ）/ 行政区划单元。"""

    zone_id: str
    name: str
    polygon: List[Point]
    centroid: Point
    population: int = 0
    employment: int = 0
    attributes: Dict[str, Any] = field(default_factory=dict)


# --------------------------------------------------------------------------- #
# 主模块
# --------------------------------------------------------------------------- #

class SpatialCalculator:
    """轻量空间计算模块，供多智能体仿真环境层调用。

    参数
    ----
    config:
        - ``crs``: 坐标系标识，默认 ``EPSG:4326``（当前版本仅存储用，计算距离用 haversine）。
        - ``speeds_kmh``: 各模式速度覆盖表。
        - ``cache_size``: 出行时间/邻域缓存最大条目数，超出后按 FIFO 淘汰。
        - ``cutoff_min``: 默认可达性时间阈值（分钟）。
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None) -> None:
        self.config: Dict[str, Any] = config or {}
        self.crs: str = self.config.get("crs", "EPSG:4326")
        self.speeds_kmh: Dict[str, float] = {
            **DEFAULT_SPEEDS_KMH,
            **self.config.get("speeds_kmh", {}),
        }
        self.cache_size: int = int(self.config.get("cache_size", 10_000))
        self.default_cutoff_min: float = float(self.config.get("cutoff_min", 30.0))

        # 图层：layer_name -> list[record]
        # record: {"id", "name", "category", "position": Point, "attributes": dict}
        self.layers: Dict[str, List[Dict[str, Any]]] = {}
        self.zones: List[Zone] = []

        # 路网邻接表：node_id -> list[(neighbor_id, weight_min, attrs)]
        self._adj: Dict[str, List[Tuple[str, float, Dict[str, Any]]]] = {}
        self._node_coords: Dict[str, Point] = {}

        # Agent 位置登记：agent_id -> Point
        self.agent_locations: Dict[str, Point] = {}

        # 缓存
        self._tt_cache: Dict[Tuple[str, str, str], Dict[str, Any]] = {}
        self._neighbor_cache: Dict[Tuple[str, str, Optional[float]], List[Dict[str, Any]]] = {}
        # 预计算结果：zone_id -> 可达性指标快照
        self._zone_accessibility: Dict[str, Dict[str, Any]] = {}

    # ------------------------------------------------------------------ #
    # 数据装载（离线/初始化阶段调用）
    # ------------------------------------------------------------------ #

    def add_layer(self, layer: str, records: List[Dict[str, Any]]) -> None:
        """装载点图层（POI、岗位、住房、机构等）。

        每条 record 至少包含 ``position: (lon, lat)``；``id`` 缺省时按序号生成。
        """
        normalized: List[Dict[str, Any]] = []
        for idx, rec in enumerate(records):
            pos = _validate_point(rec["position"])
            normalized.append(
                {
                    "id": rec.get("id", f"{layer}_{idx}"),
                    "name": rec.get("name", ""),
                    "category": rec.get("category"),
                    "position": pos,
                    "attributes": rec.get("attributes", {}),
                }
            )
        self.layers[layer] = normalized

    def add_zone(self, zone: Zone) -> None:
        """登记一个交通分析区/行政分区。"""
        self.zones.append(zone)

    def add_network_edge(
        self,
        u: str,
        v: str,
        travel_time_min: float,
        mode: str = "drive",
        attributes: Optional[Dict[str, Any]] = None,
    ) -> None:
        """向路网添加一条有向边（无向路网需双向各加一次）。"""
        self._adj.setdefault(u, []).append((v, float(travel_time_min), {"mode": mode, **(attributes or {})}))

    def set_node_coord(self, node_id: str, point: Point) -> None:
        self._node_coords[node_id] = _validate_point(point)

    # ------------------------------------------------------------------ #
    # 内部工具
    # ------------------------------------------------------------------ #

    def _layer_records(self, layer: str) -> List[Dict[str, Any]]:
        if layer not in self.layers:
            raise UnknownLayerError(f"未注册的图层: {layer!r}；可用: {list(self.layers)}")
        return self.layers[layer]

    def _check_mode(self, mode: str) -> None:
        if mode not in self.speeds_kmh:
            raise UnsupportedModeError(
                f"不支持的出行方式: {mode!r}；可用: {list(self.speeds_kmh)}"
            )

    def _zone_at(self, point: Point) -> Optional[Zone]:
        for zone in self.zones:
            if point_in_polygon(point, zone.polygon):
                return zone
        return None

    def _straight_line_time_min(self, a: Point, b: Point, mode: str) -> Tuple[float, float]:
        """无路网时的直线兜底：返回 (出行时间 min, 距离 m)。"""
        distance_m = haversine_m(a, b)
        speed_kmh = self.speeds_kmh[mode]
        travel_min = distance_m / 1000.0 / speed_kmh * 60.0
        return travel_min, distance_m

    # ------------------------------------------------------------------ #
    # 公开接口 1：query_location
    # ------------------------------------------------------------------ #

    def query_location(self, point: Point) -> Dict[str, Any]:
        """查询点位所在的空间单元与本地属性。

        输入
        ----
        point: (lon, lat)，EPSG:4326。

        输出
        ----
        dict:
            - ``point``: 校验后的坐标
            - ``crs``: 坐标系标识
            - ``taz``: 所属 Zone 的 zone_id / name / 属性（无匹配时为 ``None``）
            - ``in_bounds``: 是否落在任一分区内
            - ``errors``: 告警列表（不抛异常的降级信息）
        """
        point = _validate_point(point)
        errors: List[str] = []
        zone = self._zone_at(point)
        if zone is None:
            errors.append("点位未落在任何 TAZ/行政分区内")
        return {
            "point": list(point),
            "crs": self.crs,
            "in_bounds": zone is not None,
            "taz": None
            if zone is None
            else {
                "zone_id": zone.zone_id,
                "name": zone.name,
                "population": zone.population,
                "employment": zone.employment,
                "attributes": zone.attributes,
            },
            "errors": errors,
        }

    # ------------------------------------------------------------------ #
    # 公开接口 2：query_neighbors
    # ------------------------------------------------------------------ #

    def query_neighbors(
        self,
        point: Point,
        layer: str = "poi",
        k: Optional[int] = 5,
        radius_m: Optional[float] = None,
        mode: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """查询点位周边要素，按距离（米）升序返回。

        参数
        ----
        point: 参考点 (lon, lat)。
        layer: 目标图层名。
        k: 返回最近的 k 条；与 ``radius_m`` 同时给出时先按半径过滤再取 k。
        radius_m: 搜索半径（米）；``None`` 表示不设半径限制。
        mode: 若指定，则在结果中附加各要素的路网/直线出行时间估计。

        返回
        ----
        list[dict]：每条含 ``id/name/category/position/distance_m``；
        若给定 ``mode``，附加 ``travel_time_min`` 与 ``method``。
        """
        point = _validate_point(point)
        records = self._layer_records(layer)
        if mode is not None:
            self._check_mode(mode)

        cache_key = (layer, f"{point[0]:.6f},{point[1]:.6f}", radius_m)
        if cache_key in self._neighbor_cache:
            candidates = self._neighbor_cache[cache_key]
        else:
            candidates = []
            for rec in records:
                dist_m = haversine_m(point, rec["position"])
                if radius_m is not None and dist_m > radius_m:
                    continue
                candidates.append({**rec, "distance_m": round(dist_m, 3)})
            candidates.sort(key=lambda r: r["distance_m"])
            self._neighbor_cache[cache_key] = candidates
            self._evict(self._neighbor_cache)

        results = candidates[:k] if k is not None else candidates
        results = [dict(r) for r in results]

        if mode is not None:
            for rec in results:
                tt = self.query_travel_time(point, rec["position"], mode=mode)
                rec["travel_time_min"] = tt["travel_time_min"]
                rec["method"] = tt["method"]
        return results

    # ------------------------------------------------------------------ #
    # 公开接口 3：query_jobs
    # ------------------------------------------------------------------ #

    def query_jobs(
        self,
        location: Any,
        category: Optional[str] = None,
        k: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """查询可就业岗位。

        参数
        ----
        location: 可以是 ``(lon, lat)`` 点位，也可以是 TAZ zone_id 字符串；
            点位时返回该点所在分区内的岗位。
        category: 岗位类别过滤（可选）。
        k: 最多返回条数（可选）。

        返回
        ----
        list[dict]：岗位记录，含 ``id/name/category/position/attributes``。
        """
        records = self._layer_records("jobs")

        # 解析 location 到目标 zone_id
        zone_id: Optional[str] = None
        if isinstance(location, str):
            zone_id = location
        elif isinstance(location, (tuple, list)):
            zone = self._zone_at(_validate_point(location))
            zone_id = None if zone is None else zone.zone_id
        else:
            raise InvalidPointError("query_jobs 的 location 必须为点位或 zone_id 字符串")

        results: List[Dict[str, Any]] = []
        for rec in records:
            if category is not None and rec["category"] != category:
                continue
            if zone_id is not None:
                zone = self._zone_at(rec["position"])
                if zone is None or zone.zone_id != zone_id:
                    continue
            results.append(rec)

        if k is not None:
            results = results[:k]
        return [dict(r) for r in results]

    # ------------------------------------------------------------------ #
    # 路径与出行时间
    # ------------------------------------------------------------------ #

    def _nearest_node(self, point: Point) -> Optional[str]:
        if not self._node_coords:
            return None
        return min(
            self._node_coords,
            key=lambda n: haversine_m(point, self._node_coords[n]),
        )

    def _dijkstra(self, src: str, dst: str) -> Tuple[float, List[str]]:
        """标准 Dijkstra，返回 (最短时间 min, 节点路径)。"""
        if src == dst:
            return 0.0, [src]
        dist: Dict[str, float] = {src: 0.0}
        prev: Dict[str, Optional[str]] = {}
        pq: List[Tuple[float, str]] = [(0.0, src)]
        visited = set()
        while pq:
            d, u = heapq.heappop(pq)
            if u in visited:
                continue
            visited.add(u)
            if u == dst:
                break
            for v, w, _ in self._adj.get(u, []):
                nd = d + w
                if nd < dist.get(v, math.inf):
                    dist[v] = nd
                    prev[v] = u
                    heapq.heappush(pq, (nd, v))
        if dst not in dist:
            return math.inf, []
        # 回溯路径
        path: List[str] = []
        cur: Optional[str] = dst
        while cur is not None:
            path.append(cur)
            cur = prev.get(cur)
        path.reverse()
        return dist[dst], path

    def _astar(self, src: str, dst: str) -> Tuple[float, List[str]]:
        """A* 搜索；启发式取直线距离折算的时间下界（可采纳，保证最优）。"""
        if src == dst:
            return 0.0, [src]

        def h(node: str) -> float:
            if node not in self._node_coords or dst not in self._node_coords:
                return 0.0
            dist_m = haversine_m(self._node_coords[node], self._node_coords[dst])
            speed = max(self.speeds_kmh.values())
            return dist_m / 1000.0 / speed * 60.0

        g: Dict[str, float] = {src: 0.0}
        prev: Dict[str, Optional[str]] = {}
        open_set: List[Tuple[float, str]] = [(h(src), src)]
        visited = set()
        while open_set:
            _, u = heapq.heappop(open_set)
            if u in visited:
                continue
            visited.add(u)
            if u == dst:
                break
            for v, w, _ in self._adj.get(u, []):
                ng = g[u] + w
                if ng < g.get(v, math.inf):
                    g[v] = ng
                    prev[v] = u
                    heapq.heappush(open_set, (ng + h(v), v))
        if dst not in g:
            return math.inf, []
        path: List[str] = []
        cur: Optional[str] = dst
        while cur is not None:
            path.append(cur)
            cur = prev.get(cur)
        path.reverse()
        return g[dst], path

    # ------------------------------------------------------------------ #
    # 公开接口 4：query_travel_time
    # ------------------------------------------------------------------ #

    def query_travel_time(
        self,
        origin: Point,
        destination: Point,
        mode: str = "walk",
        algorithm: str = "dijkstra",
    ) -> Dict[str, Any]:
        """估计两点间出行时间。

        输入
        ----
        origin / destination: (lon, lat)，EPSG:4326。
        mode: ``walk | bike | drive | transit``。
        algorithm: 路网可用时的算法，``dijkstra``（默认）或 ``astar``。

        输出
        ----
        dict:
            - ``travel_time_min``: 出行时间（分钟）；不可达时为 ``None``
            - ``distance_m``: 距离（米；路网模式下为路径里程，兜底模式为直线距离）
            - ``path``: 路网节点序列（兜底时为空列表）
            - ``method``: ``network`` 或 ``straight_line_fallback``
            - ``mode``: 出行方式
            - ``cached``: 结果是否来自缓存
        """
        origin = _validate_point(origin)
        destination = _validate_point(destination)
        self._check_mode(mode)

        o_key = f"{origin[0]:.6f},{origin[1]:.6f}"
        d_key = f"{destination[0]:.6f},{destination[1]:.6f}"
        cache_key = (o_key, d_key, mode)
        if cache_key in self._tt_cache:
            result = dict(self._tt_cache[cache_key])
            result["cached"] = True
            return result

        result: Dict[str, Any] = {
            "origin": list(origin),
            "destination": list(destination),
            "mode": mode,
            "travel_time_min": None,
            "distance_m": None,
            "path": [],
            "method": "straight_line_fallback",
            "cached": False,
        }

        src_node = self._nearest_node(origin)
        dst_node = self._nearest_node(destination)

        if src_node is not None and dst_node is not None and self._adj:
            if algorithm == "astar":
                cost, path = self._astar(src_node, dst_node)
            else:
                cost, path = self._dijkstra(src_node, dst_node)
            if math.isfinite(cost):
                result.update(
                    {
                        "travel_time_min": round(cost, 3),
                        "path": path,
                        "method": "network",
                    }
                )
                # 路径里程：逐边直线距离求和（轻量近似；精确里程可由路网几何给出）
                result["distance_m"] = round(
                    self._path_distance_m(path), 3
                )
                self._cache_tt(cache_key, result)
                return result

        # 兜底：直线距离 / 模式速度
        travel_min, distance_m = self._straight_line_time_min(origin, destination, mode)
        result.update(
            {
                "travel_time_min": round(travel_min, 3),
                "distance_m": round(distance_m, 3),
            }
        )
        self._cache_tt(cache_key, result)
        return result

    def _path_distance_m(self, path: List[str]) -> float:
        total = 0.0
        for a, b in zip(path, path[1:]):
            if a in self._node_coords and b in self._node_coords:
                total += haversine_m(self._node_coords[a], self._node_coords[b])
        return total

    def _cache_tt(self, key: Tuple[str, str, str], result: Dict[str, Any]) -> None:
        self._tt_cache[key] = dict(result)
        self._evict(self._tt_cache)

    # ------------------------------------------------------------------ #
    # 公开接口 5：query_accessibility
    # ------------------------------------------------------------------ #

    def query_accessibility(
        self,
        position: Point,
        mode: str = "walk",
        cutoff_min: Optional[float] = None,
        target_layer: str = "jobs",
        method: str = "cumulative_opportunity",
    ) -> Dict[str, Any]:
        """计算点位可达性指标。

        参数
        ----
        position: 起点 (lon, lat)。
        mode: 出行方式。
        cutoff_min: 时间阈值（分钟），默认取配置。
        target_layer: 可达的目标要素图层（如 ``jobs``、``poi``）。
        method:
            - ``cumulative_opportunity``: 累积机会法，统计阈值内可达目标数。
            - ``gravity``: 重力模型，按距离衰减求和 ``W_j * exp(-beta * t_ij)``。
            - ``network_cutoff``: 网络截止区内可达要素集合（BFS/最短路阈值）。

        返回
        ----
        dict: 指标名、数值、可达目标清单摘要、所用参数。
        """
        position = _validate_point(position)
        self._check_mode(mode)
        cutoff = self.default_cutoff_min if cutoff_min is None else float(cutoff_min)
        targets = self._layer_records(target_layer)

        reachable: List[Dict[str, Any]] = []
        gravity_score = 0.0
        beta = float(self.config.get("gravity_beta", 0.1))

        for target in targets:
            tt = self.query_travel_time(position, target["position"], mode=mode)
            t_min = tt["travel_time_min"]
            if t_min is None:
                continue
            if method == "cumulative_opportunity" and t_min <= cutoff:
                reachable.append({"id": target["id"], "travel_time_min": t_min})
            elif method == "network_cutoff" and t_min <= cutoff:
                reachable.append({"id": target["id"], "travel_time_min": t_min})
            elif method == "gravity":
                weight = float(target.get("attributes", {}).get("weight", 1.0))
                gravity_score += weight * math.exp(-beta * t_min)

        result: Dict[str, Any] = {
            "position": list(position),
            "mode": mode,
            "cutoff_min": cutoff,
            "target_layer": target_layer,
            "method": method,
            "reachable_count": len(reachable),
            "reachable_targets": reachable,
        }
        if method == "gravity":
            result["gravity_score"] = round(gravity_score, 4)
        return result

    # ------------------------------------------------------------------ #
    # 公开接口 6：update_agent_location
    # ------------------------------------------------------------------ #

    def update_agent_location(self, agent_id: str, point: Point) -> Dict[str, Any]:
        """登记/更新 Agent 的当前位置。

        参数
        ----
        agent_id: Agent 唯一标识。
        point: 新位置 (lon, lat)。

        返回
        ----
        dict: ``agent_id``、``previous``、``current``、``crs``。
        """
        point = _validate_point(point)
        previous = self.agent_locations.get(agent_id)
        self.agent_locations[agent_id] = point
        # Agent 批量迁移后，分区级可达性快照可能失效；由环境层调用
        # ``invalidate_zone_accessibility()`` 显式失效，此处不自动清空全量缓存。
        return {
            "agent_id": agent_id,
            "previous": list(previous) if previous is not None else None,
            "current": list(point),
            "crs": self.crs,
        }

    # ------------------------------------------------------------------ #
    # 预计算与缓存管理
    # ------------------------------------------------------------------ #

    def precompute_zone_od_matrix(self) -> Dict[Tuple[str, str], float]:
        """预计算各 TAZ 质心之间的出行时间（默认驾车）。

        返回
        ----
        dict: ``(origin_zone_id, destination_zone_id) -> travel_time_min``。
        结果同时缓存到内部，供后续 zone 级查询复用。
        """
        od: Dict[Tuple[str, str], float] = {}
        centroids = {z.zone_id: z.centroid for z in self.zones}
        for o_id, o_pt in centroids.items():
            for d_id, d_pt in centroids.items():
                tt = self.query_travel_time(o_pt, d_pt, mode="drive")
                od[(o_id, d_id)] = tt["travel_time_min"]
        return od

    def precompute_zone_accessibility(self, mode: str = "walk") -> Dict[str, Dict[str, Any]]:
        """离线预计算每个 TAZ 质心的可达性快照，避免仿真中逐 Agent 重复计算。"""
        for zone in self.zones:
            self._zone_accessibility[zone.zone_id] = self.query_accessibility(
                zone.centroid, mode=mode
            )
        return dict(self._zone_accessibility)

    def zone_accessibility_snapshot(self, zone_id: str) -> Dict[str, Any]:
        """读取分区可达性快照；未预计算时实时计算并回填。"""
        if zone_id not in self._zone_accessibility:
            zone = next((z for z in self.zones if z.zone_id == zone_id), None)
            if zone is None:
                raise OutOfBoundsError(f"未知分区: {zone_id!r}")
            self._zone_accessibility[zone_id] = self.query_accessibility(zone.centroid)
        return dict(self._zone_accessibility[zone_id])

    def invalidate_zone_accessibility(self) -> None:
        """路网供给、岗位分布或人口发生变化后调用，清空分区可达性快照。"""
        self._zone_accessibility.clear()

    def clear_travel_time_cache(self) -> None:
        self._tt_cache.clear()
        self._neighbor_cache.clear()

    def _evict(self, cache: Dict[Any, Any]) -> None:
        """FIFO 淘汰：缓存条目超过上限时删除最早插入的条目。"""
        while len(cache) > self.cache_size:
            oldest = next(iter(cache))
            del cache[oldest]
