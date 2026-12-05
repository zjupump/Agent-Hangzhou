from __future__ import annotations
"""合成城市：8 个虚构分区、OD 可达性、租金与吸引力。

Stage 1 行为保持抽取：A08 ``mvp_loop.py`` L238–L346。
声明：本模块数据全部为合成示例，不是杭州真实数据。
"""
import math
import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from ..core.config import Config
from ..core.kernel import COMMUTE_MAX_MIN, DEFAULT_UNIT_AREA_M2, rent_per_m2_to_unit

@dataclass
class Zone:
    zone_id: str
    name: str
    x_km: float
    y_km: float
    base_rent: float          # 元/月（整套）—— 外生
    rent: float               # 元/月 —— 内生（租金模块唯一写入）
    amenity: float            # [0,1] —— 外生
    housing_capacity: int     # 户 —— 外生（MVP 固定）
    occupants: set = field(default_factory=set)      # 迁移模块唯一写入
    jobs_count: int = 0       # 汇总模块唯一写入
    open_jobs_count: int = 0
    talent_count: int = 0
    firm_count: int = 0
    accessibility: float = 0.0     # 可达性模块唯一写入
    attractiveness: float = 0.0    # 吸引力模块唯一写入
    peer_share: float = 0.0

    @property
    def occupancy(self) -> float:
        return len(self.occupants) / self.housing_capacity if self.housing_capacity else 0.0

    @property
    def rent_ratio(self) -> float:
        return self.rent / self.base_rent if self.base_rent else 0.0


class City:
    """城市环境：分区 + OD 矩阵 + 政策参数。"""

    def __init__(self, cfg: Config, rng: random.Random):
        self.cfg = cfg
        self.zones: Dict[str, Zone] = {}
        self.zone_ids: List[str] = []
        self._build_zones(rng)
        self.travel_time: Dict[Tuple[str, str], float] = {}
        self.distance_km: Dict[Tuple[str, str], float] = {}
        self._build_od()
        self.policy: Dict[str, float] = {
            "subsidy_bachelor": cfg.subsidy_bachelor,
            "subsidy_master": cfg.subsidy_master,
            "subsidy_doctor": cfg.subsidy_doctor,
            "rent_subsidy_year": cfg.rent_subsidy_year,
        }
        self.snapshot: Dict[str, Dict[str, float]] = {}

    # ---- 合成 4×2 网格城市，y 方向中线为「江」 ----
    def _build_zones(self, rng: random.Random) -> None:
        cfg = self.cfg
        nx = cfg.n_zones // 2
        ny = 2
        cell_km = 8.0
        # 核心区在左下（示意），租金与便利度随到核心距离衰减
        core = (0.0, 0.0)
        total_cap = int(cfg.n_talents * 1.35)
        idx = 0
        raw = []
        for iy in range(ny):
            for ix in range(nx):
                idx += 1
                zid = f"Z{idx:02d}"
                x, y = ix * cell_km, iy * cell_km
                d = math.hypot(x - core[0], y - core[1])
                rent_m2 = 20.0 + 45.0 * math.exp(-d / 5.0) + rng.uniform(-2, 2)
                amenity = min(1.0, max(0.05, 0.85 * math.exp(-d / 7.0) + rng.uniform(-0.05, 0.05)))
                weight = math.exp(-d / 20.0)
                raw.append((zid, x, y, rent_m2, amenity, weight))
        wsum = sum(r[5] for r in raw)
        for zid, x, y, rent_m2, amenity, weight in raw:
            cap = max(20, int(total_cap * weight / wsum))
            base_rent = rent_per_m2_to_unit(rent_m2, DEFAULT_UNIT_AREA_M2)
            self.zones[zid] = Zone(
                zone_id=zid, name=f"zone-{zid}", x_km=x, y_km=y,
                base_rent=base_rent, rent=base_rent, amenity=amenity,
                housing_capacity=cap,
            )
            self.zone_ids.append(zid)
        self.zone_ids.sort()

    def _build_od(self) -> None:
        cfg = self.cfg
        ny = 2
        for a in self.zone_ids:
            for b in self.zone_ids:
                za, zb = self.zones[a], self.zones[b]
                d = math.hypot(za.x_km - zb.x_km, za.y_km - zb.y_km)
                t = d / cfg.commute_speed_kmh * 60.0 + cfg.access_min
                # 跨「江」附加时间（y 分属两侧）
                if (za.y_km > 0) != (zb.y_km > 0):
                    t += cfg.river_penalty_min
                self.distance_km[(a, b)] = d
                self.travel_time[(a, b)] = min(COMMUTE_MAX_MIN, t)

    def t(self, a: str, b: str) -> float:
        return self.travel_time[(a, b)]

    def d(self, a: str, b: str) -> float:
        return self.distance_km[(a, b)]

    @property
    def diameter_km(self) -> float:
        return max(self.distance_km.values()) or 1.0


# ============================================================================
# 3. Agent
# ============================================================================

