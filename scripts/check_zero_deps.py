#!/usr/bin/env python3
"""核心链路零第三方依赖检查。

规则
----
``src/agent_hangzhou/`` 下除 ``legacy/`` 与 ``dataio/etl/`` 之外的所有模块，
只允许 import：

1. Python 标准库（以 ``sys.stdlib_module_names`` 为准）；
2. 本包 ``agent_hangzhou``；
3. ``viz`` 层的 ``matplotlib``（静态图，唯一的例外）。

为什么需要
----------
V0 的设计约束是「任何机器都能复现」：核心链路只用标准库，就不需要 conda-forge、
不会在 Windows 上因为 GEOS/GDAL/PROJ 装不上而无法运行。
A09 的实测教训：引入 ``mesa-geo`` 会连带 ``folium`` / ``ipyleaflet`` / ``xyzservices``
（默认 OSM 瓦片，属地图合规禁止项）——依赖树比主库许可证更值得看。

退出码：0 通过；1 存在违规。
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PKG = ROOT / "src" / "agent_hangzhou"
PKG_NAME = "agent_hangzhou"

EXEMPT_DIRS = {"legacy"}
ETL = ("dataio", "etl")
VIZ_ALLOWED = {"matplotlib"}


def module_parts(path: Path) -> list[str]:
    rel = path.relative_to(PKG).with_suffix("")
    parts = list(rel.parts)
    if parts and parts[-1] == "__init__":
        parts = parts[:-1]
    return parts


def is_exempt(parts: list[str]) -> bool:
    return bool(parts) and (parts[0] in EXEMPT_DIRS or tuple(parts[:2]) == ETL)


def top_level(name: str) -> str:
    return name.split(".")[0]


def check_file(path: Path, parts: list[str]) -> list[str]:
    problems: list[str] = []
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    is_viz = bool(parts) and parts[0] == "viz"
    for node in ast.walk(tree):
        names: list[str] = []
        if isinstance(node, ast.Import):
            names = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            names = [node.module]
        for name in names:
            top = top_level(name)
            if top in ("__future__", PKG_NAME):
                continue
            if top in sys.stdlib_module_names:
                continue
            if is_viz and top in VIZ_ALLOWED:
                continue
            rel = path.relative_to(ROOT).as_posix()
            problems.append(f"{rel}:{node.lineno} 非法第三方依赖：{name}")
    return problems


def main() -> int:
    if not PKG.is_dir():
        print(f"[check_zero_deps] 找不到包目录：{PKG}")
        return 1
    problems: list[str] = []
    checked = 0
    for path in sorted(PKG.rglob("*.py")):
        parts = module_parts(path)
        if is_exempt(parts):
            continue
        checked += 1
        problems.extend(check_file(path, parts))
    if problems:
        print(f"[check_zero_deps] 失败：{len(problems)} 处违规（检查了 {checked} 个文件）")
        for p in problems:
            print("  -", p)
        return 1
    print(f"[check_zero_deps] 通过：{checked} 个文件仅依赖标准库"
          f"（viz 层额外允许 {sorted(VIZ_ALLOWED)}）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
