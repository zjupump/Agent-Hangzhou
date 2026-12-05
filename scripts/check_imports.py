#!/usr/bin/env python3
"""依赖方向检查：下层不得 import 上层；主链路不得 import legacy 与离线 ETL。

分层（自下而上，index 递增）::

    core → dataio → env → agents → mechanisms → engine → viz → cli

规则
----
1. 任何模块不得 import **index 更大**的层（只允许自下而上依赖）。
2. ``legacy/`` 与 ``dataio/etl/`` 是豁免区：它们**不能被**主链路 import，
   自身也不受分层约束（历史代码与离线工具）。
3. 包根 ``__init__.py`` 可以 import 任意下层，但不得 import ``legacy``。

为什么需要
----------
「下层 import 上层」不会报错，只会慢慢把架构变成一团循环依赖，最后谁也重构不动。
A09 的结论是：架构约束靠 CI 强制，不靠自觉。

退出码：0 通过；1 存在违规。
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PKG = ROOT / "src" / "agent_hangzhou"
PKG_NAME = "agent_hangzhou"

LAYERS = ["core", "dataio", "env", "agents", "mechanisms", "engine", "viz", "cli"]
LAYER_INDEX = {name: i for i, name in enumerate(LAYERS)}
EXEMPT = {"legacy"}
ETL = ("dataio", "etl")


def module_parts(path: Path) -> list[str]:
    """文件路径 → 包内模块路径（不含 ``agent_hangzhou`` 前缀）。"""
    rel = path.relative_to(PKG).with_suffix("")
    parts = list(rel.parts)
    if parts and parts[-1] == "__init__":
        parts = parts[:-1]
    return parts


def is_exempt(parts: list[str]) -> bool:
    return bool(parts) and (parts[0] in EXEMPT or tuple(parts[:2]) == ETL)


def layer_index(parts: list[str]) -> int | None:
    for p in parts:
        if p in LAYER_INDEX:
            return LAYER_INDEX[p]
    return None


def resolve_target(node: ast.ImportFrom, own: list[str]) -> list[str] | None:
    """把 import 语句解析成包内目标模块路径；非包内目标返回 None。"""
    if node.level and node.level > 0:
        base = own[:]                      # own 已去掉文件名，剩包路径
        up = node.level - 1
        if up > len(base):
            return None
        base = base[: len(base) - up] if up else base
        if node.module:
            base = base + node.module.split(".")
        return base
    if node.module and (node.module == PKG_NAME or node.module.startswith(PKG_NAME + ".")):
        return node.module.split(".")[1:]
    return None


def check_file(path: Path) -> list[str]:
    own = module_parts(path)
    if is_exempt(own):
        return []
    own_idx = layer_index(own)
    problems: list[str] = []
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for node in ast.walk(tree):
        if not isinstance(node, ast.ImportFrom):
            continue
        target = resolve_target(node, own)
        if not target:
            continue
        rel = path.relative_to(ROOT).as_posix()
        if target[0] in EXEMPT:
            problems.append(f"{rel}:{node.lineno} 主链路不得 import legacy（{'.'.join(target)}）")
            continue
        if tuple(target[:2]) == ETL:
            problems.append(f"{rel}:{node.lineno} 主链路不得 import 离线 ETL（{'.'.join(target)}）")
            continue
        tgt_idx = layer_index(target)
        if own_idx is None or tgt_idx is None:
            continue
        if tgt_idx > own_idx:
            problems.append(
                f"{rel}:{node.lineno} 依赖方向违规：{own[0]}（第 {own_idx} 层）"
                f" import 了 {target[0]}（第 {tgt_idx} 层）"
            )
    return problems


def main() -> int:
    if not PKG.is_dir():
        print(f"[check_imports] 找不到包目录：{PKG}")
        return 1
    files = sorted(p for p in PKG.rglob("*.py"))
    problems: list[str] = []
    checked = 0
    for path in files:
        own = module_parts(path)
        if is_exempt(own):
            continue
        checked += 1
        problems.extend(check_file(path))
    if problems:
        print(f"[check_imports] 失败：{len(problems)} 处违规（检查了 {checked} 个文件）")
        for p in problems:
            print("  -", p)
        return 1
    print(f"[check_imports] 通过：{checked} 个文件，分层顺序 {' → '.join(LAYERS)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
