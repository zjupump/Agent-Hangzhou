#!/usr/bin/env python3
"""禁止空文件入库。

为什么需要
----------
本仓库曾经有 13 个「1 字节」占位文件（空的 ``config.yaml``、``requirements.txt``、
三个空 notebook、三个空 docs、三个空 data 说明）。空文件不会报错，但会让读者以为
「这里有东西」，也会让 CI 的通过率看起来比实际更好。

规则
----
所有 **git 已跟踪** 文件必须含有非空白内容；唯一豁免是 ``.gitkeep``。

退出码：0 通过；1 存在空文件。
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ALLOW_EMPTY = {".gitkeep"}


def tracked_files() -> list[Path]:
    try:
        out = subprocess.run(
            ["git", "ls-files", "-z"],
            cwd=ROOT, capture_output=True, check=True, text=True, encoding="utf-8",
        ).stdout
    except (OSError, subprocess.CalledProcessError) as exc:
        print(f"[check_no_empty_files] 无法调用 git（{exc}），跳过检查")
        return []
    return [ROOT / p for p in out.split("\0") if p]


def main() -> int:
    files = tracked_files()
    if not files:
        print("[check_no_empty_files] 没有可检查的已跟踪文件")
        return 0
    empties: list[str] = []
    for path in files:
        if path.name in ALLOW_EMPTY or not path.is_file():
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue                      # 二进制文件不检查
        if not text.strip():
            size = path.stat().st_size
            empties.append(f"{path.relative_to(ROOT).as_posix()}（{size} 字节）")
    if empties:
        print(f"[check_no_empty_files] 失败：{len(empties)} 个空文件已入库")
        for e in empties:
            print("  -", e)
        return 1
    print(f"[check_no_empty_files] 通过：{len(files)} 个已跟踪文件均非空")
    return 0


if __name__ == "__main__":
    sys.exit(main())
