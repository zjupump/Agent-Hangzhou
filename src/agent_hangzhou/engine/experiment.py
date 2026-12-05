"""可复现实验装置：run_id、manifest、批量执行与拒绝覆盖（Stage 1 / PR 1-11）。

本模块**不改仿真行为**：它只在 ``runner.run_once`` 外面包一层可审计的记录。
设计依据：A09 要求「任何结果都能说清是哪个引擎版本、哪组参数、哪个种子产出的」；
A10 发现 A08 的调度不变性 bug 正是因为无法追溯结果出自哪种实现。

关键约束
--------
- ``run_id`` 由 (scenario, seed, steps, config_hash) 决定，**不含时间戳**，
  同配置重复运行得到同一个 id，从而能检测覆盖；
- 目标目录已存在且非空时直接拒绝（不会静默覆盖历史结果）；
- manifest 里的依赖列表来自 ``pyproject.toml`` 的 ``dependencies = []``；
- git commit 仅在仓库内可得，取不到写 ``null``，不伪造。
"""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

from ..core.config import validate_config
from .runner import run_once, write_outputs
from .scenarios import build_config
from .simulation import Simulation

REPO_ROOT = Path(__file__).resolve().parents[3]

def source_hash() -> str:
    """Hash the actual package source, including uncommitted edits."""
    root = Path(__file__).resolve().parents[1]
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*.py")):
        digest.update(path.relative_to(root).as_posix().encode("utf-8") + b"\0")
        digest.update(path.read_bytes())
    return digest.hexdigest()

def git_dirty() -> Optional[bool]:
    try:
        result = subprocess.run(["git", "status", "--porcelain"], cwd=REPO_ROOT,
                                capture_output=True, text=True, timeout=5)
        return bool(result.stdout.strip()) if result.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        return None


def config_hash(cfg) -> str:
    """按字段名排序的规范化 JSON 求 sha256；避免 dict 插入顺序影响哈希。"""
    payload = json.dumps(asdict(cfg), sort_keys=True, separators=(",", ":"),
                         ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def make_run_id(scenario: str, cfg) -> str:
    return f"{scenario}-s{cfg.seed}-t{cfg.steps}-{config_hash(cfg)[:12]}"


def git_commit() -> Optional[str]:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True,
            check=False, timeout=5, cwd=REPO_ROOT,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    value = out.stdout.strip() if out.returncode == 0 else ""
    return value or None


@dataclass
class ExperimentResult:
    run_id: str
    out_dir: Path
    manifest_path: Path
    fingerprints: List[str]


def run_experiment(scenario: str, *, reps: int = 1, steps: int = 36,
                   seed: Optional[int] = None, out_root: str | Path = "runs",
                   golden_version: str = "none") -> ExperimentResult:
    """批量运行并写 manifest；目标目录非空时拒绝执行。"""
    if type(reps) is not int or type(steps) is not int or reps < 1 or steps < 1:
        raise ValueError("reps and steps must be positive")
    base = build_config(scenario, steps=steps, seed=seed)
    validate_config(base)
    run_id = f"{make_run_id(scenario, base)}-r{reps}"
    out_dir = Path(out_root) / run_id
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(
            f"拒绝覆盖已有实验结果：{out_dir}。"
            "如需重跑，请换 --out 目录或明确删除旧目录。"
        )
    out_dir.mkdir(parents=True, exist_ok=True)

    sims: List[Simulation] = []
    rows: List[Dict] = []
    fingerprints: List[str] = []
    for rep in range(reps):
        cfg = build_config(scenario, steps=steps,
                           seed=(base.seed + rep) if reps > 1 else base.seed)
        sim, hist = run_once(cfg)
        for r in hist:
            r["seed"] = cfg.seed
            r["rep"] = rep
        rows.extend(hist)
        sims.append(sim)
        fingerprints.append(sim.fingerprint())

    write_outputs(out_dir / scenario, rows, sims, scenario, base)

    manifest = {
        "schema_version": 1,
        "run_id": run_id,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "scenario": scenario,
        "reps": reps,
        "config": asdict(base),
        "config_hash": config_hash(base),
        "seeds": [base.seed + r for r in range(reps)] if reps > 1 else [base.seed],
        "fingerprints": fingerprints,
        "engine_version": "v2-correctness-in-progress",
        "golden_version": golden_version,
        "git_commit": git_commit(),
        "git_dirty": git_dirty(),
        "source_sha256": source_hash(),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "dependencies": [],       # V0 硬约束，由 check_zero_deps.py 强制
        "data_version": "synthetic-v1（合成城市，非杭州真实数据）",
        "caveat": "程序正确性层结果；参数未校准，不构成杭州经验结论或政策建议。",
    }
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return ExperimentResult(run_id, out_dir, manifest_path, fingerprints)
