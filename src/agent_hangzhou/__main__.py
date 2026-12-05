"""``python -m agent_hangzhou`` 入口。

Stage 1 只做薄封装：``run`` 子命令把参数原样交给 A08 行为保持抽取出的
``cli.main()``，不重写仿真逻辑，避免指纹漂移。
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from .engine.experiment import run_experiment
from .engine.scenarios import SCENARIOS
from .cli import main as run_cli


def scenarios() -> int:
    print("可用情景（合成示例，非杭州实证）：")
    for name, overrides in sorted(SCENARIOS.items()):
        detail = ", ".join(f"{k}={v}" for k, v in overrides.items()) or "默认参数"
        print(f"  {name:<18} {detail}")
    return 0


def verify_repro(argv: list[str]) -> int:
    if argv:
        print("verify-repro does not accept arguments; run the script directly.", file=sys.stderr)
        return 2
    script = Path(__file__).resolve().parents[2] / "scripts" / "verify_repro_v2.py"
    if not script.is_file():
        print(f"找不到等价性校验脚本：{script}", file=sys.stderr)
        return 1
    return subprocess.call([sys.executable, str(script), *argv])


def experiment(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="python -m agent_hangzhou experiment")
    ap.add_argument("--scenario", default="base", choices=sorted(SCENARIOS))
    ap.add_argument("--reps", type=int, default=1)
    ap.add_argument("--steps", type=int, default=36)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--out", default="runs")
    a = ap.parse_args(argv)
    result = run_experiment(a.scenario, reps=a.reps, steps=a.steps,
                            seed=a.seed, out_root=a.out)
    print(f"[experiment] {result.run_id}")
    print(f"[experiment] manifest -> {result.manifest_path.resolve()}")
    for fp in result.fingerprints:
        print(f"  fingerprint={fp}")
    return 0


def cli(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv:
        print(__doc__)
        print("用法：python -m agent_hangzhou {run,experiment,scenarios,verify-repro} ...")
        return 0
    cmd, rest = argv[0], argv[1:]
    if cmd == "run":
        saved = sys.argv
        try:
            sys.argv = [saved[0], *rest]
            run_cli()
        finally:
            sys.argv = saved
        return 0
    if cmd == "experiment":
        try:
            return experiment(rest)
        except FileExistsError as exc:
            print(f"[experiment] {exc}", file=sys.stderr)
            return 3
    if cmd == "scenarios":
        return scenarios()
    if cmd == "verify-repro":
        return verify_repro(rest)
    print(f"未知子命令：{cmd}（可用：run / scenarios / verify-repro）", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(cli())
