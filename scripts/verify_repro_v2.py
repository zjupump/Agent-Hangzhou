"""Run every current scenario twice and compare all period metrics and fingerprints."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from agent_hangzhou.engine.runner import run_once
from agent_hangzhou.engine.scenarios import SCENARIOS, build_config

for scenario in sorted(SCENARIOS):
    cfg = build_config(scenario, n_talents=80, n_firms=8, steps=8, seed=20261204)
    a, a_rows = run_once(cfg)
    b, b_rows = run_once(cfg)
    if a_rows != b_rows or a.fingerprint() != b.fingerprint():
        raise SystemExit(f"Reproducibility failed: {scenario}")
    print(f"{scenario}: {a.fingerprint()}")
print("Reproducible: 8 synthetic scenarios, 2 runs each")
