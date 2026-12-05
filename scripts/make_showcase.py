"""Generate a reproducible, synthetic two-scenario demonstration (stdlib only).

Usage: python scripts/make_showcase.py path/to/new-output-directory
The destination must not exist; nothing is overwritten.
"""
from __future__ import annotations

import csv
import json
import platform
import statistics
import sys
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from agent_hangzhou.engine.experiment import source_hash
from agent_hangzhou.engine.runner import run_once
from agent_hangzhou.engine.scenarios import build_config

SCENARIOS = ("base", "no_rent_feedback")
SEEDS = (20261204, 20261205, 20261206)
METRICS = (("employment_rate", "Employment rate", "Share"),
           ("mean_commute_min", "Mean commute", "Minutes"),
           ("mean_rent", "Mean rent", "Synthetic currency / month"))


def make_chart(rows, destination):
    width, height = 1080, 600
    lines = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
             '<rect width="100%" height="100%" fill="#f8fafc"/>',
             '<g font-family="Arial, sans-serif" fill="#10243a">',
             '<text x="40" y="48" font-size="25" font-weight="bold">Synthetic city: a reproducible scenario comparison</text>',
             '<text x="40" y="77" font-size="15" fill="#53687c">200 agents · 16 firms · 3 paired seeds · 18 periods · mean across seeds</text>',
             '<text x="40" y="102" font-size="14" fill="#9a431e">Illustrative model output — not Hangzhou data or a policy evaluation</text>']
    colors = {"base": "#2463aa", "no_rent_feedback": "#d77c36"}
    for index, (metric, label, unit) in enumerate(METRICS):
        left, right = 70 + index * 350, 350 + index * 350
        top, bottom = 200, 475
        values = {(sc, t): statistics.mean(float(r[metric]) for r in rows
                   if r["scenario"] == sc and int(r["t"]) == t)
                  for sc in SCENARIOS for t in range(1, 19)}
        low, high = min(values.values()), max(values.values())
        padding = max((high - low) * .12, abs(high) * .01, .001)
        low, high = low - padding, high + padding
        lines.append(f'<text x="{left}" y="155" font-size="18" font-weight="bold">{label}</text>')
        lines.append(f'<text x="{left}" y="177" font-size="12" fill="#53687c">{unit}</text>')
        for grid in range(5):
            y = top + grid * (bottom - top) / 4
            val = high - grid * (high - low) / 4
            lines.extend((f'<line x1="{left}" y1="{y:.1f}" x2="{right}" y2="{y:.1f}" stroke="#d7e1ea"/>',
                          f'<text x="{left-9}" y="{y+4:.1f}" text-anchor="end" font-size="11">{val:.2f}</text>'))
        for sc in SCENARIOS:
            points = ' '.join(f'{left+(t-1)*(right-left)/17:.1f},{bottom-(values[(sc,t)]-low)*(bottom-top)/(high-low):.1f}' for t in range(1,19))
            lines.append(f'<polyline fill="none" stroke="{colors[sc]}" stroke-width="3" points="{points}"/>')
        lines.extend((f'<text x="{left}" y="{bottom+23}" font-size="12">1</text>',
                      f'<text x="{right}" y="{bottom+23}" text-anchor="end" font-size="12">18</text>',
                      f'<text x="{(left+right)/2}" y="{bottom+45}" text-anchor="middle" font-size="12">Simulation period</text>'))
    lines.extend(('<line x1="70" y1="560" x2="100" y2="560" stroke="#2463aa" stroke-width="3"/>',
                  '<text x="110" y="565" font-size="14">Baseline</text>',
                  '<line x1="225" y1="560" x2="255" y2="560" stroke="#d77c36" stroke-width="3"/>',
                  '<text x="265" y="565" font-size="14">Rent feedback disabled</text>',
                  '</g></svg>'))
    destination.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main():
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=False)
    rows, fingerprints, configs = [], {}, {}
    for scenario in SCENARIOS:
        for seed in SEEDS:
            cfg = build_config(scenario, n_talents=200, n_firms=16, steps=18, seed=seed)
            sim, history = run_once(cfg)
            configs[f"{scenario}:{seed}"] = asdict(cfg)
            fingerprints[f"{scenario}:{seed}"] = sim.fingerprint()
            rows.extend({"scenario": scenario, "seed": seed, "t": r["t"],
                         **{key: r[key] for key, _, _ in METRICS}} for r in history)
    with (out / "timeseries.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (out / "manifest.json").write_text(json.dumps({"configs": configs, "fingerprints": fingerprints,
        "source_sha256": source_hash(), "python_version": platform.python_version(),
        "note": "Synthetic city and uncalibrated parameters; not Hangzhou or causal policy evidence."},
        ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    make_chart(rows, out / "scenario_comparison.svg")
    print(f"Wrote {len(rows)} period rows and 6 fingerprints to {out}")


if __name__ == "__main__":
    main()
