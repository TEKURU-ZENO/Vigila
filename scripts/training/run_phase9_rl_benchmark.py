"""Reproducible Phase 9 Cyber Digital Twin & Constrained Safe RL benchmark runner (R3)."""

from __future__ import annotations

import json
from pathlib import Path

from backend.reinforcement_learning.training.evaluator import run_rl_comparison_benchmark


def main() -> None:
    report = run_rl_comparison_benchmark(train_episodes=160, eval_seeds=[42, 137, 256, 512, 1024])
    out = Path("research/reports/phase9_rl_benchmark.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved Phase 9 RL benchmark to {out}")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
