"""Seeded synthetic dataset generator mimicking CICIDS2017, UNSW-NB15, and CSE-CIC-IDS2018 schemas.

Used for reproducible CI, Phase 3 pipeline validation, and Phase 4 smoke tests before
downloading multi-GB public datasets via DVC.
"""

from __future__ import annotations

import argparse
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd


def generate_cicids2017_csv(output_path: Path, *, n_rows: int = 400, seed: int = 42) -> Path:
    """Generate a chronologically ordered CICIDS2017-schema CSV with deliberate hygiene edge cases."""
    rng = np.random.default_rng(seed)
    start = datetime(2026, 7, 3, 9, 0, 0, tzinfo=UTC)
    labels = ["BENIGN", "DDoS", "PortScan", "SSH-Patator", "Bot", "Infiltration"]
    probs = [0.68, 0.10, 0.08, 0.06, 0.05, 0.03]

    rows = []
    for i in range(n_rows):
        label = str(rng.choice(labels, p=probs))
        ts = start + timedelta(seconds=i * 15)
        day_scenario = f"day_{i // (n_rows // 4 + 1)}"

        if label == "BENIGN":
            dur_us = float(rng.lognormal(11.5, 1.0))
            b_fwd = float(rng.integers(200, 15000))
            b_bwd = float(rng.integers(400, 30000))
            p_fwd = int(rng.integers(2, 40))
            p_bwd = int(rng.integers(2, 50))
            dport = int(rng.choice([80, 443, 53, 8080]))
            proto = 6 if dport != 53 else 17
        elif label == "DDoS":
            dur_us = float(rng.uniform(1000, 50000))
            b_fwd = float(rng.integers(50000, 300000))
            b_bwd = float(rng.integers(0, 500))
            p_fwd = int(rng.integers(80, 500))
            p_bwd = int(rng.integers(0, 5))
            dport = 80
            proto = 6
        elif label == "PortScan":
            dur_us = float(rng.uniform(50, 2000))
            b_fwd = float(rng.integers(40, 120))
            b_bwd = float(rng.integers(0, 60))
            p_fwd = int(rng.integers(1, 3))
            p_bwd = int(rng.integers(0, 2))
            dport = int(rng.integers(1, 65000))
            proto = 6
        else:
            dur_us = float(rng.lognormal(13.0, 1.2))
            b_fwd = float(rng.integers(1500, 40000))
            b_bwd = float(rng.integers(800, 12000))
            p_fwd = int(rng.integers(10, 120))
            p_bwd = int(rng.integers(5, 80))
            dport = 22 if label == "SSH-Patator" else 443
            proto = 6

        rows.append(
            {
                " Timestamp": ts.isoformat(),
                " Flow Duration": dur_us,
                " Total Fwd Packets": p_fwd,
                " Total Backward Packets": p_bwd,
                " Total Length of Fwd Packets": b_fwd,
                " Total Length of Bwd Packets": b_bwd,
                " Destination Port": dport,
                " Protocol": proto,
                " Scenario": day_scenario,
                " Label": label,
            }
        )

    # Inject deliberate artifacts (NaN, Inf, exact duplicate) to test DataValidator
    rows[3][" Flow Duration"] = float("inf")
    rows[7][" Total Length of Fwd Packets"] = float("nan")
    rows.append(dict(rows[5]))

    df = pd.DataFrame(rows)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    return output_path


def generate_unsw_nb15_csv(output_path: Path, *, n_rows: int = 300, seed: int = 137) -> Path:
    """Generate a chronologically ordered UNSW-NB15-schema CSV."""
    rng = np.random.default_rng(seed)
    base_epoch = int(datetime(2026, 8, 1, 0, 0, 0, tzinfo=UTC).timestamp())
    cats = ["", "DoS", "Reconnaissance", "Exploits", "Backdoor", "Worms"]
    probs = [0.70, 0.10, 0.08, 0.06, 0.04, 0.02]

    rows = []
    for i in range(n_rows):
        cat = str(rng.choice(cats, p=probs))
        is_atk = 0 if cat == "" else 1
        rows.append(
            {
                "stime": base_epoch + i * 20,
                "dur": float(rng.uniform(0.01, 5.0))
                if not is_atk
                else float(rng.uniform(0.001, 2.0)),
                "sbytes": int(rng.integers(120, 8000))
                if not is_atk
                else int(rng.integers(500, 120000)),
                "dbytes": int(rng.integers(200, 15000))
                if not is_atk
                else int(rng.integers(0, 4000)),
                "spkts": int(rng.integers(2, 30)) if not is_atk else int(rng.integers(10, 300)),
                "dpkts": int(rng.integers(2, 35)) if not is_atk else int(rng.integers(0, 20)),
                "dsport": int(rng.choice([80, 443, 53, 22])),
                "proto": str(rng.choice(["tcp", "udp"])),
                "attack_cat": cat,
                "label": is_atk,
            }
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output_path, index=False)
    return output_path


def generate_cse_cic_ids2018_csv(output_path: Path, *, n_rows: int = 300, seed: int = 256) -> Path:
    """Generate a chronologically ordered CSE-CIC-IDS2018-schema CSV (including 'Infilteration' typo)."""
    rng = np.random.default_rng(seed)
    start = datetime(2026, 9, 1, 8, 0, 0, tzinfo=UTC)
    labels = ["Benign", "DDOS attack-HOIC", "SSH-Bruteforce", "Bot", "Infilteration"]
    probs = [0.72, 0.10, 0.08, 0.06, 0.04]

    rows = []
    for i in range(n_rows):
        label = str(rng.choice(labels, p=probs))
        ts = start + timedelta(seconds=i * 18)
        rows.append(
            {
                "Timestamp": ts.isoformat(),
                "Flow Duration": float(rng.uniform(500, 800000)),
                "Tot Fwd Pkts": int(rng.integers(1, 200)),
                "Tot Bwd Pkts": int(rng.integers(0, 150)),
                "TotLen Fwd Pkts": float(rng.integers(60, 150000)),
                "TotLen Bwd Pkts": float(rng.integers(0, 60000)),
                "Dst Port": int(rng.choice([80, 443, 22, 53])),
                "Protocol": 6,
                "Label": label,
            }
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output_path, index=False)
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate synthetic benchmark datasets for Phase 3 validation"
    )
    parser.add_argument("--output-dir", type=Path, default=Path("research/datasets/raw"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    p1 = generate_cicids2017_csv(args.output_dir / "cicids2017_synthetic.csv", seed=args.seed)
    p2 = generate_unsw_nb15_csv(args.output_dir / "unsw_nb15_synthetic.csv", seed=args.seed + 95)
    p3 = generate_cse_cic_ids2018_csv(
        args.output_dir / "cse_cic_ids2018_synthetic.csv", seed=args.seed + 214
    )
    print(f"Generated:\n- {p1}\n- {p2}\n- {p3}")


if __name__ == "__main__":
    main()
