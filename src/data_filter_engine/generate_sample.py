"""Generate a sample large-ish CSV for demo / testing."""

from __future__ import annotations

import argparse
import random
import string
from pathlib import Path

import numpy as np
import pandas as pd


def random_email() -> str:
    name = "".join(random.choices(string.ascii_lowercase, k=7))
    domain = random.choice(["gmail.com", "example.com", "test.org", "bad-domain"])
    return f"{name}@{domain}"


def generate(
    rows: int,
    noise_ratio: float = 0.05,
    seed: int = 42,
    output: Path = Path("sample_data/large_dataset.csv"),
) -> Path:
    rng = np.random.default_rng(seed)

    n_noise = int(rows * noise_ratio)
    n_good = rows - n_noise

    good = pd.DataFrame({
        "id": range(n_good),
        "age": rng.integers(18, 80, size=n_good),
        "revenue": rng.normal(5000, 1200, size=n_good).round(2),
        "clicks": rng.integers(0, 500, size=n_good),
        "latency_ms": rng.exponential(50, size=n_good).round(2),
        "email": [random_email() for _ in range(n_good)],
    })

    # Inject bad records
    bad = pd.DataFrame({
        "id": range(n_good, rows),
        "age": rng.integers(-10, 5, size=n_noise),  # invalid ages
        "revenue": rng.normal(50000, 5000, size=n_noise).round(2),  # extreme outliers
        "clicks": rng.integers(10000, 20000, size=n_noise),
        "latency_ms": rng.exponential(5000, size=n_noise).round(2),
        "email": ["invalid" if i % 2 == 0 else "" for i in range(n_noise)],
    })

    df = pd.concat([good, bad], ignore_index=True)
    df = df.sample(frac=1, random_state=seed).reset_index(drop=True)

    output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output, index=False)
    print(f"Generated {len(df)} rows -> {output}")
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=int, default=500_000)
    parser.add_argument("--noise", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("sample_data/large_dataset.csv"))
    args = parser.parse_args()
    generate(args.rows, args.noise, args.seed, args.output)
