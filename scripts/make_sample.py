"""Generate ``examples/sample_returns.csv``: synthetic daily returns (one-factor model).

Usage: python scripts/make_sample.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

N_ASSETS = 8
N_DAYS = 252  # one year of business days
SEED = 21


def generate() -> str:
    """Return the sample CSV (deterministic for a given SEED)."""
    rng = np.random.default_rng(SEED)
    market = rng.normal(0.0005, 0.010, N_DAYS)
    betas = rng.uniform(0.4, 1.4, N_ASSETS)
    drift = rng.uniform(-0.0001, 0.0008, N_ASSETS)
    idio_vol = rng.uniform(0.004, 0.015, N_ASSETS)
    returns = drift + np.outer(market, betas) + rng.normal(0.0, 1.0, (N_DAYS, N_ASSETS)) * idio_vol

    calendar = np.arange(np.datetime64("2023-01-02"), np.datetime64("2026-01-01"))
    dates = calendar[np.is_busday(calendar)][:N_DAYS]
    tickers = [f"ASSET{i + 1:02d}" for i in range(N_ASSETS)]

    lines = ["date," + ",".join(tickers)]
    lines += [f"{d}," + ",".join(f"{x:.4f}" for x in row) for d, row in zip(dates, returns)]
    return "\n".join(lines) + "\n"


def main() -> None:
    out = Path(__file__).resolve().parent.parent / "examples" / "sample_returns.csv"
    out.parent.mkdir(exist_ok=True)
    out.write_text(generate(), encoding="utf-8", newline="")
    print(f"wrote {out} ({N_DAYS} rows x {N_ASSETS} assets)")


if __name__ == "__main__":
    main()
