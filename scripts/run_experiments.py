"""Compare the inventory and symmetric strategies across risk-aversion levels.

Usage (from the repo root, venv active):
    python scripts/run_experiments.py

Prints a comparison table and saves it to results/summary.csv.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from inventory_skew.metrics import summarize
from inventory_skew.simulator import SimConfig, simulate
from inventory_skew.strategies import InventoryQuoter, SymmetricQuoter

GAMMAS = [0.01, 0.1, 0.5]
STRATEGIES = {"inventory": InventoryQuoter, "symmetric": SymmetricQuoter}
SEED = 42
RESULTS_DIR = Path("results")


def main() -> None:
    config = SimConfig()
    rows = []
    for gamma in GAMMAS:
        for name, cls in STRATEGIES.items():
            strategy = cls(gamma=gamma, sigma=config.sigma, k=config.k, T=config.T)
            rng = np.random.default_rng(SEED)
            result = simulate(strategy, config, rng)
            row = summarize(result).as_dict()
            row = {"gamma": gamma, "strategy": name, **summarize(result).as_dict()}
            rows.append(row)
    df = pd.DataFrame(rows)
    print(df.round(2).to_string(index=False))
    RESULTS_DIR.mkdir(exist_ok=True)
    df.to_csv(RESULTS_DIR / "summary.csv", index=False, float_format="%.4f")


if __name__ == "__main__":
    main()
