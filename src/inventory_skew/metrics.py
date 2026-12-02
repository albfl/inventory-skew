"""Summary statistics of a simulation run (one number per metric, across paths)."""

from dataclasses import asdict, dataclass

import numpy as np

from inventory_skew.simulator import SimResult


@dataclass(frozen=True)
class Summary:
    """Statistics across Monte Carlo paths. Std uses NumPy's default (ddof=0)."""

    mean_pnl: float  # average final PnL
    std_pnl: float  # dispersion of final PnL: the risk measure
    se_mean_pnl: float  # standard error of mean_pnl = std_pnl / sqrt(n_paths)
    sharpe: float  # mean_pnl / std_pnl (per session, not annualised); nan if std == 0
    pnl_p05: float  # 5th percentile of final PnL: a bad-but-plausible day
    mean_final_inventory: float
    std_final_inventory: float
    mean_max_abs_inventory: float  # average over paths of the peak |q| in the session
    mean_trades: float  # average number of fills (bid + ask) per path

    def as_dict(self) -> dict[str, float]:
        return asdict(self)


def summarize(result: SimResult) -> Summary:
    """Compute a Summary from a SimResult."""
    pnl = result.final_pnl
    final_q = result.inventory[:, -1]

    mean_pnl = np.mean(pnl)
    std_pnl = np.std(pnl)
    se_mean_pnl = std_pnl / np.sqrt(np.size(pnl))
    if std_pnl == 0:
        sharpe = float("nan")
    else:
        sharpe = mean_pnl / std_pnl
    pnl_p05 = np.percentile(pnl, 5)
    mean_final_inventory = np.mean(final_q)
    std_final_inventory = np.std(final_q)
    mean_max_abs_inventory = np.mean(np.abs(result.inventory).max(axis=1))
    mean_trades = np.mean(result.bid_fills.sum(axis=1) + result.ask_fills.sum(axis=1))

    return Summary(
        mean_pnl=float(mean_pnl),
        std_pnl=float(std_pnl),
        se_mean_pnl=float(se_mean_pnl),
        sharpe=float(sharpe),
        pnl_p05=float(pnl_p05),
        mean_final_inventory=float(mean_final_inventory),
        std_final_inventory=float(std_final_inventory),
        mean_max_abs_inventory=float(mean_max_abs_inventory),
        mean_trades=float(mean_trades),
    )
