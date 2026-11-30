"""Monte Carlo simulator: runs one quoting strategy over many independent paths.

Order of events in each step i (time t = i * dt):
    1. the strategy quotes (bid, ask) given mid s[:, i] and inventory q[:, i]
    2. market orders arrive: each quote is filled or not (fills.sample_fills)
    3. inventory and cash are updated with the fills
    4. the mid moves to s[:, i + 1] (pre-simulated with price.simulate_mid)

Loop over time (the strategy depends on inventory, which depends on past fills),
vectorise over paths (every array inside the loop has shape (n_paths,)).
"""

from dataclasses import dataclass

import numpy as np

from inventory_skew.fills import sample_fills
from inventory_skew.price import simulate_mid
from inventory_skew.strategies import Quoter


@dataclass(frozen=True)
class SimConfig:
    """Market parameters. Defaults are those of Avellaneda & Stoikov (2008).

    sigma here is the *true* market volatility; a strategy carries its own sigma,
    which is its estimate of it (they are equal unless you test misspecification).
    """

    s0: float = 100.0
    T: float = 1.0
    dt: float = 0.005
    sigma: float = 2.0
    A: float = 140.0
    k: float = 1.5
    n_paths: int = 1000
    q0: float = 0.0

    def __post_init__(self) -> None:
        if self.T <= 0:
            raise ValueError(f"T must be positive, got {self.T}")
        if self.dt <= 0:
            raise ValueError(f"dt must be positive, got {self.dt}")
        if self.dt > self.T:
            raise ValueError(
                f"dt must be smaller than T, got dt={self.dt} and T={self.T}"
            )
        if self.n_paths < 1:
            raise ValueError(f"n_paths must be larger than 1, got {self.n_paths}")

    @property
    def n_steps(self) -> int:
        return round(self.T / self.dt)


@dataclass(frozen=True)
class SimResult:
    """Everything recorded during a run. Arrays are (n_paths, n_steps [+ 1]).

    State arrays (mid, inventory, cash) have n_steps + 1 columns: the state at
    each time t_0 ... t_n. Per-step arrays (bid, ask, fills) have n_steps columns:
    what happened during step i, between t_i and t_{i+1}.
    """

    times: np.ndarray  # (n_steps + 1,)
    mid: np.ndarray  # (n_paths, n_steps + 1)
    inventory: np.ndarray  # (n_paths, n_steps + 1)
    cash: np.ndarray  # (n_paths, n_steps + 1)
    bid: np.ndarray  # (n_paths, n_steps)
    ask: np.ndarray  # (n_paths, n_steps)
    bid_fills: np.ndarray  # (n_paths, n_steps), bool
    ask_fills: np.ndarray  # (n_paths, n_steps), bool

    @property
    def pnl(self) -> np.ndarray:
        """Mark-to-market PnL at every time: cash + inventory valued at the mid."""
        return self.cash + self.inventory * self.mid

    @property
    def final_pnl(self) -> np.ndarray:
        """PnL at t = T, one value per path."""
        return self.pnl[:, -1]


def simulate(
    strategy: Quoter, config: SimConfig, rng: np.random.Generator
) -> SimResult:
    """Run `strategy` on `config.n_paths` independent paths."""
    n, m = config.n_paths, config.n_steps
    times = np.linspace(0.0, config.T, m + 1)
    mid = np.vstack(
        [
            simulate_mid(
                config.s0, sigma=config.sigma, dt=config.dt, n_steps=m, rng=rng
            )
            for _ in range(n)
        ]
    )
    inventory = np.empty((n, m + 1))
    cash = np.empty((n, m + 1))
    inventory[:, 0] = config.q0
    cash[:, 0] = 0
    bid = np.empty((n, m), float)
    ask = np.empty((n, m), float)
    bid_fills = np.empty((n, m), bool)
    ask_fills = np.empty((n, m), bool)

    for i in range(m):
        s, q = mid[:, i], inventory[:, i]
        b, a = strategy.quote(times[i], s, q)
        delta_b = s - b
        delta_a = a - s
        filled_b = sample_fills(delta_b, config.A, config.k, config.dt, rng)
        filled_a = sample_fills(delta_a, config.A, config.k, config.dt, rng)
        inventory[:, i + 1] = q + filled_b - filled_a
        cash[:, i + 1] = cash[:, i] - b * filled_b + a * filled_a
        bid[:, i] = b
        ask[:, i] = a
        bid_fills[:, i] = filled_b
        ask_fills[:, i] = filled_a
    return SimResult(
        times=times,
        mid=mid,
        inventory=inventory,
        cash=cash,
        bid=bid,
        ask=ask,
        bid_fills=bid_fills,
        ask_fills=ask_fills,
    )
