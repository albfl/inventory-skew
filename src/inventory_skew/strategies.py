"""Quoting strategies.

Every strategy exposes the same method:

    quote(t, s, q) -> (bid, ask)

    t : current time, a float in [0, T]
    s : current mid-price, one per Monte Carlo path (array or float)
    q : current inventory, one per path (array or float)

so the simulator can run any strategy without knowing which one it is.
"""

from dataclasses import dataclass
from typing import Protocol

import numpy as np


def _validate_params(gamma: float, sigma: float, k: float, T: float) -> None:
    if gamma <= 0:
        raise ValueError(f"gamma must be positive, got {gamma}")
    if sigma < 0:
        raise ValueError(f"sigma must be non-negative, got {sigma}")
    if k <= 0:
        raise ValueError(f"k must be positive, got {k}")
    if T <= 0:
        raise ValueError(f"T must be positive, got {T}")


class Quoter(Protocol):
    """Interface every strategy must satisfy (structural typing: no inheritance)."""

    def quote(
        self, t: float, s: np.ndarray | float, q: np.ndarray | float
    ) -> tuple[np.ndarray, np.ndarray]: ...


def reservation_price(
    s: np.ndarray | float,
    q: np.ndarray | float,
    t: float,
    gamma: float,
    sigma: float,
    T: float,
) -> np.ndarray:
    """Avellaneda-Stoikov reservation (indifference) price.

    r = s - q * gamma * sigma^2 * (T - t)
    """
    s = np.asarray(s, dtype=float)
    q = np.asarray(q, dtype=float)
    r = s - q * gamma * sigma**2 * (T - t)
    return r


def optimal_spread(t: float, gamma: float, sigma: float, k: float, T: float) -> float:
    """Avellaneda-Stoikov total spread (ask - bid).

    spread = gamma * sigma^2 * (T - t) + (2 / gamma) * ln(1 + gamma / k)
    """
    spread = gamma * sigma**2 * (T - t) + (2 / gamma) * np.log1p(gamma / k)
    return spread


@dataclass(frozen=True)
class InventoryQuoter:
    """Avellaneda-Stoikov strategy: quotes centred on the reservation price."""

    gamma: float
    sigma: float
    k: float
    T: float

    def __post_init__(self) -> None:
        _validate_params(self.gamma, self.sigma, self.k, self.T)

    def quote(
        self, t: float, s: np.ndarray | float, q: np.ndarray | float
    ) -> tuple[np.ndarray, np.ndarray]:
        r = reservation_price(s, q, t, self.gamma, self.sigma, self.T)
        spread = optimal_spread(t, self.gamma, self.sigma, self.k, self.T)

        return r - spread / 2, r + spread / 2


@dataclass(frozen=True)
class SymmetricQuoter:
    """Benchmark: same spread as InventoryQuoter, but centred on the mid.

    Ignores inventory entirely, so any difference in results between the two
    strategies is caused by the inventory skew alone.
    """

    gamma: float
    sigma: float
    k: float
    T: float

    def __post_init__(self) -> None:
        _validate_params(self.gamma, self.sigma, self.k, self.T)

    def quote(
        self, t: float, s: np.ndarray | float, q: np.ndarray | float
    ) -> tuple[np.ndarray, np.ndarray]:
        spread = optimal_spread(t, self.gamma, self.sigma, self.k, self.T)
        shape = np.broadcast_shapes(np.shape(s), np.shape(q))
        s = np.broadcast_to(np.asarray(s, dtype=float), shape)
        return s - spread / 2, s + spread / 2
