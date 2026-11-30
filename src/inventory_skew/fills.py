"""Fill model: market orders arrive as a Poisson process whose intensity
decays exponentially with the quote's distance from the mid-price.

    lambda(delta) = A * exp(-k * delta)

delta is the distance of a quote from the mid:
    bid side: delta_b = mid - bid
    ask side: delta_a = ask - mid
"""

import numpy as np


def fill_intensity(delta: np.ndarray | float, A: float, k: float) -> np.ndarray:
    """Arrival intensity of market orders that would hit a quote at distance delta.

    lambda(delta) = A * exp(-k * delta)

    Works element-wise on arrays (one delta per Monte Carlo path).
    Raises ValueError if A < 0 or k <= 0.
    """
    if A < 0:
        raise ValueError
    if k <= 0:
        raise ValueError
    delta = np.asarray(delta, dtype=float)
    lambda_d = A * np.exp(-k * delta)
    return lambda_d


def fill_probability(
    delta: np.ndarray | float, A: float, k: float, dt: float
) -> np.ndarray:
    """Probability that a quote at distance delta is filled within one step dt.

    Uses the exact Poisson probability of at least one arrival:
        p = 1 - exp(-lambda(delta) * dt)
    which is always in [0, 1] and is ~ lambda * dt when lambda * dt is small.

    Raises ValueError if dt <= 0 (A and k are validated by fill_intensity).
    """
    if dt <= 0:
        raise ValueError
    lambda_d = fill_intensity(delta, A, k)
    p_fill = -np.expm1(-lambda_d * dt)
    return p_fill


def sample_fills(
    delta: np.ndarray | float,
    A: float,
    k: float,
    dt: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Draw whether each quote is filled in this step.

    Returns a boolean array with the same shape as delta (True = filled).
    """
    p_fill = fill_probability(delta, A, k, dt)
    u = rng.random(size=p_fill.shape)
    fills = np.less(u, p_fill)
    return fills
