import numpy as np


def simulate_mid(
    s0: float,
    sigma: float,
    dt: float,
    n_steps: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Simulate an arithmetic random walk for the mid-price.

    S[i+1] = S[i] + sigma * sqrt(dt) * Z[i],  Z[i] ~ N(0, 1)

    Returns an array of length n_steps + 1, with S[0] = s0.
    Raises ValueError if sigma < 0, dt <= 0 or n_steps < 1.
    """
    if sigma < 0:
        raise ValueError(f"sigma must be non-negative, got {sigma}")
    if dt <= 0:
        raise ValueError(f"dt must be positive, got {dt}")
    if n_steps < 1:
        raise ValueError(f"n_steps must be at least 1, got {n_steps}")

    increments = sigma * np.sqrt(dt) * rng.standard_normal(n_steps)
    return s0 + np.concatenate(([0.0], np.cumsum(increments)))
