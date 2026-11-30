import numpy as np
import pytest

from inventory_skew.fills import fill_intensity, fill_probability, sample_fills

A, K, DT = 140.0, 1.5, 0.005  # parameters from Avellaneda & Stoikov (2008)


def test_intensity_at_zero_distance_equals_A():
    assert fill_intensity(0.0, A, K) == pytest.approx(A)


def test_intensity_decreases_with_distance():
    deltas = np.linspace(0.0, 5.0, 50)
    lam = fill_intensity(deltas, A, K)
    assert np.all(np.diff(lam) < 0)


def test_intensity_preserves_shape():
    deltas = np.ones((3, 4))
    assert fill_intensity(deltas, A, K).shape == (3, 4)


def test_probability_is_valid_even_for_extreme_deltas():
    # negative delta = quote through the mid, very aggressive -> intensity > A
    deltas = np.array([-10.0, -1.0, 0.0, 0.5, 2.0, 50.0])
    p = fill_probability(deltas, A, K, DT)
    assert np.all((p >= 0.0) & (p <= 1.0))


def test_probability_matches_lambda_dt_when_small():
    delta, dt = 3.0, 1e-5
    lam = fill_intensity(delta, A, K)
    assert fill_probability(delta, A, K, dt) == pytest.approx(lam * dt, rel=1e-3)


def test_sample_frequency_matches_probability():
    n = 200_000
    deltas = np.full(n, 0.8)
    fills = sample_fills(deltas, A, K, DT, np.random.default_rng(3))
    p = fill_probability(0.8, A, K, DT)
    standard_error = np.sqrt(p * (1 - p) / n)
    assert fills.dtype == bool
    assert abs(fills.mean() - p) < 5 * standard_error


def test_sample_fills_reproducible():
    deltas = np.full(100, 0.8)
    a = sample_fills(deltas, A, K, DT, np.random.default_rng(7))
    b = sample_fills(deltas, A, K, DT, np.random.default_rng(7))
    np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize(
    "a, k, dt", [(-1.0, K, DT), (A, 0.0, DT), (A, -1.0, DT), (A, K, 0.0)]
)
def test_invalid_parameters_raise(a, k, dt):
    with pytest.raises(ValueError):
        fill_probability(0.5, a, k, dt)
