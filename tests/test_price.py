import numpy as np
import pytest

from inventory_skew.price import simulate_mid


def test_shape_and_start():
    rng = np.random.default_rng(0)
    s = simulate_mid(100.0, 2.0, 0.005, 200, rng)
    assert s.shape == (201,)
    assert s[0] == 100.0


def test_reproducible_with_same_seed():
    a = simulate_mid(100.0, 2.0, 0.005, 200, np.random.default_rng(42))
    b = simulate_mid(100.0, 2.0, 0.005, 200, np.random.default_rng(42))
    np.testing.assert_array_equal(a, b)


def test_zero_volatility_is_constant():
    s = simulate_mid(100.0, 0.0, 0.005, 200, np.random.default_rng(0))
    assert np.all(s == 100.0)


def test_increment_statistics():
    sigma, dt, n = 2.0, 0.005, 200_000
    s = simulate_mid(100.0, sigma, dt, n, np.random.default_rng(1))
    inc = np.diff(s)
    expected_std = sigma * np.sqrt(dt)
    # mean of increments ~ 0, within 5 standard errors
    assert abs(inc.mean()) < 5 * expected_std / np.sqrt(n)
    # std of increments ~ sigma * sqrt(dt)
    assert inc.std() == pytest.approx(expected_std, rel=0.02)


@pytest.mark.parametrize(
    "sigma, dt, n_steps",
    [(-1.0, 0.005, 10), (2.0, 0.0, 10), (2.0, -0.1, 10), (2.0, 0.005, 0)],
)
def test_invalid_inputs_raise(sigma, dt, n_steps):
    with pytest.raises(ValueError):
        simulate_mid(100.0, sigma, dt, n_steps, np.random.default_rng(0))
