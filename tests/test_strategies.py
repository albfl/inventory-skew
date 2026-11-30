import numpy as np
import pytest

from inventory_skew.strategies import (
    InventoryQuoter,
    SymmetricQuoter,
    optimal_spread,
    reservation_price,
)

# parameters from Avellaneda & Stoikov (2008)
GAMMA, SIGMA, K, T = 0.1, 2.0, 1.5, 1.0


@pytest.fixture
def inv():
    return InventoryQuoter(gamma=GAMMA, sigma=SIGMA, k=K, T=T)


@pytest.fixture
def sym():
    return SymmetricQuoter(gamma=GAMMA, sigma=SIGMA, k=K, T=T)


# --- reservation price -------------------------------------------------------


def test_reservation_equals_mid_when_flat():
    assert reservation_price(100.0, 0.0, 0.0, GAMMA, SIGMA, T) == pytest.approx(100.0)


def test_reservation_skews_against_inventory():
    long_r = reservation_price(100.0, 5.0, 0.0, GAMMA, SIGMA, T)
    short_r = reservation_price(100.0, -5.0, 0.0, GAMMA, SIGMA, T)
    assert long_r < 100.0 < short_r


def test_reservation_skew_vanishes_at_horizon():
    assert reservation_price(100.0, 5.0, T, GAMMA, SIGMA, T) == pytest.approx(100.0)


def test_reservation_is_vectorised():
    q = np.array([-2.0, 0.0, 3.0])
    s = np.full(3, 100.0)
    r = reservation_price(s, q, 0.0, GAMMA, SIGMA, T)
    assert r.shape == (3,)
    assert np.all(np.diff(r) < 0)  # more inventory -> lower reservation price


# --- spread --------------------------------------------------------------------


def test_spread_known_value_at_start():
    # 0.1 * 2^2 * 1 + (2 / 0.1) * ln(1 + 0.1 / 1.5)
    assert optimal_spread(0.0, GAMMA, SIGMA, K, T) == pytest.approx(1.690770, rel=1e-6)


def test_spread_shrinks_over_time_but_stays_positive():
    times = np.linspace(0.0, T, 11)
    spreads = np.array([optimal_spread(t, GAMMA, SIGMA, K, T) for t in times])
    assert np.all(np.diff(spreads) < 0)
    assert spreads[-1] > 0  # at t = T only the liquidity term is left


# --- InventoryQuoter -----------------------------------------------------------


def test_inventory_quotes_are_centred_on_reservation_price(inv):
    s, q, t = np.array([100.0, 100.0]), np.array([0.0, 4.0]), 0.3
    bid, ask = inv.quote(t, s, q)
    r = reservation_price(s, q, t, GAMMA, SIGMA, T)
    np.testing.assert_allclose((bid + ask) / 2, r)
    np.testing.assert_allclose(ask - bid, optimal_spread(t, GAMMA, SIGMA, K, T))


def test_long_inventory_lowers_both_quotes(inv):
    bid_flat, ask_flat = inv.quote(0.0, 100.0, 0.0)
    bid_long, ask_long = inv.quote(0.0, 100.0, 5.0)
    assert bid_long < bid_flat and ask_long < ask_flat


# --- SymmetricQuoter -----------------------------------------------------------


def test_symmetric_ignores_inventory(sym):
    s, q = np.full(3, 100.0), np.array([-5.0, 0.0, 5.0])
    bid, ask = sym.quote(0.0, s, q)
    assert bid.shape == ask.shape == (3,)
    np.testing.assert_allclose((bid + ask) / 2, s)


def test_both_strategies_use_the_same_spread(inv, sym):
    s, q, t = np.full(2, 100.0), np.array([3.0, -1.0]), 0.5
    inv_bid, inv_ask = inv.quote(t, s, q)
    sym_bid, sym_ask = sym.quote(t, s, q)
    np.testing.assert_allclose(inv_ask - inv_bid, sym_ask - sym_bid)


# --- validation ----------------------------------------------------------------


@pytest.mark.parametrize("cls", [InventoryQuoter, SymmetricQuoter])
@pytest.mark.parametrize(
    "gamma, sigma, k, T_",
    [
        (0.0, SIGMA, K, T),
        (GAMMA, -1.0, K, T),
        (GAMMA, SIGMA, 0.0, T),
        (GAMMA, SIGMA, K, 0.0),
    ],
)
def test_invalid_parameters_raise(cls, gamma, sigma, k, T_):
    with pytest.raises(ValueError):
        cls(gamma=gamma, sigma=sigma, k=k, T=T_)
