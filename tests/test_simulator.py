from dataclasses import replace

import numpy as np
import pytest

from inventory_skew.simulator import SimConfig, simulate
from inventory_skew.strategies import InventoryQuoter, SymmetricQuoter

SMALL = SimConfig(n_paths=50)


def make_inventory(config: SimConfig, gamma: float = 0.1) -> InventoryQuoter:
    return InventoryQuoter(gamma=gamma, sigma=config.sigma, k=config.k, T=config.T)


def make_symmetric(config: SimConfig, gamma: float = 0.1) -> SymmetricQuoter:
    return SymmetricQuoter(gamma=gamma, sigma=config.sigma, k=config.k, T=config.T)


# --- config ------------------------------------------------------------------


def test_default_config_has_200_steps():
    assert SimConfig().n_steps == 200


@pytest.mark.parametrize(
    "kwargs", [{"T": 0.0}, {"dt": 0.0}, {"dt": 2.0}, {"n_paths": 0}]
)
def test_invalid_config_raises(kwargs):
    with pytest.raises(ValueError):
        SimConfig(**kwargs)


# --- structure -----------------------------------------------------------------


def test_result_shapes():
    res = simulate(make_inventory(SMALL), SMALL, np.random.default_rng(0))
    n, m = SMALL.n_paths, SMALL.n_steps
    assert res.times.shape == (m + 1,)
    for arr in (res.mid, res.inventory, res.cash, res.pnl):
        assert arr.shape == (n, m + 1)
    for arr in (res.bid, res.ask, res.bid_fills, res.ask_fills):
        assert arr.shape == (n, m)
    assert res.final_pnl.shape == (n,)
    assert res.bid_fills.dtype == bool


def test_initial_state():
    res = simulate(make_inventory(SMALL), SMALL, np.random.default_rng(0))
    assert np.all(res.mid[:, 0] == SMALL.s0)
    assert np.all(res.inventory[:, 0] == SMALL.q0)
    assert np.all(res.cash[:, 0] == 0.0)
    assert res.times[0] == 0.0 and res.times[-1] == pytest.approx(SMALL.T)


def test_reproducible_with_same_seed():
    a = simulate(make_inventory(SMALL), SMALL, np.random.default_rng(5))
    b = simulate(make_inventory(SMALL), SMALL, np.random.default_rng(5))
    np.testing.assert_array_equal(a.final_pnl, b.final_pnl)


# --- accounting --------------------------------------------------------------------


def test_inventory_equals_cumulative_fills():
    res = simulate(make_inventory(SMALL), SMALL, np.random.default_rng(1))
    net_fills = res.bid_fills.astype(int) - res.ask_fills.astype(int)
    expected = SMALL.q0 + np.concatenate(
        [np.zeros((SMALL.n_paths, 1)), np.cumsum(net_fills, axis=1)], axis=1
    )
    np.testing.assert_array_equal(res.inventory, expected)


def test_cash_equals_sum_of_trade_prices():
    res = simulate(make_inventory(SMALL), SMALL, np.random.default_rng(2))
    paid = (res.bid * res.bid_fills).sum(axis=1)
    received = (res.ask * res.ask_fills).sum(axis=1)
    np.testing.assert_allclose(res.cash[:, -1], received - paid)


def test_no_order_flow_means_no_trades():
    config = replace(SMALL, A=0.0)
    res = simulate(make_inventory(config), config, np.random.default_rng(3))
    assert not res.bid_fills.any() and not res.ask_fills.any()
    np.testing.assert_allclose(res.pnl, 0.0)


def test_bid_always_below_ask():
    res = simulate(make_inventory(SMALL), SMALL, np.random.default_rng(4))
    assert np.all(res.bid < res.ask)


def test_symmetric_quoter_cannot_lose_if_the_price_never_moves():
    # sigma = 0: every fill earns half the spread against a fixed mid
    config = replace(SMALL, sigma=0.0)
    res = simulate(make_symmetric(config), config, np.random.default_rng(6))
    assert np.all(res.final_pnl >= 0.0)
    assert res.final_pnl.mean() > 0.0


# --- the headline result of the paper ----------------------------------------------


def test_inventory_strategy_reduces_risk():
    """Same random numbers for both strategies (common random numbers), so the
    difference is due to the strategy alone."""
    config = SimConfig(n_paths=500)
    inv = simulate(make_inventory(config), config, np.random.default_rng(42))
    sym = simulate(make_symmetric(config), config, np.random.default_rng(42))
    assert inv.final_pnl.std() < sym.final_pnl.std()
    assert inv.inventory[:, -1].std() < sym.inventory[:, -1].std()
