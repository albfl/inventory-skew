"""Metrics are tested on a tiny hand-built run, so every expected value can be
checked with pen and paper.

Two paths, two steps, mid moves only on path 1:
    path 0: buys at 99.5, sells at 100.5          -> flat, earned the spread
    path 1: buys at 99.5, buys again at 100.5     -> long 2 while the price rises
"""

import math

import numpy as np
import pytest

from inventory_skew.metrics import summarize
from inventory_skew.simulator import SimConfig, SimResult, simulate
from inventory_skew.strategies import InventoryQuoter


@pytest.fixture
def toy() -> SimResult:
    return SimResult(
        times=np.array([0.0, 0.5, 1.0]),
        mid=np.array([[100.0, 100.0, 100.0], [100.0, 101.0, 102.0]]),
        inventory=np.array([[0.0, 1.0, 0.0], [0.0, 1.0, 2.0]]),
        cash=np.array([[0.0, -99.5, 1.0], [0.0, -99.5, -200.0]]),
        bid=np.array([[99.5, 99.0], [99.5, 100.5]]),
        ask=np.array([[100.5, 100.5], [100.5, 101.5]]),
        bid_fills=np.array([[True, False], [True, True]]),
        ask_fills=np.array([[False, True], [False, False]]),
    )


def test_toy_final_pnl_by_hand(toy):
    # path 0: 1.0 + 0 * 100 = 1.0 ; path 1: -200 + 2 * 102 = 4.0
    np.testing.assert_allclose(toy.final_pnl, [1.0, 4.0])


def test_pnl_statistics(toy):
    s = summarize(toy)
    assert s.mean_pnl == pytest.approx(2.5)
    assert s.std_pnl == pytest.approx(1.5)
    assert s.se_mean_pnl == pytest.approx(1.5 / math.sqrt(2))
    assert s.sharpe == pytest.approx(2.5 / 1.5)
    assert s.pnl_p05 == pytest.approx(1.15)  # linear interpolation between 1 and 4


def test_inventory_statistics(toy):
    s = summarize(toy)
    assert s.mean_final_inventory == pytest.approx(1.0)
    assert s.std_final_inventory == pytest.approx(1.0)
    assert s.mean_max_abs_inventory == pytest.approx(1.5)  # peaks: 1 and 2


def test_trade_count(toy):
    assert summarize(toy).mean_trades == pytest.approx(2.0)


def test_sharpe_is_nan_when_there_is_no_risk():
    config = SimConfig(n_paths=10, A=0.0)  # no trades -> PnL is 0 on every path
    strat = InventoryQuoter(gamma=0.1, sigma=config.sigma, k=config.k, T=config.T)
    s = summarize(simulate(strat, config, np.random.default_rng(0)))
    assert s.std_pnl == 0.0
    assert math.isnan(s.sharpe)


def test_summary_contains_plain_floats(toy):
    d = summarize(toy).as_dict()
    assert all(type(v) is float for v in d.values())
