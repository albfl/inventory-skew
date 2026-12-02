"""Make the README figures.

Usage (from the repo root, venv active):
    python scripts/make_plots.py

Saves PNGs to docs/figures/ (committed, unlike results/, so the README can show them).
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from inventory_skew.metrics import summarize
from inventory_skew.simulator import SimConfig, SimResult, simulate
from inventory_skew.strategies import InventoryQuoter, SymmetricQuoter

SEED = 42
GAMMA = 0.1  # the gamma used for plots 1-3
GAMMAS_SWEEP = [0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0]  # plot 4
STRATEGIES = {"inventory": InventoryQuoter, "symmetric": SymmetricQuoter}
FIG_DIR = Path("docs/figures")
DPI = 150

# Colours: one fixed colour per strategy, used in every plot (colour = identity).
COLORS = {"inventory": "#257de0", "symmetric": "#f47230"}  # blue, orange
BUY_COLOR, SELL_COLOR = "#257de0", "#f47230"  # bid fill = we buy, ask fill = we sell
INK = "#191919"  # titles and the main data line
INK_2 = "#666666"  # axis labels, ticks, legend, quotes
GRID = "#e7e7e7"
AXIS = "#c2c2c2"


def style_axes(ax: plt.Axes) -> None:
    """Recessive chrome: light horizontal grid, no top/right spines, grey text."""
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(AXIS)
    ax.tick_params(colors=INK_2)
    ax.xaxis.label.set_color(INK_2)
    ax.yaxis.label.set_color(INK_2)


def run(name: str, gamma: float, config: SimConfig) -> SimResult:
    """Simulate one strategy with a fresh generator (common random numbers)."""
    strategy = STRATEGIES[name](gamma=gamma, sigma=config.sigma, k=config.k, T=config.T)
    return simulate(strategy, config, np.random.default_rng(SEED))


def plot_example_path(res: SimResult, gamma: float, path: int = 0) -> plt.Figure:
    """Plot 1: one session. Top: mid, bid/ask and fills. Bottom: inventory."""
    fig, (ax_top, ax_bot) = plt.subplots(
        2, 1, sharex=True, figsize=(9, 6), height_ratios=[2, 1]
    )
    times = res.times
    step_times = times[:-1]  # quotes and fills are per-step arrays

    # top panel: prices
    ax_top.plot(times, res.mid[path], color=INK, linewidth=2, label="mid")
    ax_top.plot(
        step_times, res.bid[path], color=INK_2, linewidth=1, label="bid / ask quotes"
    )
    ax_top.plot(step_times, res.ask[path], color=INK_2, linewidth=1)

    buys = res.bid_fills[path]
    sells = res.ask_fills[path]
    marker_style = {"s": 30, "zorder": 3, "edgecolor": "white", "linewidth": 0.8}
    ax_top.scatter(
        step_times[buys],
        res.bid[path][buys],
        color=BUY_COLOR,
        label="buy (bid filled)",
        **marker_style,
    )
    ax_top.scatter(
        step_times[sells],
        res.ask[path][sells],
        color=SELL_COLOR,
        label="sell (ask filled)",
        **marker_style,
    )
    ax_top.set_ylabel("price")
    ax_top.legend(frameon=False, labelcolor=INK_2, ncols=2)

    # bottom panel: inventory (a step line: it only changes at fills)
    ax_bot.step(times, res.inventory[path], where="post", color=INK, linewidth=2)
    ax_bot.axhline(0, color=INK_2, linewidth=0.8)
    ax_bot.set_ylabel("inventory")
    ax_bot.set_xlabel("time")

    style_axes(ax_top)
    style_axes(ax_bot)
    fig.suptitle(f"One simulated session (inventory strategy, γ = {gamma})", color=INK)
    fig.tight_layout()
    return fig


def plot_histograms(
    results: dict[str, SimResult], values: str, xlabel: str, title: str
) -> plt.Figure:
    """Plots 2 and 3: overlaid histograms of one per-path value for each strategy.

    values is "final_pnl" or "final_inventory".
    """
    if values == "final_pnl":
        data = {name: res.final_pnl for name, res in results.items()}
    elif values == "final_inventory":
        data = {name: res.inventory[:, -1] for name, res in results.items()}
    else:
        raise ValueError(f"unknown values: {values!r}")

    # same bins for every strategy, so bar heights are comparable
    all_values = np.concatenate(list(data.values()))
    if values == "final_inventory":
        # integer-centred bins: one bar per inventory level
        bins = np.arange(all_values.min() - 0.5, all_values.max() + 1.5)
    else:
        bins = np.histogram_bin_edges(all_values, bins=40)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for name, x in data.items():
        ax.hist(x, bins=bins, color=COLORS[name], alpha=0.35)
        ax.hist(
            x,
            bins=bins,
            color=COLORS[name],
            histtype="step",
            linewidth=2,
            label=f"{name}  (mean {x.mean():.1f}, std {x.std():.1f})",
        )
    ax.set_xlabel(xlabel)
    ax.set_ylabel("number of paths")
    ax.set_title(title, color=INK)
    ax.legend(frameon=False, labelcolor=INK_2)
    style_axes(ax)
    fig.tight_layout()
    return fig


def plot_risk_return(config: SimConfig) -> plt.Figure:
    """Plot 4: mean final PnL vs its std, one point per gamma, one line per strategy."""
    fig, ax = plt.subplots(figsize=(7, 5))
    for name in STRATEGIES:
        summaries = [summarize(run(name, g, config)) for g in GAMMAS_SWEEP]
        stds = [s.std_pnl for s in summaries]
        means = [s.mean_pnl for s in summaries]
        ax.plot(stds, means, marker="o", color=COLORS[name], linewidth=2, label=name)

        # label the inventory line only, or the labels collide
        if name == "inventory":
            for g, x, y in zip(GAMMAS_SWEEP, stds, means, strict=True):
                ax.annotate(
                    f"γ={g}",
                    (x, y),
                    textcoords="offset points",
                    xytext=(6, 4),
                    color=INK_2,
                    fontsize=9,
                )

    ax.set_xlabel("std of final PnL (risk)")
    ax.set_ylabel("mean final PnL (return)")
    ax.set_title("Risk vs return across risk aversion γ", color=INK)
    ax.legend(frameon=False, labelcolor=INK_2)
    style_axes(ax)
    fig.tight_layout()
    return fig


def save(fig: plt.Figure, filename: str) -> None:
    fig.savefig(FIG_DIR / filename, dpi=DPI)
    plt.close(fig)
    print(f"saved {FIG_DIR / filename}")


def main() -> None:
    config = SimConfig()  # paper defaults, 1000 paths
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    results = {name: run(name, GAMMA, config) for name in STRATEGIES}
    n = config.n_paths

    save(plot_example_path(results["inventory"], GAMMA), "example_path.png")
    save(
        plot_histograms(
            results,
            "final_pnl",
            "final PnL",
            f"Final PnL over {n} sessions (γ = {GAMMA})",
        ),
        "pnl_histogram.png",
    )
    save(
        plot_histograms(
            results,
            "final_inventory",
            "final inventory",
            f"Final inventory over {n} sessions (γ = {GAMMA})",
        ),
        "inventory_histogram.png",
    )
    save(plot_risk_return(config), "risk_return.png")


if __name__ == "__main__":
    main()
