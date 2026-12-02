# inventory-skew

[![CI](https://github.com/albfl/inventory-skew/actions/workflows/ci.yml/badge.svg)](https://github.com/albfl/inventory-skew/actions/workflows/ci.yml)

A small Monte Carlo simulator of a market maker, built to understand the core
trade-off of market making: **earning the spread vs. carrying inventory risk**.

It implements the classic Avellaneda–Stoikov (2008) model and compares an
**inventory-aware** quoting strategy against a **symmetric** benchmark that ignores
inventory. With the paper's parameters, skewing quotes by inventory gives up about
6% of average profit and **halves the volatility of profit and loss (PnL)**.

This is a learning project: a toy model with explicit assumptions, not a trading
strategy. The [limitations](#limitations) section lists what a real desk would do
differently.

Built with Claude as a tutor and reviewer. I wrote the core modules (price, fills, strategies, simulator, metrics, experiment script), with Claude reviewing code and explaining market making concepts. I used Claude to write the test suites, the plotting script and the first draft of this README.

![One simulated session](docs/figures/example_path.png)

*One simulated session. The market maker quotes a bid and an ask around the
mid-price; blue dots are buys (bid filled), orange dots are sells (ask filled).
Around t = 0.4 it gets short 4 units and shifts both quotes above the mid to buy back.*

---

## What a market maker does

A market maker continuously quotes a price to buy (bid) and a price to sell (ask).
When other traders trade against both quotes, it earns the difference, the
**spread**, much like a casino earns a small edge on every bet.

The catch is that trades rarely arrive in matched pairs. After a run of sells from
other traders, the market maker is left holding stock (it is **long**). If the
price then falls, the losses on that inventory can wipe out many spreads.

So a market maker has two levers:

- **How wide to quote.** A tight spread means many fills but little earned per
  fill. A wide spread means more per fill, but fewer fills.
- **Where to centre the quotes.** When long, quote lower so that selling becomes
  more likely and buying less likely, pushing inventory back toward zero.

The Avellaneda–Stoikov model gives a closed-form answer for both.

## The model

**Mid-price.** An arithmetic random walk (discretised Brownian motion):

$$S_{t+\Delta t} = S_t + \sigma \sqrt{\Delta t}\, Z, \qquad Z \sim \mathcal{N}(0, 1)$$

There is no drift: the market maker cannot predict the price, so its only edge is
the spread.

**Fills.** Market orders arrive as a Poisson process. A quote at distance
$\delta$ from the mid is hit with intensity

$$\lambda(\delta) = A\, e^{-k\delta}$$

so quotes far from the mid are filled less often. Here $A$ is the baseline order
flow and $k$ controls how fast it decays with distance. In each step, a quote is
filled with probability $1 - e^{-\lambda \Delta t}$. This is the exact Poisson
probability of at least one arrival, which always lies in $[0, 1]$; the paper uses
the first-order approximation $\lambda \Delta t$.

**Inventory strategy.** Quotes are centred on the *reservation price*

$$r = S - q\,\gamma\,\sigma^2\,(T - t)$$

where $q$ is inventory and $\gamma$ is risk aversion. When long ($q > 0$), $r$
falls below the mid and both quotes move down. The skew is stronger when the
market maker is more risk-averse, when volatility is higher, and when more time
is left. It vanishes at the end of the session. The total spread is

$$\delta^a + \delta^b = \gamma\sigma^2(T - t) + \frac{2}{\gamma}\ln\left(1 + \frac{\gamma}{k}\right)$$

The first term is a charge for inventory risk. The second is the spread that best
trades off fill rate against profit per fill.

**Symmetric benchmark.** The same spread, centred on the mid instead of $r$. The
two strategies differ only in the skew, so any difference in results is caused by
the skew alone.

**Parameters** (from the paper): $S_0 = 100$, $T = 1$, $\Delta t = 0.005$
(200 steps), $\sigma = 2$, $A = 140$, $k = 1.5$, starting inventory 0, and 1,000
paths per run.

## Results

Both strategies are run on **the same random numbers** (common random numbers):
identical price paths and identical uniform draws for the fills. Differences
therefore come from the strategy, not from luck.

| γ | strategy | mean PnL | std PnL | Sharpe (per session) | 5th pct PnL | std final inventory |
|---:|---|---:|---:|---:|---:|---:|
| 0.01 | inventory | 60.3 | 9.2 | 6.6 | 45.5 | 5.4 |
| 0.01 | symmetric | 60.7 | 13.1 | 4.6 | 41.1 | 8.3 |
| 0.1 | inventory | 57.2 | 6.4 | 9.0 | 46.7 | 2.9 |
| 0.1 | symmetric | 60.9 | 13.1 | 4.7 | 41.0 | 8.2 |
| 0.5 | inventory | 42.8 | 5.6 | 7.7 | 33.9 | 2.0 |
| 0.5 | symmetric | 53.7 | 10.9 | 4.9 | 36.7 | 6.8 |

The standard error of the mean PnL is 0.2–0.4, so the differences in means are
statistically clear.

![Final PnL distribution](docs/figures/pnl_histogram.png)

![Final inventory distribution](docs/figures/inventory_histogram.png)

**Reading the results (γ = 0.1).** Both strategies earn similar amounts on
average, but the symmetric strategy's PnL has long tails on both sides. The
inventory histogram shows why: without skew, inventory drifts freely out to ±20
units, and that position carries the price risk. The inventory strategy keeps it
mostly within ±4.

![Risk vs return](docs/figures/risk_return.png)

**The role of γ.** As γ grows, the inventory strategy moves down and to the left:
less risk and less return. Its curve lies above and to the left of the symmetric
one throughout. For every symmetric setting, there is an inventory setting with
similar return and much lower risk.

Lower risk is not automatically better, though. At γ = 0.5 the strategy is so
cautious that its bad day (5th percentile 33.9) is *worse* than the symmetric
strategy's (36.7): it gives up more profit than it saves in risk. The best
risk-adjusted result here is around γ = 0.1. Choosing γ is a business decision
about risk appetite, not a free lunch.

## Design and testing

- **Modules**, each tested separately:
  - `price.py`: the random walk;
  - `fills.py`: the fill model;
  - `strategies.py`: the two quoters;
  - `simulator.py`: the time loop and accounting;
  - `metrics.py`: the summary statistics.
- **One interface for every strategy.** Each implements `quote(t, s, q) -> (bid, ask)`,
  described by a `Protocol`. The simulator depends only on this interface, so
  adding a strategy requires no change to the simulator.
- **Fast enough without compiled code.** The simulator loops over time, because
  quotes depend on inventory, which depends on past fills. It is vectorised
  across paths: 1,000 paths × 200 steps take well under a second.
- **Reproducible runs.** Randomness comes only from an injected
  `np.random.Generator`, with no global state.
- **Statistical tests** check simulated quantities, such as random-walk increments
  and fill frequencies, against theory. Their tolerances come from standard
  errors, not arbitrary thresholds.
- **Accounting tests:**
  - inventory equals cumulative net fills;
  - cash equals the money received minus the money paid;
  - with no order flow, PnL is exactly zero;
  - with zero volatility, the symmetric quoter can never lose.
- **Metrics are tested on a hand-built two-path example**, so every expected
  value can be checked on paper.
- **CI on GitHub Actions** runs the linter (ruff), a formatting check and the
  tests (pytest) on Python 3.11 and 3.12 for every push.

## Limitations

The model is deliberately simple. What it leaves out, and how a real desk would
handle it:

- **No adverse selection.** Fills are independent of future price moves. In
  reality, informed traders tend to hit your quotes just before the price moves
  against you. Desks measure this with *markouts* (the price move after each
  fill) and widen or pull quotes when flow looks informed. This is the most
  important missing effect.
- **Continuous prices and no queue.** Real exchanges have a tick size and
  price-time priority, so where you are in the queue at a price level matters.
  Here a quote is a point on a continuous line, and fill probability depends only
  on distance from the mid.
- **No fees, rebates or latency.** These often decide whether a quoting
  strategy is profitable at all.
- **No market impact.** The mid ignores the market maker's own trades, and every
  fill is exactly one unit.
- **Simplistic price dynamics.** Volatility is constant, there are no jumps, and
  the arithmetic random walk can in principle go negative (negligible with these
  parameters).
- **No hard risk limits, and a single instrument.** Real desks cap inventory and
  hedge across correlated instruments, such as an ETF against its constituents.
- **Terminal inventory valued at the mid**, with no cost to close the position.

## Next steps

- **Informed traders and markouts.** Add a fraction of traders who know the next
  price move (in the spirit of Glosten–Milgrom), and measure how much of each
  strategy's spread income they take back.
- **Volatility regimes.** Let σ switch between calm and volatile states with a
  two-state Markov chain, and compare a strategy that knows the regime with one
  that does not.
- **Misjudged volatility.** Run the strategy with a σ different from the market's.
- **Inventory limits.** Stop quoting one side when |q| reaches a cap.

## Project structure

```
src/inventory_skew/
    price.py        random-walk mid-price
    fills.py        Poisson fill model
    strategies.py   InventoryQuoter, SymmetricQuoter, Quoter protocol
    simulator.py    SimConfig, SimResult, simulate()
    metrics.py      Summary, summarize()
scripts/
    run_experiments.py   gamma sweep -> results/summary.csv
    make_plots.py        figures -> docs/figures/
tests/                   pytest suite
```

## Running it

```bash
git clone git@github.com:albfl/inventory-skew.git
cd inventory-skew
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

pytest                               # run the tests
python scripts/run_experiments.py    # print the results table
python scripts/make_plots.py         # regenerate the figures
```

## Reference

M. Avellaneda and S. Stoikov, "High-frequency trading in a limit order book",
*Quantitative Finance* 8(3), 217–224, 2008.
