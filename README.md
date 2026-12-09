# 🛡️ Delta Hedging P&L

> Sell an option, hedge it with its delta, and measure what is left: the hedging error, how fast it shrinks with rebalancing, what transaction costs take back, and what a volatility seller actually earned on ten years of real SPY prices.

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-vectorised%20Monte%20Carlo-013243?logo=numpy&logoColor=white)
![Plotly](https://img.shields.io/badge/Plotly-dashboard-3F4F75?logo=plotly&logoColor=white)
![yfinance](https://img.shields.io/badge/yfinance-SPY%20%26%20VIX-blueviolet)
![tests](https://github.com/mariatejedorg/delta-hedging-pnl/actions/workflows/tests.yml/badge.svg)

---

## What it does

Black-Scholes says a sold call can be neutralised by holding *delta* shares of the underlying at every instant. This project takes that claim literally and checks what survives contact with reality:

1. **Simulation.** It sells a one-month at-the-money call and delta-hedges it on 20,000 simulated paths, in a self-financing account, rebalancing 7, 21, 63 or 210 times. It measures the distribution of the hedging error, how it decays with the number of rebalances, how transaction costs grow with it, and the P&L of selling above the volatility the underlying actually realises.
2. **Real data.** Every month for ten years it sells a one-month at-the-money call on SPY, priced at that day's VIX, and hedges it daily with the real closing prices. The result is a direct measurement of the **variance risk premium**: what the market pays for implied volatility compared with what is then realised.

## Why this project is different from the rest of the portfolio

Project 6 *priced* options and inverted Black-Scholes for implied volatility; this project *trades* one. The pricing formula and its delta are reused from Project 6 unchanged (loaded by path, the same mechanism Projects 7, 8, 10 and 13-15 use). What is new is everything around the formula: the self-financing hedge, the discretisation error, transaction costs, and the identity that explains the P&L of any delta-hedged option book.

## Dashboard preview

| Hedging error by number of rebalances | Real exercise on SPY |
|---|---|
| ![Hedging error](outputs/hedging_error.png) | ![Real P&L](outputs/real_pnl.png) |

The interactive version is [`outputs/dashboard.html`](outputs/dashboard.html): double-click to open it, no server required.

## Project structure

```
proyecto-16-cobertura-delta/
├── config/cobertura_delta.py   <- option, volatilities, rebalancing, costs, simulation, real data
├── src/
│   ├── hedging.py              <- GBM paths, self-financing delta hedge, hedging gains, realised vol
│   ├── analysis.py             <- error statistics, 1/sqrt(N) convergence, gamma P&L formula
│   ├── historical.py           <- monthly short call on SPY sold at the VIX, hedged daily
│   ├── data.py                 <- SPY and VIX closes (yfinance), one-day cache
│   ├── visualize.py            <- static PNGs for this README
│   ├── dashboard.py            <- self-contained interactive dashboard (Plotly)
│   └── main.py                 <- runs the simulation and the real exercise
├── tests/                      <- 28 tests, offline
├── outputs/                    <- dashboard.html, metrics.json, PNGs
└── quant-project.toml          <- manifest; depends on Project 6
```

## How to run it

```bash
python -m venv venv
source venv/bin/activate  # on Windows: venv\Scripts\activate
pip install -r requirements.txt
python src/main.py
```

Or from the workbench: `qw run cobertura-delta`. **Requires Project 6 (`proyecto-6-opciones-volatilidad-implicita`) as a sibling folder**, because Black-Scholes is loaded from it rather than copied.

## The method

**The hedge.** At the start the seller receives the Black-Scholes premium at the selling volatility and buys `delta` shares, financing them from a cash account that earns the risk-free rate. At every rebalance the position is moved to the new delta, buying or selling against cash and paying a proportional cost on the shares traded. At expiry the shares are sold and the option's payoff is paid:

```
cash_0     = premium - delta_0 S_0 - cost
cash_(i+1) = cash_i e^(r dt) - (delta_(i+1) - delta_i) S_(i+1) - cost
P&L_T      = cash_N + delta_(N-1) S_T - closing cost - max(S_T - K, 0)
```

**The identity behind every result.** Over each interval, a sold and delta-hedged call earns approximately

```
1/2 * gamma * S^2 * (sigma_hedge^2 * dt - (dS / S)^2)
```

It makes money when the underlying moves less than the hedging volatility assumes, and loses when it moves more. Summed over the life of the option, that is the P&L: a short option position is a bet on realised variance staying below implied variance.

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

Every result is checked against Black-Scholes theory before any real data is touched, with fixed seeds and explicit Monte Carlo tolerances:

- hedging at the true volatility has a zero mean P&L, whether the stock drifts up 30% a year or down 30%;
- the hedging error falls as `1/sqrt(N)` (slope −0.5 measured in log-log);
- selling at 24% what moves at 20% earns the Black-Scholes price difference, capitalised to expiry;
- the hedge is self-financing: premium + hedging gains − payoff reproduces the P&L to 1e-10;
- with costs, more rebalancing always costs more; without costs, the frequency does not move the mean;
- the gamma formula correlates above 0.97 with the simulated P&L;
- each real month uses only prices inside its own window.

The tests run offline on synthetic data and never write into `outputs/` or `data/`. They are skipped when the sibling Project 6 is not checked out.

## Results

_(simulation with 20,000 paths, seed 42; real exercise on SPY and the VIX, 119 months to December 2026)_

| | Value |
|---|---|
| Hedging error std, 7 / 21 / 63 / 210 rebalances | 0.730 / 0.429 / 0.251 / 0.139 |
| Convergence slope (log std vs log rebalances) | −0.488 (theory −0.5) |
| Mean P&L selling at 24%, hedging at 20% | 0.4596 (Black-Scholes difference 0.4605) |
| Real: mean P&L per month | +0.30% of spot |
| Real: months with a profit | 81.5% |
| Real: mean implied minus realised volatility | +3.5 vol points |
| Real: worst month | −2.4% of spot (option sold 20 March 2025) |
| Real: correlation of monthly P&L with implied − realised variance | 0.56 |

## Key findings

- **The hedging error falls exactly as fast as theory says, and no faster.** Quadrupling the rebalances halves the error (slope −0.49). Removing it entirely would need continuous trading, and with costs the mean P&L becomes more negative at every step: there is an optimal rebalancing frequency, and it is not "as often as possible".
- **Selling volatility on SPY paid in four months out of five.** Over 119 months the VIX priced options 3.5 vol points above the volatility SPY then realised, and the seller earned 0.30% of spot per month. That is the variance risk premium: investors pay to be insured against volatility.
- **The losses are rare and large.** The worst month, the option sold on 20 March 2025, met a realised volatility of 50% against 19.8% implied. The profile of short volatility is many small gains and occasional sharp losses, which is why the premium exists.
- **The real P&L is explained by implied minus realised variance, but only partly (correlation 0.56).** The P&L weights each move by gamma, which is largest when the price is near the strike, while realised variance weights every move equally. A large move early in the month, far from the strike by expiry, costs less than the same move on the last day.

## Concepts to be able to explain in an interview

- **Why a delta-hedged option's P&L does not depend on the stock's drift**: the hedge removes the first-order exposure to price direction; what is left is exposure to the *size* of moves (gamma), not their sign.
- **The gamma-theta trade-off**: a short option collects theta every day and pays gamma on every large move; break-even is exactly when realised volatility equals the hedging volatility.
- **Why the hedging error scales as 1/sqrt(N)**: each interval contributes an independent error whose variance is proportional to dt squared; summing N of them gives a variance proportional to 1/N.
- **Self-financing portfolio**: no money enters or leaves after the start; this is what makes "premium + hedging gains − payoff" an identity rather than an approximation.
- **Variance risk premium**: why implied volatility is on average above realised volatility, and why selling it is compensation for crash risk, not free money.
- **Limitations stated, not hidden**: the VIX is the S&P 500's 30-calendar-day implied volatility, not SPY's at the exact strike and expiry; prices are dividend-adjusted closes; the risk-free rate is constant.
