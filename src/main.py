"""Punto de entrada de Delta Hedging P&L.

1. Simulación: vende una call a un mes y la cubre con la delta, para medir el error de
   cobertura, cómo cae con el número de ajustes, el efecto de los costes y el P&L de vender
   por encima de la volatilidad realizada.
2. Datos reales: vende cada mes una call en el dinero sobre SPY al precio del VIX y la cubre
   a diario con los cierres reales.

Se ejecuta con el intérprete propio del proyecto: ``python src/main.py``.
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config.cobertura_delta import (  # noqa: E402
    HEDGE_STEPS_GRID,
    HISTORY_PERIOD,
    IMPLIED_VOL,
    N_PATHS,
    OPTION_DAYS,
    REALIZED_VOL,
    REBALANCES_PER_DAY,
    RISK_FREE_RATE,
    SEED,
    SPOT,
    STRIKE_MONEYNESS,
    TICKER,
    TRADING_DAYS_PER_YEAR,
    TRANSACTION_COST_BP,
    VOL_INDEX_TICKER,
)
from analysis import convergence_slope, convergence_study, summary  # noqa: E402
from dashboard import build_dashboard  # noqa: E402
from data import load_or_download_closes  # noqa: E402
from hedging import bs_price, hedge_short_call, realized_volatility, simulate_gbm_paths  # noqa: E402
from historical import monthly_short_calls, summarise, variance_premium_correlation  # noqa: E402
from visualize import plot_hedging_error, plot_real_pnl  # noqa: E402

OUTPUTS = Path(__file__).resolve().parent.parent / "outputs"

# El subyacente simulado sube a un 8 % anual: con la cobertura delta, el resultado no debe
# depender de esta cifra (se comprueba en los tests); se fija solo para que la simulación
# tenga una deriva realista y no la neutral al riesgo.
_SIMULATED_DRIFT = 0.08


def _paths(n_steps: int, vol: float):
    maturity = OPTION_DAYS / TRADING_DAYS_PER_YEAR
    return simulate_gbm_paths(SPOT, _SIMULATED_DRIFT, vol, maturity, n_steps, N_PATHS, SEED)


def run_simulation() -> dict:
    """Las cuatro preguntas de la simulación, con las mismas trayectorias para todas."""
    maturity = OPTION_DAYS / TRADING_DAYS_PER_YEAR
    strike = SPOT * STRIKE_MONEYNESS
    cost_rate = TRANSACTION_COST_BP / 10_000
    main_steps = OPTION_DAYS * REBALANCES_PER_DAY

    # 1. Error de cobertura frente al número de ajustes (vender y cubrir a la volatilidad real).
    paths_by_steps = {n: _paths(n, REALIZED_VOL) for n in HEDGE_STEPS_GRID}
    study = convergence_study(paths_by_steps, strike, maturity, RISK_FREE_RATE, REALIZED_VOL)
    pnl_by_steps = {
        n: hedge_short_call(p, strike, maturity, RISK_FREE_RATE, REALIZED_VOL, REALIZED_VOL)["pnl"]
        for n, p in paths_by_steps.items()
    }
    slope = convergence_slope(list(study), [row["std"] for row in study.values()])

    # 2. Costes de transacción: P&L medio con y sin costes según la frecuencia de ajuste.
    cost_study = convergence_study(paths_by_steps, strike, maturity, RISK_FREE_RATE, REALIZED_VOL, cost_rate)

    # 3. Vender por encima de la volatilidad realizada y cubrir con la realizada. Sin costes:
    #    se compara con la diferencia de precios de Black-Scholes, que tampoco los incluye.
    paths = _paths(main_steps, REALIZED_VOL)
    premium_trade = hedge_short_call(paths, strike, maturity, RISK_FREE_RATE, IMPLIED_VOL, REALIZED_VOL)
    theory = (
        bs_price(SPOT, strike, maturity, RISK_FREE_RATE, IMPLIED_VOL, "call")
        - bs_price(SPOT, strike, maturity, RISK_FREE_RATE, REALIZED_VOL, "call")
    ) * np.exp(RISK_FREE_RATE * maturity)

    # 4. P&L frente a la volatilidad que realiza cada trayectoria (vendiendo y cubriendo a la
    #    implícita, como hace el mercado): gana quien vende más cara de lo que luego se mueve.
    market_style = hedge_short_call(paths, strike, maturity, RISK_FREE_RATE, IMPLIED_VOL, IMPLIED_VOL, cost_rate)

    return {
        "study": study,
        "cost_study": cost_study,
        "pnl_by_steps": pnl_by_steps,
        "slope": slope,
        "premium_trade": summary(premium_trade["pnl"]),
        "theory": float(theory),
        "scatter_realized": realized_volatility(paths, maturity),
        "scatter_pnl": market_style["pnl"],
        "implied_vol": IMPLIED_VOL,
    }


def run_historical():
    """El ejercicio real mes a mes, con su resumen."""
    closes = load_or_download_closes([TICKER, VOL_INDEX_TICKER], HISTORY_PERIOD)
    trades = monthly_short_calls(
        closes[TICKER],
        closes[VOL_INDEX_TICKER],
        option_days=OPTION_DAYS,
        moneyness=STRIKE_MONEYNESS,
        rate=RISK_FREE_RATE,
        cost_rate=TRANSACTION_COST_BP / 10_000,
        trading_days_per_year=TRADING_DAYS_PER_YEAR,
    )
    return trades, summarise(trades), variance_premium_correlation(trades)


def main() -> None:
    """Ejecuta todo el pipeline una vez."""
    sim = run_simulation()
    trades, real, correlation = run_historical()

    print("Delta Hedging P&L")
    print(f"Option: {OPTION_DAYS}-day call, strike {STRIKE_MONEYNESS:.0%} of spot, costs {TRANSACTION_COST_BP:.1f} bp")
    for steps, row in sim["study"].items():
        print(f"Hedging error std with {steps} rebalances: {row['std']:.4f}")
    print(f"Convergence slope (log std vs log rebalances): {sim['slope']:.3f}")
    print(f"Mean P&L selling at {IMPLIED_VOL:.0%}, hedging at {REALIZED_VOL:.0%}: {sim['premium_trade']['mean']:.4f} (theory {sim['theory']:.4f})")
    print(f"Real exercise ({TICKER}, {real['n_months']} months): mean P&L {real['mean_pnl_pct']:.3f}% of spot per month")
    print(f"Months with a profit: {real['win_rate']:.1%}")
    print(f"Mean volatility premium (implied - realized): {real['mean_vol_premium'] * 100:.2f} vol points")
    print(f"Worst month: {real['worst_month_pct']:.3f}% of spot")
    print(f"Correlation of monthly P&L with implied minus realized variance: {correlation:.3f}")

    OUTPUTS.mkdir(exist_ok=True)
    metrics = {
        "convergence_slope": sim["slope"],
        "hedging_error_std": {str(k): v["std"] for k, v in sim["study"].items()},
        "premium_trade_mean_pnl": sim["premium_trade"]["mean"],
        "premium_trade_theory": sim["theory"],
        **{f"real_{k}": v for k, v in real.items()},
        "real_variance_premium_correlation": correlation,
    }
    (OUTPUTS / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    plot_hedging_error(sim["pnl_by_steps"])
    plot_real_pnl(trades)
    build_dashboard(sim=sim, trades=trades, real=real, correlation=correlation)
    print("Dashboard written to outputs/dashboard.html")


if __name__ == "__main__":
    main()
