"""El ejercicio con datos reales: vender cada mes una call en el dinero a un mes sobre SPY,
al precio que marca el VIX de ese día, y cubrirla a diario con los cierres reales.

Es la operación de un vendedor de volatilidad. Su resultado mide la prima de riesgo de
varianza: lo que el mercado cobra por la volatilidad implícita frente a la que luego se
realiza. Limitación declarada: el VIX es la volatilidad implícita a 30 días naturales del
S&P 500 (no de SPY a ese strike exacto), así que es una aproximación de la prima real.
"""

import numpy as np
import pandas as pd

from hedging import hedge_short_call, realized_volatility


def monthly_short_calls(
    spot: pd.Series,
    implied_vol_pct: pd.Series,
    *,
    option_days: int,
    moneyness: float,
    rate: float,
    cost_rate: float,
    trading_days_per_year: int,
) -> pd.DataFrame:
    """Una fila por mes: la opción se vende al cierre de la sesión ``i`` con la volatilidad
    implícita de ese cierre, se cubre con los ``option_days`` cierres siguientes y vence en el
    último. Ventanas consecutivas, sin solaparse. Cada fila usa solo precios de su ventana:
    ninguna decisión mira el futuro.

    El P&L se da también en % del spot de venta, para que meses con SPY a 200 y a 600 sean
    comparables.
    """
    maturity = option_days / trading_days_per_year
    rows = []
    for start in range(0, len(spot) - option_days, option_days):
        window = spot.iloc[start : start + option_days + 1].to_numpy()[None, :]
        sold_vol = float(implied_vol_pct.iloc[start]) / 100
        strike = moneyness * window[0, 0]
        result = hedge_short_call(window, strike, maturity, rate, sold_vol, sold_vol, cost_rate)
        pnl = float(result["pnl"][0])
        rows.append(
            {
                "sold_on": spot.index[start],
                "expires_on": spot.index[start + option_days],
                "spot": window[0, 0],
                "implied_vol": sold_vol,
                "realized_vol": float(realized_volatility(window, maturity)[0]),
                "premium": result["premium"],
                "payoff": float(result["payoff"][0]),
                "pnl": pnl,
                "pnl_pct_spot": pnl / window[0, 0] * 100,
            }
        )
    return pd.DataFrame(rows)


def summarise(trades: pd.DataFrame) -> dict[str, float]:
    """Cifras del ejercicio real: P&L medio y acumulado (en % del spot), proporción de meses
    con beneficio y prima de volatilidad media (implícita menos realizada, en puntos)."""
    return {
        "n_months": int(len(trades)),
        "mean_pnl_pct": float(trades["pnl_pct_spot"].mean()),
        "total_pnl_pct": float(trades["pnl_pct_spot"].sum()),
        "win_rate": float((trades["pnl"] > 0).mean()),
        "mean_vol_premium": float((trades["implied_vol"] - trades["realized_vol"]).mean()),
        "worst_month_pct": float(trades["pnl_pct_spot"].min()),
    }


def variance_premium_correlation(trades: pd.DataFrame) -> float:
    """Correlación entre el P&L de cada mes y su (varianza implícita - varianza realizada):
    la teoría dice que el segundo explica el primero."""
    variance_gap = trades["implied_vol"] ** 2 - trades["realized_vol"] ** 2
    return float(np.corrcoef(variance_gap, trades["pnl_pct_spot"])[0, 1])
