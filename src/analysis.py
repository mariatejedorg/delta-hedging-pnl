"""Análisis del error de cobertura: estadísticos, convergencia con el número de ajustes y la
descomposición del P&L en gamma por (varianza implícita - varianza realizada).

La identidad que explica todo el proyecto: en cada tramo, una call vendida y cubierta con la
delta gana o pierde aproximadamente

    1/2 * gamma * S^2 * (sigma_cobertura^2 * dt - (dS / S)^2)

es decir, gana si el subyacente se mueve menos de lo que la volatilidad de cobertura supone y
pierde si se mueve más. Sumado sobre toda la vida de la opción, eso es el P&L.
"""

import numpy as np

from hedging import _black_scholes, hedge_short_call


def summary(pnl: np.ndarray) -> dict[str, float]:
    """Media, desviación típica y percentiles 5 y 95 del P&L por trayectoria."""
    return {
        "mean": float(np.mean(pnl)),
        "std": float(np.std(pnl, ddof=1)),
        "p05": float(np.percentile(pnl, 5)),
        "p95": float(np.percentile(pnl, 95)),
    }


def convergence_slope(steps: list[int], stds: list[float]) -> float:
    """Pendiente de log(desviación típica) frente a log(número de ajustes), por mínimos
    cuadrados. La teoría dice -1/2: cuadruplicar los ajustes divide el error entre dos."""
    slope, _ = np.polyfit(np.log(steps), np.log(stds), 1)
    return float(slope)


def convergence_study(
    paths_by_steps: dict[int, np.ndarray],
    strike: float,
    maturity: float,
    rate: float,
    vol: float,
    cost_rate: float = 0.0,
) -> dict[int, dict[str, float]]:
    """Para cada número de ajustes, vende a ``vol``, cubre a ``vol`` y resume el P&L. Las
    trayectorias de cada entrada deben moverse con esa misma ``vol``: así lo único que
    cambia entre filas es la frecuencia de cobertura."""
    return {
        steps: summary(hedge_short_call(paths, strike, maturity, rate, vol, vol, cost_rate)["pnl"])
        for steps, paths in paths_by_steps.items()
    }


def gamma_pnl(paths: np.ndarray, strike: float, maturity: float, rate: float, hedge_vol: float) -> np.ndarray:
    """Aproximación del P&L de cobertura por la fórmula de gamma: suma, tramo a tramo, de
    1/2 * gamma * S^2 * (sigma^2 dt - (S_(i+1)/S_i - 1)^2). Ignora el efecto del tipo de
    interés sobre la caja, que es de segundo orden para una opción de un mes."""
    n_steps = paths.shape[1] - 1
    dt = maturity / n_steps
    times = maturity * (1 - np.arange(n_steps) / n_steps)
    gammas = _black_scholes.gamma(paths[:, :-1], strike, times, rate, hedge_vol)
    simple_returns = paths[:, 1:] / paths[:, :-1] - 1
    return (0.5 * gammas * paths[:, :-1] ** 2 * (hedge_vol**2 * dt - simple_returns**2)).sum(axis=1)
