"""Cobertura delta de una call vendida, escrita a mano y vectorizada sobre trayectorias.

Quien vende una call cobra una prima y queda expuesto a que el subyacente suba. Black-Scholes
dice que esa exposición se puede neutralizar manteniendo en cada instante ``delta`` acciones
del subyacente, financiadas con una cuenta de caja que rinde el tipo libre de riesgo. Si la
cobertura se ajustase de forma continua y la volatilidad realizada fuese exactamente la usada
para calcular la delta, el resultado final sería cero en todas las trayectorias. En la
práctica se ajusta un número finito de veces, cuesta dinero negociar, y la volatilidad que
de verdad se realiza no es la de la prima: este módulo mide cuánto importa cada cosa.

Reutiliza el precio y la delta de Black-Scholes del proyecto 6 sin duplicarlos, con el mismo
mecanismo de carga por ruta que ya usan los proyectos 7, 8, 10, 13, 14 y 15.
"""

import importlib.util
import sys
from pathlib import Path

import numpy as np


def _load_from_project(relative_project: str, module_filename: str, module_alias: str):
    """Carga un módulo de otro proyecto del portfolio por ruta de archivo, retirando y
    restaurando las entradas "config" de sys.modules para que los dos paquetes "config"
    (el de este proyecto y el del cargado) no se pisen."""
    module_path = Path(__file__).resolve().parents[2] / relative_project / "src" / module_filename

    saved_config_modules = {
        name: mod for name, mod in sys.modules.items() if name == "config" or name.startswith("config.")
    }
    for name in saved_config_modules:
        del sys.modules[name]

    try:
        spec = importlib.util.spec_from_file_location(module_alias, module_path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        for name in [n for n in sys.modules if n == "config" or n.startswith("config.")]:
            del sys.modules[name]
        sys.modules.update(saved_config_modules)

    return module


_black_scholes = _load_from_project(
    "proyecto-6-opciones-volatilidad-implicita", "black_scholes.py", "proyecto6_black_scholes"
)
bs_price = _black_scholes.bs_price
bs_delta = _black_scholes.delta


def simulate_gbm_paths(
    spot: float, drift: float, vol: float, maturity: float, n_steps: int, n_paths: int, seed: int
) -> np.ndarray:
    """Trayectorias de un movimiento browniano geométrico con paso exacto (sin error de
    discretización): matriz (n_paths, n_steps + 1) cuya primera columna es el spot.

        S(t + dt) = S(t) exp((mu - sigma^2 / 2) dt + sigma sqrt(dt) Z)
    """
    rng = np.random.default_rng(seed)
    dt = maturity / n_steps
    shocks = rng.standard_normal((n_paths, n_steps))
    log_steps = (drift - 0.5 * vol**2) * dt + vol * np.sqrt(dt) * shocks
    log_paths = np.concatenate([np.zeros((n_paths, 1)), np.cumsum(log_steps, axis=1)], axis=1)
    return spot * np.exp(log_paths)


def hedge_deltas(paths: np.ndarray, strike: float, maturity: float, rate: float, hedge_vol: float) -> np.ndarray:
    """Acciones mantenidas entre cada ajuste: la delta de la call en cada instante de ajuste,
    con la volatilidad de cobertura. Matriz (n_paths, n_steps): la columna i es la posición
    desde el instante i hasta el i + 1. En el vencimiento no se calcula delta (T = 0)."""
    n_steps = paths.shape[1] - 1
    times_to_expiry = maturity * (1 - np.arange(n_steps) / n_steps)
    return bs_delta(paths[:, :-1], strike, times_to_expiry, rate, hedge_vol, "call")


def hedge_short_call(
    paths: np.ndarray,
    strike: float,
    maturity: float,
    rate: float,
    sell_vol: float,
    hedge_vol: float,
    cost_rate: float = 0.0,
) -> dict[str, np.ndarray | float]:
    """Vende una call a ``sell_vol`` y la cubre con la delta calculada a ``hedge_vol``,
    ajustando en cada columna de ``paths``. Devuelve el P&L de cada trayectoria en el
    vencimiento, junto con sus piezas.

    La cartera es autofinanciada: todo lo que se compra sale de la cuenta de caja y todo lo
    que se vende entra en ella; la caja crece al tipo ``rate``. Cada compraventa de acciones
    paga ``cost_rate`` veces el nominal negociado, también el cierre final de la posición.

        caja_0       = prima - delta_0 S_0 - coste
        caja_(i+1)   = caja_i e^(r dt) - (delta_(i+1) - delta_i) S_(i+1) - coste
        P&L_T        = caja_N + delta_(N-1) S_T - coste de cierre - max(S_T - K, 0)
    """
    n_steps = paths.shape[1] - 1
    dt = maturity / n_steps
    growth = np.exp(rate * dt)
    premium = float(bs_price(paths[0, 0], strike, maturity, rate, sell_vol, "call"))
    deltas = hedge_deltas(paths, strike, maturity, rate, hedge_vol)

    trades = np.diff(deltas, axis=1, prepend=0.0)  # acciones compradas en cada instante
    trade_cost = cost_rate * np.abs(trades) * paths[:, :-1]
    closing_cost = cost_rate * np.abs(deltas[:, -1]) * paths[:, -1]

    cash = np.full(paths.shape[0], premium)
    for i in range(n_steps):
        cash = cash * (growth if i > 0 else 1.0) - trades[:, i] * paths[:, i] - trade_cost[:, i]
    cash = cash * growth  # último tramo, del último ajuste al vencimiento

    payoff = np.maximum(paths[:, -1] - strike, 0.0)
    pnl = cash + deltas[:, -1] * paths[:, -1] - closing_cost - payoff
    total_costs = trade_cost.sum(axis=1) + closing_cost
    return {"pnl": pnl, "premium": premium, "payoff": payoff, "costs": total_costs, "deltas": deltas}


def hedging_gains(paths: np.ndarray, deltas: np.ndarray, maturity: float, rate: float) -> np.ndarray:
    """Ganancia acumulada de la cartera de cobertura sin costes, escrita de otra forma: cada
    tramo aporta delta_i (S_(i+1) - S_i e^(r dt)), capitalizado hasta el vencimiento. Sirve
    para comprobar que ``hedge_short_call`` es autofinanciada: prima capitalizada + estas
    ganancias - payoff debe dar exactamente el mismo P&L."""
    n_steps = paths.shape[1] - 1
    dt = maturity / n_steps
    excess_moves = paths[:, 1:] - paths[:, :-1] * np.exp(rate * dt)
    capitalisation = np.exp(rate * dt * (n_steps - 1 - np.arange(n_steps)))
    return (deltas * excess_moves * capitalisation).sum(axis=1)


def realized_volatility(paths: np.ndarray, maturity: float) -> np.ndarray:
    """Volatilidad anualizada realizada por cada trayectoria: raíz de la suma de retornos
    logarítmicos al cuadrado dividida por el tiempo (sin restar la media, como en los
    contratos de varianza)."""
    log_returns = np.diff(np.log(paths), axis=1)
    return np.sqrt((log_returns**2).sum(axis=1) / maturity)
