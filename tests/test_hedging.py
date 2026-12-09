"""Tests del motor de cobertura delta: cada resultado contra lo que la teoría de Black-Scholes
dice que debe pasar, con semilla fija y tolerancias explícitas de Monte Carlo."""

import numpy as np
import pytest

from analysis import convergence_slope, convergence_study, gamma_pnl, summary
from hedging import (
    bs_delta,
    bs_price,
    hedge_deltas,
    hedge_short_call,
    hedging_gains,
    realized_volatility,
    simulate_gbm_paths,
)

S, K, T, R = 100.0, 100.0, 21 / 252, 0.045
VOL = 0.20


def _paths(n_steps: int, vol: float = VOL, n_paths: int = 20_000, seed: int = 1, drift: float = 0.08):
    return simulate_gbm_paths(S, drift, vol, T, n_steps, n_paths, seed)


# ------------------------------------------------------------- simulación
def test_paths_start_at_the_spot_and_have_one_column_per_step():
    paths = _paths(n_steps=21, n_paths=5)

    assert paths.shape == (5, 22)
    assert (paths[:, 0] == S).all()
    assert (paths > 0).all()


def test_the_terminal_log_price_has_the_gbm_mean_and_variance():
    log_growth = np.log(_paths(n_steps=21, n_paths=200_000)[:, -1] / S)

    assert log_growth.mean() == pytest.approx((0.08 - 0.5 * VOL**2) * T, abs=4e-4)
    assert log_growth.var() == pytest.approx(VOL**2 * T, rel=0.01)


def test_realized_volatility_of_many_steps_is_close_to_the_true_one():
    realized = realized_volatility(_paths(n_steps=2_000, n_paths=200), T)

    assert realized.mean() == pytest.approx(VOL, rel=0.01)


# ------------------------------------------------------------------ deltas
def test_hedge_ratios_are_the_black_scholes_deltas_with_the_time_left_at_each_rebalance():
    paths = _paths(n_steps=4, n_paths=3)

    deltas = hedge_deltas(paths, K, T, R, VOL)

    assert deltas.shape == (3, 4)
    # El instante 2 de 4 es la mitad de la vida: la delta usa el tiempo que queda, T/2, no T.
    assert deltas[:, 2] == pytest.approx(bs_delta(paths[:, 2], K, T / 2, R, VOL, "call"))


def test_deltas_of_a_call_lie_between_zero_and_one():
    # Cerca del vencimiento, muy dentro o muy fuera de dinero, llegan a 0 o 1 en coma flotante.
    deltas = hedge_deltas(_paths(n_steps=21, n_paths=500), K, T, R, VOL)

    assert ((deltas >= 0) & (deltas <= 1)).all()


# ----------------------------------------------- autofinanciación y signos
def test_the_hedge_is_self_financing():
    # Prima capitalizada + ganancias de la cobertura - payoff = P&L, sin ninguna entrada de caja.
    paths = _paths(n_steps=21, n_paths=2_000)
    result = hedge_short_call(paths, K, T, R, VOL, VOL)

    reconstructed = result["premium"] * np.exp(R * T) + hedging_gains(paths, result["deltas"], T, R) - result["payoff"]

    assert reconstructed == pytest.approx(result["pnl"], abs=1e-10)


def test_the_premium_is_the_black_scholes_price_at_the_selling_volatility():
    result = hedge_short_call(_paths(n_steps=7, n_paths=10), K, T, R, 0.3, VOL)

    assert result["premium"] == pytest.approx(bs_price(S, K, T, R, 0.3, "call"))


def test_an_unhedged_short_call_loses_exactly_the_payoff_minus_the_capitalised_premium():
    # Volatilidad de cobertura casi nula y strike enorme: delta = 0, nunca se compran acciones.
    paths = _paths(n_steps=21, n_paths=1_000)
    result = hedge_short_call(paths, 1e6, T, R, VOL, 1e-6)

    expected = result["premium"] * np.exp(R * T) - np.maximum(paths[:, -1] - 1e6, 0.0)
    assert result["pnl"] == pytest.approx(expected)


# ------------------------------------------------------ teoría de la cobertura
def test_hedging_at_the_true_volatility_has_zero_mean_pnl():
    result = hedge_short_call(_paths(n_steps=63), K, T, R, VOL, VOL)

    standard_error = result["pnl"].std() / np.sqrt(len(result["pnl"]))
    assert abs(result["pnl"].mean()) < 3 * standard_error


def test_the_real_world_drift_does_not_matter_for_a_hedged_option():
    # Con el subyacente cubierto, que suba al 30 % o baje al -30 % anual no cambia el P&L medio.
    bull = hedge_short_call(_paths(n_steps=63, drift=0.30), K, T, R, VOL, VOL)["pnl"]
    bear = hedge_short_call(_paths(n_steps=63, drift=-0.30), K, T, R, VOL, VOL)["pnl"]

    assert bull.mean() == pytest.approx(0.0, abs=0.01)
    assert bear.mean() == pytest.approx(0.0, abs=0.01)


def test_the_hedging_error_falls_as_one_over_the_square_root_of_the_number_of_rebalances():
    stds = [summary(hedge_short_call(_paths(n), K, T, R, VOL, VOL)["pnl"])["std"] for n in (7, 21, 63, 210)]

    assert convergence_slope([7, 21, 63, 210], stds) == pytest.approx(-0.5, abs=0.05)
    assert all(a > b for a, b in zip(stds, stds[1:]))


def test_selling_above_realized_volatility_earns_the_price_difference():
    # Vender a 24 % lo que realmente se mueve a 20 % y cubrir a 20 %: se gana la diferencia
    # de precios de Black-Scholes, capitalizada hasta el vencimiento.
    result = hedge_short_call(_paths(n_steps=210), K, T, R, 0.24, VOL)
    expected = (bs_price(S, K, T, R, 0.24, "call") - bs_price(S, K, T, R, VOL, "call")) * np.exp(R * T)

    standard_error = result["pnl"].std() / np.sqrt(len(result["pnl"]))
    assert result["pnl"].mean() == pytest.approx(expected, abs=3 * standard_error)


def test_selling_below_realized_volatility_loses_money():
    result = hedge_short_call(_paths(n_steps=63, vol=0.30), K, T, R, 0.20, 0.20)

    assert result["pnl"].mean() < -0.3


def test_with_costs_more_rebalancing_costs_more_and_without_costs_it_does_not():
    no_cost = [hedge_short_call(_paths(n, n_paths=5_000, seed=2), K, T, R, VOL, VOL)["pnl"].mean() for n in (7, 21, 63, 210)]
    costly = [hedge_short_call(_paths(n, n_paths=5_000, seed=2), K, T, R, VOL, VOL, 5e-4)["pnl"].mean() for n in (7, 21, 63, 210)]

    assert all(a > b for a, b in zip(costly, costly[1:]))  # cada vez más negativo
    assert max(abs(x) for x in no_cost) < 0.02  # sin costes, la frecuencia no mueve la media


def test_costs_are_charged_on_every_share_traded_including_the_final_unwind():
    paths = _paths(n_steps=7, n_paths=50)
    result = hedge_short_call(paths, K, T, R, VOL, VOL, cost_rate=1e-3)
    deltas = result["deltas"]
    traded = np.abs(np.diff(deltas, axis=1, prepend=0.0)) * paths[:, :-1]
    unwind = np.abs(deltas[:, -1]) * paths[:, -1]

    assert result["costs"] == pytest.approx(1e-3 * (traded.sum(axis=1) + unwind))


# ------------------------------------------------------ descomposición gamma
def test_the_gamma_formula_explains_almost_all_of_the_hedging_pnl():
    paths = _paths(n_steps=210, n_paths=5_000)
    pnl = hedge_short_call(paths, K, T, R, VOL, VOL)["pnl"]

    approximation = gamma_pnl(paths, K, T, R, VOL)

    assert np.corrcoef(approximation, pnl)[0, 1] > 0.97
    assert approximation.mean() == pytest.approx(pnl.mean(), abs=0.01)


def test_a_path_that_moves_more_than_the_hedging_volatility_loses_money():
    paths = _paths(n_steps=63, n_paths=5_000)
    pnl = hedge_short_call(paths, K, T, R, VOL, VOL)["pnl"]
    realized = realized_volatility(paths, T)

    calm, wild = realized < 0.17, realized > 0.23
    assert pnl[calm].mean() > 0 > pnl[wild].mean()


def test_convergence_study_summarises_one_row_per_rebalancing_frequency():
    paths_by_steps = {n: _paths(n, n_paths=2_000) for n in (7, 21)}

    study = convergence_study(paths_by_steps, K, T, R, VOL)

    assert list(study) == [7, 21]
    assert study[21]["std"] < study[7]["std"]
    assert study[7]["p05"] < study[7]["mean"] < study[7]["p95"]
