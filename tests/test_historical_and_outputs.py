"""Tests del ejercicio con datos reales (con series sintéticas, sin red), de la caché de
precios y de la generación de gráficos y dashboard."""

import os
import time

import numpy as np
import pandas as pd
import pytest

import dashboard
import data
import main
import visualize
from historical import monthly_short_calls, summarise, variance_premium_correlation

ARGS = dict(option_days=21, moneyness=1.0, rate=0.045, cost_rate=0.0, trading_days_per_year=252)


def _market(n_days: int = 300, vol: float = 0.15, vix: float = 20.0, seed: int = 0) -> tuple[pd.Series, pd.Series]:
    rng = np.random.default_rng(seed)
    index = pd.bdate_range("2020-01-02", periods=n_days)
    spot = pd.Series(300 * np.exp(np.cumsum(rng.normal(0, vol / np.sqrt(252), n_days))), index=index)
    return spot, pd.Series(vix, index=index)


# --------------------------------------------------------- ejercicio real
def test_one_option_per_month_in_consecutive_windows():
    spot, vix = _market(n_days=100)

    trades = monthly_short_calls(spot, vix, **ARGS)

    assert len(trades) == 4  # 100 sesiones: ventanas que empiezan en 0, 21, 42 y 63
    assert list(trades["sold_on"]) == [spot.index[i] for i in (0, 21, 42, 63)]
    assert list(trades["expires_on"]) == [spot.index[i] for i in (21, 42, 63, 84)]


def test_each_month_uses_the_implied_volatility_of_its_own_selling_day():
    spot, vix = _market(n_days=50)
    vix.iloc[21] = 35.0

    trades = monthly_short_calls(spot, vix, **ARGS)

    assert trades["implied_vol"].tolist() == pytest.approx([0.20, 0.35])


def test_a_month_never_depends_on_prices_after_its_expiry():
    spot, vix = _market()
    altered = spot.copy()
    altered.iloc[100:] *= 1.8

    original = monthly_short_calls(spot, vix, **ARGS)
    changed = monthly_short_calls(altered, vix, **ARGS)

    finished = original["expires_on"] < spot.index[100]
    assert original.loc[finished, "pnl"].tolist() == changed.loc[finished, "pnl"].tolist()


def test_selling_well_above_realized_volatility_wins_most_months():
    spot, vix = _market(n_days=2_000, vol=0.12, vix=25.0)

    real = summarise(monthly_short_calls(spot, vix, **ARGS))

    assert real["win_rate"] > 0.8
    assert real["mean_pnl_pct"] > 0
    assert real["mean_vol_premium"] == pytest.approx(0.25 - 0.12, abs=0.02)


def test_monthly_pnl_is_explained_by_implied_minus_realized_variance():
    # Volatilidad realizada distinta cada mes: los meses tranquilos ganan y los agitados pierden.
    rng = np.random.default_rng(4)
    vols = np.repeat(rng.uniform(0.08, 0.40, 60), 21)
    index = pd.bdate_range("2015-01-02", periods=len(vols) + 1)
    spot = pd.Series(300 * np.exp(np.concatenate([[0], np.cumsum(rng.normal(0, vols / np.sqrt(252)))])), index=index)

    trades = monthly_short_calls(spot, pd.Series(20.0, index=index), **ARGS)

    # Alta pero no perfecta: el P&L pondera cada movimiento por la gamma, que es mayor cuanto
    # más cerca del strike está el precio, y la varianza realizada los pondera a todos igual.
    assert variance_premium_correlation(trades) > 0.7


def test_summary_counts_months_and_reports_pnl_in_percent_of_spot():
    trades = pd.DataFrame({"pnl": [1.0, -2.0, 3.0], "pnl_pct_spot": [0.5, -1.0, 1.5],
                           "implied_vol": [0.2, 0.2, 0.2], "realized_vol": [0.1, 0.3, 0.15]})

    real = summarise(trades)

    assert real["n_months"] == 3
    assert real["win_rate"] == pytest.approx(2 / 3)
    assert real["total_pnl_pct"] == pytest.approx(1.0)
    assert real["worst_month_pct"] == -1.0
    assert real["mean_vol_premium"] == pytest.approx((0.1 - 0.1 + 0.05) / 3)


# ------------------------------------------------------------------- caché
@pytest.fixture
def cache_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(data, "DATA_DIR", tmp_path)
    return tmp_path


def test_a_fresh_cache_with_both_series_is_used_without_downloading(cache_dir, monkeypatch):
    spot, vix = _market(n_days=5)
    pd.DataFrame({"SPY": spot, "^VIX": vix}).to_csv(cache_dir / "closes.csv")
    monkeypatch.setattr(data, "download_closes", lambda *a: pytest.fail("no debe descargar"))

    assert list(data.load_or_download_closes(["SPY", "^VIX"], "1y").columns) == ["SPY", "^VIX"]


def test_a_failed_download_falls_back_to_the_stale_cache(cache_dir, monkeypatch):
    spot, vix = _market(n_days=5)
    path = cache_dir / "closes.csv"
    pd.DataFrame({"SPY": spot, "^VIX": vix}).to_csv(path)
    two_days_ago = time.time() - 2 * 24 * 3600
    os.utime(path, (two_days_ago, two_days_ago))

    def failing(*args):
        raise ConnectionError("yfinance caído")

    monkeypatch.setattr(data, "download_closes", failing)

    assert len(data.load_or_download_closes(["SPY", "^VIX"], "1y")) == 5


# -------------------------------------------------------- pipeline y salidas
def test_the_simulation_answers_its_four_questions(monkeypatch):
    monkeypatch.setattr(main, "N_PATHS", 3_000)

    sim = main.run_simulation()

    assert list(sim["study"]) == main.HEDGE_STEPS_GRID
    assert sim["slope"] == pytest.approx(-0.5, abs=0.08)
    assert sim["premium_trade"]["mean"] == pytest.approx(sim["theory"], abs=0.05)
    assert len(sim["scatter_realized"]) == len(sim["scatter_pnl"]) == 3_000


def test_charts_and_dashboard_are_written_to_a_temporary_folder(tmp_path, monkeypatch):
    for module in (visualize, dashboard):
        monkeypatch.setattr(module, "OUTPUTS_DIR", tmp_path)
    monkeypatch.setattr(main, "N_PATHS", 1_000)
    sim = main.run_simulation()
    spot, vix = _market(n_days=200)
    trades = monthly_short_calls(spot, vix, **ARGS)

    visualize.plot_hedging_error(sim["pnl_by_steps"])
    visualize.plot_real_pnl(trades)
    path = dashboard.build_dashboard(sim=sim, trades=trades, real=summarise(trades), correlation=0.5)

    assert sorted(p.name for p in tmp_path.glob("*.png")) == ["hedging_error.png", "real_pnl.png"]
    html = path.read_text(encoding="utf-8")
    assert html.lstrip().lower().startswith("<!doctype html>")
    assert "Delta Hedging" in html
