"""Gráficos estáticos (matplotlib) para el README: distribución del error de cobertura y P&L
acumulado del ejercicio real."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUTPUTS_DIR = Path(__file__).resolve().parent.parent / "outputs"


def plot_hedging_error(pnl_by_steps: dict[int, np.ndarray]) -> None:
    """Histograma del P&L de cobertura para cada número de ajustes: se estrecha al ajustar más."""
    fig, ax = plt.subplots(figsize=(11, 5))
    for steps, pnl in pnl_by_steps.items():
        ax.hist(pnl, bins=120, histtype="step", linewidth=1.5, density=True, label=f"{steps} ajustes")
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_title("Error de cobertura de una call vendida a un mes, según el número de ajustes")
    ax.set_xlabel("P&L al vencimiento (por opción sobre un subyacente de 100)")
    ax.set_ylabel("Densidad")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    OUTPUTS_DIR.mkdir(exist_ok=True)
    fig.savefig(OUTPUTS_DIR / "hedging_error.png", dpi=150)
    plt.close(fig)


def plot_real_pnl(trades: pd.DataFrame) -> None:
    """P&L acumulado (en % del spot) de vender y cubrir una call al mes sobre SPY."""
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(trades["expires_on"], trades["pnl_pct_spot"].cumsum(), color="tab:blue", linewidth=1.8)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_title("Vender volatilidad: P&L acumulado de una call mensual cubierta a diario (SPY, VIX)")
    ax.set_xlabel("Fecha de vencimiento")
    ax.set_ylabel("P&L acumulado (% del spot)")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    OUTPUTS_DIR.mkdir(exist_ok=True)
    fig.savefig(OUTPUTS_DIR / "real_pnl.png", dpi=150)
    plt.close(fig)
