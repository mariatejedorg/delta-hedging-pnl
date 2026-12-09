"""Dashboard HTML interactivo con Plotly: un único archivo en outputs/. Mismos colores,
tipografía y estructura que el resto de dashboards del portfolio."""

from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio

OUTPUTS_DIR = Path(__file__).resolve().parent.parent / "outputs"

BLUE = "#2a78d6"
GREEN = "#1baf7a"
RED = "#e34948"
ORANGE = "#e3a648"
PURPLE = "#7a5af5"

SURFACE = "#fcfcfb"
PAGE_PLANE = "#f9f9f7"
INK_PRIMARY = "#0b0b0b"
INK_SECONDARY = "#52514e"
INK_MUTED = "#898781"
GRIDLINE = "#e1e0d9"
BASELINE = "#c3c2b7"
BORDER = "rgba(11,11,11,0.10)"

FONT_FAMILY = 'system-ui, -apple-system, "Segoe UI", sans-serif'
SERIES_COLORS = [BLUE, GREEN, ORANGE, PURPLE, RED]


def _base_layout(title: str, **extra) -> dict:
    layout = dict(
        title=dict(text=title, font=dict(family=FONT_FAMILY, size=15, color=INK_PRIMARY)),
        font=dict(family=FONT_FAMILY, size=12, color=INK_SECONDARY),
        paper_bgcolor=SURFACE,
        plot_bgcolor=SURFACE,
        legend=dict(font=dict(color=INK_SECONDARY, size=11), bgcolor="rgba(0,0,0,0)"),
        margin=dict(l=55, r=30, t=50, b=45),
    )
    layout.update(extra)
    return layout


def _axis(**extra) -> dict:
    axis = dict(
        gridcolor=GRIDLINE,
        gridwidth=1,
        linecolor=BASELINE,
        tickfont=dict(color=INK_MUTED, size=11),
        title_font=dict(color=INK_SECONDARY, size=12),
        zeroline=False,
    )
    axis.update(extra)
    return axis


def _error_histogram(pnl_by_steps: dict[int, np.ndarray]) -> go.Figure:
    fig = go.Figure()
    for color, (steps, pnl) in zip(SERIES_COLORS, pnl_by_steps.items()):
        fig.add_trace(go.Histogram(x=pnl, name=f"{steps} ajustes", histnorm="probability density",
                                   nbinsx=120, opacity=0.55, marker_color=color))
    fig.update_layout(**_base_layout("Error de cobertura según el número de ajustes", barmode="overlay",
                                     xaxis=_axis(title="P&L al vencimiento"), yaxis=_axis(title="Densidad"), height=380))
    return fig


def _convergence_figure(study: dict, cost_study: dict) -> go.Figure:
    steps = list(study)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=steps, y=[study[s]["std"] for s in steps], mode="lines+markers",
                             name="Desviación típica del error", marker_color=BLUE))
    reference = study[steps[0]]["std"] * np.sqrt(steps[0] / np.array(steps))
    fig.add_trace(go.Scatter(x=steps, y=reference, mode="lines", name="1 / raíz(N) teórico",
                             line=dict(color=INK_MUTED, dash="dash")))
    fig.add_trace(go.Scatter(x=steps, y=[cost_study[s]["mean"] for s in steps], mode="lines+markers",
                             name="P&L medio con costes", marker_color=RED, yaxis="y2"))
    fig.update_layout(**_base_layout(
        "Ajustar más reduce el error... y multiplica los costes",
        xaxis=_axis(title="Número de ajustes (escala log)", type="log"),
        yaxis=_axis(title="Desviación típica", type="log"),
        yaxis2=dict(title="P&L medio con costes", overlaying="y", side="right", showgrid=False,
                    tickfont=dict(color=INK_MUTED, size=11)),
        height=380,
    ))
    return fig


def _scatter_figure(realized: np.ndarray, pnl: np.ndarray, implied_vol: float) -> go.Figure:
    sample = slice(0, 4000)
    fig = go.Figure(go.Scattergl(x=realized[sample] * 100, y=pnl[sample], mode="markers",
                                 marker=dict(size=4, color=BLUE, opacity=0.35), name="Trayectoria"))
    fig.add_vline(x=implied_vol * 100, line=dict(color=ORANGE, dash="dash"),
                  annotation_text=f"Volatilidad vendida {implied_vol:.0%}")
    fig.add_hline(y=0, line=dict(color=BASELINE))
    fig.update_layout(**_base_layout("Se gana si el subyacente se mueve menos de lo vendido",
                                     xaxis=_axis(title="Volatilidad realizada de la trayectoria (%)"),
                                     yaxis=_axis(title="P&L al vencimiento"), height=380, showlegend=False))
    return fig


def _real_figure(trades: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=trades["expires_on"], y=trades["pnl_pct_spot"].cumsum(), mode="lines",
                             name="P&L acumulado (% del spot)", line=dict(color=BLUE, width=2)))
    fig.add_trace(go.Bar(x=trades["expires_on"], y=(trades["implied_vol"] - trades["realized_vol"]) * 100,
                         name="Implícita - realizada (puntos)", marker_color=GREEN, opacity=0.45, yaxis="y2"))
    fig.update_layout(**_base_layout(
        "Datos reales: una call mensual sobre SPY vendida al VIX y cubierta a diario",
        xaxis=_axis(title="Vencimiento"), yaxis=_axis(title="P&L acumulado (% del spot)"),
        yaxis2=dict(title="Prima de volatilidad (puntos)", overlaying="y", side="right", showgrid=False,
                    tickfont=dict(color=INK_MUTED, size=11)),
        height=420,
    ))
    return fig


def _tile(label: str, value: str, sublabel: str) -> str:
    return (f'<div class="tile"><div class="tile-label">{label}</div>'
            f'<div class="tile-value">{value}</div><div class="tile-sublabel">{sublabel}</div></div>')


def _html(fig: go.Figure, first: bool = False) -> str:
    return pio.to_html(fig, full_html=False, include_plotlyjs="cdn" if first else False,
                       config={"displaylogo": False})


def build_dashboard(*, sim: dict, trades: pd.DataFrame, real: dict, correlation: float) -> Path:
    """Escribe outputs/dashboard.html con las cuatro piezas del proyecto."""
    tiles = "".join([
        _tile("Convergencia", f"{sim['slope']:.2f}", "pendiente log-log (teoría: -0,50)"),
        _tile("Vender caro", f"{sim['premium_trade']['mean']:+.3f}", f"P&L medio (teoría {sim['theory']:+.3f})"),
        _tile("Meses con beneficio", f"{real['win_rate']:.0%}", f"{real['n_months']} meses reales en SPY"),
        _tile("P&L medio real", f"{real['mean_pnl_pct']:+.2f}%", "del spot por mes"),
        _tile("Prima de volatilidad", f"{real['mean_vol_premium'] * 100:+.1f}", "puntos, implícita - realizada"),
        _tile("Peor mes", f"{real['worst_month_pct']:+.2f}%", "del spot"),
    ])
    figures = [
        ("Distribución del error de cobertura", _error_histogram(sim["pnl_by_steps"])),
        ("Convergencia y costes", _convergence_figure(sim["study"], sim["cost_study"])),
        ("P&L frente a volatilidad realizada",
         _scatter_figure(sim["scatter_realized"], sim["scatter_pnl"], sim["implied_vol"])),
        ("Ejercicio real", _real_figure(trades)),
    ]
    cards = "".join(f'<div class="card"><h2>{title}</h2>{_html(fig, i == 0)}</div>'
                    for i, (title, fig) in enumerate(figures))
    run_timestamp = datetime.now().strftime("%d/%m/%Y %H:%M")
    page = f"""<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Proyecto 16 — Delta Hedging P&amp;L</title>
<style>
  * {{ box-sizing: border-box; }}
  body {{ font-family: {FONT_FAMILY}; margin: 0; background: {PAGE_PLANE}; color: {INK_PRIMARY}; }}
  .wrap {{ max-width: 1080px; margin: 0 auto; padding: 0 24px 64px; }}
  .hero {{ background: linear-gradient(135deg, #14304f 0%, #2a78d6 100%); color: #fff; padding: 48px 24px 40px; margin-bottom: 28px; }}
  .hero-inner {{ max-width: 1080px; margin: 0 auto; }}
  .hero h1 {{ font-size: 1.75rem; margin: 0 0 8px; font-weight: 700; }}
  .hero p {{ margin: 0; color: rgba(255,255,255,0.85); font-size: 0.95rem; }}
  .hero .meta {{ margin-top: 18px; font-size: 0.8rem; color: rgba(255,255,255,0.65); }}
  .tiles {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(160px, 1fr)); gap: 14px; margin: 0 0 28px; }}
  .tile {{ background: {SURFACE}; border: 1px solid {BORDER}; border-radius: 10px; padding: 16px 18px; }}
  .tile-label {{ font-size: 0.72rem; color: {INK_MUTED}; text-transform: uppercase; letter-spacing: 0.04em; }}
  .tile-value {{ font-size: 1.55rem; font-weight: 700; margin: 6px 0 2px; }}
  .tile-sublabel {{ font-size: 0.8rem; color: {INK_SECONDARY}; }}
  .card {{ background: {SURFACE}; border: 1px solid {BORDER}; border-radius: 12px; padding: 24px; margin-bottom: 22px; }}
  .card h2 {{ font-size: 1.05rem; margin: 0 0 16px; font-weight: 600; }}
  footer {{ text-align: center; font-size: 0.78rem; color: {INK_MUTED}; padding-top: 8px; }}
</style>
</head>
<body>
<div class="hero"><div class="hero-inner">
  <h1>Delta Hedging P&amp;L</h1>
  <p>Vender una opción, cubrirla con la delta y medir qué queda: error de cobertura, costes y prima de volatilidad. Black-Scholes reutilizado del proyecto 6.</p>
  <div class="meta">Simulación Monte Carlo · Datos reales SPY y VIX vía yfinance · Correlación P&amp;L real con varianza implícita - realizada: {correlation:.2f} · Última ejecución: {run_timestamp}</div>
</div></div>
<div class="wrap">
<div class="tiles">{tiles}</div>
{cards}
<footer>Proyecto 16 · Roadmap Quant · Python (numpy, scipy, pandas, yfinance, Plotly) · reutiliza Black-Scholes del proyecto 6</footer>
</div>
</body>
</html>"""
    OUTPUTS_DIR.mkdir(exist_ok=True)
    out_path = OUTPUTS_DIR / "dashboard.html"
    out_path.write_text(page, encoding="utf-8")
    return out_path
