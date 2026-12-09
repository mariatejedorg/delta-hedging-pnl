"""Parámetros del proyecto 16: la opción que se vende, cómo se cubre, la simulación y el
ejercicio con datos reales. Todo editable sin tocar la lógica.
"""

# --- La opción vendida ---

# Precio del subyacente al vender la opción (en la simulación; en el ejercicio real se usa
# el cierre real del día de venta).
SPOT = 100.0

# Strike como fracción del spot: 1.0 = opción en el dinero (ATM).
STRIKE_MONEYNESS = 1.0

# Vida de la opción en sesiones de bolsa (21 = un mes de mercado).
OPTION_DAYS = 21

# Tipo de interés libre de riesgo anualizado, constante (misma cifra que los proyectos 6 y 7).
RISK_FREE_RATE = 0.045

# --- Volatilidades de la simulación ---

# Volatilidad anual con la que se mueve de verdad el subyacente simulado (0.20 = 20 %).
REALIZED_VOL = 0.20

# Volatilidad implícita a la que se vende la opción. Por encima de la realizada, el vendedor
# cobra una prima mayor que el coste de replicarla: esa diferencia es su beneficio esperado.
IMPLIED_VOL = 0.24

# --- La cobertura ---

# Ajustes de la cobertura por sesión de bolsa (1 = una vez al día). Más ajustes reducen el
# error de cobertura (como 1/raíz(N)) pero multiplican los costes de transacción.
REBALANCES_PER_DAY = 1

# Coste de transacción proporcional, en puntos básicos del nominal negociado (5 = 0,05 %).
TRANSACTION_COST_BP = 5.0

# Número total de ajustes de cobertura a lo largo de la vida de la opción que se comparan
# en el estudio de convergencia (cada 3 días, diario, 3 al día, 10 al día).
HEDGE_STEPS_GRID = [7, 21, 63, 210]

# --- Simulación ---

# Semilla del generador aleatorio: la misma semilla reproduce exactamente los resultados.
SEED = 42

# Número de trayectorias simuladas del subyacente.
N_PATHS = 20000

# Sesiones de bolsa en un año, para pasar de días a fracción de año.
TRADING_DAYS_PER_YEAR = 252

# --- Ejercicio con datos reales ---

# Subyacente del ejercicio real (un ETF del S&P 500 muy líquido).
TICKER = "SPY"

# Índice de volatilidad implícita usado como aproximación de la volatilidad a la que se
# vende cada opción (el VIX es la implícita a 30 días naturales del S&P 500).
VOL_INDEX_TICKER = "^VIX"

# Historia descargada para el ejercicio real.
HISTORY_PERIOD = "10y"
