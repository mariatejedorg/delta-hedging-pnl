"""Configuración común de los tests.

Añade la raíz del proyecto y `src/` a `sys.path`, igual que ocurre al ejecutar
`python src/main.py`, y fuerza un backend de matplotlib sin ventana. Si la carpeta
hermana del proyecto 6 (de donde sale Black-Scholes) no existe, se omite todo: este
proyecto no puede ni importar su núcleo sin ella.
"""

import os
import sys
from pathlib import Path

import pytest

os.environ.setdefault("MPLBACKEND", "Agg")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
for path in (PROJECT_ROOT, PROJECT_ROOT / "src"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

SIBLING = PROJECT_ROOT.parent / "proyecto-6-opciones-volatilidad-implicita" / "src" / "black_scholes.py"


def pytest_collection_modifyitems(config, items):
    if SIBLING.is_file():
        return
    skip = pytest.mark.skip(reason="requiere la carpeta hermana proyecto-6-opciones-volatilidad-implicita")
    for item in items:
        item.add_marker(skip)


def pytest_ignore_collect(collection_path, config):
    """Sin el proyecto 6 ni siquiera se pueden importar los módulos: no se recogen."""
    return not SIBLING.is_file() and collection_path.name.startswith("test_")
