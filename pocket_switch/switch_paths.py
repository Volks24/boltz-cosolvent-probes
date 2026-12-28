"""Rutas compartidas por los procesos de run_switch.py."""
import os
from pathlib import Path

INPUT = Path(os.environ["SWITCH_INPUT"])
OUTPUT = Path(os.environ["SWITCH_OUTPUT"])
DATA = INPUT / "Set_Replicas"
ROC = INPUT / "ROC_scripts"
# Admitir un único directorio anterior con sufijo simple.
if not ROC.exists():
    candidates = [d for d in INPUT.glob("ROC_scripts_*")
                  if d.is_dir() and d.name.count("_") == 2
                  and all((d / f"results_{state}/probe_runs.csv").is_file()
                          for state in ("apo", "holo"))]
    if len(candidates) == 1:
        ROC = candidates[0]
CLASSIFICATION = INPUT / "Clasificacion_nueva/clasificacion_nueva.csv"


def relative_prediction(value):
    """Guarda únicamente la parte del identificador relativa al conjunto."""
    p = Path(value.replace(chr(92), "/"))
    if "Set_Replicas" in p.parts:
        p = Path(*p.parts[p.parts.index("Set_Replicas") + 1:])
    if p.is_absolute() or ".." in p.parts or ":" in str(p) or not p.parts:
        raise ValueError("El inventario debe usar rutas relativas a Set_Replicas")
    return p.as_posix()


def prediction(value):
    ident = relative_prediction(value)
    if not (DATA / ident).is_file():
        raise FileNotFoundError(f"Falta la predicción {ident}")
    return ident
