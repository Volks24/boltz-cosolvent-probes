"""Carga de config/*.yaml.

Las rutas relativas se resuelven contra ROOT (Set_Replicas/). Un archivo puede heredar de
otro con `extends: base.yaml` (ruta relativa al propio archivo); las claves del hijo
reemplazan a las del padre (los diccionarios se mezclan un nivel).

prediction_roots acepta patrones glob (p. ej. Apo/boltz_out_set1_x*).
"""
import os
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "config" / "holo.yaml"

PATH_KEYS = ["results_dir", "references_dir", "pocket_classification"]


def _read(path):
    path = Path(path)
    with open(path) as fh:
        cfg = yaml.safe_load(fh) or {}
    parent = cfg.pop("extends", None)
    if parent is None:
        return cfg
    base = _read(path.parent / parent)
    for k, v in cfg.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            base[k] = {**base[k], **v}
        else:
            base[k] = v
    return base


def _abs(p):
    p = Path(os.path.expanduser(str(p)))
    return p if p.is_absolute() else ROOT / p


def load_config(path=None):
    path = Path(path) if path else Path(os.environ.get("SILC_CONFIG", DEFAULT_CONFIG))
    if not path.is_absolute() and not path.exists():
        path = ROOT / path
    cfg = _read(path)
    cfg["_config_path"] = path

    roots = []
    for pat in cfg.get("prediction_roots", []):
        hits = sorted(ROOT.glob(pat)) if any(c in str(pat) for c in "*?[") else [_abs(pat)]
        roots += [h for h in hits if h.is_dir()]
    cfg["prediction_roots"] = roots

    for k in PATH_KEYS:
        if cfg.get(k):
            cfg[k] = _abs(cfg[k])
    if "interactions" in cfg:
        icfg = cfg["interactions"]
        for k in ("repo", "config"):
            if icfg.get(k):
                icfg[k] = _abs(icfg[k])
    cfg.setdefault("pocket_classes", [])
    cfg.setdefault("n_workers", os.cpu_count() or 4)
    if os.environ.get("SILC_WORKERS"):          # p. ej. SLURM_CPUS_PER_TASK desde el .slurm
        cfg["n_workers"] = int(os.environ["SILC_WORKERS"])
    return cfg
