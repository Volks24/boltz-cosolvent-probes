#!/usr/bin/env python3
"""Ejecuta la etapa final compacta en un único intérprete Python."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys

import crear_dashboard_pockets as pockets
import crear_dashboard_resumen_sistemas as resumen
import crear_tabla_hallazgos_tres_metodos as hallazgos
from exportar_sas_p2rank import export_sas


def process_case(args) -> int:
    root = args.root.resolve()
    case_dir = root / args.case
    for state in ("apo", "holo"):
        if not (case_dir / f"comparacion_p2rank_docking_{state}.csv").is_file():
            raise ValueError(f"Falta comparación {args.case}/{state}")
        export_sas(case_dir / f"{state}_target.pdb",
                   root / "resultados-p2rank" / args.case / state,
                   args.p2rank_bin, args.threads, args.java)
    common = ["--root", str(root), "--case", args.case,
              "--p2rank-distance-metric", args.p2rank_distance_metric,
              "--p2rank-distance-cutoff", str(args.p2rank_distance_cutoff)]
    probability = ["--p2rank-probability-cutoff", str(args.min_probability)]
    code = pockets.main(common + probability + ["--write-volume-tables",
                        "--pocket-spatial-cutoff", str(args.pocket_spatial_cutoff)])
    if code:
        return code
    code = resumen.main(common + probability)
    if code:
        return code
    code = hallazgos.main(common + ["--docking-rmsd-cutoff", "2.0"])
    if code == 0:
        print(f"Etapa final compacta terminada en un único Python: {args.case}")
    return code


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--case", required=True)
    parser.add_argument("--p2rank-bin", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--min-probability", type=float, default=0.7)
    parser.add_argument("--p2rank-distance-metric", choices=("dca", "dcc", "dcc_real"), default="dca")
    parser.add_argument("--p2rank-distance-cutoff", type=float, default=4.0)
    parser.add_argument("--pocket-spatial-cutoff", type=float, default=4.0)
    parser.add_argument("--java", default=str(Path(os.environ["JAVA_HOME"]) / "bin/java")
                        if os.environ.get("JAVA_HOME") else "java")
    args = parser.parse_args(argv)
    if (args.threads < 1 or not 0 <= args.min_probability <= 1
            or not 0 < args.p2rank_distance_cutoff < float("inf")
            or not 0 < args.pocket_spatial_cutoff < float("inf")):
        parser.error("Hilos o umbrales inválidos")
    if Path(args.case).name != args.case or args.case in (".", ".."):
        parser.error("--case debe ser un nombre de sistema")
    # These functions normally run in independent processes; scope the compact flag.
    previous = os.environ.get("PIPELINE_CSV_ONLY")
    os.environ["PIPELINE_CSV_ONLY"] = "1"
    try:
        return process_case(args)
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    finally:
        if previous is None:
            os.environ.pop("PIPELINE_CSV_ONLY", None)
        else:
            os.environ["PIPELINE_CSV_ONLY"] = previous


if __name__ == "__main__":
    raise SystemExit(main())
