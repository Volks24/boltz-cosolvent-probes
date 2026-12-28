#!/usr/bin/env python3
"""Ejecuta el análisis del switch conformacional con corte de 2,5 Å."""
import argparse
import csv
import os
from pathlib import Path
import subprocess
import sys

BASE = Path(__file__).resolve().parent
AH = "results_apo_o_holo"
DC = "results_apo_o_holo_delta_chi"
FINAL = "tablas_finales"
STEPS = [
    (AH, "calcular_apo_holo.py", [], "modelos_apo_holo.csv"),
    (AH, "calcular_apo_holo.py", ["--distancia"], "modelos_apo_holo_distancia_sin_interaccion.csv"),
    (AH, "calcular_apo_holo.py", ["--dist-cut", "2.5"], "modelos_apo_holo_dist_extra.csv"),
    (AH, "tabla_apo_holo.py", ["--dist-cut", "2.5"], "sistemas_apo_holo_dist2.5.csv"),
    (DC, "calcular_delta_chi.py", [], "modelos_delta_chi.csv"),
    (DC, "tabla_delta_chi.py", [], "sistemas_delta_chi.csv"),
    (DC, "tabla_apo_holo_delta_chi.py", [], "sistemas_apo_holo_delta_chi.csv"),
    (FINAL, "tabla_pareada.py", [], "tabla_pareada.csv"),
    (FINAL, "tabla_distancia_holo_pareada.py", [], "tabla_distancia_holo_pareada.csv"),
    (FINAL, "tablas_solo_pocket.py", [], "tabla_principal_combined_pocket.png"),
]
GEOMETRY = {1, 2, 3, 5}


def copy_models(source, target, relative_prediction):
    """Elimina rutas locales y mensajes de error del análisis anterior."""
    with source.open(newline="") as src, target.open("w", newline="") as dst:
        rows = csv.DictReader(src)
        writer = csv.DictWriter(dst, fieldnames=rows.fieldnames)
        writer.writeheader()
        for row in rows:
            if row.get("pdb_path"):
                row["pdb_path"] = relative_prediction(row["pdb_path"])
            if row.get("error"):
                row["error"] = row.get("status", "error")
            writer.writerow(row)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--entrada", required=True, type=Path, help="Carpeta que contiene Set_Replicas, ROC_scripts y Clasificacion_nueva")
    parser.add_argument("--salida", required=True, type=Path, help="Carpeta nueva o vacía")
    parser.add_argument("--solo-tablas", action="store_true", help="Reutilizar los cuatro CSV de modelos de Set_Replicas")
    parser.add_argument("--validar", action="store_true", help="Verificar archivos de entrada sin ejecutar el análisis")
    args = parser.parse_args()
    source, dest = (p.expanduser().resolve() for p in (args.entrada, args.salida))
    os.environ.update(SWITCH_INPUT=str(source), SWITCH_OUTPUT=str(dest))
    import switch_paths as paths
    required = [
        paths.CLASSIFICATION,
        paths.DATA / "results_apo_holo_interaction_pipeline/inventory.csv",
        paths.DATA / "results_tipo_pocket_boltz/clasificacion_sistemas_boltz.csv",
        *(paths.ROC / f"results_{state}/probe_runs.csv" for state in ("apo", "holo")),
        *(BASE / "scripts" / script for folder, script, _, _ in STEPS),
    ]
    if args.solo_tablas:
        required.extend(paths.DATA / folder / result
                        for i, (folder, _, _, result) in enumerate(STEPS, 1) if i in GEOMETRY)
    else:
        required.extend([paths.DATA / "results_confidence_interactions/predictions_labeled.csv",
                         BASE / "scripts/08_confidence_audit.py", BASE / "scripts/09_ensemble_consistency.py",
                         BASE / "scripts/calcular_proteina.py"])
    missing = [str(p) for p in required if not p.is_file() or not p.stat().st_size]
    if not args.solo_tablas and not any((paths.DATA / "data/references/holo").glob("*.cif")):
        missing.append(str(paths.DATA / "data/references/holo/*.cif"))
    if missing:
        parser.error("Faltan archivos o están vacíos\n" + "\n".join(missing))
    if dest.exists() and (not dest.is_dir() or any(dest.iterdir())):
        parser.error(f"Usá una carpeta nueva o vacía para evitar sobrescribir resultados: {dest}")
    if args.validar:
        print("Archivos de entrada principales encontrados. Los PDB se verifican al calcular.")
        return
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(BASE), *filter(None, [os.getenv("PYTHONPATH")])]),
               MPLBACKEND="Agg", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
               PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1")
    for folder in (AH, DC, FINAL):
        (dest / folder).mkdir(parents=True)
    log = dest / "switch.log"
    with log.open("w") as out:
        print(f"Python {sys.version.split()[0]}", file=out)
        for i, (folder, script, flags, result) in enumerate(STEPS, 1):
            reuse = args.solo_tablas and i in GEOMETRY
            label = f"Copiando {result}" if reuse else " ".join([script, *flags])
            message = f"[{i}/10] {label}"
            print(message, flush=True)
            print(message, file=out, flush=True)
            target = dest / folder / result
            if reuse:
                copy_models(paths.DATA / folder / result, target, paths.relative_prediction)
            else:
                code = subprocess.call([sys.executable, str(BASE / "scripts" / script), *flags],
                                       env=env, cwd=dest / folder, stdout=out)
                if code:
                    print(f"Error en paso {i}, código {code}", file=out)
                    raise SystemExit(f"Falló el paso {i}. Revisá {log}")
            if not target.is_file() or not target.stat().st_size:
                raise SystemExit(f"Falta el resultado del paso {i}: {target}")
    for name in ("tabla_principal_combined_pocket", "tabla_suplementaria_medidas_pocket", "tabla_distancia_holo_pocket"):
        for ext in ("png", "pdf"):
            fig = dest / FINAL / f"{name}.{ext}"
            if not fig.is_file() or not fig.stat().st_size:
                raise SystemExit(f"Falta la figura {fig}")
    with (dest / FINAL / "sistemas_pareados.csv").open() as f:
        systems = {row["case_id"] for row in csv.DictReader(f)}
    if not systems:
        raise SystemExit(f"No se encontraron sistemas pareados. Revisá {log}")
    print(f"{len(systems)} sistemas pareados. Tablas en {dest / FINAL}")


if __name__ == "__main__":
    main()
