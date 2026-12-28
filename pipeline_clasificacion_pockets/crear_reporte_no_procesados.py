#!/usr/bin/env python3
"""Genera un reporte accionable de sistemas que no completaron el pipeline."""

from __future__ import annotations

import argparse
import csv
from collections import Counter
from pathlib import Path

from leer_manifest_sistemas import load_manifest


STAGES = ("entrada", "targets", "p2rank", "interactions", "comparaciones", "dashboard")


def nonempty(path: Path) -> bool:
    return path.is_file() and path.stat().st_size > 0


def original_input_problems(case_dir: Path) -> list[str]:
    problems: list[str] = []
    required = [
        "apo_aligned.pdb",
        "holo_protein.pdb",
        "dock_apo/receptor.gpf",
        "redock_holo/receptor.gpf",
        "dock_apo/receptor.pdb",
        "dock_apo/ligand.pdb",
        "dock_apo/ligand_base.pdbqt",
        "dock_apo/ligand.dlg",
        "redock_holo/receptor.pdb",
        "redock_holo/ligand.pdb",
        "redock_holo/ligand_base.pdbqt",
        "redock_holo/ligand.dlg",
    ]
    for relative in required:
        if not nonempty(case_dir / relative):
            problems.append(f"falta o está vacío: {relative}")

    ligands = sorted(
        path
        for path in case_dir.glob("*.pdb")
        if path.is_file() and not path.name.startswith(("apo_", "holo_"))
    )
    if len(ligands) != 1:
        problems.append(
            f"se esperaba un único ligando PDB original y se encontraron {len(ligands)}"
        )
    return problems


def interaction_problems(output_root: Path, case_name: str) -> list[str]:
    problems: list[str] = []
    base = output_root / "resultados-interactions" / case_name
    interaction_dirs = {
        "crystal": base / "crystal" / "receptor_crystal_ligand",
        "apo": base / "apo" / "receptor_best_rmsd_pose",
        "holo": base / "holo" / "receptor_best_rmsd_pose",
    }
    for state, directory in interaction_dirs.items():
        if not nonempty(directory / "summary.csv"):
            problems.append(f"{state}: falta summary.csv")
            continue
        true_tables = [
            path for path in directory.glob("Interaction_*_true.csv") if nonempty(path)
        ]
        if not true_tables:
            problems.append(f"{state}: falta Interaction_*_true.csv")
    return problems


def failure_for(
    input_case: Path, output_root: Path
) -> tuple[str, list[str]] | None:
    case_name = input_case.name
    output_case = output_root / case_name
    final_outputs = (
        output_case / "comparacion_p2rank_docking_apo.csv",
        output_case / "comparacion_p2rank_docking_holo.csv",
        output_case / "dashboard_pockets_docking.html",
    )
    if all(nonempty(path) for path in final_outputs):
        return None

    reasons = original_input_problems(input_case)
    if reasons:
        return "entrada", reasons

    if not output_case.is_dir():
        return "targets", ["no se creó el directorio del sistema en el output"]

    missing_targets = [
        name for name in ("apo_target.pdb", "holo_target.pdb")
        if not nonempty(output_case / name)
    ]
    if missing_targets:
        return "targets", [f"falta o está vacío: {name}" for name in missing_targets]

    missing_p2rank = []
    for state in ("apo", "holo"):
        marker = (
            output_root
            / "resultados-p2rank"
            / case_name
            / state
            / f"{state}_target.pdb_predictions.csv"
        )
        if not nonempty(marker):
            missing_p2rank.append(f"{state}: falta {marker.name}")
    if missing_p2rank:
        return "p2rank", missing_p2rank

    missing_comparisons = [
        name
        for name in (
            "comparacion_p2rank_docking_apo.csv",
            "comparacion_p2rank_docking_holo.csv",
        )
        if not nonempty(output_case / name)
    ]
    if missing_comparisons:
        return "comparaciones", [
            f"falta o está vacío: {name}" for name in missing_comparisons
        ]

    if not nonempty(output_case / "dashboard_pockets_docking.html"):
        return "dashboard", ["falta dashboard_pockets_docking.html"]

    return None


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Reporta sistemas que no completaron todas las etapas."
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--input", type=Path)
    source.add_argument("--manifest", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--csv", type=Path)
    parser.add_argument("--summary", type=Path)
    args = parser.parse_args()

    output_root = args.output.expanduser().resolve()
    csv_path = (
        args.csv.expanduser().resolve()
        if args.csv
        else output_root / "sistemas_no_procesados.csv"
    )
    summary_path = (
        args.summary.expanduser().resolve()
        if args.summary
        else output_root / "resumen_sistemas_no_procesados.txt"
    )
    output_root.mkdir(parents=True, exist_ok=True)

    if args.manifest:
        cases = load_manifest(args.manifest)
    else:
        input_root = args.input.expanduser().resolve()
        cases = sorted(
            path
            for path in input_root.glob("Clu*_Apo*_Holo*")
            if path.is_dir()
        )
    failures: list[dict[str, str]] = []
    for input_case in cases:
        failure = failure_for(input_case, output_root)
        if failure is None:
            continue
        stage, reasons = failure
        failures.append(
            {
                "case": input_case.name,
                "failed_stage": stage,
                "reason": " | ".join(reasons),
                "input_case": str(input_case),
                "output_case": str(output_root / input_case.name),
            }
        )

    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=("case", "failed_stage", "reason", "input_case", "output_case"),
        )
        writer.writeheader()
        writer.writerows(failures)

    counts = Counter(row["failed_stage"] for row in failures)
    completed = len(cases) - len(failures)
    lines = [
        f"Sistemas encontrados: {len(cases)}",
        f"Sistemas procesados completamente: {completed}",
        f"Sistemas no procesados o incompletos: {len(failures)}",
        "",
        "No procesados por etapa:",
    ]
    lines.extend(f"  {stage}: {counts.get(stage, 0)}" for stage in STAGES)
    lines.extend(
        [
            "",
            f"Detalle CSV: {csv_path}",
        ]
    )
    summary_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"Reporte de no procesados: {csv_path}")
    print(f"Resumen de no procesados: {summary_path}")
    print(f"Sistemas completos: {completed}; no procesados/incompletos: {len(failures)}")


if __name__ == "__main__":
    main()
