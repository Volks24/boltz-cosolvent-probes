#!/usr/bin/env python3
"""Resume por sistema si docking y P2Rank encontraron el sitio experimental."""

from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path
from typing import Iterable

from comparar_pockets_docking import parse_autodock_dlg


STATES = ("apo", "holo")


def best_p2rank_match(
    path: Path,
) -> tuple[str, float, float, float, float, str, float, bool | None]:
    """Devuelve pocket, tres distancias, probability, métrica y detección."""
    if not path.is_file():
        raise FileNotFoundError(f"Falta la comparación: {path}")
    with path.open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        return "", math.nan, math.nan, math.nan, math.nan, "", math.nan, None
    try:
        marked = [row for row in rows if row.get("p2rank_selected", "").lower() == "yes"]
        chosen = marked[0] if len(marked) == 1 else min(
            rows,
            key=lambda row: (
                float(row["dca_A"]), -float(row["probability"]),
                int(float(row["p2rank_rank"])), int(float(row["pocket"])),
            ),
        )
        detected = chosen.get("p2rank_detected", "").lower() == "yes"
        metric = chosen.get("localization_metric", "dca").lower()
        localization_distance = float(
            chosen.get("localization_distance_A", chosen[f"{metric}_A"])
        )
        return (
            chosen["pocket"],
            float(chosen["dca_A"]),
            float(chosen["dcc_A"]),
            float(chosen["dcc_real_A"]),
            float(chosen["probability"]),
            metric,
            localization_distance,
            detected,
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Valores inválidos en {path}") from exc


def best_docking_rmsd(path: Path) -> float:
    poses = parse_autodock_dlg(path)
    candidates = [pose for pose in poses if pose.reference_rmsd is not None]
    if not candidates:
        raise ValueError(f"El DLG no contiene Reference RMSD: {path}")
    chosen = min(candidates, key=lambda pose: (float(pose.reference_rmsd), pose.energy))
    return float(chosen.reference_rmsd)


def yes_no(value: bool) -> str:
    return "yes" if value else "no"


def clean_number(value: float) -> str:
    return "" if math.isnan(value) else f"{value:.6f}"


def analyze_case(
    case_dir: Path,
    docking_rmsd_cutoff: float,
    p2rank_distance_cutoff: float,
) -> dict[str, str]:
    result: dict[str, str] = {"system": case_dir.name}
    both_by_state: list[bool] = []

    for state in STATES:
        docking_subdir = "dock_apo" if state == "apo" else "redock_holo"
        docking_rmsd = best_docking_rmsd(case_dir / docking_subdir / "ligand.dlg")
        docking_found = docking_rmsd <= docking_rmsd_cutoff
        result[f"{state}_docking_rmsd_A"] = clean_number(docking_rmsd)
        result[f"{state}_docking_found"] = yes_no(docking_found)

        (
            pocket,
            dca,
            dcc,
            dcc_real,
            probability,
            metric,
            localization_distance,
            p2rank_detected,
        ) = best_p2rank_match(case_dir / f"comparacion_p2rank_docking_{state}.csv")
        p2rank_found = bool(p2rank_detected)
        result[f"{state}_p2rank_pocket"] = pocket
        result[f"{state}_p2rank_dca_A"] = clean_number(dca)
        result[f"{state}_p2rank_dcc_A"] = clean_number(dcc)
        result[f"{state}_p2rank_dcc_real_A"] = clean_number(dcc_real)
        result[f"{state}_p2rank_probability"] = clean_number(probability)
        result[f"{state}_p2rank_distance_metric"] = metric
        result[f"{state}_p2rank_localization_distance_A"] = clean_number(localization_distance)
        result[f"{state}_p2rank_found"] = yes_no(p2rank_found)

        both_found = docking_found and p2rank_found
        result[f"{state}_both_found"] = yes_no(both_found)
        both_by_state.append(both_found)

    result["both_in_both_states"] = yes_no(all(both_by_state))
    result["both_in_any_state"] = yes_no(any(both_by_state))
    return result


FIELDNAMES = [
    "system",
    "apo_docking_rmsd_A", "apo_docking_found",
    "apo_p2rank_pocket", "apo_p2rank_dca_A", "apo_p2rank_dcc_A",
    "apo_p2rank_dcc_real_A", "apo_p2rank_probability", "apo_p2rank_distance_metric",
    "apo_p2rank_localization_distance_A", "apo_p2rank_found",
    "apo_both_found",
    "holo_docking_rmsd_A", "holo_docking_found",
    "holo_p2rank_pocket", "holo_p2rank_dca_A", "holo_p2rank_dcc_A",
    "holo_p2rank_dcc_real_A", "holo_p2rank_probability", "holo_p2rank_distance_metric",
    "holo_p2rank_localization_distance_A", "holo_p2rank_found",
    "holo_both_found",
    "both_in_both_states", "both_in_any_state",
]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, default=Path(__file__).resolve().parent.parent
    )
    parser.add_argument("--case", action="append", default=[], help="Caso; repetible")
    parser.add_argument("--docking-rmsd-cutoff", type=float, default=2.0)
    parser.add_argument(
        "--p2rank-distance-cutoff", "--p2rank-dca-cutoff",
        dest="p2rank_distance_cutoff", type=float, default=4.0,
    )
    parser.add_argument(
        "--p2rank-distance-metric", choices=("dca", "dcc", "dcc_real"), default="dca"
    )
    parser.add_argument("--output", type=Path)
    return parser


def main(argv: Iterable[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        root = args.root.expanduser().resolve()
        if args.docking_rmsd_cutoff <= 0 or args.p2rank_distance_cutoff <= 0:
            raise ValueError("Los umbrales deben ser positivos")
        if args.case:
            case_dirs = [root / name for name in args.case]
        else:
            case_dirs = sorted(root.glob("Clu*_Apo*_Holo*"))
        missing = [path for path in case_dirs if not path.is_dir()]
        if missing:
            raise FileNotFoundError("No existen: " + ", ".join(map(str, missing)))
        if not case_dirs:
            raise FileNotFoundError(f"No se encontraron sistemas en {root}")

        rows = [
            analyze_case(
                case_dir, args.docking_rmsd_cutoff, args.p2rank_distance_cutoff,
            )
            for case_dir in case_dirs
        ]
        output = (
            args.output.expanduser().resolve()
            if args.output
            else root / "hallazgos_p2rank_docking_por_sistema.csv"
        )
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=FIELDNAMES)
            writer.writeheader()
            writer.writerows(rows)
        print(f"Tabla P2Rank+docking: {output} ({len(rows)} sistemas)")
        return 0
    except (OSError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
