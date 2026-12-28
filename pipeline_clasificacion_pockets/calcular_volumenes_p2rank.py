#!/usr/bin/env python3
"""Calcula volúmenes derivados de los puntos SAS de pockets P2Rank."""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
import re
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

from comparar_p2rank_ligando import parse_prediction_residues


XYZ = tuple[float, float, float]
EXTENDED_POCKET_CUTOFF_A = 3.5
# Cada coordenada del PDB está redondeada a 0.001 Å. La distancia entre dos
# puntos puede desviarse hasta ~0.0018 Å respecto de las coordenadas internas.
PDB_DISTANCE_TOLERANCE_A = 0.002
CENTER_MATCH_TOLERANCE_A = 0.005


@dataclass(frozen=True)
class PocketVolume:
    system: str
    state: str
    pocket: int
    rank: int
    score: float
    probability: float
    sas_points_reported: int
    sas_points_found: int
    point_hull_volume_A3: float | None
    selected_pocket: bool
    sas_reconstruction_method: str
    sas_boundary_points: int
    sas_points_count_delta: int
    point_hull_volume_approximate: bool


@dataclass(frozen=True)
class ReconstructedPoints:
    points: list[XYZ]
    method: str
    boundary_points: int
    approximate: bool


POCKET_FIELDS = tuple(PocketVolume.__dataclass_fields__)
SUMMARY_FIELDS = (
    "system",
    "apo_selected_pocket",
    "holo_selected_pocket",
    "apo_selected_point_hull_volume_A3",
    "holo_selected_point_hull_volume_A3",
    "p2rank_volume_change_holo_minus_apo_A3",
    "p2rank_volume_change_percent",
    "p2rank_volume_fold_change",
    "apo_selected_volume_approximate",
    "holo_selected_volume_approximate",
    "p2rank_volume_change_approximate",
    "apo_real_pocket_coverage_percent",
    "apo_real_pocket_residues_covered",
    "real_pocket_residues_total",
    "apo_predicted_pocket_count",
)


def normalized_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.reader(handle)
        try:
            fields = [field.strip() for field in next(reader)]
        except StopIteration as error:
            raise ValueError(f"CSV vacío: {path}") from error
        return [
            {key: value.strip() for key, value in zip(fields, values)}
            for values in reader
            if any(value.strip() for value in values)
        ]


def pocket_number(row: dict[str, str], path: Path) -> int:
    match = re.search(r"(\d+)$", row.get("name", ""))
    if not match:
        raise ValueError(f"{path}: nombre de pocket inválido: {row.get('name', '')}")
    return int(match.group(1))


def read_sas_points(path: Path) -> list[tuple[int, XYZ]]:
    opener = gzip.open if path.suffix == ".gz" else open
    points: list[tuple[int, XYZ]] = []
    with opener(path, "rt", encoding="utf-8", errors="replace") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.startswith(("ATOM  ", "HETATM")):
                continue
            if line[17:20].strip() != "STP":
                continue
            raw_pocket = line[22:26].strip()
            if not raw_pocket.isdigit():
                continue
            try:
                xyz: XYZ = (
                    float(line[30:38]),
                    float(line[38:46]),
                    float(line[46:54]),
                )
            except ValueError as error:
                raise ValueError(f"{path}:{line_number}: coordenadas inválidas") from error
            points.append((int(raw_pocket), xyz))
    if not points:
        raise ValueError(f"{path}: no contiene puntos SAS STP")
    return points


def read_pocket_points(path: Path) -> dict[int, list[XYZ]]:
    pockets: dict[int, list[XYZ]] = {}
    for pocket, xyz in read_sas_points(path):
        if pocket == 0:
            continue
        pockets.setdefault(pocket, []).append(xyz)
    return pockets


def prediction_center(row: dict[str, str], path: Path) -> XYZ:
    try:
        return float(row["center_x"]), float(row["center_y"]), float(row["center_z"])
    except (KeyError, ValueError) as error:
        raise ValueError(f"{path}: centro de pocket inválido") from error


def match_core_pockets(
    prediction_rows: list[dict[str, str]],
    core_rows: list[dict[str, str]],
    predictions: Path,
    core_predictions: Path,
) -> dict[int, int]:
    """Relaciona pockets normales y clusters base por su centro invariante."""
    core_centers = [
        (pocket_number(row, core_predictions), prediction_center(row, core_predictions))
        for row in core_rows
    ]
    matches: dict[int, int] = {}
    used_core: set[int] = set()
    for row in prediction_rows:
        number = pocket_number(row, predictions)
        center = prediction_center(row, predictions)
        candidates = [
            core_number
            for core_number, core_center in core_centers
            if math.dist(center, core_center) <= CENTER_MATCH_TOLERANCE_A
        ]
        if len(candidates) != 1:
            raise ValueError(
                f"{core_predictions}: pocket{number} de {predictions} tiene "
                f"{len(candidates)} clusters base con el mismo centro"
            )
        core_number = candidates[0]
        if core_number in used_core:
            raise ValueError(f"{core_predictions}: el cluster base pocket{core_number} se reutiliza")
        used_core.add(core_number)
        matches[number] = core_number
    return matches


def reconstruct_extended_points(
    all_points: list[XYZ],
    core_points: list[XYZ],
    reported: int,
    pocket: int,
    predictions: Path,
) -> ReconstructedPoints:
    """Reconstruye SAS; usa el cutoff nominal si el redondeo es ambiguo."""
    from scipy.spatial import cKDTree
    if not core_points:
        raise ValueError(f"{predictions}: pocket{pocket} no tiene puntos en su cluster base")
    if reported < len(core_points) or reported > len(all_points):
        raise ValueError(
            f"{predictions}: pocket{pocket} declara {reported} puntos, incompatible "
            f"con {len(core_points)} puntos base y {len(all_points)} puntos totales"
        )

    distances, _indices = cKDTree(core_points).query(all_points, k=1)
    definitely_inside = [
        index
        for index, distance in enumerate(distances)
        if float(distance) < EXTENDED_POCKET_CUTOFF_A - PDB_DISTANCE_TOLERANCE_A
    ]
    boundary = [
        index
        for index, distance in enumerate(distances)
        if abs(float(distance) - EXTENDED_POCKET_CUTOFF_A)
        <= PDB_DISTANCE_TOLERANCE_A
    ]
    boundary_needed = reported - len(definitely_inside)
    if not 0 <= boundary_needed <= len(boundary):
        raise ValueError(
            f"{predictions}: pocket{pocket} declara {reported} puntos; "
            f"hay {len(definitely_inside)} interiores y {len(boundary)} en el límite. "
            "La discrepancia no puede explicarse por el redondeo PDB"
        )
    if boundary_needed not in {0, len(boundary)}:
        points = [
            all_points[index] for index, distance in enumerate(distances)
            if float(distance) <= EXTENDED_POCKET_CUTOFF_A
        ]
        warnings.warn(
            f"{predictions}: pocket{pocket}: pertenencia ambigua de "
            f"{len(boundary)} puntos por redondeo PDB; se usa distancia "
            f"≤ {EXTENDED_POCKET_CUTOFF_A:g} Å. Volumen de envolvente aproximado; "
            f"puntos encontrados={len(points)}, reportados={reported}",
            RuntimeWarning,
            stacklevel=2,
        )
        return ReconstructedPoints(points, "rounded_pdb_cutoff", len(boundary), True)
    selected_indices = definitely_inside + (boundary if boundary_needed else [])
    if len(selected_indices) != reported:
        raise ValueError(
            f"{predictions}: pocket{pocket} declara {reported} puntos, pero la "
            f"reconstrucción geométrica obtiene {len(selected_indices)}"
        )
    return ReconstructedPoints(
        [all_points[int(index)] for index in selected_indices],
        "count_resolved", len(boundary), False,
    )


def point_hull_volume(points: list[XYZ]) -> float | None:
    from scipy.spatial import ConvexHull, QhullError

    if len(points) < 4:
        return None
    try:
        return float(ConvexHull(points).volume)
    except QhullError:
        return None


def read_exact_sas_csv(
    path: Path, prediction_rows: list[dict[str, str]],
) -> dict[int, list[XYZ]]:
    """Lee todas las pertenencias, también cuando un punto es compartido."""
    expected = {pocket_number(row, path): int(row['sas_points']) for row in prediction_rows}
    points: dict[int, list[XYZ]] = {number: [] for number in expected}
    with path.open(newline='', encoding='utf-8') as handle:
        reader = csv.DictReader(handle)
        if not {'pocket', 'point_index', 'x', 'y', 'z'} <= set(reader.fieldnames or []):
            raise ValueError(f'{path}: faltan columnas SAS exactas')
        for row_number, row in enumerate(reader, 2):
            number = int(row['pocket'])
            xyz = (float(row['x']), float(row['y']), float(row['z']))
            if number not in points or not all(math.isfinite(value) for value in xyz):
                raise ValueError(f'{path}:{row_number}: pocket o coordenadas inválidos')
            if int(row['point_index']) != len(points[number]) + 1:
                raise ValueError(f'{path}:{row_number}: índice SAS repetido o fuera de secuencia')
            points[number].append(xyz)
    for number, count in expected.items():
        if len(points[number]) != count:
            raise ValueError(f'{path}: pocket{number}: {len(points[number])} puntos, esperados {count}')
    return points


def selected_pocket(comparison: Path) -> int | None:
    rows = normalized_csv_rows(comparison)
    if not rows:
        return None
    selected = [
        int(row["pocket"])
        for row in rows
        if row.get("p2rank_selected", "").lower() == "yes"
    ]
    if len(selected) != 1:
        raise ValueError(
            f"{comparison}: se esperaba un pocket P2Rank seleccionado y hay {len(selected)}"
        )
    return selected[0]


def state_volumes(root: Path, case: str, state: str) -> list[PocketVolume]:
    result_dir = root / "resultados-p2rank" / case / state
    predictions = result_dir / f"{state}_target.pdb_predictions.csv"
    exact_path = result_dir / f"{state}_target.pdb_sas_exact.csv"
    metadata_path = result_dir / f"{state}_target.pdb_sas_exact.json"
    comparison = root / case / f"comparacion_p2rank_{state}.csv"
    for required in (predictions, comparison):
        if not required.is_file():
            raise FileNotFoundError(f"falta archivo requerido: {required}")
    if not exact_path.is_file() or not metadata_path.is_file():
        raise FileNotFoundError(
            f"{case}/{state}: faltan puntos SAS exactos. Ejecute "
            "ejecutar_fpocket_p2rank_todos.sh --root <resultados> --program p2rank "
            "--docking-chains --p2rank-bin <ruta/prank> para exportarlos sin borrar predicciones."
        )
    metadata = json.loads(metadata_path.read_text(encoding='utf-8'))
    if (metadata.get('format_version') != 1
            or metadata.get('method') != 'p2rank_internal_sas'
            or metadata.get('extended_pocket_cutoff_A') != EXTENDED_POCKET_CUTOFF_A):
        raise ValueError(f'{metadata_path}: formato o método SAS incompatible')
    target = root / case / f'{state}_target.pdb'
    for key, path in (('target_sha256', target), ('predictions_sha256', predictions),
                      ('sas_sha256', exact_path)):
        if not path.is_file() or metadata.get(key) != hashlib.sha256(path.read_bytes()).hexdigest():
            raise ValueError(f'{metadata_path}: SAS exactos desactualizados o alterados ({key})')

    chosen = selected_pocket(comparison)
    prediction_rows = normalized_csv_rows(predictions)
    exact_points = read_exact_sas_csv(exact_path, prediction_rows)
    volumes: list[PocketVolume] = []
    for row in prediction_rows:
        number = pocket_number(row, predictions)
        reported = int(row.get("sas_points", 0))
        points = exact_points[number]
        volumes.append(
            PocketVolume(
                system=case,
                state=state,
                pocket=number,
                rank=int(row["rank"]),
                score=float(row["score"]),
                probability=float(row["probability"]),
                sas_points_reported=reported,
                sas_points_found=len(points),
                point_hull_volume_A3=point_hull_volume(points),
                selected_pocket=number == chosen,
                sas_reconstruction_method="p2rank_internal_sas",
                sas_boundary_points=0,
                sas_points_count_delta=len(points) - reported,
                point_hull_volume_approximate=False,
            )
        )
    if not volumes and chosen is not None:
        raise ValueError(f"{predictions}: no contiene pockets pero la comparación selecciona {chosen}")
    if volumes and chosen is None:
        raise ValueError(f"{comparison}: comparación sin filas pero existen pockets predichos")
    if chosen is not None and not any(item.selected_pocket for item in volumes):
        raise ValueError(f"{predictions}: no contiene el pocket seleccionado {chosen}")
    return volumes


def residue_numbers(raw: str, experimental: bool) -> set[int]:
    if experimental:
        numbers: set[int] = set()
        for token in raw.split(";"):
            match = re.search(r"(-?\d+)(?:[A-Za-z])?$", token.strip())
            if match:
                numbers.add(int(match.group(1)))
        return numbers
    return {
        number
        for _chain, number in parse_prediction_residues(raw, ignore_chain=True)
    }


def apo_real_pocket_coverage(root: Path, case: str) -> tuple[float | None, int | None, int | None, int]:
    apo_rows = normalized_csv_rows(root / case / "comparacion_p2rank_apo.csv")
    holo_rows = normalized_csv_rows(root / case / "comparacion_p2rank_holo.csv")
    pocket_count = len({int(row['pocket']) for row in apo_rows})
    if not holo_rows:
        # Header-only comparisons are valid when P2Rank predicts zero pockets.
        # Without HOLO rows the experimental residue reference is not exported.
        return None, None, None, pocket_count

    experimental_sets = {
        frozenset(residue_numbers(row.get("experimental_residue_ids", ""), True))
        for row in holo_rows
    }
    if len(experimental_sets) != 1:
        raise ValueError(f"{case}: el sitio experimental HOLO no es único")
    real = set(experimental_sets.pop())
    if not real:
        raise ValueError(f"{case}: el sitio experimental HOLO está vacío")

    predicted: set[int] = set()
    pockets: set[int] = set()
    for row in apo_rows:
        pockets.add(int(row["pocket"]))
        predicted.update(residue_numbers(row.get("pocket_residue_ids", ""), False))
    covered = real & predicted
    return 100.0 * len(covered) / len(real), len(covered), len(real), len(pockets)


def volume_fold_change(apo: object, holo: object) -> float | None:
    """Cociente HOLO/APO, definido sólo para volúmenes válidos y APO positivo."""
    if apo in (None, "") or holo in (None, ""):
        return None
    apo, holo = float(apo), float(holo)
    if not math.isfinite(apo) or not math.isfinite(holo) or apo <= 0 or holo < 0:
        return None
    return holo / apo


def volume_change_percent(apo: object, holo: object) -> float | None:
    """Cambio firmado respecto de APO; no definido con APO cero o datos ausentes."""
    if apo in (None, "") or holo in (None, ""):
        return None
    apo, holo = float(apo), float(holo)
    if not math.isfinite(apo) or not math.isfinite(holo) or apo <= 0 or holo < 0:
        return None
    return 100.0 * (holo - apo) / apo


def case_metrics(root: Path, case: str) -> tuple[list[PocketVolume], dict[str, object]]:
    volumes = state_volumes(root, case, "apo") + state_volumes(root, case, "holo")
    selected = {
        item.state: item for item in volumes if item.selected_pocket
    }
    apo = selected.get("apo")
    holo = selected.get("holo")
    change = (
        None
        if apo is None or holo is None or apo.point_hull_volume_A3 is None or holo.point_hull_volume_A3 is None
        else holo.point_hull_volume_A3 - apo.point_hull_volume_A3
    )
    coverage, covered, total, pocket_count = apo_real_pocket_coverage(root, case)
    summary: dict[str, object] = {
        "system": case,
        "apo_selected_pocket": apo.pocket if apo else None,
        "holo_selected_pocket": holo.pocket if holo else None,
        "apo_selected_point_hull_volume_A3": apo.point_hull_volume_A3 if apo else None,
        "holo_selected_point_hull_volume_A3": holo.point_hull_volume_A3 if holo else None,
        "p2rank_volume_change_holo_minus_apo_A3": change,
        "p2rank_volume_fold_change": volume_fold_change(
            apo.point_hull_volume_A3 if apo else None, holo.point_hull_volume_A3 if holo else None),
        "p2rank_volume_change_percent": volume_change_percent(
            apo.point_hull_volume_A3 if apo else None, holo.point_hull_volume_A3 if holo else None),
        "apo_selected_volume_approximate": apo.point_hull_volume_approximate if apo else None,
        "holo_selected_volume_approximate": holo.point_hull_volume_approximate if holo else None,
        "p2rank_volume_change_approximate": (
            None if change is None else apo.point_hull_volume_approximate or holo.point_hull_volume_approximate
        ),
        "apo_real_pocket_coverage_percent": coverage,
        "apo_real_pocket_residues_covered": covered,
        "real_pocket_residues_total": total,
        "apo_predicted_pocket_count": pocket_count,
    }
    return volumes, summary


def formatted(value: object) -> object:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        if not math.isfinite(value):
            return ""
        return f"{value:.6f}"
    return value


def write_csv(path: Path, fields: Iterable[str], rows: Iterable[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    field_list = list(fields)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=field_list)
        writer.writeheader()
        writer.writerows(
            {field: formatted(row.get(field, "")) for field in field_list}
            for row in rows
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Calcula el volumen ConvexHull de los puntos SAS de cada pocket P2Rank "
            "y resume el cambio APO–HOLO y la cobertura del sitio experimental."
        )
    )
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--case", action="append", dest="cases")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--summary-output", type=Path)
    args = parser.parse_args()

    root = args.root.expanduser().resolve()
    cases = args.cases or sorted(path.name for path in root.glob("Clu*_Apo*_Holo*") if path.is_dir())
    if not cases:
        parser.error(f"no se encontraron sistemas en {root}")

    all_volumes: list[PocketVolume] = []
    summaries: list[dict[str, object]] = []
    try:
        for case in cases:
            volumes, summary = case_metrics(root, case)
            all_volumes.extend(volumes)
            summaries.append(summary)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    output = (args.output or root / "volumenes_p2rank.csv").expanduser().resolve()
    summary_output = (
        args.summary_output or root / "resumen_volumenes_p2rank.csv"
    ).expanduser().resolve()
    write_csv(output, POCKET_FIELDS, (asdict(item) for item in all_volumes))
    write_csv(summary_output, SUMMARY_FIELDS, summaries)
    print(f"Volúmenes por pocket: {output} ({len(all_volumes)} filas)")
    print(f"Resumen APO–HOLO: {summary_output} ({len(summaries)} filas)")


if __name__ == "__main__":
    main()
