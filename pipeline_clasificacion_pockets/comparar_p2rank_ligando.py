#!/usr/bin/env python3
"""Compara predicciones de P2Rank con un sitio definido por un ligando.

El resultado contiene una fila por pocket y usa los criterios posicionales
nativos de P2Rank: DCA y DCC, calculados desde el centro reportado del pocket.
DCC es la distancia entre ese punto y el centro de masa del ligando.
"""

from __future__ import annotations

import argparse
import csv
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

from comparar_fpocket_ligando import (
    Atom,
    center_of_mass,
    choose_ligand_atoms,
    choose_protein_atoms,
    clean_number,
    distance,
    validate_file,
)


@dataclass(frozen=True)
class InputCase:
    input_id: str
    protein: Path
    ligand: Path
    predictions: Path
    real_pocket_protein: Path | None = None
    holo_reference: Path | None = None
    holo_pocket: int | None = None


def prediction_files(path: Path) -> list[Path]:
    """Encuentra uno o varios archivos *_predictions.csv."""
    path = path.expanduser()
    if not path.exists():
        raise FileNotFoundError(f"No existe la ruta de P2Rank: {path}")
    if path.is_file():
        if not path.name.endswith("_predictions.csv"):
            raise ValueError(f"No parece una tabla de predicciones P2Rank: {path}")
        return [path.resolve()]
    direct = sorted(path.glob("*_predictions.csv"))
    if direct:
        return [item.resolve() for item in direct]
    return sorted(
        (item.resolve() for item in path.rglob("*_predictions.csv")),
        key=lambda item: str(item),
    )


def parse_prediction_residues(raw: str, ignore_chain: bool) -> set[tuple[str, int]]:
    residues: set[tuple[str, int]] = set()
    for token in raw.split():
        match = re.match(r"(.+)_(-?\d+)(?:[A-Za-z])?$", token)
        if not match:
            continue
        chain, number = match.groups()
        residues.add(("" if ignore_chain else chain, int(number)))
    return residues


def contact_residues(
    protein_atoms: Sequence[Atom],
    ligand_atoms: Sequence[Atom],
    cutoff: float,
    ignore_chain: bool,
) -> dict[tuple[str, int], str]:
    cutoff_squared = cutoff * cutoff
    contacts: dict[tuple[str, int], str] = {}
    for atom in protein_atoms:
        ax, ay, az = atom.xyz
        if any(
            (ax - bx) ** 2 + (ay - by) ** 2 + (az - bz) ** 2 <= cutoff_squared
            for bx, by, bz in (ligand.xyz for ligand in ligand_atoms)
        ):
            contacts[("" if ignore_chain else atom.chain, atom.residue_number)] = atom.residue_name
    return contacts


def contact_atoms(
    protein_atoms: Sequence[Atom], ligand_atoms: Sequence[Atom], cutoff: float
) -> list[Atom]:
    """Devuelve los atomos proteicos pesados que delimitan el pocket experimental."""
    cutoff_squared = cutoff * cutoff
    return [
        atom
        for atom in protein_atoms
        if any(
            (atom.xyz[0] - ligand.xyz[0]) ** 2
            + (atom.xyz[1] - ligand.xyz[1]) ** 2
            + (atom.xyz[2] - ligand.xyz[2]) ** 2
            <= cutoff_squared
            for ligand in ligand_atoms
        )
    ]


def coordinate_centroid(atoms: Sequence[Atom]) -> tuple[float, float, float]:
    if not atoms:
        raise ValueError("No hay atomos para calcular el centro del pocket real")
    return tuple(
        sum(atom.xyz[axis] for atom in atoms) / len(atoms) for axis in range(3)
    )  # type: ignore[return-value]


def format_p2_residue(key: tuple[str, int], residue_names: dict[tuple[str, int], str]) -> str:
    chain, number = key
    name = residue_names.get(key, "")
    prefix = f"{chain}:" if chain else ""
    return f"{prefix}{name}{number}"


def p2rank_reference_centers(
    predictions: Path,
    holo_pocket: int,
) -> dict[int, tuple[float, float, float]]:
    """Lee el centro P2Rank del pocket holo seleccionado explícitamente."""
    centers: dict[int, tuple[float, float, float]] = {}
    with predictions.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.reader(handle)
        try:
            fieldnames = [field.strip() for field in next(reader)]
        except StopIteration as exc:
            raise ValueError(f"Tabla P2Rank vacía: {predictions}") from exc
        for values in reader:
            row = {key: value.strip() for key, value in zip(fieldnames, values)}
            pocket_match = re.search(r"(\d+)$", row.get("name", ""))
            if not pocket_match or int(pocket_match.group(1)) != holo_pocket:
                continue
            center = tuple(float(row[key]) for key in ("center_x", "center_y", "center_z"))
            centers[holo_pocket] = center  # type: ignore[assignment]
    if not centers:
        raise ValueError(f"No existe pocket{holo_pocket} en {predictions}")
    return centers


def select_experimental_pocket(
    rows: Sequence[dict[str, object]],
    distance_cutoff: float,
    probability_cutoff: float = 0.7,
    distance_metric: str = "dca",
) -> tuple[dict[str, object] | None, int, int]:
    """Aplica primero distancia, después probabilidad, y selecciona el mejor.

    ``p2rank_hit_count`` cuenta los pockets que satisfacen simultáneamente
    probability y el umbral de distancia. El tercer resultado cuenta los
    pockets dentro del umbral aunque la confianza sea insuficiente.
    """
    if distance_metric not in {"dca", "dcc", "dcc_real"}:
        raise ValueError("La métrica de distancia debe ser 'dca', 'dcc' o 'dcc_real'")
    if distance_cutoff <= 0:
        raise ValueError("--p2rank-distance-cutoff debe ser positivo")
    if not 0.0 <= probability_cutoff <= 1.0:
        raise ValueError("--p2rank-probability-cutoff debe estar entre 0 y 1")
    if not rows:
        return None, 0, 0
    distance_field = f"{distance_metric}_A"
    localized = [
        row for row in rows if float(row[distance_field]) <= distance_cutoff
    ]
    qualified = [
        row
        for row in localized
        if float(row["probability"]) >= probability_cutoff
    ]
    # La cascada es deliberada: distancia primero y probabilidad después. Si
    # ningún pocket supera una etapa, se conserva el mejor de la etapa anterior
    # para poder informarlo, pero p2rank_detected seguirá siendo falso.
    candidates = qualified or localized or list(rows)
    selected = min(
        candidates,
        key=lambda row: (
            float(row[distance_field]),
            -float(row["probability"]),
            int(row["rank"]),
            int(row["pocket"]),
        ),
    )
    distance_hit_count = sum(
        float(row[distance_field]) <= distance_cutoff for row in rows
    )
    qualified_hit_count = len(qualified)
    return selected, qualified_hit_count, distance_hit_count



def clean_output(value: object) -> object:
    if isinstance(value, bool):
        return "yes" if value else "no"
    return clean_number(value)


def analyze_case(
    case: InputCase,
    contact_cutoff: float,
    protein_chain: str | None,
    ligand_resname: str | None,
    ligand_chain: str | None,
    ligand_residue: int | None,
    ignore_chain: bool,
    p2rank_distance_cutoff: float = 4.0,
    p2rank_probability_cutoff: float = 0.7,
    p2rank_distance_metric: str = "dca",
) -> list[dict[str, object]]:
    protein_atoms = choose_protein_atoms(case.protein, protein_chain)
    ligand_atoms = choose_ligand_atoms(case.ligand, ligand_resname, ligand_chain, ligand_residue)
    ligand_mass_atoms = choose_ligand_atoms(
        case.ligand,
        ligand_resname,
        ligand_chain,
        ligand_residue,
        heavy_only=False,
    )
    contacts = contact_residues(protein_atoms, ligand_atoms, contact_cutoff, ignore_chain)
    ligand_center = center_of_mass(ligand_mass_atoms)
    real_pocket_path = case.real_pocket_protein or case.protein
    # La referencia HOLO puede tener una cadena distinta de la APO. El target de
    # referencia ya contiene la cadena elegida, por lo que no se reutiliza aquí
    # --protein-chain (que describe la proteína analizada).
    real_protein_atoms = choose_protein_atoms(real_pocket_path, None)
    real_pocket_atoms = contact_atoms(real_protein_atoms, ligand_atoms, contact_cutoff)
    if not real_pocket_atoms:
        raise ValueError(
            f"{real_pocket_path}: no hay atomos proteicos pesados a <= "
            f"{contact_cutoff:g} A del ligando; no se puede definir el pocket real"
        )
    real_pocket_center = coordinate_centroid(real_pocket_atoms)
    holo_centers = (
        p2rank_reference_centers(case.holo_reference, case.holo_pocket)
        if case.holo_reference and case.holo_pocket is not None
        else {}
    )

    rows: list[dict[str, object]] = []
    with case.predictions.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.reader(handle)
        try:
            fieldnames = [field.strip() for field in next(reader)]
        except StopIteration as exc:
            raise ValueError(f"Tabla P2Rank vacía: {case.predictions}") from exc
        required = {"name", "rank", "score", "probability", "center_x", "center_y", "center_z", "residue_ids"}
        missing = required - set(fieldnames)
        if missing:
            raise ValueError(f"Faltan columnas P2Rank en {case.predictions}: {', '.join(sorted(missing))}")
        for values in reader:
            row = {key: value.strip() for key, value in zip(fieldnames, values)}
            pocket_match = re.search(r"(\d+)$", row["name"])
            if not pocket_match:
                raise ValueError(f"Nombre de pocket P2Rank inválido: {row['name']}")
            pocket_number = int(pocket_match.group(1))
            predicted = parse_prediction_residues(row["residue_ids"], ignore_chain)
            overlap = set(contacts) & predicted
            center = tuple(float(row[key]) for key in ("center_x", "center_y", "center_z"))
            dca = min(distance(center, ligand.xyz) for ligand in ligand_atoms)
            dcc = distance(center, ligand_center)
            dcc_real = distance(center, real_pocket_center)
            distances = {"dca": dca, "dcc": dcc, "dcc_real": dcc_real}
            localization_distance = distances[p2rank_distance_metric]
            if holo_centers:
                nearest_holo, holo_distance = min(
                    (
                        (holo_number, distance(center, holo_center))
                        for holo_number, holo_center in holo_centers.items()
                    ),
                    key=lambda item: item[1],
                )
                nearest_holo_center = holo_centers[int(nearest_holo)]
            else:
                nearest_holo, holo_distance = "", float("nan")
                nearest_holo_center = None
            rows.append(
                {
                    "program": "p2rank",
                    "input_id": case.input_id,
                    "pocket": pocket_number,
                    "rank": int(row["rank"]),
                    "p2rank_score": float(row["score"]),
                    "probability": float(row["probability"]),
                    "sas_points_reported": int(row.get("sas_points", 0)),
                    "surf_atoms": int(row.get("surf_atoms", 0)),
                    "center_x": center[0],
                    "center_y": center[1],
                    "center_z": center[2],
                    "pocket_centroid_x": center[0],
                    "pocket_centroid_y": center[1],
                    "pocket_centroid_z": center[2],
                    "experimental_residues": len(contacts),
                    "pocket_residues": len(predicted),
                    "matched_residues": len(overlap),
                    "dca_A": dca,
                    "dcc_A": dcc,
                    "dcc_real_A": dcc_real,
                    "real_pocket_center_x": real_pocket_center[0],
                    "real_pocket_center_y": real_pocket_center[1],
                    "real_pocket_center_z": real_pocket_center[2],
                    "real_pocket_contact_atoms": len(real_pocket_atoms),
                    "real_pocket_cutoff_A": contact_cutoff,
                    "real_pocket_protein_source": str(real_pocket_path),
                    "localization_metric": p2rank_distance_metric,
                    "localization_distance_A": localization_distance,
                    "localization_cutoff_A": p2rank_distance_cutoff,
                    "localized_hit": localization_distance <= p2rank_distance_cutoff,
                    "confidence_pass": float(row["probability"]) >= p2rank_probability_cutoff,
                    "qualified_hit": (
                        localization_distance <= p2rank_distance_cutoff
                        and float(row["probability"]) >= p2rank_probability_cutoff
                    ),
                    "ligand_heavy_atoms": len(ligand_atoms),
                    "holo_reference_pocket": nearest_holo,
                    "holo_reference_centroid_x": nearest_holo_center[0] if nearest_holo_center else "",
                    "holo_reference_centroid_y": nearest_holo_center[1] if nearest_holo_center else "",
                    "holo_reference_centroid_z": nearest_holo_center[2] if nearest_holo_center else "",
                    "pocket_holo_center_distance_A": holo_distance,
                    "matched_residue_ids": ";".join(
                        format_p2_residue(key, contacts) for key in sorted(overlap)
                    ),
                    "experimental_residue_ids": ";".join(
                        format_p2_residue(key, contacts) for key in sorted(contacts)
                    ),
                    "pocket_residue_ids": row["residue_ids"],
                }
            )
    selected, hit_count, distance_hit_count = select_experimental_pocket(
        rows,
        p2rank_distance_cutoff,
        p2rank_probability_cutoff,
        p2rank_distance_metric,
    )
    for result in rows:
        is_selected = result is selected
        confident = float(result["probability"]) >= p2rank_probability_cutoff
        localized = (
            float(result[f"{p2rank_distance_metric}_A"])
            <= p2rank_distance_cutoff
        )
        result["p2rank_selected"] = is_selected
        result["p2rank_confident"] = is_selected and confident
        result["p2rank_localized"] = is_selected and localized
        result["p2rank_detected"] = is_selected and confident and localized
        result["p2rank_hit_count"] = hit_count
        result["p2rank_distance_hit_count"] = distance_hit_count
        result["p2rank_dca_hit_count"] = sum(
            float(row["dca_A"]) <= p2rank_distance_cutoff for row in rows
        )
    return rows


FIELDNAMES = [
    "program",
    "input_id",
    "pocket",
    "rank",
    "p2rank_score",
    "probability",
    "sas_points_reported",
    "surf_atoms",
    "center_x",
    "center_y",
    "center_z",
    "pocket_centroid_x",
    "pocket_centroid_y",
    "pocket_centroid_z",
    "experimental_residues",
    "pocket_residues",
    "matched_residues",
    "dca_A",
    "dcc_A",
    "dcc_real_A",
    "real_pocket_center_x",
    "real_pocket_center_y",
    "real_pocket_center_z",
    "real_pocket_contact_atoms",
    "real_pocket_cutoff_A",
    "real_pocket_protein_source",
    "localization_metric",
    "localization_distance_A",
    "localization_cutoff_A",
    "localized_hit",
    "confidence_pass",
    "qualified_hit",
    "p2rank_selected",
    "p2rank_confident",
    "p2rank_localized",
    "p2rank_detected",
    "p2rank_hit_count",
    "p2rank_distance_hit_count",
    "p2rank_dca_hit_count",
    "ligand_heavy_atoms",
    "holo_reference_pocket",
    "holo_reference_centroid_x",
    "holo_reference_centroid_y",
    "holo_reference_centroid_z",
    "pocket_holo_center_distance_A",
    "matched_residue_ids",
    "experimental_residue_ids",
    "pocket_residue_ids",
]


def resolve_manifest_path(raw: str, base: Path) -> Path:
    path = Path(raw).expanduser()
    return path if path.is_absolute() else base / path


def cases_from_manifest(path: Path) -> list[InputCase]:
    cases: list[InputCase] = []
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        required = {"input_id", "protein", "ligand", "p2rank_dir"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Faltan columnas en el manifiesto: {', '.join(sorted(missing))}")
        for line_number, row in enumerate(reader, 2):
            if not any((value or "").strip() for value in row.values()):
                continue
            files = prediction_files(resolve_manifest_path(row["p2rank_dir"], path.parent))
            if not files:
                raise ValueError(f"Manifiesto, fila {line_number}: no hay predicciones P2Rank")
            protein = resolve_manifest_path(row["protein"], path.parent)
            ligand = resolve_manifest_path(row["ligand"], path.parent)
            real_pocket_protein = (
                resolve_manifest_path(row["real_pocket_protein"], path.parent)
                if (row.get("real_pocket_protein") or "").strip()
                else None
            )
            holo_reference = None
            holo_pocket = None
            if (row.get("holo_reference") or "").strip():
                references = prediction_files(
                    resolve_manifest_path(row["holo_reference"], path.parent)
                )
                if len(references) != 1:
                    raise ValueError(
                        f"Manifiesto, fila {line_number}: holo_reference debe identificar "
                        "una única predicción P2Rank"
                    )
                holo_reference = references[0]
                if not (row.get("holo_pocket") or "").strip():
                    raise ValueError(
                        f"Manifiesto, fila {line_number}: holo_reference requiere holo_pocket"
                    )
                holo_pocket = int(row["holo_pocket"])
            for predictions in files:
                suffix = "" if len(files) == 1 else f":{predictions.name.removesuffix('_predictions.csv')}"
                cases.append(
                    InputCase(
                        row["input_id"].strip() + suffix,
                        protein,
                        ligand,
                        predictions,
                        real_pocket_protein,
                        holo_reference,
                        holo_pocket,
                    )
                )
    return cases


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Compara pockets P2Rank con un ligando experimental.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--protein", type=Path, help="PDB de la proteína de referencia")
    parser.add_argument("--ligand", type=Path, help="PDB/PQR del ligando en las mismas coordenadas")
    parser.add_argument(
        "--real-pocket-protein",
        type=Path,
        help=(
            "PDB HOLO usado para definir el pocket real mediante atomos pesados "
            "a --contact-cutoff del ligando; por defecto usa --protein"
        ),
    )
    parser.add_argument("--p2rank-dir", type=Path, action="append", help="Directorio P2Rank; repetible")
    parser.add_argument("--p2rank-root", type=Path, help="Busca *_predictions.csv recursivamente")
    parser.add_argument("--predictions", type=Path, action="append", help="Archivo *_predictions.csv; repetible")
    parser.add_argument("--manifest", type=Path, help="CSV: input_id,protein,ligand,p2rank_dir")
    parser.add_argument(
        "--holo-reference",
        type=Path,
        help="Predicción/directorio P2Rank holo para medir distancias apo-holo",
    )
    parser.add_argument("--holo-pocket", type=int, help="Número del pocket holo de referencia")
    parser.add_argument("--output", type=Path, required=True, help="Tabla CSV de salida")
    parser.add_argument("--input-id", help="Identificador para el modo simple")
    parser.add_argument("--contact-cutoff", type=float, default=4.0, help="Corte proteína-ligando en Å")
    parser.add_argument(
        "--p2rank-distance-cutoff",
        "--p2rank-dca-cutoff",
        dest="p2rank_distance_cutoff",
        type=float,
        default=4.0,
        help="Distancia máxima para considerar localizado el sitio experimental (Å); --p2rank-dca-cutoff se conserva como alias",
    )
    parser.add_argument(
        "--p2rank-distance-metric",
        choices=("dca", "dcc", "dcc_real"),
        default="dca",
        help="Distancia usada para seleccionar y localizar el pocket",
    )
    parser.add_argument(
        "--p2rank-probability-cutoff",
        type=float,
        default=0.7,
        help="Probability mínima para considerar confiable un pocket P2Rank",
    )
    parser.add_argument("--protein-chain", help="Analiza sólo esta cadena de proteína")
    parser.add_argument("--ligand-resname", help="Filtra el ligando por nombre de residuo")
    parser.add_argument("--ligand-chain", help="Filtra el ligando por cadena")
    parser.add_argument("--ligand-residue", type=int, help="Filtra el ligando por número de residuo")
    parser.add_argument("--ignore-chain", action="store_true", help="Compara residuos sin considerar cadena")
    return parser


def build_cases(args: argparse.Namespace) -> list[InputCase]:
    if args.manifest:
        if (
            args.protein
            or args.ligand
            or args.p2rank_dir
            or args.p2rank_root
            or args.predictions
            or args.real_pocket_protein
            or args.holo_reference
            or args.holo_pocket is not None
        ):
            raise ValueError("--manifest no se combina con inputs del modo simple")
        return cases_from_manifest(validate_file(args.manifest, "el manifiesto"))
    if not args.protein or not args.ligand:
        raise ValueError("El modo simple requiere --protein y --ligand")
    requested = list(args.p2rank_dir or []) + list(args.predictions or [])
    if args.p2rank_root:
        requested.append(args.p2rank_root)
    if not requested:
        raise ValueError("Indique --p2rank-dir, --p2rank-root o --predictions")
    files: list[Path] = []
    for path in requested:
        files.extend(prediction_files(path))
    files = sorted(set(files), key=lambda item: str(item))
    if not files:
        raise ValueError("No se encontraron tablas de predicciones P2Rank")
    protein = validate_file(args.protein, "la proteína")
    ligand = validate_file(args.ligand, "el ligando")
    real_pocket_protein = (
        validate_file(args.real_pocket_protein, "la proteína HOLO del pocket real")
        if args.real_pocket_protein
        else None
    )
    holo_reference = None
    holo_pocket = None
    if args.holo_reference:
        references = prediction_files(args.holo_reference)
        if len(references) != 1:
            raise ValueError("--holo-reference debe identificar una única predicción P2Rank")
        holo_reference = references[0]
        if args.holo_pocket is None:
            raise ValueError("--holo-reference requiere --holo-pocket")
        holo_pocket = args.holo_pocket
    elif args.holo_pocket is not None:
        raise ValueError("--holo-pocket requiere --holo-reference")
    return [
        InputCase(
            args.input_id or file.name.removesuffix("_predictions.csv"),
            protein,
            ligand,
            file,
            real_pocket_protein,
            holo_reference,
            holo_pocket,
        )
        for file in files
    ]


def main(argv: Iterable[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.contact_cutoff <= 0 or args.p2rank_distance_cutoff <= 0:
            raise ValueError("Los cutoffs de distancia deben ser positivos")
        if not 0.0 <= args.p2rank_probability_cutoff <= 1.0:
            raise ValueError("--p2rank-probability-cutoff debe estar entre 0 y 1")
        rows: list[dict[str, object]] = []
        cases = build_cases(args)
        for case in cases:
            checked = InputCase(
                case.input_id,
                validate_file(case.protein, "la proteína"),
                validate_file(case.ligand, "el ligando"),
                validate_file(case.predictions, "las predicciones P2Rank"),
                validate_file(case.real_pocket_protein, "la proteína HOLO del pocket real")
                if case.real_pocket_protein
                else None,
                validate_file(case.holo_reference, "la referencia holo")
                if case.holo_reference
                else None,
                case.holo_pocket,
            )
            rows.extend(
                analyze_case(
                    checked,
                    args.contact_cutoff,
                    args.protein_chain,
                    args.ligand_resname,
                    args.ligand_chain,
                    args.ligand_residue,
                    args.ignore_chain,
                    args.p2rank_distance_cutoff,
                    args.p2rank_probability_cutoff,
                    args.p2rank_distance_metric,
                )
            )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=FIELDNAMES)
            writer.writeheader()
            writer.writerows({key: clean_output(value) for key, value in row.items()} for row in rows)
        print(f"Se escribieron {len(rows)} pockets de {len(cases)} inputs en {args.output}")
        return 0
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
