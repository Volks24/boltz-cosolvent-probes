#!/usr/bin/env python3
"""Compara pockets de fpocket o P2Rank con un ligando experimental.

Ejemplos
--------
Un resultado de fpocket::

    python comparar_fpocket_ligando.py \
      --mode fpocket \
      --protein receptor.pdb --ligand ligando.pdb \
      --fpocket-dir receptor_out --output comparacion.csv

Un resultado de P2Rank::

    python comparar_fpocket_ligando.py \
      --mode p2rank \
      --protein receptor.pdb --ligand ligando.pdb \
      --p2rank-dir resultados_p2rank --output comparacion.csv

Todos los resultados ``*_out`` contenidos en una carpeta::

    python comparar_fpocket_ligando.py \
      --protein receptor.pdb --ligand ligando.pdb \
      --fpocket-root resultados-fpocket --output comparacion.csv

Sistemas con proteínas y ligandos diferentes::

    python comparar_fpocket_ligando.py \
      --manifest inputs.csv --output comparacion.csv

El manifiesto debe tener las columnas ``input_id``, ``protein``, ``ligand`` y
``fpocket_dir``. Las rutas relativas se resuelven respecto del manifiesto.
"""

from __future__ import annotations

import argparse
import csv
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence


# Pesos atómicos estándar (u) de los elementos que aparecen habitualmente
# en proteínas, ligandos orgánicos y cofactores/metales cristalográficos.
ATOMIC_MASSES = {
    "H": 1.008,
    "D": 2.014,
    "B": 10.81,
    "C": 12.011,
    "N": 14.007,
    "O": 15.999,
    "F": 18.998403,
    "NA": 22.989769,
    "MG": 24.305,
    "AL": 26.981538,
    "SI": 28.085,
    "P": 30.973762,
    "S": 32.06,
    "CL": 35.45,
    "K": 39.0983,
    "CA": 40.078,
    "CR": 51.9961,
    "MN": 54.938044,
    "FE": 55.845,
    "CO": 58.933194,
    "NI": 58.6934,
    "CU": 63.546,
    "ZN": 65.38,
    "AS": 74.921595,
    "SE": 78.971,
    "BR": 79.904,
    "MO": 95.95,
    "RU": 101.07,
    "RH": 102.9055,
    "PD": 106.42,
    "AG": 107.8682,
    "CD": 112.414,
    "SN": 118.710,
    "I": 126.90447,
    "PT": 195.084,
    "AU": 196.96657,
    "HG": 200.592,
    "PB": 207.2,
}


@dataclass(frozen=True)
class Atom:
    record: str
    name: str
    residue_name: str
    chain: str
    residue_number: int
    insertion_code: str
    xyz: tuple[float, float, float]
    element: str


@dataclass(frozen=True)
class InputCase:
    input_id: str
    protein: Path
    ligand: Path
    fpocket_dir: Path
    holo_reference: Path | None = None
    holo_pocket: int | None = None


def parse_pdb_atoms(path: Path) -> list[Atom]:
    """Lee registros ATOM/HETATM de un PDB o PQR con columnas PDB."""
    atoms: list[Atom] = []
    with path.open(encoding="utf-8", errors="replace") as handle:
        for line_number, line in enumerate(handle, 1):
            record = line[0:6].strip()
            if record not in {"ATOM", "HETATM"}:
                continue
            try:
                residue_number = int(line[22:26])
                xyz = (float(line[30:38]), float(line[38:46]), float(line[46:54]))
            except (ValueError, IndexError) as exc:
                raise ValueError(
                    f"{path}:{line_number}: registro PDB/PQR inválido"
                ) from exc
            atom_name = line[12:16].strip()
            element = line[76:78].strip().upper() if len(line) >= 78 else ""
            if not element:
                element = re.sub(r"[^A-Za-z]", "", atom_name)[:1].upper()
            atoms.append(
                Atom(
                    record=record,
                    name=atom_name,
                    residue_name=line[17:20].strip(),
                    chain=line[21:22].strip(),
                    residue_number=residue_number,
                    insertion_code=line[26:27].strip(),
                    xyz=xyz,
                    element=element,
                )
            )
    return atoms


def is_heavy(atom: Atom) -> bool:
    return atom.element not in {"H", "D"} and not atom.name.upper().startswith("H")


def distance(a: Sequence[float], b: Sequence[float]) -> float:
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def centroid(atoms: Sequence[Atom]) -> tuple[float, float, float]:
    return tuple(sum(atom.xyz[i] for atom in atoms) / len(atoms) for i in range(3))  # type: ignore[return-value]


def center_of_mass(atoms: Sequence[Atom]) -> tuple[float, float, float]:
    """Calcula el centro de masa usando el elemento químico de cada átomo."""
    if not atoms:
        raise ValueError("No se puede calcular el centro de masa de un conjunto vacío")
    try:
        masses = [ATOMIC_MASSES[atom.element.upper()] for atom in atoms]
    except KeyError as exc:
        raise ValueError(
            f"No hay un peso atómico definido para el elemento {exc.args[0]!r}"
        ) from exc
    total_mass = sum(masses)
    return tuple(
        sum(atom.xyz[i] * mass for atom, mass in zip(atoms, masses)) / total_mass
        for i in range(3)
    )  # type: ignore[return-value]


def residue_key(atom: Atom, ignore_chain: bool = False) -> tuple[str, int, str, str]:
    return (
        "" if ignore_chain else atom.chain,
        atom.residue_number,
        atom.insertion_code,
        atom.residue_name,
    )


def format_residue(residue: tuple[str, int, str, str]) -> str:
    chain, number, insertion_code, residue_name = residue
    prefix = f"{chain}:" if chain else ""
    return f"{prefix}{residue_name}{number}{insertion_code}"


def experimental_contacts(
    protein_atoms: Sequence[Atom], ligand_atoms: Sequence[Atom], cutoff: float
) -> set[tuple[str, int, str, str]]:
    contacts: set[tuple[str, int, str, str]] = set()
    cutoff_squared = cutoff * cutoff
    for atom in protein_atoms:
        ax, ay, az = atom.xyz
        if any(
            (ax - bx) ** 2 + (ay - by) ** 2 + (az - bz) ** 2 <= cutoff_squared
            for bx, by, bz in (ligand.xyz for ligand in ligand_atoms)
        ):
            contacts.add(residue_key(atom))
    return contacts


def parse_fpocket_info(result_dir: Path) -> dict[int, dict[str, float]]:
    candidates = sorted(result_dir.glob("*_info.txt"))
    if not candidates:
        return {}
    values: dict[int, dict[str, float]] = {}
    current: int | None = None
    field_names = {
        "Score": "fpocket_score",
        "Druggability Score": "druggability_score",
        "Number of Alpha Spheres": "alpha_spheres",
        "Volume": "volume",
    }
    with candidates[0].open(encoding="utf-8", errors="replace") as handle:
        for line in handle:
            pocket_match = re.match(r"\s*Pocket\s+(\d+)\s*:", line)
            if pocket_match:
                current = int(pocket_match.group(1))
                values[current] = {}
                continue
            if current is None or ":" not in line:
                continue
            label, raw_value = (part.strip() for part in line.split(":", 1))
            if label not in field_names:
                continue
            try:
                values[current][field_names[label]] = float(raw_value)
            except ValueError:
                pass
    return values


def normalize_result_dir(path: Path) -> Path:
    if path.name == "pockets" and path.is_dir():
        return path.parent
    return path


def discover_fpocket_results(root: Path) -> list[Path]:
    """Encuentra directorios que contienen pockets/pocketN_atm.pdb."""
    if not root.exists():
        raise FileNotFoundError(f"No existe la ruta de fpocket: {root}")
    direct = normalize_result_dir(root)
    if (direct / "pockets").is_dir() and any((direct / "pockets").glob("pocket*_atm.pdb")):
        return [direct.resolve()]
    results = {
        pocket_file.parent.parent.resolve()
        for pocket_file in root.rglob("pocket*_atm.pdb")
        if pocket_file.parent.name == "pockets"
    }
    return sorted(results, key=lambda path: str(path))


def choose_ligand_atoms(
    path: Path,
    residue_name: str | None,
    chain: str | None,
    residue_number: int | None,
    heavy_only: bool = True,
) -> list[Atom]:
    atoms = parse_pdb_atoms(path)
    if heavy_only:
        atoms = [atom for atom in atoms if is_heavy(atom)]
    if residue_name:
        atoms = [atom for atom in atoms if atom.residue_name == residue_name]
    if chain is not None:
        atoms = [atom for atom in atoms if atom.chain == chain]
    if residue_number is not None:
        atoms = [atom for atom in atoms if atom.residue_number == residue_number]
    if not atoms:
        raise ValueError(f"No se encontraron átomos del ligando con los filtros indicados en {path}")
    return atoms


def choose_protein_atoms(path: Path, chain: str | None) -> list[Atom]:
    atoms = [
        atom
        for atom in parse_pdb_atoms(path)
        if atom.record == "ATOM" and is_heavy(atom) and (chain is None or atom.chain == chain)
    ]
    if not atoms:
        raise ValueError(f"No se encontraron átomos de proteína en {path}")
    return atoms


def pocket_number(path: Path) -> int:
    match = re.match(r"pocket(\d+)_atm\.pdb$", path.name)
    if not match:
        raise ValueError(f"Nombre de pocket inesperado: {path.name}")
    return int(match.group(1))


def fpocket_reference_centers(
    result_dir: Path, holo_pocket: int
) -> dict[int, tuple[float, float, float]]:
    """Lee el centro del pocket holo seleccionado explícitamente."""
    centers: dict[int, tuple[float, float, float]] = {}
    for vert_path in sorted((result_dir / "pockets").glob("pocket*_vert.pqr")):
        match = re.match(r"pocket(\d+)_vert\.pqr$", vert_path.name)
        if not match or int(match.group(1)) != holo_pocket:
            continue
        vertices = [atom for atom in parse_pdb_atoms(vert_path) if is_heavy(atom)]
        if not vertices:
            continue
        centers[holo_pocket] = centroid(vertices)
    if not centers:
        raise ValueError(f"No existe pocket{holo_pocket}_vert.pqr en {result_dir / 'pockets'}")
    return centers


def analyze_case(
    case: InputCase,
    contact_cutoff: float,
    coverage_cutoff: float,
    protein_chain: str | None,
    ligand_resname: str | None,
    ligand_chain: str | None,
    ligand_residue: int | None,
    ignore_chain: bool,
) -> list[dict[str, object]]:
    protein_atoms = choose_protein_atoms(case.protein, protein_chain)
    ligand_atoms = choose_ligand_atoms(
        case.ligand, ligand_resname, ligand_chain, ligand_residue
    )
    ligand_mass_atoms = choose_ligand_atoms(
        case.ligand,
        ligand_resname,
        ligand_chain,
        ligand_residue,
        heavy_only=False,
    )
    contacts = experimental_contacts(protein_atoms, ligand_atoms, contact_cutoff)
    if ignore_chain:
        contacts = {("", number, insertion, name) for _, number, insertion, name in contacts}
    ligand_center = center_of_mass(ligand_mass_atoms)
    info = parse_fpocket_info(case.fpocket_dir)
    holo_centers = (
        fpocket_reference_centers(case.holo_reference, case.holo_pocket)
        if case.holo_reference and case.holo_pocket is not None
        else {}
    )
    pocket_files = sorted(
        (case.fpocket_dir / "pockets").glob("pocket*_atm.pdb"), key=pocket_number
    )
    if not pocket_files:
        raise ValueError(f"No se encontraron pocket*_atm.pdb en {case.fpocket_dir / 'pockets'}")

    rows: list[dict[str, object]] = []
    for atm_path in pocket_files:
        number = pocket_number(atm_path)
        pocket_atoms = [atom for atom in parse_pdb_atoms(atm_path) if atom.record == "ATOM"]
        pocket_residues = {residue_key(atom, ignore_chain) for atom in pocket_atoms}
        overlap = contacts & pocket_residues

        vert_path = atm_path.with_name(f"pocket{number}_vert.pqr")
        vertices = [atom for atom in parse_pdb_atoms(vert_path) if is_heavy(atom)] if vert_path.exists() else []
        if vertices:
            pocket_center = centroid(vertices)
            minimum_distance = min(
                distance(vertex.xyz, ligand.xyz)
                for vertex in vertices
                for ligand in ligand_atoms
            )
            center_distance = distance(pocket_center, ligand_center)
            covered_atoms = sum(
                any(distance(ligand.xyz, vertex.xyz) <= coverage_cutoff for vertex in vertices)
                for ligand in ligand_atoms
            )
            coverage = covered_atoms / len(ligand_atoms)
        else:
            pocket_center = None
            minimum_distance = center_distance = coverage = math.nan
            covered_atoms = 0

        if pocket_center is not None and holo_centers:
            nearest_holo, holo_distance = min(
                (
                    (holo_number, distance(pocket_center, holo_center))
                    for holo_number, holo_center in holo_centers.items()
                ),
                key=lambda item: item[1],
            )
            nearest_holo_center = holo_centers[int(nearest_holo)]
        else:
            nearest_holo, holo_distance = "", math.nan
            nearest_holo_center = None

        fpocket_values = info.get(number, {})
        rows.append(
            {
                "program": "fpocket",
                "input_id": case.input_id,
                "pocket": number,
                "pocket_centroid_x": pocket_center[0] if pocket_center else "",
                "pocket_centroid_y": pocket_center[1] if pocket_center else "",
                "pocket_centroid_z": pocket_center[2] if pocket_center else "",
                "fpocket_score": fpocket_values.get("fpocket_score", ""),
                "druggability_score": fpocket_values.get("druggability_score", ""),
                "volume_A3": fpocket_values.get("volume", ""),
                "alpha_spheres": fpocket_values.get("alpha_spheres", len(vertices) or ""),
                "experimental_residues": len(contacts),
                "pocket_residues": len(pocket_residues),
                "matched_residues": len(overlap),
                "min_vertex_ligand_A": minimum_distance,
                "centroid_vertex_ligand_A": center_distance,
                "ligand_heavy_atoms": len(ligand_atoms),
                "covered_ligand_atoms": covered_atoms,
                "ligand_coverage_percent": coverage * 100.0,
                "holo_reference_pocket": nearest_holo,
                "holo_reference_centroid_x": nearest_holo_center[0] if nearest_holo_center else "",
                "holo_reference_centroid_y": nearest_holo_center[1] if nearest_holo_center else "",
                "holo_reference_centroid_z": nearest_holo_center[2] if nearest_holo_center else "",
                "pocket_holo_center_distance_A": holo_distance,
                "matched_residue_ids": ";".join(map(format_residue, sorted(overlap))),
                "experimental_residue_ids": ";".join(map(format_residue, sorted(contacts))),
            }
        )
    return rows


FIELDNAMES = [
    "program",
    "input_id",
    "pocket",
    "pocket_centroid_x",
    "pocket_centroid_y",
    "pocket_centroid_z",
    "fpocket_score",
    "druggability_score",
    "volume_A3",
    "alpha_spheres",
    "experimental_residues",
    "pocket_residues",
    "matched_residues",
    "min_vertex_ligand_A",
    "centroid_vertex_ligand_A",
    "ligand_heavy_atoms",
    "covered_ligand_atoms",
    "ligand_coverage_percent",
    "holo_reference_pocket",
    "holo_reference_centroid_x",
    "holo_reference_centroid_y",
    "holo_reference_centroid_z",
    "pocket_holo_center_distance_A",
    "matched_residue_ids",
    "experimental_residue_ids",
]


def resolve_manifest_path(raw_path: str, base: Path) -> Path:
    path = Path(raw_path).expanduser()
    return path if path.is_absolute() else base / path


def cases_from_manifest(path: Path) -> list[InputCase]:
    cases: list[InputCase] = []
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        required = {"input_id", "protein", "ligand", "fpocket_dir"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Faltan columnas en el manifiesto: {', '.join(sorted(missing))}")
        for line_number, row in enumerate(reader, 2):
            if not any((value or "").strip() for value in row.values()):
                continue
            try:
                result_dirs = discover_fpocket_results(
                    resolve_manifest_path(row["fpocket_dir"].strip(), path.parent)
                )
                protein = resolve_manifest_path(row["protein"].strip(), path.parent)
                ligand = resolve_manifest_path(row["ligand"].strip(), path.parent)
                holo_reference = None
                holo_pocket = None
                if (row.get("holo_reference") or "").strip():
                    references = discover_fpocket_results(
                        resolve_manifest_path(row["holo_reference"].strip(), path.parent)
                    )
                    if len(references) != 1:
                        raise ValueError("holo_reference debe identificar un único resultado fpocket")
                    holo_reference = references[0]
                    if not (row.get("holo_pocket") or "").strip():
                        raise ValueError("holo_reference requiere la columna holo_pocket")
                    holo_pocket = int(row["holo_pocket"])
            except (AttributeError, FileNotFoundError) as exc:
                raise ValueError(f"Manifiesto, fila {line_number}: {exc}") from exc
            if not result_dirs:
                raise ValueError(f"Manifiesto, fila {line_number}: no hay resultados fpocket")
            for result_dir in result_dirs:
                suffix = "" if len(result_dirs) == 1 else f":{result_dir.name}"
                cases.append(
                    InputCase(
                        row["input_id"].strip() + suffix,
                        protein,
                        ligand,
                        result_dir,
                        holo_reference,
                        holo_pocket,
                    )
                )
    return cases


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Compara pockets de fpocket o P2Rank con un ligando experimental.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--mode",
        choices=("fpocket", "p2rank"),
        default="fpocket",
        help="Programa cuyos resultados se analizarán",
    )
    parser.add_argument("--protein", type=Path, help="PDB de la proteína de referencia")
    parser.add_argument("--ligand", type=Path, help="PDB/PQR del ligando en las mismas coordenadas")
    parser.add_argument(
        "--real-pocket-protein",
        type=Path,
        help="PDB HOLO para definir el centro real; sólo en modo p2rank",
    )
    parser.add_argument("--fpocket-dir", type=Path, action="append", help="Directorio *_out; repetible")
    parser.add_argument("--fpocket-root", type=Path, help="Busca resultados fpocket recursivamente")
    parser.add_argument("--p2rank-dir", type=Path, action="append", help="Directorio P2Rank; repetible")
    parser.add_argument("--p2rank-root", type=Path, help="Busca *_predictions.csv recursivamente")
    parser.add_argument("--predictions", type=Path, action="append", help="Archivo P2Rank *_predictions.csv; repetible")
    parser.add_argument(
        "--holo-reference",
        type=Path,
        help="Resultado holo de referencia del mismo programa para medir distancias apo-holo",
    )
    parser.add_argument(
        "--holo-pocket",
        type=int,
        help="Número del pocket holo de referencia; evita selección automática",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        help="CSV para múltiples sistemas; fpocket_dir o p2rank_dir según el modo",
    )
    parser.add_argument("--output", type=Path, required=True, help="Tabla CSV de salida")
    parser.add_argument("--input-id", help="Identificador para el modo simple")
    parser.add_argument("--contact-cutoff", type=float, default=4.0, help="Corte proteína-ligando en Å")
    parser.add_argument("--coverage-cutoff", type=float, default=4.0, help="Corte esfera-ligando en Å")
    parser.add_argument("--protein-chain", help="Analiza sólo esta cadena de proteína")
    parser.add_argument("--ligand-resname", help="Filtra el ligando por nombre de residuo")
    parser.add_argument("--ligand-chain", help="Filtra el ligando por cadena")
    parser.add_argument("--ligand-residue", type=int, help="Filtra el ligando por número de residuo")
    parser.add_argument(
        "--ignore-chain",
        action="store_true",
        help="Compara residuos sin considerar la cadena (útil entre apo/holo equivalentes)",
    )
    return parser


def validate_file(path: Path, description: str) -> Path:
    path = path.expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"No existe {description}: {path}")
    return path


def build_cases(args: argparse.Namespace) -> list[InputCase]:
    if args.manifest:
        if (
            args.protein
            or args.ligand
            or args.fpocket_dir
            or args.fpocket_root
            or args.holo_reference
            or args.holo_pocket is not None
        ):
            raise ValueError(
                "--manifest no se combina con inputs del modo simple; use la columna "
                "opcional holo_reference"
            )
        return cases_from_manifest(validate_file(args.manifest, "el manifiesto"))
    if not args.protein or not args.ligand:
        raise ValueError("El modo simple requiere --protein y --ligand")
    requested = list(args.fpocket_dir or [])
    if args.fpocket_root:
        requested.append(args.fpocket_root)
    if not requested:
        raise ValueError("Indique --fpocket-dir o --fpocket-root")
    result_dirs: list[Path] = []
    for path in requested:
        result_dirs.extend(discover_fpocket_results(path.expanduser()))
    result_dirs = sorted(set(result_dirs), key=lambda path: str(path))
    if not result_dirs:
        raise ValueError("No se encontraron resultados de fpocket")
    protein = validate_file(args.protein, "la proteína")
    ligand = validate_file(args.ligand, "el ligando")
    holo_reference = None
    holo_pocket = None
    if args.holo_reference:
        references = discover_fpocket_results(args.holo_reference)
        if len(references) != 1:
            raise ValueError("--holo-reference debe identificar un único resultado fpocket")
        holo_reference = references[0]
        if args.holo_pocket is None:
            raise ValueError("--holo-reference requiere --holo-pocket")
        holo_pocket = args.holo_pocket
    elif args.holo_pocket is not None:
        raise ValueError("--holo-pocket requiere --holo-reference")
    return [
        InputCase(
            args.input_id or result_dir.name,
            protein,
            ligand,
            result_dir,
            holo_reference,
            holo_pocket,
        )
        for result_dir in result_dirs
    ]


def clean_number(value: object) -> object:
    if isinstance(value, float):
        if math.isnan(value):
            return ""
        return f"{value:.6f}"
    return value


def main(argv: Iterable[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.contact_cutoff <= 0 or args.coverage_cutoff <= 0:
            raise ValueError("Los cutoffs deben ser positivos")
        rows: list[dict[str, object]] = []
        if args.mode == "fpocket":
            if args.p2rank_dir or args.p2rank_root or args.predictions or args.real_pocket_protein:
                raise ValueError(
                    "El modo fpocket no acepta --p2rank-dir/--p2rank-root/"
                    "--predictions/--real-pocket-protein"
                )
            cases = build_cases(args)
            for case in cases:
                case = InputCase(
                    case.input_id,
                    validate_file(case.protein, "la proteína"),
                    validate_file(case.ligand, "el ligando"),
                    case.fpocket_dir.resolve(),
                    case.holo_reference.resolve() if case.holo_reference else None,
                    case.holo_pocket,
                )
                rows.extend(
                    analyze_case(
                        case,
                        args.contact_cutoff,
                        args.coverage_cutoff,
                        args.protein_chain,
                        args.ligand_resname,
                        args.ligand_chain,
                        args.ligand_residue,
                        args.ignore_chain,
                    )
                )
            fieldnames = FIELDNAMES
        else:
            if args.fpocket_dir or args.fpocket_root:
                raise ValueError("El modo p2rank no acepta --fpocket-dir/--fpocket-root")
            import comparar_p2rank_ligando as p2rank

            cases = p2rank.build_cases(args)
            for case in cases:
                checked = p2rank.InputCase(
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
                    p2rank.analyze_case(
                        checked,
                        args.contact_cutoff,
                        args.protein_chain,
                        args.ligand_resname,
                        args.ligand_chain,
                        args.ligand_residue,
                        args.ignore_chain,
                    )
                )
            fieldnames = p2rank.FIELDNAMES
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows({key: clean_number(value) for key, value in row.items()} for row in rows)
        print(f"Se escribieron {len(rows)} pockets de {len(cases)} inputs en {args.output}")
        return 0
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
