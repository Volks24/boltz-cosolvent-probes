#!/usr/bin/env python3
"""Genera una escena PyMOL de un pocket P2Rank sobre el complejo HOLO."""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path


XYZ = tuple[float, float, float]


def normalized_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return [
            {
                (key or "").strip(): (value or "").strip()
                for key, value in row.items()
            }
            for row in csv.DictReader(handle)
        ]


def prediction_for_rank(path: Path, rank: int) -> dict[str, str]:
    for row in normalized_rows(path):
        if int(row["rank"]) == rank:
            return row
    raise ValueError(f"{path}: no existe el pocket de rango {rank}")


def pdb_element(line: str) -> str:
    element = line[76:78].strip().upper() if len(line) >= 78 else ""
    if element:
        return element
    return "".join(char for char in line[12:16] if char.isalpha())[:1].upper()


def heavy_ligand_atoms(path: Path) -> list[tuple[int, str, XYZ]]:
    atoms: list[tuple[int, str, XYZ]] = []
    for line_number, line in enumerate(
        path.read_text(encoding="utf-8", errors="replace").splitlines(), 1
    ):
        if not line.startswith(("ATOM  ", "HETATM")) or pdb_element(line) == "H":
            continue
        try:
            serial = int(line[6:11])
            xyz = (
                float(line[30:38]),
                float(line[38:46]),
                float(line[46:54]),
            )
        except ValueError as error:
            raise ValueError(f"{path}:{line_number}: registro PDB inválido") from error
        atoms.append((serial, line[12:16].strip(), xyz))
    if not atoms:
        raise ValueError(f"{path}: el ligando no contiene átomos pesados")
    return atoms


def distance(first: XYZ, second: XYZ) -> float:
    return math.sqrt(sum((a - b) ** 2 for a, b in zip(first, second)))


def pymol_path(path: Path) -> str:
    return str(path.resolve()).replace("\\", "/").replace('"', '\\"')


def pocket_residue_selection(raw_ids: str) -> str:
    selections: list[str] = []
    for token in raw_ids.split():
        if "_" not in token:
            continue
        chain, residue = token.split("_", 1)
        selections.append(f"(chain {chain} and resi {residue})")
    if not selections:
        raise ValueError("la predicción no contiene residue_ids utilizables")
    return " or ".join(selections)


def find_crystal_ligand(case_dir: Path) -> Path:
    candidates = sorted(
        path
        for path in case_dir.glob("*.pdb")
        if path.is_file() and not path.name.startswith(("apo_", "holo_"))
    )
    if len(candidates) != 1:
        raise ValueError(
            f"{case_dir}: se esperaba un ligando PDB y se encontraron {len(candidates)}"
        )
    return candidates[0]


def build_pml(
    protein: Path,
    ligand: Path,
    points: Path | None,
    prediction: dict[str, str],
    rank: int,
) -> tuple[str, float, str]:
    center: XYZ = tuple(
        float(prediction[key]) for key in ("center_x", "center_y", "center_z")
    )  # type: ignore[assignment]
    nearest = min(
        heavy_ligand_atoms(ligand),
        key=lambda atom: distance(center, atom[2]),
    )
    serial, atom_name, atom_xyz = nearest
    dca = distance(center, atom_xyz)
    probability = float(prediction["probability"])
    score = float(prediction["score"])
    residues = pocket_residue_selection(prediction["residue_ids"])
    lines = [
        "reinitialize",
        f'load "{pymol_path(protein)}", holo_protein',
        f'load "{pymol_path(ligand)}", crystal_ligand',
        "hide everything, all",
        "show cartoon, holo_protein",
        "color gray80, holo_protein",
        "show sticks, crystal_ligand",
        "color magenta, crystal_ligand",
        f"select p2rank_residues, holo_protein and ({residues})",
        "show sticks, p2rank_residues",
        "color cyan, p2rank_residues",
        "show surface, p2rank_residues",
        "set transparency, 0.55, p2rank_residues",
        (
            "pseudoatom p2rank_center, "
            f"pos=[{center[0]:.4f},{center[1]:.4f},{center[2]:.4f}]"
        ),
        "show spheres, p2rank_center",
        "set sphere_scale, 0.65, p2rank_center",
        "color yellow, p2rank_center",
        (
            "label p2rank_center, "
            f'"P2Rank pocket {rank} | prob={probability:.3f} | score={score:.2f}"'
        ),
        f"select nearest_ligand_atom, crystal_ligand and id {serial}",
        "show spheres, nearest_ligand_atom",
        "set sphere_scale, 0.35, nearest_ligand_atom",
        "distance p2rank_DCA, p2rank_center, nearest_ligand_atom",
        "set dash_color, yellow, p2rank_DCA",
        "set dash_width, 3, p2rank_DCA",
        "set dash_gap, 0.25, p2rank_DCA",
        "set label_color, yellow, p2rank_DCA",
    ]
    if points is not None:
        lines.extend(
            [
                f'load "{pymol_path(points)}", p2rank_points',
                (
                    "select pocket_points, p2rank_points and "
                    f"resn STP and resi {rank}"
                ),
                "hide everything, p2rank_points",
                "show spheres, pocket_points",
                "set sphere_scale, 0.22, pocket_points",
                "color marine, pocket_points",
                "set sphere_transparency, 0.15, pocket_points",
            ]
        )
    group_members = "p2rank_center p2rank_residues p2rank_DCA"
    if points is not None:
        group_members += " pocket_points"
    lines.extend(
        [
            "bg_color white",
            "set ray_opaque_background, off",
            "set label_color, black, p2rank_center",
            "set label_size, 18",
            f"group p2rank_pocket, {group_members}",
            "orient p2rank_residues or crystal_ligand",
            "zoom p2rank_residues or crystal_ligand, 6",
            "deselect",
        ]
    )
    return "\n".join(lines) + "\n", dca, atom_name


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Crea un PML con proteína HOLO, ligando cristalográfico, pocket P2Rank "
            "y la línea DCA al átomo pesado más cercano."
        )
    )
    parser.add_argument("--case-dir", required=True, type=Path)
    parser.add_argument("--predictions", required=True, type=Path)
    parser.add_argument("--points", type=Path)
    parser.add_argument("--rank", type=int, default=1)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    case_dir = args.case_dir.expanduser().resolve()
    protein = case_dir / "holo_target.pdb"
    ligand = find_crystal_ligand(case_dir)
    predictions = args.predictions.expanduser().resolve()
    points = args.points.expanduser().resolve() if args.points else None
    for required in (protein, ligand, predictions):
        if not required.is_file():
            parser.error(f"no existe el archivo requerido: {required}")
    if points is not None and not points.is_file():
        parser.error(f"no existe el archivo de puntos P2Rank: {points}")

    try:
        prediction = prediction_for_rank(predictions, args.rank)
        pml, dca, atom_name = build_pml(
            protein, ligand, points, prediction, args.rank
        )
    except ValueError as error:
        parser.error(str(error))

    output = args.output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(pml, encoding="utf-8")
    print(f"Visualización PyMOL: {output}")
    print(f"Pocket {args.rank} -> ligando {ligand.name}: DCA={dca:.3f} Å ({atom_name})")


if __name__ == "__main__":
    main()
