#!/usr/bin/env python3
"""Filtra pockets fpocket drogables y compara sus centros con poses AutoDock DLG.

En modo fpocket, el centroide se calcula directamente con los átomos de cada
``pockets/pocketN_atm.pdb`` admitido por el umbral de druggability.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Sequence


XYZ = tuple[float, float, float]


@dataclass
class DockingPose:
    model: int
    run: int
    energy: float
    atoms: list[XYZ]
    cluster_rank: int | None = None
    cluster_subrank: int | None = None
    cluster_rmsd: float | None = None
    reference_rmsd: float | None = None


def distance(a: Sequence[float], b: Sequence[float]) -> float:
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def centroid(points: Sequence[XYZ]) -> XYZ:
    if not points:
        raise ValueError("No se puede calcular el centroide de un conjunto vacío")
    return tuple(sum(point[i] for point in points) / len(points) for i in range(3))  # type: ignore[return-value]


def parse_pdb_atom_coordinates(path: Path) -> list[XYZ]:
    """Lee las coordenadas ATOM de un pocket PDB generado por fpocket."""
    coordinates: list[XYZ] = []
    with path.open(encoding="utf-8", errors="replace") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.startswith("ATOM"):
                continue
            try:
                coordinates.append(
                    (float(line[30:38]), float(line[38:46]), float(line[46:54]))
                )
            except (ValueError, IndexError) as exc:
                raise ValueError(
                    f"{path}:{line_number}: coordenadas ATOM inválidas"
                ) from exc
    if not coordinates:
        raise ValueError(f"No se encontraron registros ATOM en {path}")
    return coordinates


def parse_dlg_atom(line: str, line_number: int, path: Path) -> tuple[XYZ, bool]:
    """Devuelve coordenadas y si el átomo PDBQT es pesado."""
    pdbqt = line.removeprefix("DOCKED: ")
    try:
        xyz: XYZ = (
            float(pdbqt[30:38]),
            float(pdbqt[38:46]),
            float(pdbqt[46:54]),
        )
    except (ValueError, IndexError) as exc:
        raise ValueError(f"{path}:{line_number}: coordenadas DOCKED inválidas") from exc
    atom_name = pdbqt[12:16].strip().upper()
    atom_type = pdbqt.split()[-1].upper()
    heavy = not atom_name.startswith("H") and not atom_type.startswith("H")
    return xyz, heavy


def parse_ranking(lines: Sequence[str]) -> dict[int, tuple[int, int, float, float]]:
    rankings: dict[int, tuple[int, int, float, float]] = {}
    pattern = re.compile(
        r"^\s*(\d+)\s+(\d+)\s+(\d+)\s+"
        r"[-+]?\d+(?:\.\d+)?\s+([-+]?\d+(?:\.\d+)?)\s+"
        r"([-+]?\d+(?:\.\d+)?)\s+RANKING\s*$"
    )
    for line in lines:
        match = pattern.match(line)
        if match:
            rank, subrank, run, cluster_rmsd, reference_rmsd = match.groups()
            rankings[int(run)] = (
                int(rank),
                int(subrank),
                float(cluster_rmsd),
                float(reference_rmsd),
            )
    return rankings


def parse_autodock_dlg(path: Path) -> list[DockingPose]:
    """Reutiliza las poses entre etapas cuando se habilita una caché privada."""
    cache_root = os.environ.get("PIPELINE_DLG_CACHE")
    if not cache_root:
        return _parse_autodock_dlg(path)
    resolved = path.resolve()
    stat = resolved.stat()
    identity = [str(resolved), stat.st_size, stat.st_mtime_ns, 1]
    cache = Path(cache_root) / (hashlib.sha256(str(resolved).encode()).hexdigest() + ".json")
    if cache.is_file():
        try:
            data = json.loads(cache.read_text(encoding="utf-8"))
            if data["identity"] == identity and data["poses"]:
                return [DockingPose(**dict(pose, atoms=[tuple(xyz) for xyz in pose["atoms"]]))
                        for pose in data["poses"]]
        except (OSError, ValueError, KeyError, TypeError):
            pass  # Interrupted or stale cache: regenerate from the original DLG.
    poses = _parse_autodock_dlg(resolved)
    cache.parent.mkdir(parents=True, exist_ok=True)
    temporary = cache.with_suffix(".tmp")
    temporary.write_text(json.dumps({"identity": identity, "poses": [asdict(p) for p in poses]}),
                         encoding="utf-8")
    os.replace(temporary, cache)
    return poses


def _parse_autodock_dlg(path: Path) -> list[DockingPose]:
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    rankings = parse_ranking(lines)
    poses: list[DockingPose] = []
    current: DockingPose | None = None

    for line_number, line in enumerate(lines, 1):
        model_match = re.match(r"^DOCKED: MODEL\s+(\d+)", line)
        if model_match:
            if current is not None:
                raise ValueError(f"{path}:{line_number}: MODEL antes de ENDMDL")
            model = int(model_match.group(1))
            current = DockingPose(model=model, run=model, energy=math.nan, atoms=[])
            continue
        if current is None:
            continue

        run_match = re.match(r"^DOCKED: USER\s+Run\s*=\s*(\d+)", line)
        if run_match:
            current.run = int(run_match.group(1))
            continue
        energy_match = re.search(
            r"Estimated Free Energy of Binding\s*=\s*([-+]?\d+(?:\.\d+)?)",
            line,
        )
        if energy_match:
            current.energy = float(energy_match.group(1))
            continue
        if line.startswith(("DOCKED: ATOM", "DOCKED: HETATM")):
            xyz, heavy = parse_dlg_atom(line, line_number, path)
            if heavy:
                current.atoms.append(xyz)
            continue
        if line.startswith("DOCKED: ENDMDL"):
            if not current.atoms:
                raise ValueError(f"{path}:{line_number}: pose sin átomos pesados")
            if math.isnan(current.energy):
                raise ValueError(f"{path}:{line_number}: pose sin energía de unión")
            ranking = rankings.get(current.run)
            if ranking:
                (
                    current.cluster_rank,
                    current.cluster_subrank,
                    current.cluster_rmsd,
                    current.reference_rmsd,
                ) = ranking
            poses.append(current)
            current = None

    if current is not None:
        raise ValueError(f"{path}: último MODEL sin ENDMDL")
    if not poses:
        raise ValueError(f"No se encontraron poses DOCKED en {path}")
    return poses


def normalize_fpocket_dir(path: Path) -> Path:
    """Acepta tanto el directorio *_out como su subdirectorio pockets."""
    return path.parent if path.name == "pockets" else path


def load_druggable_pockets(
    path: Path, minimum: float, fpocket_dir: Path
) -> list[dict[str, str]]:
    result_dir = normalize_fpocket_dir(fpocket_dir)
    pockets_dir = result_dir / "pockets"
    if not pockets_dir.is_dir():
        raise FileNotFoundError(f"No existe el directorio de pockets: {pockets_dir}")

    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        required = {
            "input_id",
            "pocket",
            "druggability_score",
            "ligand_coverage_percent",
        }
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(
                f"Faltan columnas en {path}: {', '.join(sorted(missing))}"
            )
        pockets: list[dict[str, str]] = []
        for row_number, row in enumerate(reader, 2):
            try:
                score = float(row["druggability_score"])
                pocket_number = int(row["pocket"])
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{path}:{row_number}: valores numéricos inválidos") from exc
            if score >= minimum:
                pocket_path = pockets_dir / f"pocket{pocket_number}_atm.pdb"
                if not pocket_path.is_file():
                    raise FileNotFoundError(
                        f"Falta el PDB del pocket {pocket_number}: {pocket_path}"
                    )
                pocket_coordinates = parse_pdb_atom_coordinates(pocket_path)
                pocket_center = centroid(pocket_coordinates)
                pocket = dict(row)
                pocket["pocket_centroid_x"] = str(pocket_center[0])
                pocket["pocket_centroid_y"] = str(pocket_center[1])
                pocket["pocket_centroid_z"] = str(pocket_center[2])
                pocket["pocket_centroid_source"] = pocket_path.name
                pocket["pocket_atoms_used"] = str(len(pocket_coordinates))
                pockets.append(pocket)
    return pockets


def load_p2rank_pockets(
    path: Path, minimum_probability: float | None
) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        required = {
            "input_id",
            "pocket",
            "rank",
            "p2rank_score",
            "probability",
            "center_x",
            "center_y",
            "center_z",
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
            "pocket_residue_ids",
        }
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(
                f"Faltan columnas P2Rank en {path}: {', '.join(sorted(missing))}"
            )
        pockets: list[dict[str, str]] = []
        for row_number, row in enumerate(reader, 2):
            try:
                probability = float(row["probability"])
                tuple(float(row[key]) for key in ("center_x", "center_y", "center_z"))
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{path}:{row_number}: valores P2Rank inválidos") from exc
            # La probabilidad es descriptiva: nunca filtra la localización experimental.
            pockets.append(row)
    return pockets


FIELDNAMES = [
    "comparison_id",
    "pose_selection",
    "input_id",
    "pocket",
    "druggability_score",
    "experimental_ligand_coverage_percent",
    "pocket_centroid_x",
    "pocket_centroid_y",
    "pocket_centroid_z",
    "pocket_centroid_source",
    "pocket_atoms_used",
    "docking_run",
    "docking_cluster_rank",
    "docking_cluster_subrank",
    "binding_energy_kcal_mol",
    "docking_cluster_rmsd_A",
    "crystal_ligand_rmsd_A",
    "docking_centroid_x",
    "docking_centroid_y",
    "docking_centroid_z",
    "fpocket_docking_centroid_distance_A",
]


P2RANK_FIELDNAMES = [
    "comparison_id",
    "pose_selection",
    "input_id",
    "pocket",
    "p2rank_rank",
    "p2rank_score",
    "probability",
    "p2rank_center_x",
    "p2rank_center_y",
    "p2rank_center_z",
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
    "pocket_residue_ids",
    "docking_run",
    "docking_cluster_rank",
    "docking_cluster_subrank",
    "binding_energy_kcal_mol",
    "docking_cluster_rmsd_A",
    "crystal_ligand_rmsd_A",
    "docking_centroid_x",
    "docking_centroid_y",
    "docking_centroid_z",
    "p2rank_docking_center_distance_A",
]


def compare(
    pockets: Sequence[dict[str, str]],
    poses: Sequence[DockingPose],
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for pose in poses:
        pose_center = centroid(pose.atoms)
        for pocket in pockets:
            pocket_center: XYZ = tuple(
                float(pocket[key])
                for key in ("pocket_centroid_x", "pocket_centroid_y", "pocket_centroid_z")
            )  # type: ignore[assignment]
            rows.append(
                {
                    "input_id": pocket["input_id"],
                    "comparison_id": (
                        f"pocket_{pocket['pocket']}_vs_docking_run_{pose.run}"
                    ),
                    "pose_selection": "",
                    "pocket": pocket["pocket"],
                    "druggability_score": float(pocket["druggability_score"]),
                    "experimental_ligand_coverage_percent": float(
                        pocket["ligand_coverage_percent"]
                    ),
                    "pocket_centroid_x": pocket_center[0],
                    "pocket_centroid_y": pocket_center[1],
                    "pocket_centroid_z": pocket_center[2],
                    "pocket_centroid_source": pocket["pocket_centroid_source"],
                    "pocket_atoms_used": int(pocket["pocket_atoms_used"]),
                    "docking_run": pose.run,
                    "docking_cluster_rank": pose.cluster_rank if pose.cluster_rank is not None else "",
                    "docking_cluster_subrank": (
                        pose.cluster_subrank if pose.cluster_subrank is not None else ""
                    ),
                    "binding_energy_kcal_mol": pose.energy,
                    "docking_cluster_rmsd_A": (
                        pose.cluster_rmsd if pose.cluster_rmsd is not None else ""
                    ),
                    "crystal_ligand_rmsd_A": (
                        pose.reference_rmsd if pose.reference_rmsd is not None else ""
                    ),
                    "docking_centroid_x": pose_center[0],
                    "docking_centroid_y": pose_center[1],
                    "docking_centroid_z": pose_center[2],
                    "fpocket_docking_centroid_distance_A": distance(pocket_center, pose_center),
                }
            )
    rows.sort(
        key=lambda row: (
            int(row["pocket"]),
            row["docking_cluster_rank"]
            if isinstance(row["docking_cluster_rank"], int)
            else math.inf,
            row["binding_energy_kcal_mol"],
            row["docking_run"],
        )
    )
    return rows


def compare_p2rank(
    pockets: Sequence[dict[str, str]], poses: Sequence[DockingPose]
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for pose in poses:
        pose_center = centroid(pose.atoms)
        for pocket in pockets:
            pocket_center: XYZ = tuple(
                float(pocket[key]) for key in ("center_x", "center_y", "center_z")
            )  # type: ignore[assignment]
            rows.append(
                {
                    "comparison_id": (
                        f"p2rank_pocket_{pocket['pocket']}_vs_docking_run_{pose.run}"
                    ),
                    "pose_selection": "",
                    "input_id": pocket["input_id"],
                    "pocket": pocket["pocket"],
                    "p2rank_rank": int(pocket["rank"]),
                    "p2rank_score": float(pocket["p2rank_score"]),
                    "probability": float(pocket["probability"]),
                    "p2rank_center_x": pocket_center[0],
                    "p2rank_center_y": pocket_center[1],
                    "p2rank_center_z": pocket_center[2],
                    "dca_A": float(pocket["dca_A"]),
                    "dcc_A": float(pocket["dcc_A"]),
                    "dcc_real_A": float(pocket["dcc_real_A"]),
                    "real_pocket_center_x": float(pocket["real_pocket_center_x"]),
                    "real_pocket_center_y": float(pocket["real_pocket_center_y"]),
                    "real_pocket_center_z": float(pocket["real_pocket_center_z"]),
                    "real_pocket_contact_atoms": int(pocket["real_pocket_contact_atoms"]),
                    "real_pocket_cutoff_A": float(pocket["real_pocket_cutoff_A"]),
                    "real_pocket_protein_source": pocket["real_pocket_protein_source"],
                    "localization_metric": pocket["localization_metric"],
                    "localization_distance_A": float(pocket["localization_distance_A"]),
                    "localization_cutoff_A": float(pocket["localization_cutoff_A"]),
                    "localized_hit": pocket["localized_hit"],
                    "confidence_pass": pocket["confidence_pass"],
                    "qualified_hit": pocket["qualified_hit"],
                    "p2rank_selected": pocket["p2rank_selected"],
                    "p2rank_confident": pocket["p2rank_confident"],
                    "p2rank_localized": pocket["p2rank_localized"],
                    "p2rank_detected": pocket["p2rank_detected"],
                    "p2rank_hit_count": int(pocket["p2rank_hit_count"]),
                    "p2rank_distance_hit_count": int(pocket["p2rank_distance_hit_count"]),
                    "p2rank_dca_hit_count": int(pocket["p2rank_dca_hit_count"]),
                    "pocket_residue_ids": pocket["pocket_residue_ids"],
                    "docking_run": pose.run,
                    "docking_cluster_rank": pose.cluster_rank if pose.cluster_rank is not None else "",
                    "docking_cluster_subrank": (
                        pose.cluster_subrank if pose.cluster_subrank is not None else ""
                    ),
                    "binding_energy_kcal_mol": pose.energy,
                    "docking_cluster_rmsd_A": (
                        pose.cluster_rmsd if pose.cluster_rmsd is not None else ""
                    ),
                    "crystal_ligand_rmsd_A": (
                        pose.reference_rmsd if pose.reference_rmsd is not None else ""
                    ),
                    "docking_centroid_x": pose_center[0],
                    "docking_centroid_y": pose_center[1],
                    "docking_centroid_z": pose_center[2],
                    "p2rank_docking_center_distance_A": distance(pocket_center, pose_center),
                }
            )
    rows.sort(
        key=lambda row: (
            int(row["pocket"]),
            row["docking_cluster_rank"]
            if isinstance(row["docking_cluster_rank"], int)
            else math.inf,
            row["binding_energy_kcal_mol"],
            row["docking_run"],
        )
    )
    return rows


def select_pose_rows(
    rows: Sequence[dict[str, object]], mode: str, distance_field: str
) -> list[dict[str, object]]:
    if mode == "all":
        selected = [dict(row) for row in rows]
        for row in selected:
            row["pose_selection"] = "all_cluster_representatives"
        return selected

    groups: dict[tuple[str, str], list[dict[str, object]]] = {}
    for row in rows:
        key = (str(row["input_id"]), str(row["pocket"]))
        groups.setdefault(key, []).append(row)

    selected = []
    for group in groups.values():
        if mode == "closest":
            chosen = min(
                group,
                key=lambda row: (
                    float(row[distance_field]),
                    float(row["binding_energy_kcal_mol"]),
                ),
            )
            label = "closest_docking_centroid"
        elif mode == "best-energy":
            chosen = min(
                group,
                key=lambda row: (
                    float(row["binding_energy_kcal_mol"]),
                    float(row[distance_field]),
                ),
            )
            label = "best_binding_energy"
        else:
            candidates = [row for row in group if row["crystal_ligand_rmsd_A"] != ""]
            if not candidates:
                raise ValueError(
                    "El DLG no contiene Reference RMSD; ejecute AutoDock con --xraylfile"
                )
            chosen = min(
                candidates,
                key=lambda row: (
                    float(row["crystal_ligand_rmsd_A"]),
                    float(row["binding_energy_kcal_mol"]),
                ),
            )
            label = "lowest_crystal_ligand_rmsd"
        chosen = dict(chosen)
        chosen["pose_selection"] = label
        selected.append(chosen)
    selected.sort(key=lambda row: (str(row["input_id"]), int(row["pocket"])))
    return selected


def clean(value: object) -> object:
    return f"{value:.6f}" if isinstance(value, float) else value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Compara centros de pockets fpocket o P2Rank con poses de un AutoDock DLG."
        )
    )
    parser.add_argument("--mode", choices=("fpocket", "p2rank"), default="fpocket")
    parser.add_argument("--pockets-csv", type=Path, required=True)
    parser.add_argument(
        "--fpocket-dir",
        type=Path,
        help=(
            "Directorio *_out que contiene pockets/pocketN_atm.pdb; "
            "requerido en modo fpocket"
        ),
    )
    parser.add_argument("--docking-dlg", type=Path, required=True)
    parser.add_argument(
        "--min-druggability",
        type=float,
        help="Mínimo inclusivo de druggability_score; requerido en modo fpocket",
    )
    parser.add_argument(
        "--min-probability",
        type=float,
        help="Obsoleto: se acepta por compatibilidad pero no filtra pockets P2Rank",
    )
    parser.add_argument(
        "--pose-selection",
        choices=("best-rmsd", "closest", "best-energy", "all"),
        default="best-rmsd",
        help=(
            "best-rmsd: pose con menor RMSD al ligando cristalográfico (predeterminado); "
            "all: todos los representantes; closest: pose más cercana al pocket; "
            "best-energy: pose con la menor energía"
        ),
    )
    parser.add_argument("--output", type=Path, required=True)
    return parser


def main(argv: Iterable[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if not args.pockets_csv.is_file():
            raise FileNotFoundError(f"No existe la tabla: {args.pockets_csv}")
        if not args.docking_dlg.is_file():
            raise FileNotFoundError(f"No existe el DLG: {args.docking_dlg}")
        poses = parse_autodock_dlg(args.docking_dlg)
        if args.mode == "fpocket":
            if args.fpocket_dir is None:
                raise ValueError("El modo fpocket requiere --fpocket-dir")
            if args.min_druggability is None:
                raise ValueError("El modo fpocket requiere --min-druggability")
            if not 0.0 <= args.min_druggability <= 1.0:
                raise ValueError("--min-druggability debe estar entre 0 y 1")
            if args.min_probability is not None:
                raise ValueError("--min-probability sólo se acepta en modo p2rank")
            pockets = load_druggable_pockets(
                args.pockets_csv, args.min_druggability, args.fpocket_dir
            )
            all_rows = compare(pockets, poses)
            distance_field = "fpocket_docking_centroid_distance_A"
            fieldnames = FIELDNAMES
        else:
            if args.fpocket_dir is not None:
                raise ValueError("--fpocket-dir sólo se acepta en modo fpocket")
            if args.min_druggability is not None:
                raise ValueError("--min-druggability sólo se acepta en modo fpocket")
            if args.min_probability is not None and not 0.0 <= args.min_probability <= 1.0:
                raise ValueError("--min-probability debe estar entre 0 y 1")
            if args.min_probability is not None:
                print(
                    "AVISO: --min-probability se ignora; todos los pockets P2Rank "
                    "se conservan; la selección y localización ya vienen de la "
                    "comparación P2Rank-ligando."
                )
            pockets = load_p2rank_pockets(args.pockets_csv, None)
            all_rows = compare_p2rank(pockets, poses)
            distance_field = "p2rank_docking_center_distance_A"
            fieldnames = P2RANK_FIELDNAMES
        rows = select_pose_rows(all_rows, args.pose_selection, distance_field)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(
                {key: clean(value) for key, value in row.items()} for row in rows
            )
        print(
            f"Se compararon {len(pockets)} pockets con {len(poses)} poses: "
            f"{len(rows)} filas ({args.pose_selection}) en {args.output}"
        )
        if args.mode == "fpocket" and not pockets:
            print(
                f"AVISO: ningún pocket fpocket alcanzó druggability_score >= "
                f"{args.min_druggability:g}; se escribió una tabla vacía con encabezado"
            )
        elif args.mode == "p2rank" and not pockets:
            print(
                "AVISO: P2Rank no reportó pockets; "
                "se escribió una tabla vacía con encabezado"
            )
        return 0
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
