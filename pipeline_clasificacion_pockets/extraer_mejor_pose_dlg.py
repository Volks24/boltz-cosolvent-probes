#!/usr/bin/env python3
"""Extrae de un DLG de AutoDock la pose con menor Reference RMSD.

La salida es un PDB convencional que puede ser leído por Interactions Search.
La selección se hace únicamente con la columna Reference RMSD de la tabla
RANKING; energía y cluster rank se conservan sólo como metadatos.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence


@dataclass
class Pose:
    model: int
    run: int
    energy: float
    atom_lines: list[str]
    cluster_rank: int | None = None
    cluster_subrank: int | None = None
    cluster_rmsd: float | None = None
    reference_rmsd: float | None = None


RANKING_RE = re.compile(
    r"^\s*(\d+)\s+(\d+)\s+(\d+)\s+"
    r"[-+]?\d+(?:\.\d+)?\s+([-+]?\d+(?:\.\d+)?)\s+"
    r"([-+]?\d+(?:\.\d+)?)\s+RANKING\s*$"
)


def parse_rankings(lines: Sequence[str]) -> dict[int, tuple[int, int, float, float]]:
    rankings: dict[int, tuple[int, int, float, float]] = {}
    for line in lines:
        match = RANKING_RE.match(line)
        if match:
            rank, subrank, run, cluster_rmsd, reference_rmsd = match.groups()
            rankings[int(run)] = (
                int(rank),
                int(subrank),
                float(cluster_rmsd),
                float(reference_rmsd),
            )
    return rankings


def parse_dlg(path: Path) -> list[Pose]:
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    rankings = parse_rankings(lines)
    poses: list[Pose] = []
    current: Pose | None = None

    for line_number, line in enumerate(lines, 1):
        model_match = re.match(r"^DOCKED: MODEL\s+(\d+)", line)
        if model_match:
            if current is not None:
                raise ValueError(f"{path}:{line_number}: MODEL antes de ENDMDL")
            model = int(model_match.group(1))
            current = Pose(model=model, run=model, energy=math.nan, atom_lines=[])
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
            current.atom_lines.append(line.removeprefix("DOCKED: "))
            continue

        if line.startswith("DOCKED: ENDMDL"):
            if not current.atom_lines:
                raise ValueError(f"{path}:{line_number}: pose sin átomos")
            ranking = rankings.get(current.run)
            if ranking is not None:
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


def autodock_element(atom_type: str, atom_name: str) -> str:
    """Convierte un tipo atómico AutoDock al símbolo usado por PDB."""
    mapping = {
        "A": "C",
        "C": "C",
        "N": "N",
        "NA": "N",
        "NS": "N",
        "O": "O",
        "OA": "O",
        "OS": "O",
        "S": "S",
        "SA": "S",
        "P": "P",
        "HD": "H",
        "HS": "H",
        "F": "F",
        "CL": "Cl",
        "BR": "Br",
        "I": "I",
        "MG": "Mg",
        "MN": "Mn",
        "ZN": "Zn",
        "CA": "Ca",
        "FE": "Fe",
    }
    normalized = atom_type.strip().upper()
    if normalized in mapping:
        return mapping[normalized]
    letters = "".join(char for char in atom_name if char.isalpha())
    return (letters[:1] or "X").upper()


def pdb_atom_line(source: str) -> str:
    """Elimina carga/tipo PDBQT y produce un registro HETATM PDB válido."""
    try:
        serial = int(source[6:11])
        atom_name = source[12:16]
        altloc = source[16:17]
        resname = source[17:20]
        chain = source[21:22]
        resseq = int(source[22:26])
        icode = source[26:27]
        x = float(source[30:38])
        y = float(source[38:46])
        z = float(source[46:54])
    except (ValueError, IndexError) as exc:
        raise ValueError(f"Registro DOCKED inválido: {source!r}") from exc

    fields = source.split()
    atom_type = fields[-1] if fields else ""
    element = autodock_element(atom_type, atom_name.strip())
    return (
        f"HETATM{serial:5d} {atom_name:4s}{altloc}{resname:>3s} {chain}"
        f"{resseq:4d}{icode}   {x:8.3f}{y:8.3f}{z:8.3f}"
        f"{1.00:6.2f}{0.00:6.2f}          {element:>2s}  "
    )


def choose_best_rmsd(poses: Sequence[Pose], path: Path) -> Pose:
    ranked = [pose for pose in poses if pose.reference_rmsd is not None]
    if not ranked:
        raise ValueError(
            f"El DLG no contiene Reference RMSD: {path}. "
            "AutoDock debe haberse ejecutado con xraylfile."
        )
    return min(
        ranked,
        key=lambda pose: (
            pose.reference_rmsd,
            pose.energy if not math.isnan(pose.energy) else math.inf,
            pose.run,
            pose.model,
        ),
    )


def atom_identity(line: str) -> tuple[str, str, str, int]:
    return (
        line[12:16].strip(),
        line[17:20].strip(),
        line[21:22],
        int(line[22:26]),
    )


def atom_coordinates(line: str) -> tuple[float, float, float]:
    return float(line[30:38]), float(line[38:46]), float(line[46:54])


def read_pdbqt_atoms(path: Path) -> dict[int, tuple[str, tuple[float, float, float]]]:
    atoms: dict[int, tuple[str, tuple[float, float, float]]] = {}
    with path.open(encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if not line.startswith(("ATOM", "HETATM")):
                continue
            serial = int(line[6:11])
            atoms[serial] = (
                autodock_element(line.split()[-1], line[12:16].strip()),
                atom_coordinates(line),
            )
    if not atoms:
        raise ValueError(f"No se encontraron átomos en {path}")
    return atoms


def template_conect_records(
    template_pdb: Path, template_pdbqt: Path, pose: Pose
) -> list[str]:
    """Transfiere al PDB dockeado la conectividad del ligando de referencia.

    Las coordenadas cambian durante el docking, pero los nombres de átomo y la
    topología covalente permanecen. Los hidrógenos polares agregados por ADT,
    que normalmente no están en el PDB cristalográfico, se conectan al átomo
    pesado más cercano de la pose.
    """
    try:
        from rdkit import Chem
    except ImportError as exc:
        raise RuntimeError(
            "Se necesita RDKit para transferir la conectividad del ligando"
        ) from exc

    template = Chem.MolFromPDBFile(str(template_pdb), removeHs=False)
    if template is None:
        raise ValueError(f"RDKit no pudo leer el ligando plantilla: {template_pdb}")

    pose_lines: dict[int, str] = {}
    pose_elements: dict[int, str] = {}
    for line in pose.atom_lines:
        serial = int(line[6:11])
        pose_lines[serial] = line
        pose_elements[serial] = autodock_element(
            line.split()[-1], atom_identity(line)[0]
        )

    # ligand_base.pdbqt conserva las coordenadas cristalográficas y usa los
    # mismos seriales que todas las poses DOCKED. El emparejamiento espacial
    # evita depender de nombres de átomo: ADT puede truncarlos y crear nombres
    # duplicados (por ejemplo CD1 y CD11 terminan ambos como CD1).
    base_atoms = read_pdbqt_atoms(template_pdbqt)
    conformer = template.GetConformer()
    template_serials: set[int] = set()
    serial_by_index: dict[int, int] = {}
    used_base_serials: set[int] = set()
    for atom in template.GetAtoms():
        # AutoDock elimina los hidrógenos no polares del PDB de entrada. La
        # topología pesada es estable; los hidrógenos presentes en la pose se
        # conectan después por proximidad al átomo pesado correspondiente.
        if atom.GetAtomicNum() == 1:
            continue
        position = conformer.GetAtomPosition(atom.GetIdx())
        xyz = (position.x, position.y, position.z)
        candidates = [
            (math.dist(xyz, base_xyz), serial)
            for serial, (element, base_xyz) in base_atoms.items()
            if serial not in used_base_serials and element.upper() == atom.GetSymbol().upper()
        ]
        if not candidates:
            raise ValueError(
                f"No se pudo mapear el átomo {atom.GetIdx()} de {template_pdb} a {template_pdbqt}"
            )
        distance, serial = min(candidates)
        if distance > 0.20:
            raise ValueError(
                f"Mapeo inconsistente entre {template_pdb} y {template_pdbqt}: "
                f"distancia mínima {distance:.2f} Å"
            )
        if serial not in pose_lines:
            raise ValueError(f"El serial {serial} de {template_pdbqt} no existe en la pose")
        serial_by_index[atom.GetIdx()] = serial
        used_base_serials.add(serial)
        template_serials.add(serial)

    edges: set[tuple[int, int]] = set()
    for bond in template.GetBonds():
        left_index = bond.GetBeginAtomIdx()
        right_index = bond.GetEndAtomIdx()
        if left_index not in serial_by_index or right_index not in serial_by_index:
            continue
        left = serial_by_index[left_index]
        right = serial_by_index[right_index]
        edges.add(tuple(sorted((left, right))))

    heavy_serials = [
        serial for serial, element in pose_elements.items() if element.upper() != "H"
    ]
    for serial, element in pose_elements.items():
        if serial in template_serials:
            continue
        if element.upper() != "H":
            identity = atom_identity(pose_lines[serial])
            raise ValueError(
                f"Átomo pesado de la pose ausente en {template_pdb}: {identity}"
            )
        hydrogen_xyz = atom_coordinates(pose_lines[serial])
        distance, neighbor = min(
            (
                math.dist(hydrogen_xyz, atom_coordinates(pose_lines[heavy_serial])),
                heavy_serial,
            )
            for heavy_serial in heavy_serials
        )
        if distance > 1.35:
            raise ValueError(
                f"No se pudo conectar el hidrógeno {serial}: átomo pesado más cercano a {distance:.2f} Å"
            )
        edges.add(tuple(sorted((serial, neighbor))))

    adjacency: dict[int, list[int]] = defaultdict(list)
    for left, right in edges:
        adjacency[left].append(right)
        adjacency[right].append(left)
    return [
        "CONECT" + f"{serial:5d}" + "".join(f"{neighbor:5d}" for neighbor in sorted(neighbors))
        for serial, neighbors in sorted(adjacency.items())
    ]


def write_pose(
    path: Path,
    pose: Pose,
    source_dlg: Path,
    template_pdb: Path,
    template_pdbqt: Path,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    remarks = [
        "REMARK 900 EXTRACTED FROM AUTODOCK DLG",
        f"REMARK 900 SOURCE_DLG {source_dlg}",
        f"REMARK 900 MODEL {pose.model}",
        f"REMARK 900 RUN {pose.run}",
        f"REMARK 900 REFERENCE_RMSD {pose.reference_rmsd:.3f}",
        f"REMARK 900 BINDING_ENERGY {pose.energy:.3f}",
        f"REMARK 900 DOCKING_CLUSTER_RANK {pose.cluster_rank}",
        f"REMARK 900 DOCKING_CLUSTER_SUBRANK {pose.cluster_subrank}",
        f"REMARK 900 CLUSTER_RMSD {pose.cluster_rmsd}",
        f"REMARK 900 TOPOLOGY_TEMPLATE {template_pdb}",
        f"REMARK 900 SERIAL_TEMPLATE {template_pdbqt}",
    ]
    atom_records = [pdb_atom_line(line) for line in pose.atom_lines]
    conect_records = template_conect_records(template_pdb, template_pdbqt, pose)
    path.write_text(
        "\n".join([*remarks, *atom_records, *conect_records, "END", ""]),
        encoding="utf-8",
    )


def metadata(
    pose: Pose,
    dlg: Path,
    output: Path,
    template_pdb: Path,
    template_pdbqt: Path,
    cutoff: float,
) -> dict[str, object]:
    result = asdict(pose)
    result.pop("atom_lines")
    result.update(
        {
            "source_dlg": str(dlg.resolve()),
            "pose_pdb": str(output.resolve()),
            "topology_template": str(template_pdb.resolve()),
            "serial_template": str(template_pdbqt.resolve()),
            "atom_count": len(pose.atom_lines),
            "docking_found": bool(pose.reference_rmsd <= cutoff),
            "rmsd_cutoff": cutoff,
        }
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extrae la pose AutoDock con menor Reference RMSD como PDB."
    )
    parser.add_argument("--dlg", type=Path, required=True, help="Archivo ligand.dlg")
    parser.add_argument("--output", type=Path, required=True, help="PDB de salida")
    parser.add_argument(
        "--template-pdb",
        type=Path,
        required=True,
        help="Ligando PDB original usado para transferir la conectividad",
    )
    parser.add_argument(
        "--template-pdbqt",
        type=Path,
        required=True,
        help="ligand_base.pdbqt usado para mapear los seriales de AutoDock",
    )
    parser.add_argument("--metadata", type=Path, help="JSON de metadatos opcional")
    parser.add_argument("--rmsd-cutoff", type=float, default=2.0)
    parser.add_argument("--force", action="store_true", help="Reemplaza salidas existentes")
    args = parser.parse_args()

    if args.rmsd_cutoff < 0:
        parser.error("--rmsd-cutoff debe ser mayor o igual a cero")
    if not args.dlg.is_file():
        parser.error(f"no existe el DLG: {args.dlg}")
    if not args.template_pdb.is_file():
        parser.error(f"no existe el PDB plantilla: {args.template_pdb}")
    if not args.template_pdbqt.is_file():
        parser.error(f"no existe el PDBQT plantilla: {args.template_pdbqt}")
    for target in (args.output, args.metadata):
        if target is not None and target.exists() and not args.force:
            parser.error(f"la salida ya existe: {target}; use --force para reemplazarla")

    pose = choose_best_rmsd(parse_dlg(args.dlg), args.dlg)
    write_pose(
        args.output, pose, args.dlg, args.template_pdb, args.template_pdbqt
    )
    info = metadata(
        pose,
        args.dlg,
        args.output,
        args.template_pdb,
        args.template_pdbqt,
        args.rmsd_cutoff,
    )
    if args.metadata is not None:
        args.metadata.parent.mkdir(parents=True, exist_ok=True)
        args.metadata.write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(info, sort_keys=True))


if __name__ == "__main__":
    main()
