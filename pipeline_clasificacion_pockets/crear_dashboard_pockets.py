#!/usr/bin/env python3
"""Unifica comparaciones pocket-docking y crea un dashboard Plotly por sistema."""

from __future__ import annotations

import argparse
import os
import csv
import html
import math
import re
import subprocess
from dataclasses import asdict, dataclass
import sys
from pathlib import Path
from typing import Iterable, Sequence

import plotly.graph_objects as go
import plotly.io as pio
from plotly.subplots import make_subplots

from calcular_volumenes_p2rank import case_metrics, write_csv, POCKET_FIELDS, SUMMARY_FIELDS, volume_change_percent, volume_fold_change
from comparar_p2rank_ligando import parse_prediction_residues
from comparar_pockets_docking import parse_autodock_dlg
from comparar_pockets_docking import centroid as docking_centroid


@dataclass(frozen=True)
class Atom:
    record: str
    name: str
    chain: str
    residue_number: int
    xyz: tuple[float, float, float]
    element: str


def parse_pdb_atoms(path: Path) -> list[Atom]:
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
                raise ValueError(f"{path}:{line_number}: registro PDB/PQR inválido") from exc
            name = line[12:16].strip()
            element = line[76:78].strip().upper() if len(line) >= 78 else ""
            if not element:
                element = re.sub(r"[^A-Za-z]", "", name)[:1].upper()
            atoms.append(Atom(record, name, line[21:22].strip(), residue_number, xyz, element))
    return atoms


def is_heavy(atom: Atom) -> bool:
    return atom.element not in {"H", "D"} and not atom.name.upper().startswith("H")


def distance(a: Sequence[float], b: Sequence[float]) -> float:
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


STATE_ORDER = {"apo": 0, "holo": 1}
PROGRAM_ORDER = {"p2rank": 0}
COLORS = {
    ("apo", "p2rank"): "#06b6d4",
    ("holo", "p2rank"): "#f59e0b",
}


def numeric(row: dict[str, str], key: str, path: Path) -> float:
    try:
        return float(row[key])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"{path}: valor numérico inválido o ausente en {key}") from exc


def integer(row: dict[str, str], key: str, path: Path) -> int:
    value = numeric(row, key, path)
    if not value.is_integer():
        raise ValueError(f"{path}: {key} no es entero: {value}")
    return int(value)


def boolean(row: dict[str, str], key: str, path: Path) -> bool:
    value = row.get(key, "").strip().lower()
    if value not in {"yes", "no"}:
        raise ValueError(f"{path}: {key} debe ser yes o no")
    return value == "yes"


def load_comparison(path: Path, system: str, state: str, program: str) -> list[dict[str, object]]:
    if not path.is_file():
        raise FileNotFoundError(f"Falta la comparación: {path}")

    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            raise ValueError(f"Tabla vacía: {path}")
        rows = list(reader)
    if not rows:
        return []

    if program != "p2rank":
        raise ValueError(f"Programa no admitido: {program}")
    normalized: list[dict[str, object]] = []
    for source in rows:
        pocket = integer(source, "pocket", path)
        rank = integer(source, "p2rank_rank", path)
        raw_score = numeric(source, "p2rank_score", path)
        probability = numeric(source, "probability", path)
        score = probability
        score_name = "probability"
        center_keys = ("p2rank_center_x", "p2rank_center_y", "p2rank_center_z")
        distance_key = "p2rank_docking_center_distance_A"
        coverage: object = ""
        dca: object = numeric(source, "dca_A", path)
        dcc: object = numeric(source, "dcc_A", path)
        dcc_real: object = numeric(source, "dcc_real_A", path)
        localization_metric = source.get("localization_metric", "dca").strip().lower()
        localization_distance: object = numeric(source, "localization_distance_A", path)
        localization_cutoff: object = numeric(source, "localization_cutoff_A", path)
        localized_hit = boolean(source, "localized_hit", path)
        confidence_pass = boolean(source, "confidence_pass", path)
        qualified_hit = boolean(source, "qualified_hit", path)
        p2rank_selected = boolean(source, "p2rank_selected", path)
        p2rank_confident = boolean(source, "p2rank_confident", path)
        p2rank_localized = boolean(source, "p2rank_localized", path)
        p2rank_detected = boolean(source, "p2rank_detected", path)
        p2rank_hit_count: object = integer(source, "p2rank_hit_count", path)
        p2rank_distance_hit_count: object = integer(
            source, "p2rank_distance_hit_count", path
        )
        p2rank_dca_hit_count: object = integer(source, "p2rank_dca_hit_count", path)
        pocket_residue_ids = source.get("pocket_residue_ids", "").strip()
        if not pocket_residue_ids:
            raise ValueError(f"{path}: falta pocket_residue_ids")

        normalized.append(
            {
                "system": system,
                "state": state,
                "program": program,
                "input_id": source.get("input_id", ""),
                "pocket": pocket,
                "predictor_rank": rank,
                "predictor_score": score,
                "predictor_raw_score": raw_score,
                "score_type": score_name,
                "confidence_0_1": probability,
                "experimental_ligand_coverage_percent": coverage,
                "pocket_center_x": numeric(source, center_keys[0], path),
                "pocket_center_y": numeric(source, center_keys[1], path),
                "pocket_center_z": numeric(source, center_keys[2], path),
                "docking_run": integer(source, "docking_run", path),
                "docking_cluster_rank": integer(source, "docking_cluster_rank", path),
                "binding_energy_kcal_mol": numeric(source, "binding_energy_kcal_mol", path),
                "crystal_ligand_rmsd_A": numeric(source, "crystal_ligand_rmsd_A", path),
                "docking_center_x": numeric(source, "docking_centroid_x", path),
                "docking_center_y": numeric(source, "docking_centroid_y", path),
                "docking_center_z": numeric(source, "docking_centroid_z", path),
                "pocket_docking_center_distance_A": numeric(source, distance_key, path),
                "dca_A": dca,
                "dcc_A": dcc,
                "dcc_real_A": dcc_real,
                "real_pocket_center_x": numeric(source, "real_pocket_center_x", path),
                "real_pocket_center_y": numeric(source, "real_pocket_center_y", path),
                "real_pocket_center_z": numeric(source, "real_pocket_center_z", path),
                "real_pocket_contact_atoms": integer(source, "real_pocket_contact_atoms", path),
                "real_pocket_cutoff_A": numeric(source, "real_pocket_cutoff_A", path),
                "real_pocket_protein_source": source.get("real_pocket_protein_source", ""),
                "localization_metric": localization_metric,
                "localization_distance_A": localization_distance,
                "localization_cutoff_A": localization_cutoff,
                "localized_hit": localized_hit,
                "confidence_pass": confidence_pass,
                "qualified_hit": qualified_hit,
                "p2rank_selected": p2rank_selected,
                "p2rank_confident": p2rank_confident,
                "p2rank_localized": p2rank_localized,
                "p2rank_detected": p2rank_detected,
                "p2rank_hit_count": p2rank_hit_count,
                "p2rank_distance_hit_count": p2rank_distance_hit_count,
                "p2rank_dca_hit_count": p2rank_dca_hit_count,
                "pocket_residue_ids": pocket_residue_ids,
                "pose_selection": source.get("pose_selection", ""),
                "selected_pocket": False,
                "best_match_to_docking": False,
                "within_match_cutoff": False,
                "docking_rmsd_pass": False,
            }
        )
    return normalized


FIELDNAMES = [
    "system", "state", "program", "input_id", "pocket",
    "predictor_rank", "predictor_score", "predictor_raw_score", "score_type",
    "confidence_0_1", "experimental_ligand_coverage_percent",
    "pocket_center_x", "pocket_center_y", "pocket_center_z",
    "docking_run", "docking_cluster_rank", "binding_energy_kcal_mol",
    "crystal_ligand_rmsd_A", "docking_center_x", "docking_center_y",
    "docking_center_z", "pocket_docking_center_distance_A",
    "dca_A", "dcc_A", "dcc_real_A", "real_pocket_center_x",
    "real_pocket_center_y", "real_pocket_center_z", "real_pocket_contact_atoms", "real_pocket_cutoff_A",
    "real_pocket_protein_source", "localization_metric", "localization_distance_A",
    "localization_cutoff_A", "localized_hit", "confidence_pass", "qualified_hit",
    "p2rank_selected", "p2rank_confident", "p2rank_localized",
    "p2rank_detected", "p2rank_hit_count", "p2rank_distance_hit_count",
    "p2rank_dca_hit_count",
    "pocket_residue_ids",
    "pose_selection", "selected_pocket", "best_match_to_docking",
    "within_match_cutoff", "docking_rmsd_pass",
    "holo_reference_pocket", "holo_reference_detected",
    "holo_reference_dca_A", "holo_reference_dcc_A",
    "holo_reference_probability", "holo_reference_rank",
    "same_experimental_site", "apo_holo_center_distance_A",
    "apo_atoms_near_holo_percent", "holo_atoms_near_apo_percent",
    "spatial_overlap_f1", "apo_selected_point_hull_volume_A3",
    "holo_selected_point_hull_volume_A3",
    "p2rank_volume_change_holo_minus_apo_A3",
    "p2rank_volume_change_percent",
    "p2rank_volume_fold_change",
    "apo_real_pocket_coverage_percent",
    "apo_real_pocket_residues_covered", "real_pocket_residues_total",
    "apo_predicted_pocket_count",
]


def mark_best_matches(
    rows: list[dict[str, object]],
    cutoff: float,
    docking_rmsd_cutoff: float,
    p2rank_distance_metric: str,
    p2rank_distance_cutoff: float,
    p2rank_probability_cutoff: float,
) -> None:
    groups: dict[tuple[str, str], list[dict[str, object]]] = {}
    for row in rows:
        groups.setdefault((str(row["state"]), str(row["program"])), []).append(row)
    for (state, program), group in groups.items():
        for row in group:
            row["docking_rmsd_pass"] = (
                float(row["crystal_ligand_rmsd_A"]) <= docking_rmsd_cutoff
            )
        if program == "p2rank":
            distance_field = f"{p2rank_distance_metric}_A"
            distance_hits = [
                row for row in group
                if float(row[distance_field]) <= p2rank_distance_cutoff
            ]
            qualified_hits = [
                row for row in distance_hits
                if float(row["confidence_0_1"]) >= p2rank_probability_cutoff
            ]
            candidates = qualified_hits or distance_hits or group
            chosen = min(
                candidates,
                key=lambda item: (
                    float(item[distance_field]),
                    -float(item["confidence_0_1"]),
                    int(item["predictor_rank"]),
                    int(item["pocket"]),
                ),
            )
            for row in group:
                selected = row is chosen
                localized = float(row[distance_field]) <= p2rank_distance_cutoff
                confidence = float(row["confidence_0_1"]) >= p2rank_probability_cutoff
                row["localized_hit"] = localized
                row["confidence_pass"] = confidence
                row["qualified_hit"] = localized and confidence
                row["p2rank_selected"] = selected
                row["p2rank_confident"] = selected and confidence
                row["p2rank_localized"] = selected and localized
                row["p2rank_detected"] = selected and confidence and localized
                row["p2rank_hit_count"] = len(qualified_hits)
                row["p2rank_distance_hit_count"] = len(distance_hits)
                row["localization_metric"] = p2rank_distance_metric
                row["localization_distance_A"] = float(row[distance_field])
                row["localization_cutoff_A"] = p2rank_distance_cutoff
                row["selected_pocket"] = selected
            continue

        chosen = min(
            group,
            key=lambda item: (
                float(item["pocket_docking_center_distance_A"]),
                int(item["predictor_rank"]),
            ),
        )
        chosen["selected_pocket"] = True
        chosen["best_match_to_docking"] = True
        chosen["within_match_cutoff"] = (
            float(chosen["pocket_docking_center_distance_A"]) <= cutoff
        )


def pocket_atom_coordinates(protein: Path, residue_ids: str) -> list[tuple[float, float, float]]:
    """Recupera átomos pesados de los residuos P2Rank en su propia estructura."""
    residues = parse_prediction_residues(residue_ids, ignore_chain=False)
    if not residues:
        raise ValueError(f"No se pudieron interpretar residue_ids P2Rank: {residue_ids!r}")
    coordinates = [
        atom.xyz
        for atom in parse_pdb_atoms(protein)
        if atom.record == "ATOM"
        and is_heavy(atom)
        and (atom.chain, atom.residue_number) in residues
    ]
    if not coordinates:
        raise ValueError(
            f"Ningún átomo de {protein} coincide con residue_ids P2Rank: {residue_ids}"
        )
    return coordinates


def directional_near_percent(
    source: Sequence[tuple[float, float, float]],
    target: Sequence[tuple[float, float, float]],
    cutoff: float,
) -> float:
    cutoff_squared = cutoff * cutoff
    near = sum(
        any(
            (ax - bx) ** 2 + (ay - by) ** 2 + (az - bz) ** 2 <= cutoff_squared
            for bx, by, bz in target
        )
        for ax, ay, az in source
    )
    return 100.0 * near / len(source)


def spatial_overlap(
    apo_atoms: Sequence[tuple[float, float, float]],
    holo_atoms: Sequence[tuple[float, float, float]],
    cutoff: float,
) -> tuple[float, float, float]:
    apo_near = directional_near_percent(apo_atoms, holo_atoms, cutoff)
    holo_near = directional_near_percent(holo_atoms, apo_atoms, cutoff)
    f1 = 0.0 if apo_near + holo_near == 0 else 2.0 * apo_near * holo_near / (apo_near + holo_near)
    return apo_near, holo_near, f1


def p2rank_state_comparison(
    rows: list[dict[str, object]], case_dir: Path, spatial_cutoff: float
) -> dict[str, object]:
    selected = {
        str(row["state"]): row
        for row in rows
        if row["program"] == "p2rank" and bool(row["selected_pocket"])
    }
    apo = selected.get("apo")
    holo = selected.get("holo")
    holo_detected = bool(holo and holo["p2rank_detected"])
    result: dict[str, object] = {
        "holo_reference_pocket": holo["pocket"] if holo else "",
        "holo_reference_detected": holo_detected,
        "holo_reference_dca_A": holo["dca_A"] if holo else "",
        "holo_reference_dcc_A": holo["dcc_A"] if holo else "",
        "holo_reference_probability": holo["confidence_0_1"] if holo else "",
        "holo_reference_rank": holo["predictor_rank"] if holo else "",
        "same_experimental_site": bool(
            apo and holo_detected and apo["p2rank_detected"]
        ),
        "apo_holo_center_distance_A": "",
        "apo_atoms_near_holo_percent": "",
        "holo_atoms_near_apo_percent": "",
        "spatial_overlap_f1": "",
    }
    if not apo or not holo_detected:
        return result

    apo_center = tuple(float(apo[key]) for key in ("pocket_center_x", "pocket_center_y", "pocket_center_z"))
    holo_center = tuple(float(holo[key]) for key in ("pocket_center_x", "pocket_center_y", "pocket_center_z"))
    apo_atoms = pocket_atom_coordinates(case_dir / "apo_target.pdb", str(apo["pocket_residue_ids"]))
    holo_atoms = pocket_atom_coordinates(case_dir / "holo_target.pdb", str(holo["pocket_residue_ids"]))
    apo_near, holo_near, overlap_f1 = spatial_overlap(apo_atoms, holo_atoms, spatial_cutoff)
    result.update(
        {
            "apo_holo_center_distance_A": distance(apo_center, holo_center),
            "apo_atoms_near_holo_percent": apo_near,
            "holo_atoms_near_apo_percent": holo_near,
            "spatial_overlap_f1": overlap_f1,
        }
    )
    return result


def clean_csv_value(value: object) -> object:
    if isinstance(value, float):
        if math.isnan(value):
            return ""
        return f"{value:.6f}"
    if isinstance(value, bool):
        return "yes" if value else "no"
    return value


def write_unified_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(
            {key: clean_csv_value(row[key]) for key in FIELDNAMES} for row in rows
        )


SUMMARY_FIELDNAMES = [
    "system", "state", "program", "pocket", "p2rank_selected_pocket",
    "predictor_rank", "p2rank_rank", "predictor_score",
    "p2rank_probability", "p2rank_score", "dca_A", "dcc_A", "dcc_real_A",
    "real_pocket_center_x", "real_pocket_center_y", "real_pocket_center_z",
    "real_pocket_contact_atoms", "real_pocket_cutoff_A", "real_pocket_protein_source",
    "localization_metric", "localization_distance_A", "localization_cutoff_A",
    "p2rank_confident", "p2rank_localized", "p2rank_detected",
    "p2rank_hit_count", "p2rank_distance_hit_count", "p2rank_dca_hit_count",
    "docking_cluster_rank",
    "crystal_ligand_rmsd_A", "docking_rmsd_pass",
    "pocket_docking_center_distance_A", "holo_reference_pocket",
    "holo_reference_detected", "holo_reference_dca_A",
    "holo_reference_dcc_A", "holo_reference_probability",
    "holo_reference_rank", "same_experimental_site",
    "apo_holo_center_distance_A", "apo_atoms_near_holo_percent",
    "holo_atoms_near_apo_percent", "spatial_overlap_f1",
    "apo_selected_point_hull_volume_A3",
    "holo_selected_point_hull_volume_A3",
    "p2rank_volume_change_holo_minus_apo_A3",
    "p2rank_volume_change_percent",
    "p2rank_volume_fold_change",
    "apo_real_pocket_coverage_percent",
    "apo_real_pocket_residues_covered", "real_pocket_residues_total",
    "apo_predicted_pocket_count",
]


def best_docking_pose(case_dir: Path, state: str):
    docking_dir = "dock_apo" if state == "apo" else "redock_holo"
    poses = parse_autodock_dlg(case_dir / docking_dir / "ligand.dlg")
    candidates = [pose for pose in poses if pose.reference_rmsd is not None]
    if not candidates:
        raise ValueError(f"{case_dir.name}/{state}: el DLG no contiene Reference RMSD")
    return min(candidates, key=lambda pose: (float(pose.reference_rmsd), pose.energy))


def write_summary_csv(
    path: Path,
    rows: list[dict[str, object]],
    case_dir: Path,
    docking_rmsd_cutoff: float,
    comparison: dict[str, object],
) -> int:
    selected = [row for row in rows if bool(row["selected_pocket"])]
    output_rows: list[dict[str, object]] = []
    for row in selected:
        output = dict(row)
        output.update(
            {
                "p2rank_selected_pocket": row["pocket"],
                "p2rank_rank": row["predictor_rank"],
                "p2rank_probability": row["confidence_0_1"],
                "p2rank_score": row["predictor_raw_score"],
            }
        )
        output_rows.append(output)

    present_states = {str(row["state"]) for row in output_rows}
    for state in ("apo", "holo"):
        if state in present_states:
            continue
        pose = best_docking_pose(case_dir, state)
        placeholder: dict[str, object] = {
            "system": case_dir.name,
            "state": state,
            "program": "p2rank",
            "pocket": "",
            "p2rank_selected_pocket": "",
            "predictor_rank": "",
            "p2rank_rank": "",
            "predictor_score": "",
            "p2rank_probability": "",
            "p2rank_score": "",
            "dca_A": "",
            "dcc_A": "",
            "dcc_real_A": "",
            "real_pocket_center_x": "",
            "real_pocket_center_y": "",
            "real_pocket_center_z": "",
            "real_pocket_contact_atoms": "",
            "real_pocket_cutoff_A": "",
            "real_pocket_protein_source": "",
            "localization_metric": "",
            "localization_distance_A": "",
            "localization_cutoff_A": "",
            "p2rank_confident": False,
            "p2rank_localized": False,
            "p2rank_detected": False,
            "p2rank_hit_count": 0,
            "p2rank_distance_hit_count": 0,
            "p2rank_dca_hit_count": 0,
            "docking_cluster_rank": pose.cluster_rank or 0,
            "crystal_ligand_rmsd_A": float(pose.reference_rmsd),
            "docking_rmsd_pass": float(pose.reference_rmsd) <= docking_rmsd_cutoff,
            "pocket_docking_center_distance_A": "",
        }
        placeholder.update(comparison)
        output_rows.append(placeholder)

    output_rows.sort(key=lambda row: STATE_ORDER[str(row["state"])])
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        csv_writer = csv.DictWriter(handle, fieldnames=SUMMARY_FIELDNAMES)
        csv_writer.writeheader()
        csv_writer.writerows(
            {key: clean_csv_value(row.get(key, "")) for key in SUMMARY_FIELDNAMES}
            for row in output_rows
        )
    return len(output_rows)



def label(row: dict[str, object]) -> str:
    return f"{str(row['state']).upper()} · {row['program']} · pocket {row['pocket']}"


def create_dashboard(
    output: Path,
    system: str,
    rows: list[dict[str, object]],
    cutoff: float,
    docking_rmsd_cutoff: float,
    p2rank_distance_metric: str,
    p2rank_distance_cutoff: float,
    p2rank_probability_cutoff: float,
    comparison_metrics: dict[str, object] | None = None,
    case_dir: Path | None = None,
) -> None:
    best = [row for row in rows if bool(row["selected_pocket"])]
    best.sort(key=lambda row: (STATE_ORDER[str(row["state"])], PROGRAM_ORDER[str(row["program"])]))

    figure = make_subplots(
        rows=2,
        cols=2,
        specs=[[{"type": "xy"}, {"type": "xy"}], [{"type": "xy"}, {"type": "scene"}]],
        subplot_titles=(
            "RMSD de la pose de docking respecto del ligando cristalográfico",
            "Ranking del pocket seleccionado",
            "Distancia entre centros de pocket y docking",
            "Posiciones tridimensionales",
        ),
        horizontal_spacing=0.12,
        vertical_spacing=0.16,
    )

    state_rmsd: dict[str, dict[str, object]] = {}
    for row in rows:
        state_rmsd.setdefault(str(row["state"]), row)
    if case_dir is not None:
        for state in ('apo', 'holo'):
            if state in state_rmsd:
                continue
            pose = best_docking_pose(case_dir, state)
            center = docking_centroid(pose.atoms)
            state_rmsd[state] = {
                'crystal_ligand_rmsd_A': float(pose.reference_rmsd),
                'docking_rmsd_pass': float(pose.reference_rmsd) <= docking_rmsd_cutoff,
                'docking_run': pose.run, 'docking_cluster_rank': pose.cluster_rank or 0,
                'binding_energy_kcal_mol': pose.energy,
                'docking_center_x': center[0], 'docking_center_y': center[1], 'docking_center_z': center[2],
            }
    rmsd_states = sorted(state_rmsd, key=lambda state: STATE_ORDER[state])
    figure.add_trace(
        go.Bar(
            x=[state.upper() for state in rmsd_states],
            y=[float(state_rmsd[state]["crystal_ligand_rmsd_A"]) for state in rmsd_states],
            marker_color=["#2563eb" if state == "apo" else "#dc2626" for state in rmsd_states],
            text=[
                f"run {state_rmsd[state]['docking_run']}<br>"
                f"E={float(state_rmsd[state]['binding_energy_kcal_mol']):.2f} kcal/mol"
                for state in rmsd_states
            ],
            textposition="auto",
            name="RMSD docking",
            hovertemplate="%{x}<br>RMSD=%{y:.2f} Å<br>%{text}<extra></extra>",
        ),
        row=1,
        col=1,
    )

    figure.add_trace(
        go.Bar(
            x=[label(row) for row in best],
            y=[int(row["predictor_rank"]) for row in best],
            marker_color=[COLORS[(str(row["state"]), str(row["program"]))] for row in best],
            text=[f"rank {row['predictor_rank']}" for row in best],
            textposition="auto",
            customdata=[
                [
                    row["pocket"],
                    row["predictor_score"],
                    row["score_type"],
                    row["predictor_raw_score"],
                    row["pocket_docking_center_distance_A"],
                ]
                for row in best
            ],
            name="Ranking",
            hovertemplate=(
                "%{x}<br>pocket=%{customdata[0]}<br>rank=%{y}<br>"
                "%{customdata[2]}=%{customdata[1]:.3f}<br>"
                "score crudo P2Rank=%{customdata[3]}<br>"
                "distancia al docking=%{customdata[4]:.2f} Å<extra></extra>"
            ),
        ),
        row=1,
        col=2,
    )

    for state in ("apo", "holo"):
        for program in ("p2rank",):
            group = [
                row for row in rows
                if row["state"] == state and row["program"] == program
            ]
            if not group:
                continue
            figure.add_trace(
                go.Scatter(
                    x=[int(row["predictor_rank"]) for row in group],
                    y=[float(row["pocket_docking_center_distance_A"]) for row in group],
                    mode="markers+text",
                    text=[f"P{row['pocket']}" if row["selected_pocket"] else "" for row in group],
                    textposition="top center",
                    marker={
                        "color": COLORS[(state, program)],
                        "size": [13 if row["selected_pocket"] else 8 for row in group],
                        "symbol": ["diamond" if row["selected_pocket"] else "circle" for row in group],
                    },
                    customdata=[[row["pocket"], row["predictor_score"], row["score_type"]] for row in group],
                    name=f"{state.upper()} · {program}",
                    hovertemplate=(
                        "rank=%{x}<br>pocket=%{customdata[0]}<br>"
                        "distancia=%{y:.2f} Å<br>%{customdata[2]}=%{customdata[1]:.3f}<extra></extra>"
                    ),
                ),
                row=2,
                col=1,
            )

    for state in ("apo", "holo"):
        docking_row = state_rmsd.get(state)
        if docking_row:
            figure.add_trace(
                go.Scatter3d(
                    x=[float(docking_row["docking_center_x"])],
                    y=[float(docking_row["docking_center_y"])],
                    z=[float(docking_row["docking_center_z"])],
                    mode="markers+text",
                    text=[f"Docking {state.upper()}"],
                    textposition="top center",
                    marker={"size": 9, "symbol": "diamond", "color": "#111827"},
                    name=f"Docking {state.upper()}",
                    hovertemplate="(%{x:.2f}, %{y:.2f}, %{z:.2f})<extra></extra>",
                ),
                row=2,
                col=2,
            )
    if rows:
        reference = rows[0]
        figure.add_trace(
            go.Scatter3d(
                x=[float(reference["real_pocket_center_x"])],
                y=[float(reference["real_pocket_center_y"])],
                z=[float(reference["real_pocket_center_z"])],
                mode="markers+text",
                text=["Centro pocket real HOLO"],
                textposition="top center",
                marker={"size": 10, "symbol": "cross", "color": "#dc2626"},
                name="Centro pocket real HOLO",
                hovertemplate=(
                    "Centro real (%{x:.2f}, %{y:.2f}, %{z:.2f})"
                    "<extra></extra>"
                ),
            ),
            row=2,
            col=2,
        )
    for row in best:
        figure.add_trace(
            go.Scatter3d(
                x=[float(row["pocket_center_x"])],
                y=[float(row["pocket_center_y"])],
                z=[float(row["pocket_center_z"])],
                mode="markers+text",
                text=[f"{row['program']} P{row['pocket']} ({str(row['state']).upper()})"],
                textposition="top center",
                marker={"size": 7, "color": COLORS[(str(row["state"]), str(row["program"]))]},
                name=label(row),
                hovertemplate="(%{x:.2f}, %{y:.2f}, %{z:.2f})<extra></extra>",
            ),
            row=2,
            col=2,
        )

    # Se referencia el tercer par de ejes de forma explícita. Plotly 6.3
    # intenta inspeccionar también Scatter3d cuando add_hline recibe row/col.
    figure.add_shape(
        type="line",
        xref="x3 domain",
        yref="y3",
        x0=0,
        x1=1,
        y0=cutoff,
        y1=cutoff,
        line={"dash": "dash", "color": "#64748b"},
    )
    figure.add_annotation(
        xref="x3 domain",
        yref="y3",
        x=1,
        y=cutoff,
        text=f"corte {cutoff:g} Å",
        showarrow=False,
        xanchor="right",
        yanchor="bottom",
        font={"color": "#64748b"},
    )
    figure.update_yaxes(title_text="RMSD (Å)", row=1, col=1)
    figure.update_yaxes(title_text="Rank (1 = mejor)", autorange="reversed", row=1, col=2)
    figure.update_xaxes(title_text="Rank del predictor", row=2, col=1)
    figure.update_yaxes(title_text="Distancia pocket–docking (Å)", row=2, col=1)
    figure.update_scenes(xaxis_title="X (Å)", yaxis_title="Y (Å)", zaxis_title="Z (Å)")
    figure.update_layout(
        title={"text": f"{system}: pockets predichos frente al docking", "x": 0.5},
        template="plotly_white",
        height=1050,
        legend={"orientation": "h", "y": -0.08},
        margin={"t": 110, "b": 120, "l": 70, "r": 40},
    )

    table = go.Figure(
        data=[
            go.Table(
                header={
                    "values": [
                        "Estado", "Programa", "Pocket", "Rank", "Predictor score (0–1)",
                        "Score crudo P2Rank",
                        "Distancia pocket–docking (Å)", "RMSD docking (Å)", "Energía (kcal/mol)",
                        "DCA (Å)", "DCC ligando (Å)", "DCC real (Å)",
                        f"Confiable ≥ {p2rank_probability_cutoff:g}",
                        "Localized", "Detected", "Hit count combinado",
                        f"Hit count {p2rank_distance_metric.upper()}", "Pocket seleccionado",
                    ],
                    "fill_color": "#1e293b",
                    "font": {"color": "white"},
                    "align": "left",
                },
                cells={
                    "values": [
                        [str(row["state"]).upper() for row in rows],
                        [row["program"] for row in rows],
                        [row["pocket"] for row in rows],
                        [row["predictor_rank"] for row in rows],
                        [f"{float(row['predictor_score']):.3f}" for row in rows],
                        [
                            f"{float(row['predictor_raw_score']):.3f}"
                            if row["predictor_raw_score"] != "" else "—"
                            for row in rows
                        ],
                        [f"{float(row['pocket_docking_center_distance_A']):.2f}" for row in rows],
                        [f"{float(row['crystal_ligand_rmsd_A']):.2f}" for row in rows],
                        [f"{float(row['binding_energy_kcal_mol']):.2f}" for row in rows],
                        [f"{float(row['dca_A']):.2f}" if row["dca_A"] != "" else "—" for row in rows],
                        [f"{float(row['dcc_A']):.2f}" if row["dcc_A"] != "" else "—" for row in rows],
                        [f"{float(row['dcc_real_A']):.2f}" if row["dcc_real_A"] != "" else "—" for row in rows],
                        ["Sí" if row["p2rank_confident"] else ("No" if row["program"] == "p2rank" else "—") for row in rows],
                        ["Sí" if row["p2rank_localized"] else ("No" if row["program"] == "p2rank" else "—") for row in rows],
                        ["Sí" if row["p2rank_detected"] else ("No" if row["program"] == "p2rank" else "—") for row in rows],
                        [row["p2rank_hit_count"] if row["program"] == "p2rank" else "—" for row in rows],
                        [row["p2rank_distance_hit_count"] if row["program"] == "p2rank" else "—" for row in rows],
                        ["Sí" if row["selected_pocket"] else "" for row in rows],
                    ],
                    "fill_color": [
                        ["#dcfce7" if row["selected_pocket"] else "white" for row in rows]
                    ],
                    "align": "left",
                    "height": 25,
                },
            )
        ]
    )
    table.update_layout(template="plotly_white", height=max(420, 95 + 27 * len(rows)), margin={"t": 20})

    cards = []
    for state in rmsd_states:
        row = state_rmsd[state]
        rmsd_pass = bool(row["docking_rmsd_pass"])
        cards.append(
            f"<div class='card'><div class='card-title'>{html.escape(state.upper())} docking</div>"
            f"<div class='metric'>{float(row['crystal_ligand_rmsd_A']):.2f} Å RMSD</div>"
            f"<div>Run {row['docking_run']} · cluster {row['docking_cluster_rank']} · "
            f"{float(row['binding_energy_kcal_mol']):.2f} kcal/mol</div>"
            f"<div class='rmsd-{'pass' if rmsd_pass else 'fail'}'>"
            f"{'Aceptado' if rmsd_pass else 'No aceptado'} con RMSD ≤ {docking_rmsd_cutoff:g} Å"
            f"</div></div>"
        )

    note = (
        "El RMSD evalúa la pose de docking contra el ligando cristalográfico. "
        f"Para P2Rank, primero se filtra {p2rank_distance_metric.upper()} ≤ {p2rank_distance_cutoff:g} Å "
        f"y después probability ≥ {p2rank_probability_cutoff:g}; entre los que superan ambos "
        f"se selecciona el de menor {p2rank_distance_metric.upper()}. "
        "DCC real mide la distancia al centro de los átomos proteicos pesados HOLO "
        + (f"situados a ≤ {float(rows[0]['real_pocket_cutoff_A']):g} Å del ligando cristalográfico. "
           if rows else "en contacto con el ligando cristalográfico. ")
        +
        "La distancia P2Rank–docking es "
        "únicamente exploratoria y no interviene en la localización P2Rank."
    )
    observed = {(str(row["state"]), str(row["program"])) for row in rows}
    missing_predictions = [
        f"{state.upper()} {program}"
        for state in ("apo", "holo")
        for program in ("p2rank",)
        if (state, program) not in observed
    ]
    if missing_predictions:
        note += " Sin predicción disponible: " + ", ".join(missing_predictions) + "."

    comparison = comparison_metrics if comparison_metrics is not None else rows[0] if rows else {
        "holo_reference_pocket": "", "holo_reference_detected": False,
        "same_experimental_site": False, "apo_holo_center_distance_A": "",
        "apo_atoms_near_holo_percent": "", "holo_atoms_near_apo_percent": "",
        "spatial_overlap_f1": "", "apo_selected_point_hull_volume_A3": "",
        "holo_selected_point_hull_volume_A3": "",
        "p2rank_volume_change_holo_minus_apo_A3": "",
        "apo_real_pocket_coverage_percent": "",
        "apo_real_pocket_residues_covered": "", "real_pocket_residues_total": "",
        "apo_predicted_pocket_count": "",
    }
    def metric(key: str, digits: int = 2) -> str:
        value = comparison.get(key, "")
        return "—" if value is None or value == "" else f"{float(value):.{digits}f}"

    def display(key: str) -> object:
        value = comparison.get(key, "")
        return "—" if value is None or value == "" else value

    holo_volume = metric("holo_selected_point_hull_volume_A3")
    holo_volume_warning = (
        comparison.get("holo_selected_point_hull_volume_A3") not in (None, "")
        and not comparison.get("holo_reference_detected")
    )
    holo_volume_cell = (
        f"<td class='threshold-fail'>{holo_volume}<br><small>⚠ no supera umbrales</small></td>"
        if holo_volume_warning else f"<td>{holo_volume}</td>"
    )

    comparison_html = (
        "<h2>Comparación P2Rank APO vs HOLO</h2><table><thead><tr>"
        "<th>Pocket HOLO referencia</th><th>Referencia detectada</th>"
        "<th>Mismo sitio experimental</th><th>Distancia entre centros (Å)</th>"
        "<th>Átomos APO cerca de HOLO (%)</th><th>Átomos HOLO cerca de APO (%)</th>"
        "<th>Spatial overlap F1</th><th>Volumen P2Rank APO (Å³)</th>"
        "<th>Volumen P2Rank HOLO (Å³)</th><th>Cambio volumen HOLO−APO (%)</th><th>Fold change HOLO/APO</th>"
        "<th>Cobertura APO del pocket real (%)</th></tr></thead><tbody><tr>"
        f"<td>{comparison.get('holo_reference_pocket', '') or '—'}</td>"
        f"<td>{'Sí' if comparison.get('holo_reference_detected') else 'No'}</td>"
        f"<td>{'Sí' if comparison.get('same_experimental_site') else 'No'}</td>"
        f"<td>{metric('apo_holo_center_distance_A')}</td>"
        f"<td>{metric('apo_atoms_near_holo_percent')}</td>"
        f"<td>{metric('holo_atoms_near_apo_percent')}</td>"
        f"<td>{metric('spatial_overlap_f1')}</td>"
        f"<td>{metric('apo_selected_point_hull_volume_A3')}</td>"
        f"{holo_volume_cell}"
        f"<td>{metric('p2rank_volume_change_percent')}</td>"
        f"<td>{metric('p2rank_volume_fold_change', 3)}</td>"
        f"<td>{metric('apo_real_pocket_coverage_percent')} "
        f"({display('apo_real_pocket_residues_covered')}/"
        f"{display('real_pocket_residues_total')} residuos; "
        f"{display('apo_predicted_pocket_count')} pockets)</td>"
        "</tr></tbody></table>"
    )
    document = f"""<!doctype html>
<html lang="es"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{html.escape(system)} · Dashboard pockets</title>
<style>
body{{font-family:Inter,system-ui,sans-serif;background:#f8fafc;color:#0f172a;margin:0}}
.wrap{{max-width:1500px;margin:auto;padding:24px}} .cards{{display:flex;gap:16px;flex-wrap:wrap}}
.card{{background:white;border:1px solid #e2e8f0;border-radius:12px;padding:16px;min-width:250px;box-shadow:0 1px 3px #0001}}
.card-title{{font-weight:700;color:#475569}} .metric{{font-size:26px;font-weight:800;margin:6px 0}}
.rmsd-pass{{color:#15803d;font-weight:700;margin-top:8px}} .rmsd-fail{{color:#b91c1c;font-weight:700;margin-top:8px}}
.threshold-fail{{color:#b91c1c;font-weight:700;background:#fef2f2}}
.note{{background:#eff6ff;border-left:4px solid #2563eb;padding:12px 16px;margin:18px 0;border-radius:6px}}
h1{{margin-bottom:8px}} h2{{margin-top:28px}}
</style></head><body><div class="wrap">
<h1>{html.escape(system)}</h1><p>Análisis apo/holo de P2Rank y docking.</p>
<div class="cards">{''.join(cards)}</div><div class="note">{html.escape(note)}</div>
{comparison_html}
{pio.to_html(figure, full_html=False, include_plotlyjs=True, config={"responsive": True})}
<h2>Datos unificados</h2>
{pio.to_html(table, full_html=False, include_plotlyjs=False, config={"responsive": True})}
</div></body></html>"""
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(document, encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Une P2Rank apo/holo con docking y crea un dashboard Plotly.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent.parent)
    parser.add_argument("--case", required=True, help="Nombre o ruta de la carpeta del sistema")
    parser.add_argument("--output-csv", type=Path, help="Tabla unificada de salida")
    parser.add_argument("--output-summary", type=Path, help="Tabla resumen de mejores pockets")
    parser.add_argument("--output-html", type=Path, help="Dashboard HTML de salida")
    parser.add_argument("--write-volume-tables", action="store_true",
                        help="Guarda las tablas de volúmenes desde el mismo cálculo usado por el resumen")
    parser.add_argument(
        "--match-cutoff",
        type=float,
        default=4.0,
        help="Distancia máxima para marcar coincidencia espacial",
    )
    parser.add_argument(
        "--docking-rmsd-cutoff",
        type=float,
        default=2.0,
        help="RMSD máximo para aceptar únicamente la pose de docking",
    )
    parser.add_argument(
        "--p2rank-distance-cutoff",
        "--p2rank-dca-cutoff",
        dest="p2rank_distance_cutoff",
        type=float,
        default=4.0,
        help="Umbral de la distancia elegida para localizar P2Rank (Å)",
    )
    parser.add_argument(
        "--p2rank-distance-metric",
        choices=("dca", "dcc", "dcc_real"),
        default="dca",
        help="Distancia usada para seleccionar y localizar P2Rank",
    )
    parser.add_argument(
        "--p2rank-probability-cutoff",
        type=float,
        default=0.7,
        help="Probability mínima para considerar confiable P2Rank",
    )
    parser.add_argument(
        "--pocket-spatial-cutoff",
        type=float,
        default=4.0,
        help="Cutoff entre átomos pesados para el solapamiento APO–HOLO (Å)",
    )
    parser.add_argument(
        "--run-comparisons",
        action="store_true",
        help="Ejecuta primero ejecutar_comparaciones_docking.sh --force para el caso",
    )
    return parser


def resolve_case(root: Path, raw_case: str) -> Path:
    requested = Path(raw_case).expanduser()
    case_dir = requested if requested.is_absolute() else root / requested
    return case_dir.resolve()


def main(argv: Iterable[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        root = args.root.expanduser().resolve()
        case_dir = resolve_case(root, args.case)
        if not case_dir.is_dir():
            raise FileNotFoundError(f"No existe el sistema: {case_dir}")
        if args.match_cutoff <= 0:
            raise ValueError("--match-cutoff debe ser positivo")
        if args.docking_rmsd_cutoff <= 0:
            raise ValueError("--docking-rmsd-cutoff debe ser positivo")
        if args.p2rank_distance_cutoff <= 0:
            raise ValueError("--p2rank-distance-cutoff debe ser positivo")
        if not 0.0 <= args.p2rank_probability_cutoff <= 1.0:
            raise ValueError("--p2rank-probability-cutoff debe estar entre 0 y 1")
        if args.pocket_spatial_cutoff <= 0:
            raise ValueError("--pocket-spatial-cutoff debe ser positivo")

        if args.run_comparisons:
            launcher = root / "ejecutar_comparaciones_docking.sh"
            if not launcher.is_file():
                raise FileNotFoundError(f"No existe el lanzador: {launcher}")
            subprocess.run(
                [
                    str(launcher), "--root", str(root), "--case", case_dir.name,
                    "--program", "p2rank",
                    "--p2rank-distance-metric", args.p2rank_distance_metric,
                    "--p2rank-distance-cutoff", str(args.p2rank_distance_cutoff),
                    "--p2rank-probability-cutoff", str(args.p2rank_probability_cutoff),
                    "--force",
                ],
                check=True,
            )

        rows: list[dict[str, object]] = []
        for state in ("apo", "holo"):
            path = case_dir / f"comparacion_p2rank_docking_{state}.csv"
            rows.extend(load_comparison(path, case_dir.name, state, "p2rank"))

        mark_best_matches(
            rows,
            args.match_cutoff,
            args.docking_rmsd_cutoff,
            args.p2rank_distance_metric,
            args.p2rank_distance_cutoff,
            args.p2rank_probability_cutoff,
        )
        comparison = p2rank_state_comparison(rows, case_dir, args.pocket_spatial_cutoff)
        _pocket_volumes, volume_metrics = case_metrics(root, case_dir.name)
        if args.write_volume_tables:
            write_csv(case_dir / "volumenes_p2rank.csv", POCKET_FIELDS,
                      (asdict(item) for item in _pocket_volumes))
            write_csv(case_dir / "resumen_volumenes_p2rank.csv", SUMMARY_FIELDS, [volume_metrics])
        comparison.update(volume_metrics)
        for row in rows:
            row.update(comparison)
        rows.sort(
            key=lambda row: (
                STATE_ORDER[str(row["state"])],
                PROGRAM_ORDER[str(row["program"])],
                int(row["predictor_rank"]),
            )
        )

        output_csv = (
            args.output_csv.expanduser().resolve()
            if args.output_csv
            else case_dir / "analisis_unificado_pockets_docking.csv"
        )
        output_html = (
            args.output_html.expanduser().resolve()
            if args.output_html
            else case_dir / "dashboard_pockets_docking.html"
        )
        output_summary = (
            args.output_summary.expanduser().resolve()
            if args.output_summary
            else case_dir / "resumen_pockets_docking.csv"
        )
        write_unified_csv(output_csv, rows)
        summary_count = write_summary_csv(
            output_summary, rows, case_dir, args.docking_rmsd_cutoff, comparison
        )
        if os.environ.get("PIPELINE_CSV_ONLY") != "1":
            create_dashboard(
                output_html,
                case_dir.name,
                rows,
                args.match_cutoff,
                args.docking_rmsd_cutoff,
                args.p2rank_distance_metric,
                args.p2rank_distance_cutoff,
                args.p2rank_probability_cutoff,
                comparison_metrics=comparison,
                case_dir=case_dir,
            )
        print(f"Tabla unificada: {output_csv} ({len(rows)} filas)")
        print(f"Tabla resumen: {output_summary} ({summary_count} filas)")
        if os.environ.get("PIPELINE_CSV_ONLY") != "1":
            print(f"Dashboard Plotly: {output_html}")
        return 0
    except subprocess.CalledProcessError as exc:
        print(f"ERROR: falló el lanzador de comparaciones (código {exc.returncode})", file=sys.stderr)
        return exc.returncode or 1
    except (OSError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
