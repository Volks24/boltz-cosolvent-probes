#!/usr/bin/env python3
"""Crea un dashboard Plotly con clasificación y valores de decisión por sistema."""

from __future__ import annotations

from calcular_volumenes_p2rank import volume_change_percent, volume_fold_change

import argparse
import os
import csv
import html
import json
import math
import re
import sys
from pathlib import Path
from typing import Iterable

import plotly.graph_objects as go
import plotly.io as pio


REQUIRED_FIELDS = {
    "system", "state", "program", "pocket", "p2rank_rank",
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
    "apo_selected_point_hull_volume_A3", "holo_selected_point_hull_volume_A3",
    "p2rank_volume_change_holo_minus_apo_A3",
    "apo_real_pocket_coverage_percent", "apo_real_pocket_residues_covered",
    "real_pocket_residues_total", "apo_predicted_pocket_count",
}
OUTPUT_FIELDS = [
    "system", "state", "program", "p2rank_selected_pocket", "p2rank_rank",
    "p2rank_probability", "p2rank_score", "dca_A", "dcc_A", "dcc_real_A",
    "real_pocket_center_x", "real_pocket_center_y", "real_pocket_center_z",
    "real_pocket_contact_atoms", "real_pocket_cutoff_A", "real_pocket_protein_source",
    "localization_metric", "localization_distance_A", "localization_cutoff_A",
    "p2rank_confident", "p2rank_localized", "p2rank_detected",
    "p2rank_hit_count", "p2rank_distance_hit_count", "p2rank_dca_hit_count",
    "pocket_docking_center_distance_A",
    "docking_cluster_rank", "crystal_ligand_rmsd_A", "docking_rmsd_pass",
    "holo_reference_pocket", "holo_reference_detected", "holo_reference_dca_A",
    "holo_reference_dcc_A", "holo_reference_probability", "holo_reference_rank",
    "same_experimental_site", "apo_holo_center_distance_A",
    "apo_atoms_near_holo_percent", "holo_atoms_near_apo_percent",
    "spatial_overlap_f1", "apo_selected_point_hull_volume_A3",
    "holo_selected_point_hull_volume_A3",
    "p2rank_volume_change_holo_minus_apo_A3",
    "p2rank_volume_change_percent",
    "p2rank_volume_fold_change",
    "apo_real_pocket_coverage_percent", "apo_real_pocket_residues_covered",
    "real_pocket_residues_total", "apo_predicted_pocket_count",
]
STATE_ORDER = {"apo": 0, "holo": 1}
PROGRAM_ORDER = {"p2rank": 0}
COLORS = {"p2rank": "#f59e0b", "autodock": "#475569"}
CLASSIFICATION_STYLES = {
    "unclassified": ("Sin clasificar", "classification-unclassified"),
    "flexible": ("Flexible", "classification-flexible"),
    "rigid": ("Rígido", "classification-rigid"),
    "discardable": ("Descartable", "classification-discardable"),
    "cryptic": ("Críptico", "classification-cryptic"),
}
CLASSIFICATION_ORDER = ("cryptic", "flexible", "rigid", "discardable", "unclassified")
CRYPTIC_CLASSES = {"cryptic"}
CLASSIFICATION_COLORS = {
    "unclassified": "#94a3b8",
    "flexible": "#f59e0b",
    "cryptic": "#ef4444",
    "rigid": "#22c55e",
    "discardable": "#64748b",
}
SYSTEM_SUMMARY_FIELDS = [
    "system",
    "localization_metric",
    "localization_cutoff_A",
    "p2rank_probability_cutoff",
    "apo_selected_pocket",
    "apo_p2rank_probability",
    "apo_dca_A",
    "apo_dcc_A",
    "apo_dcc_real_A",
    "apo_localization_distance_A",
    "apo_docking_rmsd_A",
    "holo_selected_pocket",
    "holo_p2rank_probability",
    "holo_dca_A",
    "holo_dcc_A",
    "holo_dcc_real_A",
    "holo_localization_distance_A",
    "holo_docking_rmsd_A",
    "classification",
    "classification_label",
    "is_cryptic",
]


def integer(raw: str, field: str, path: Path, row_number: int) -> int:
    try:
        value = float(raw)
    except ValueError as exc:
        raise ValueError(f"{path}:{row_number}: {field} no es numérico") from exc
    if not value.is_integer():
        raise ValueError(f"{path}:{row_number}: {field} no es entero")
    return int(value)


def number(raw: str, field: str, path: Path, row_number: int) -> float:
    try:
        return float(raw)
    except ValueError as exc:
        raise ValueError(f"{path}:{row_number}: {field} no es numérico") from exc


def optional_number(raw: str, field: str, path: Path, row_number: int) -> float | None:
    return None if not raw.strip() else number(raw, field, path, row_number)


def optional_integer(raw: str, field: str, path: Path, row_number: int) -> int | None:
    return None if not raw.strip() else integer(raw, field, path, row_number)


def yes_no(raw: str, field: str, path: Path, row_number: int) -> bool:
    value = raw.strip().lower()
    if value not in {"yes", "no"}:
        raise ValueError(f"{path}:{row_number}: {field} debe ser yes o no")
    return value == "yes"


def read_summary(path: Path) -> list[dict[str, object]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        missing = REQUIRED_FIELDS - set(reader.fieldnames or [])
        if missing:
            raise ValueError(
                f"Faltan columnas en {path}: {', '.join(sorted(missing))}. "
                "Regénere la tabla con crear_dashboard_pockets.py."
            )
        rows: list[dict[str, object]] = []
        for row_number, source in enumerate(reader, 2):
            state = source["state"].strip().lower()
            program = source["program"].strip().lower()
            if state not in STATE_ORDER:
                raise ValueError(f"{path}:{row_number}: estado inesperado: {state}")
            if program not in PROGRAM_ORDER:
                raise ValueError(f"{path}:{row_number}: programa inesperado: {program}")
            rows.append(
                {
                    "system": source["system"].strip(), "state": state, "program": program,
                    "p2rank_selected_pocket": optional_integer(source["pocket"], "pocket", path, row_number),
                    "p2rank_rank": optional_integer(source["p2rank_rank"], "p2rank_rank", path, row_number),
                    "p2rank_probability": optional_number(source["p2rank_probability"], "p2rank_probability", path, row_number),
                    "p2rank_score": optional_number(source["p2rank_score"], "p2rank_score", path, row_number),
                    "dca_A": optional_number(source["dca_A"], "dca_A", path, row_number),
                    "dcc_A": optional_number(source["dcc_A"], "dcc_A", path, row_number),
                    "dcc_real_A": optional_number(source["dcc_real_A"], "dcc_real_A", path, row_number),
                    "real_pocket_center_x": optional_number(source["real_pocket_center_x"], "real_pocket_center_x", path, row_number),
                    "real_pocket_center_y": optional_number(source["real_pocket_center_y"], "real_pocket_center_y", path, row_number),
                    "real_pocket_center_z": optional_number(source["real_pocket_center_z"], "real_pocket_center_z", path, row_number),
                    "real_pocket_contact_atoms": optional_integer(source["real_pocket_contact_atoms"], "real_pocket_contact_atoms", path, row_number),
                    "real_pocket_cutoff_A": optional_number(source["real_pocket_cutoff_A"], "real_pocket_cutoff_A", path, row_number),
                    "real_pocket_protein_source": source["real_pocket_protein_source"].strip(),
                    "localization_metric": source["localization_metric"].strip().lower(),
                    "localization_distance_A": optional_number(source["localization_distance_A"], "localization_distance_A", path, row_number),
                    "localization_cutoff_A": optional_number(source["localization_cutoff_A"], "localization_cutoff_A", path, row_number),
                    "p2rank_confident": yes_no(source["p2rank_confident"], "p2rank_confident", path, row_number),
                    "p2rank_localized": yes_no(source["p2rank_localized"], "p2rank_localized", path, row_number),
                    "p2rank_detected": yes_no(source["p2rank_detected"], "p2rank_detected", path, row_number),
                    "p2rank_hit_count": integer(source["p2rank_hit_count"], "p2rank_hit_count", path, row_number),
                    "p2rank_distance_hit_count": integer(source["p2rank_distance_hit_count"], "p2rank_distance_hit_count", path, row_number),
                    "p2rank_dca_hit_count": integer(source["p2rank_dca_hit_count"], "p2rank_dca_hit_count", path, row_number),
                    "pocket_docking_center_distance_A": optional_number(source["pocket_docking_center_distance_A"], "pocket_docking_center_distance_A", path, row_number),
                    "docking_cluster_rank": integer(source["docking_cluster_rank"], "docking_cluster_rank", path, row_number),
                    "crystal_ligand_rmsd_A": number(source["crystal_ligand_rmsd_A"], "crystal_ligand_rmsd_A", path, row_number),
                    "docking_rmsd_pass": yes_no(source["docking_rmsd_pass"], "docking_rmsd_pass", path, row_number),
                    "holo_reference_pocket": optional_integer(source["holo_reference_pocket"], "holo_reference_pocket", path, row_number),
                    "holo_reference_detected": yes_no(source["holo_reference_detected"], "holo_reference_detected", path, row_number),
                    "holo_reference_dca_A": optional_number(source["holo_reference_dca_A"], "holo_reference_dca_A", path, row_number),
                    "holo_reference_dcc_A": optional_number(source["holo_reference_dcc_A"], "holo_reference_dcc_A", path, row_number),
                    "holo_reference_probability": optional_number(source["holo_reference_probability"], "holo_reference_probability", path, row_number),
                    "holo_reference_rank": optional_integer(source["holo_reference_rank"], "holo_reference_rank", path, row_number),
                    "same_experimental_site": yes_no(source["same_experimental_site"], "same_experimental_site", path, row_number),
                    "apo_holo_center_distance_A": optional_number(source["apo_holo_center_distance_A"], "apo_holo_center_distance_A", path, row_number),
                    "apo_atoms_near_holo_percent": optional_number(source["apo_atoms_near_holo_percent"], "apo_atoms_near_holo_percent", path, row_number),
                    "holo_atoms_near_apo_percent": optional_number(source["holo_atoms_near_apo_percent"], "holo_atoms_near_apo_percent", path, row_number),
                    "spatial_overlap_f1": optional_number(source["spatial_overlap_f1"], "spatial_overlap_f1", path, row_number),
                    "apo_selected_point_hull_volume_A3": optional_number(source["apo_selected_point_hull_volume_A3"], "apo_selected_point_hull_volume_A3", path, row_number),
                    "holo_selected_point_hull_volume_A3": optional_number(source["holo_selected_point_hull_volume_A3"], "holo_selected_point_hull_volume_A3", path, row_number),
                    "p2rank_volume_change_holo_minus_apo_A3": optional_number(source["p2rank_volume_change_holo_minus_apo_A3"], "p2rank_volume_change_holo_minus_apo_A3", path, row_number),
                    "p2rank_volume_fold_change": volume_fold_change(
                        source["apo_selected_point_hull_volume_A3"], source["holo_selected_point_hull_volume_A3"]),
                    "p2rank_volume_change_percent": volume_change_percent(
                        source["apo_selected_point_hull_volume_A3"], source["holo_selected_point_hull_volume_A3"]),
                    "apo_real_pocket_coverage_percent": optional_number(source["apo_real_pocket_coverage_percent"], "apo_real_pocket_coverage_percent", path, row_number),
                    "apo_real_pocket_residues_covered": optional_integer(source["apo_real_pocket_residues_covered"], "apo_real_pocket_residues_covered", path, row_number),
                    "real_pocket_residues_total": optional_integer(source["real_pocket_residues_total"], "real_pocket_residues_total", path, row_number),
                    "apo_predicted_pocket_count": optional_integer(source["apo_predicted_pocket_count"], "apo_predicted_pocket_count", path, row_number),
                }
            )
    if not rows:
        raise ValueError(f"Tabla resumen vacía: {path}")
    return rows


def discover_summaries(root: Path, requested: list[str]) -> list[Path]:
    if requested:
        paths = [root / case / "resumen_pockets_docking.csv" for case in requested]
    else:
        paths = sorted(root.glob("Clu*_Apo*_Holo*/resumen_pockets_docking.csv"))
    missing = [path for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "Faltan tablas resumen:\n  " + "\n  ".join(str(path) for path in missing)
        )
    if not paths:
        raise FileNotFoundError(
            f"No se encontraron tablas Clu*/resumen_pockets_docking.csv en {root}"
        )
    return paths


def write_combined(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=OUTPUT_FIELDS)
        writer.writeheader()
        for row in rows:
            formatted: dict[str, object] = {}
            for key in OUTPUT_FIELDS:
                value = row.get(key, "")
                if value is None:
                    formatted[key] = ""
                elif isinstance(value, bool):
                    formatted[key] = "yes" if value else "no"
                elif isinstance(value, float):
                    formatted[key] = f"{value:.6f}"
                else:
                    formatted[key] = value
            writer.writerow(formatted)



def safe_id(system: str) -> str:
    return "system-" + re.sub(r"[^A-Za-z0-9_-]+", "-", system)


def figure_for_system(system: str, rows: list[dict[str, object]]) -> go.Figure:
    figure = go.Figure()
    states = [state for state in ("apo", "holo") if any(row["state"] == state for row in rows)]
    positions = {state: index for index, state in enumerate(states)}
    by_state = {str(row["state"]): row for row in rows}

    figure.add_trace(
        go.Bar(
            name="P2Rank probability (confianza)",
            x=[positions[state] - 0.16 for state in states],
            y=[float(by_state[state]["p2rank_probability"] or 0.0) for state in states],
            width=0.24,
            marker_color=["#16a34a" if by_state[state]["p2rank_detected"] else "#dc2626" for state in states],
            text=[optional_metric(by_state[state]["p2rank_probability"], 3) for state in states],
            textposition="auto",
            customdata=[
                [
                    state.upper(), by_state[state]["p2rank_selected_pocket"],
                    by_state[state]["p2rank_rank"], by_state[state]["dca_A"],
                    by_state[state]["dcc_A"], by_state[state]["dcc_real_A"],
                    by_state[state]["p2rank_hit_count"],
                    "sí" if by_state[state]["p2rank_confident"] else "no",
                    "sí" if by_state[state]["p2rank_localized"] else "no",
                    "sí" if by_state[state]["p2rank_detected"] else "no",
                ]
                for state in states
            ],
            hovertemplate=(
                "P2Rank<br>estado=%{customdata[0]}<br>probability=%{y:.3f}<br>"
                "pocket=%{customdata[1]}<br>rank=%{customdata[2]}<br>"
                "DCA=%{customdata[3]:.2f} Å<br>DCC ligando=%{customdata[4]:.2f} Å<br>"
                "DCC real=%{customdata[5]:.2f} Å<br>hit count=%{customdata[6]}<br>"
                "confident=%{customdata[7]}<br>localized=%{customdata[8]}<br>"
                "detected=%{customdata[9]}<extra></extra>"
            ),
        )
    )

    docking_rmsd = [float(by_state[state]["crystal_ligand_rmsd_A"]) for state in states]
    docking_pass = [bool(by_state[state]["docking_rmsd_pass"]) for state in states]
    figure.add_trace(
        go.Bar(
            name="AutoDock RMSD",
            x=[positions[state] + 0.16 for state in states],
            y=docking_rmsd,
            yaxis="y2",
            width=0.24,
            marker_color=["#16a34a" if accepted else "#dc2626" for accepted in docking_pass],
            text=[f"{rmsd:.2f} Å" for rmsd in docking_rmsd],
            textposition="auto",
            customdata=[
                [state.upper(), by_state[state]["docking_cluster_rank"], "sí" if accepted else "no"]
                for state, accepted in zip(states, docking_pass)
            ],
            hovertemplate=(
                "AutoDock<br>estado=%{customdata[0]}<br>RMSD=%{y:.2f} Å<br>"
                "cluster rank=%{customdata[1]}<br>RMSD ≤ 2 Å: %{customdata[2]}<extra></extra>"
            ),
        )
    )
    figure.update_layout(
        title={"text": f"{system}: localización P2Rank y docking", "x": 0.5},
        barmode="group", template="plotly_white", height=590,
        xaxis={
            "title": "Estado estructural", "tickmode": "array",
            "tickvals": list(range(len(states))),
            "ticktext": [state.upper() for state in states],
            "range": [-0.6, len(states) - 0.4],
        },
        yaxis={"title": "Probability P2Rank (confianza)", "range": [0, 1.05]},
        yaxis2={"title": "RMSD docking (Å)", "overlaying": "y", "side": "right", "rangemode": "tozero"},
        legend={"orientation": "h", "y": -0.18, "x": 0.5, "xanchor": "center"},
        margin={"t": 90, "b": 120, "l": 75, "r": 35},
    )
    figure.add_shape(
        type="line", xref="paper", x0=0, x1=1, yref="y2", y0=2.0, y1=2.0,
        line={"color": "#dc2626", "dash": "dot"},
    )
    figure.add_annotation(
        xref="paper", x=1, yref="y2", y=2.0, text="corte RMSD 2 Å",
        showarrow=False, xanchor="right", yanchor="bottom", font={"color": "#991b1b"},
    )
    return figure



def predictor_pass(row: dict[str, object]) -> bool:
    return bool(row["p2rank_detected"])


def table_html(
    rows: list[dict[str, object]], probability_cutoff: float, distance_metric: str
) -> str:
    body = []
    for row in rows:
        localized = predictor_pass(row)
        body.append(
            "<tr>"
            f"<td>{html.escape(str(row['state']).upper())}</td>"
            f"<td>{row['p2rank_selected_pocket'] or '—'}</td>"
            f"<td>{optional_metric(row['dca_A'])}</td>"
            f"<td>{optional_metric(row['dcc_A'])}</td>"
            f"<td>{optional_metric(row['dcc_real_A'])}</td>"
            f"<td>{optional_metric(row['p2rank_probability'], 3)}</td>"
            f"<td>{row['p2rank_rank'] or '—'}</td>"
            f"<td>{optional_metric(row['p2rank_score'], 3)}</td>"
            f"<td class=\"{'status-pass' if row['p2rank_confident'] else 'status-fail'}\">"
            f"{'Sí' if row['p2rank_confident'] else 'No'}</td>"
            f"<td class=\"{'status-pass' if row['p2rank_localized'] else 'status-fail'}\">"
            f"{'Sí' if row['p2rank_localized'] else 'No'}</td>"
            f"<td class=\"{'status-pass' if localized else 'status-fail'}\">"
            f"{'Sí' if localized else 'No'}</td>"
            f"<td>{row['p2rank_hit_count']}</td>"
            f"<td>{row['p2rank_distance_hit_count']}</td>"
            f"<td>{optional_metric(row['pocket_docking_center_distance_A'])}</td>"
            f"<td>{row['docking_cluster_rank']}</td>"
            f"<td>{float(row['crystal_ligand_rmsd_A']):.2f}</td>"
            f"<td class=\"{'status-pass' if row['docking_rmsd_pass'] else 'status-fail'}\">"
            f"{'Sí' if row['docking_rmsd_pass'] else 'No'}</td></tr>"
        )
    return (
        "<table><thead><tr><th>Estado</th><th>Pocket P2Rank</th><th>DCA (Å)</th>"
        "<th>DCC ligando (Å)</th><th>DCC real (Å)</th><th>Probability (confianza)</th><th>Rank</th>"
        f"<th>Score crudo</th><th>Confiable ≥ {probability_cutoff:g}</th>"
        f"<th>Localized {distance_metric.upper()}</th>"
        f"<th>Detected (ambos)</th><th>Hit count combinado</th>"
        f"<th>Hit count {distance_metric.upper()}</th>"
        "<th>Distancia P2Rank–docking (Å, descriptiva)</th>"
        "<th>AutoDock cluster rank</th><th>RMSD docking (Å)</th>"
        "<th>RMSD ≤ 2 Å</th></tr></thead><tbody>" + "".join(body) + "</tbody></table>"
    )


def optional_metric(value: object, digits: int = 2) -> str:
    return "—" if value is None or value == "" else f"{float(value):.{digits}f}"


def apo_holo_html(rows: list[dict[str, object]]) -> str:
    row = rows[0]
    return (
        "<h3>P2Rank APO vs HOLO</h3><table><thead><tr>"
        "<th>Pocket HOLO referencia</th><th>Referencia HOLO detectada</th>"
        "<th>DCA HOLO (Å)</th><th>DCC HOLO (Å)</th><th>Probability HOLO</th>"
        "<th>Rank HOLO</th><th>Mismo sitio experimental</th>"
        "<th>Distancia centros APO–HOLO (Å)</th>"
        "<th>Átomos APO cerca de HOLO (%)</th><th>Átomos HOLO cerca de APO (%)</th>"
        "<th>Spatial overlap F1</th>"
        "<th>Cobertura APO del pocket real (%)</th></tr></thead><tbody><tr>"
        f"<td>{row['holo_reference_pocket'] or '—'}</td>"
        f"<td>{'Sí' if row['holo_reference_detected'] else 'No'}</td>"
        f"<td>{optional_metric(row['holo_reference_dca_A'])}</td>"
        f"<td>{optional_metric(row['holo_reference_dcc_A'])}</td>"
        f"<td>{optional_metric(row['holo_reference_probability'], 3)}</td>"
        f"<td>{row['holo_reference_rank'] or '—'}</td>"
        f"<td>{'Sí' if row['same_experimental_site'] else 'No'}</td>"
        f"<td>{optional_metric(row['apo_holo_center_distance_A'])}</td>"
        f"<td>{optional_metric(row['apo_atoms_near_holo_percent'])}</td>"
        f"<td>{optional_metric(row['holo_atoms_near_apo_percent'])}</td>"
        f"<td>{optional_metric(row['spatial_overlap_f1'])}</td>"
        f"<td>{optional_metric(row['apo_real_pocket_coverage_percent'])} "
        f"({row['apo_real_pocket_residues_covered'] if row['apo_real_pocket_residues_covered'] is not None else '—'}/"
        f"{row['real_pocket_residues_total'] if row['real_pocket_residues_total'] is not None else '—'} residuos; "
        f"{row['apo_predicted_pocket_count'] if row['apo_predicted_pocket_count'] is not None else '—'} pockets)</td>"
        "</tr></tbody></table>"
    )


def system_status(rows: list[dict[str, object]]) -> tuple[dict[str, dict[str, bool]], str]:
    """Evalúa localización P2Rank y docking por estado."""
    status: dict[str, dict[str, bool]] = {}
    for state in ("apo", "holo"):
        state_rows = [row for row in rows if str(row["state"]) == state]
        if len(state_rows) > 1:
            raise ValueError(f"{rows[0]['system']}/{state}: P2Rank no es único")
        methods = {"p2rank": bool(state_rows) and predictor_pass(state_rows[0])}
        docking_values = {bool(row["docking_rmsd_pass"]) for row in state_rows}
        methods["docking"] = docking_values.pop() if docking_values else False
        status[state] = methods

    apo = status["apo"]
    holo = status["holo"]
    if not apo["p2rank"]:
        classification = "cryptic"
    elif not holo["docking"]:
        classification = "discardable"
    elif holo["p2rank"]:
        classification = "rigid" if apo["docking"] else "flexible"
    else:
        classification = "unclassified"
    return status, classification


def system_classification_fields(rows: list[dict[str, object]]) -> dict[str, str]:
    _, classification = system_status(rows)
    return {
        "classification": classification,
        "classification_label": CLASSIFICATION_STYLES[classification][0],
        "is_cryptic": "yes" if classification in CRYPTIC_CLASSES else "no",
    }


def write_system_summary(
    path: Path,
    grouped: dict[str, list[dict[str, object]]],
    distance_metric: str,
    distance_cutoff: float,
    probability_cutoff: float,
) -> int:
    """Escribe una fila por sistema con las variables de decisión APO/HOLO."""
    output_rows: list[dict[str, object]] = []
    for system in sorted(grouped):
        system_rows = grouped[system]
        by_state = {str(row["state"]): row for row in system_rows}
        output: dict[str, object] = {
            "system": system,
            "localization_metric": distance_metric,
            "localization_cutoff_A": distance_cutoff,
            "p2rank_probability_cutoff": probability_cutoff,
            **system_classification_fields(system_rows),
        }
        for state in ("apo", "holo"):
            row = by_state.get(state)
            output[f"{state}_selected_pocket"] = (
                row["p2rank_selected_pocket"] if row else ""
            )
            output[f"{state}_p2rank_probability"] = (
                row["p2rank_probability"] if row else ""
            )
            output[f"{state}_dca_A"] = row["dca_A"] if row else ""
            output[f"{state}_dcc_A"] = row["dcc_A"] if row else ""
            output[f"{state}_dcc_real_A"] = row["dcc_real_A"] if row else ""
            output[f"{state}_localization_distance_A"] = (
                row["localization_distance_A"] if row else ""
            )
            output[f"{state}_docking_rmsd_A"] = (
                row["crystal_ligand_rmsd_A"] if row else ""
            )
        output_rows.append(output)

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=SYSTEM_SUMMARY_FIELDS)
        writer.writeheader()
        for row in output_rows:
            formatted: dict[str, object] = {}
            for key in SYSTEM_SUMMARY_FIELDS:
                value = row.get(key, "")
                if value is None:
                    formatted[key] = ""
                elif isinstance(value, bool):
                    formatted[key] = "yes" if value else "no"
                elif isinstance(value, float):
                    formatted[key] = f"{value:.6f}"
                else:
                    formatted[key] = value
            writer.writerow(formatted)
    return len(output_rows)


def status_cell(accepted: bool) -> str:
    css_class = "status-pass" if accepted else "status-fail"
    return f'<td class="{css_class}">{"OK" if accepted else "No encontrado"}</td>'


def classification_html(
    grouped: dict[str, list[dict[str, object]]],
    probability_cutoff: float,
    distance_metric: str,
    distance_cutoff: float,
) -> str:
    body: list[str] = []
    counts = {key: 0 for key in CLASSIFICATION_STYLES}
    for system in sorted(grouped):
        status, classification = system_status(grouped[system])
        label, css_class = CLASSIFICATION_STYLES[classification]
        counts[classification] += 1
        panel_id = safe_id(system)
        body.append(
            f'<tr class="{css_class} system-row" data-target="{panel_id}" '
            f'onclick="showSystem(\'{panel_id}\', true)" tabindex="0" '
            f'onkeydown="if(event.key===\'Enter\'||event.key===\' \'){{event.preventDefault();showSystem(\'{panel_id}\',true)}}">'
            f'<td><button class="system-link" type="button">{html.escape(system)}</button></td>'
            + status_cell(status["apo"]["p2rank"])
            + status_cell(status["apo"]["docking"])
            + status_cell(status["holo"]["p2rank"])
            + status_cell(status["holo"]["docking"])
            + f"<td><strong>{label}</strong></td></tr>"
        )

    summary = " · ".join(
        f"{CLASSIFICATION_STYLES[key][0]}: {counts[key]}"
        for key in CLASSIFICATION_ORDER
    )
    figure = go.Figure(
        go.Pie(
            labels=[CLASSIFICATION_STYLES[key][0] for key in CLASSIFICATION_ORDER],
            values=[counts[key] for key in CLASSIFICATION_ORDER],
            sort=False,
            textinfo="label+value+percent",
            hovertemplate="%{label}: %{value} sistemas (%{percent})<extra></extra>",
            marker={"colors": [CLASSIFICATION_COLORS[key] for key in CLASSIFICATION_ORDER]},
        )
    )
    figure.update_layout(
        title={"text": "Distribución de sistemas por clasificación", "x": 0.5},
        template="plotly_white",
        height=470,
        margin={"t": 75, "b": 35, "l": 25, "r": 25},
        legend={"orientation": "h", "y": -0.08, "x": 0.5, "xanchor": "center"},
    )
    pie = pio.to_html(
        figure,
        full_html=False,
        include_plotlyjs=True,
        config={"responsive": True, "displaylogo": False},
    )
    return (
        '<section class="classification-section"><h2>Clasificación apo–holo</h2>'
        f'<p class="classification-summary">{summary}</p>'
        f'<div class="classification-chart">{pie}</div>'
        '<p class="classification-note">P2Rank filtra primero por distancia y después por probability. Está OK cuando el pocket seleccionado '
        f'cumple {distance_metric.upper()} ≤ {distance_cutoff:g} Å y probability ≥ {probability_cutoff:g}. '
        'Docking está OK con RMSD ≤ 2 Å.</p>'
        '<ul class="classification-note">'
        '<li><strong>Rígido.</strong> P2Rank y docking dan positivo tanto en APO como en HOLO.</li>'
        '<li><strong>Flexible.</strong> P2Rank detecta en APO y HOLO y el docking da positivo solo en HOLO.</li>'
        '<li><strong>Críptico.</strong> P2Rank no detecta en APO, cualquiera sea el resultado en HOLO o del docking.</li>'
        '<li><strong>Descartable.</strong> P2Rank detecta en APO y el docking da negativo en HOLO.</li>'
        '<li><strong>Sin clasificar.</strong> P2Rank detecta solo en APO y el docking da positivo en HOLO.</li>'
        '</ul>'
        '<div class="table-scroll"><table class="classification-table"><thead><tr>'
        '<th rowspan="2">Sistema</th><th colspan="2">APO</th><th colspan="2">HOLO</th>'
        '<th rowspan="2">Clasificación</th></tr><tr><th>P2Rank detectado</th>'
        '<th>Docking</th><th>P2Rank detectado</th><th>Docking</th>'
        '</tr></thead><tbody>' + "".join(body) + "</tbody></table></div></section>"
    )



def _interaction_paths(root: Path, system: str, state: str) -> tuple[Path, Path, Path | None]:
    base = root / system / state
    ligand_name = "crystal_ligand" if state == "crystal" else "best_rmsd_pose"
    output = base / f"receptor_{ligand_name}"
    return (
        output / "summary.csv",
        output / f"Interaction_receptor_{ligand_name}_true.csv",
        None if state == "crystal" else base / "best_rmsd_pose.json",
    )


def read_interaction_state(root: Path, system: str, state: str) -> dict[str, object]:
    summary_path, true_path, metadata_path = _interaction_paths(root, system, state)
    required_paths = [summary_path, true_path]
    if metadata_path is not None:
        required_paths.append(metadata_path)
    missing = [path for path in required_paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            f"{system}/{state}: faltan resultados de Interactions Search: "
            + ", ".join(str(path) for path in missing)
        )

    with summary_path.open(newline="", encoding="utf-8-sig") as handle:
        summary_rows = list(csv.DictReader(handle))
    if len(summary_rows) != 1:
        raise ValueError(f"{summary_path}: se esperaba exactamente una fila")
    summary = summary_rows[0]
    required = {
        "Total_true", "true_acceptor", "true_donor", "true_aromatic",
        "true_hydrophobic", "true_salt_bridge", "true_pi_cation",
        "pocket_hydrophobic", "ActiveSite_Volume_A3",
    }
    missing_columns = required - set(summary)
    if missing_columns:
        raise ValueError(f"{summary_path}: faltan columnas: {', '.join(sorted(missing_columns))}")

    residues: set[tuple[int, str]] = set()
    interactions: set[tuple[str, int, str, str, str]] = set()
    with true_path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        required_interaction = {"Pos R", "Res", "Atom", "Lig", "Type"}
        missing_interaction = required_interaction - set(reader.fieldnames or [])
        if missing_interaction:
            raise ValueError(f"{true_path}: faltan columnas: {', '.join(sorted(missing_interaction))}")
        for row_number, row in enumerate(reader, 2):
            try:
                position = int(float(row["Pos R"]))
                residue = row["Res"].strip()
                residues.add((position, residue))
                interactions.add((row["Type"].strip(), position, residue, row["Atom"].strip(), row["Lig"].strip()))
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{true_path}:{row_number}: interacción inválida") from exc

    metadata = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path else {}
    return {
        "state": state,
        "run": int(metadata["run"]) if metadata else None,
        "reference_rmsd": float(metadata["reference_rmsd"]) if metadata else None,
        "volume": float(summary["ActiveSite_Volume_A3"]),
        "total": int(float(summary["Total_true"])),
        "acceptor": int(float(summary["true_acceptor"])),
        "donor": int(float(summary["true_donor"])),
        "aromatic": int(float(summary["true_aromatic"])),
        "hydrophobic": int(float(summary["true_hydrophobic"])),
        "salt_bridge": int(float(summary["true_salt_bridge"])),
        "pi_cation": int(float(summary["true_pi_cation"])),
        "hydrophobic_pockets": int(float(summary["pocket_hydrophobic"])),
        "residues": residues,
        "interactions": interactions,
    }


def residue_labels(residues: set[tuple[int, str]]) -> str:
    if not residues:
        return "—"
    return ", ".join(f"{name}{position}" for position, name in sorted(residues))


def interaction_labels(interactions: set[tuple[str, int, str, str, str]]) -> str:
    if not interactions:
        return "—"
    return "; ".join(
        f"{kind}: {residue}{position}/{atom}–{ligand_atom}"
        for kind, position, residue, atom, ligand_atom in sorted(interactions)
    )


def interactions_html(
    system: str,
    dashboard_rows: list[dict[str, object]],
    interactions_root: Path,
) -> str:
    shown_states = [
        state for state in ("holo", "apo")
        if any(str(row["state"]) == state for row in dashboard_rows)
    ]
    states = ["crystal", *shown_states]
    labels = {"crystal": "CRISTAL ORIGINAL", "holo": "REDOCKING HOLO", "apo": "DOCKING APO"}
    interaction_rows: dict[str, dict[str, object]] = {}
    body = []
    unavailable_states: list[str] = []
    for state in states:
        try:
            data = read_interaction_state(interactions_root, system, state)
        except FileNotFoundError:
            unavailable_states.append(state)
            body.append(
                "<tr>"
                f"<td>{labels[state]}</td><td colspan=\"12\">"
                "No disponible (Interactions Search omitido o fallido)</td></tr>"
            )
            continue
        if state != "crystal":
            dashboard_rmsds = {
                float(row["crystal_ligand_rmsd_A"])
                for row in dashboard_rows if str(row["state"]) == state
            }
            if len(dashboard_rmsds) != 1:
                raise ValueError(f"{system}/{state}: RMSD no único en el dashboard")
            dashboard_rmsd = dashboard_rmsds.pop()
            if abs(float(data["reference_rmsd"]) - dashboard_rmsd) > 1e-6:
                raise ValueError(
                    f"{system}/{state}: RMSD de Interactions Search "
                    f"({data['reference_rmsd']}) distinto del dashboard ({dashboard_rmsd})"
                )
        interaction_rows[state] = data
        run_text = "—" if data["run"] is None else str(data["run"])
        rmsd_text = "—" if data["reference_rmsd"] is None else f"{float(data['reference_rmsd']):.2f}"
        body.append(
            "<tr>"
            f"<td>{labels[state]}</td><td>{run_text}</td><td>{rmsd_text}</td>"
            f"<td>{float(data['volume']):.2f}</td><td>{data['total']}</td>"
            f"<td>{data['acceptor']}</td><td>{data['donor']}</td>"
            f"<td>{data['aromatic']}</td><td>{data['hydrophobic']}</td>"
            f"<td>{data['salt_bridge']}</td><td>{data['pi_cation']}</td>"
            f"<td>{data['hydrophobic_pockets']}</td>"
            f"<td>{html.escape(residue_labels(data['residues']))}</td></tr>"
        )

    state_table = (
        '<p class="interaction-note">El cristal original es la referencia. El volumen corresponde '
        "a la envolvente convexa del sitio activo construida por Interaction Search. Las interacciones "
        "se comparan por tipo, nombre y número de residuo, átomo del receptor y átomo del ligando; "
        "se ignora la cadena porque puede cambiar entre apo y holo.</p>"
        "<table><thead><tr><th>Estado</th><th>Run</th><th>RMSD (Å)</th>"
        "<th>Volumen sitio activo (Å³)</th><th>Interacciones validadas</th>"
        "<th>Ligando aceptor</th><th>Ligando donor</th><th>Aromáticas</th>"
        "<th>Hidrofóbicas</th><th>Puentes salinos</th><th>π-catión</th>"
        "<th>Pockets hidrofóbicos</th><th>Residuos con interacción</th>"
        "</tr></thead><tbody>" + "".join(body) + "</tbody></table>"
    )

    if "crystal" not in interaction_rows:
        return state_table + (
            '<p class="interaction-note">No se pueden calcular comparaciones de interacciones '
            'porque no está disponible el análisis del cristal original.</p>'
        )

    crystal = interaction_rows["crystal"]
    reference = crystal["interactions"]
    assert isinstance(reference, set)
    comparisons = []
    for state in ("holo", "apo"):
        if state not in interaction_rows:
            continue
        observed = interaction_rows[state]["interactions"]
        assert isinstance(observed, set)
        conserved = reference & observed
        missing = reference - observed
        extra = observed - reference
        conservation = 100.0 * len(conserved) / len(reference) if reference else 100.0
        delta = float(interaction_rows[state]["volume"]) - float(crystal["volume"])
        relative = 100.0 * delta / float(crystal["volume"]) if float(crystal["volume"]) else None
        relative_text = f"{relative:+.2f}%" if relative is not None else "No calculable"
        comparisons.append(
            "<tr>"
            f"<td>{labels[state]} vs cristal</td><td>{delta:+.2f}</td><td>{relative_text}</td>"
            f"<td>{len(conserved)}/{len(reference)} ({conservation:.1f}%)</td>"
            f"<td><details><summary>{len(conserved)}</summary>{html.escape(interaction_labels(conserved))}</details></td>"
            f"<td><details><summary>{len(missing)}</summary>{html.escape(interaction_labels(missing))}</details></td>"
            f"<td><details><summary>{len(extra)}</summary>{html.escape(interaction_labels(extra))}</details></td>"
            "</tr>"
        )
    return state_table + (
        '<table class="comparison-table"><thead><tr><th>Comparación</th>'
        '<th>Δ volumen docking−cristal (Å³)</th><th>Cambio relativo</th>'
        '<th>Interacciones conservadas</th><th>Conservadas (detalle)</th>'
        '<th>Faltantes respecto del cristal</th><th>Sobrantes respecto del cristal</th>'
        '</tr></thead><tbody>' + "".join(comparisons) + "</tbody></table>"
    )


def volumes_html(
    system: str,
    dashboard_rows: list[dict[str, object]],
    interactions_root: Path,
) -> str:
    """Reúne los volúmenes y sus diferencias; P2Rank requiere detección."""
    by_state = {str(row["state"]): row for row in dashboard_rows}

    def finite_volume(value: object) -> float | None:
        if value is None or value == "":
            return None
        number = float(value)
        return number if math.isfinite(number) else None

    docking: dict[str, float | None] = {}
    for state in ("crystal", "apo", "holo"):
        try:
            data = read_interaction_state(interactions_root, system, state)
        except FileNotFoundError:
            docking[state] = None
        else:
            docking[state] = finite_volume(data["volume"])

    p2rank: dict[str, float | None] = {}
    for state in ("apo", "holo"):
        row = by_state.get(state)
        p2rank[state] = (
            finite_volume(row.get(f"{state}_selected_point_hull_volume_A3"))
            if row and predictor_pass(row)
            else None
        )

    def difference(first: float | None, second: float | None) -> float | None:
        return None if first is None or second is None else first - second

    def method_row(label: str, values: dict[str, float | None]) -> str:
        apo, holo, crystal = values.get("apo"), values.get("holo"), values.get("crystal")
        delta = difference(holo, apo)
        relative = None if delta is None or apo == 0 else 100.0 * delta / apo
        cells = (
            apo, holo, delta, relative, crystal,
            difference(apo, crystal), difference(holo, crystal),
        )
        return (
            f"<tr><td>{label}</td>"
            + "".join(f"<td>{optional_metric(value)}</td>" for value in cells)
            + "</tr>"
        )

    return (
        "<h3>Volúmenes</h3>"
        '<p class="interaction-note">Docking: envolvente convexa del sitio activo de Interaction Search. '
        "P2Rank: envolvente convexa de puntos SAS del pocket seleccionado, sólo si está detectado. "
        "Δ = HOLO − APO; cambio relativo = 100 × Δ / APO. "
        "Las diferencias P2Rank requieren detección y volumen calculable en ambos estados. "
        "— indica no detectado, no disponible o no calculable. Los dos métodos usan geometrías distintas.</p>"
        '<div class="table-scroll"><table><thead><tr><th>Método</th>'
        "<th>APO (Å³)</th><th>HOLO (Å³)</th><th>Δ HOLO−APO (Å³)</th>"
        "<th>Cambio HOLO−APO (%)</th><th>Cristal original (Å³)</th>"
        "<th>Δ APO−cristal (Å³)</th><th>Δ HOLO−cristal (Å³)</th>"
        "</tr></thead><tbody>"
        + method_row("Docking / Interaction Search", docking)
        + method_row("P2Rank", p2rank)
        + "</tbody></table></div>"
    )


def system_panel_html(
    system: str,
    rows: list[dict[str, object]],
    interactions_root: Path,
    probability_cutoff: float,
    distance_metric: str,
) -> str:
    """Renderiza los datos completos para el checkpoint y el análisis de interacciones."""
    panel_id = safe_id(system)
    figure = figure_for_system(system, rows)
    plot = pio.to_html(
        figure,
        full_html=False,
        include_plotlyjs=False,
        config={"responsive": True, "displaylogo": False},
    )
    return (
        f'<section id="{panel_id}" class="tab-panel" style="display:none">'
        f"{plot}<h3>Datos utilizados</h3>"
        f"{table_html(rows, probability_cutoff, distance_metric)}"
        f"{apo_holo_html(rows)}"
        f"{volumes_html(system, rows, interactions_root)}"
        f"<h3>Datos interaction-search</h3>"
        f"{interactions_html(system, rows, interactions_root)}</section>"
    )



def panel_without_volume(panel: str) -> str:
    """Adapta también los paneles de interacción guardados en checkpoints anteriores."""
    heading = "<h3>Datos interaction-search</h3>"
    detail, separator, interactions = panel.partition(heading)
    detail = detail.partition("<h3>Volúmenes</h3>")[0]
    if not separator:
        return detail

    interactions = interactions.replace(
        " El volumen corresponde a la envolvente convexa del sitio activo construida por Interaction Search.",
        "",
    )
    interactions = interactions.replace("<th>Volumen sitio activo (Å³)</th>", "")
    interactions = interactions.replace('<td colspan="12">', '<td colspan="11">')
    interactions = re.sub(
        r"(<tr><td>(?:CRISTAL ORIGINAL|REDOCKING HOLO|DOCKING APO)</td>(?:<td>[^<]*</td>){2})<td>[^<]*</td>",
        r"\1",
        interactions,
    )
    interactions = interactions.replace("<th>Δ volumen docking−cristal (Å³)</th><th>Cambio relativo</th>", "")
    interactions = re.sub(
        r"(<tr><td>(?:REDOCKING HOLO|DOCKING APO) vs cristal</td>)(?:<td>[^<]*</td>){2}",
        r"\1",
        interactions,
    )
    return detail + separator + interactions


def write_dashboard(
    path: Path,
    grouped: dict[str, list[dict[str, object]]],
    interactions_root: Path,
    probability_cutoff: float,
    distance_metric: str,
    distance_cutoff: float,
    system_panels: Iterable[str] | None = None,
) -> None:
    if system_panels is None:
        system_panels = (
            system_panel_html(system, grouped[system], interactions_root,
                              probability_cutoff, distance_metric)
            for system in sorted(grouped)
        )
    panels = "".join(panel_without_volume(panel) for panel in system_panels)

    classifications = classification_html(
        grouped, probability_cutoff, distance_metric, distance_cutoff
    )

    document = f"""<!doctype html>
<html lang="es"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Resumen de clasificación por sistema</title>
<style>
body{{font-family:Inter,system-ui,sans-serif;background:#f8fafc;color:#0f172a;margin:0}}
.wrap{{max-width:1350px;margin:auto;padding:26px}} .note{{background:#fff7ed;border-left:4px solid #f59e0b;padding:14px 18px;margin:18px 0;border-radius:7px}}
.tab-panel{{background:white;padding:10px 18px 24px;border-radius:10px}}
table{{border-collapse:collapse;width:100%;font-size:14px}} th,td{{padding:9px;border-bottom:1px solid #e2e8f0;text-align:left}} th{{background:#f1f5f9}}
.comparison-table{{margin-top:16px}} .interaction-note{{color:#475569;font-style:italic}}
.classification-section{{background:white;margin:22px 0;padding:18px;border-radius:10px;box-shadow:0 1px 3px #0001}}
.classification-section h2{{margin-top:0}} .classification-summary{{font-weight:700}}
.classification-chart{{max-width:760px;margin:0 auto 20px}}
.classification-note{{color:#475569;line-height:1.5}} .table-scroll{{overflow-x:auto}}
.classification-table th{{text-align:center}} .classification-table td:not(:first-child){{text-align:center}}
.system-row{{cursor:pointer}} .system-row:hover td{{filter:brightness(.96)}}
.system-link{{border:0;background:transparent;color:#1d4ed8;font:inherit;font-weight:700;cursor:pointer;padding:0;text-decoration:underline}}
.classification-unclassified td{{background:#f1f5f9}} .classification-flexible td{{background:#fef3c7}} .classification-cryptic td{{background:#fecaca}} .classification-rigid td{{background:#dcfce7}}
.classification-discardable td{{background:#e2e8f0}}
.status-pass{{color:#166534;font-weight:700}} .status-fail{{color:#991b1b;font-weight:700}}
.threshold-fail{{color:#991b1b;font-weight:700;background:#fef2f2}}
</style></head><body><main class="wrap"><h1>Clasificación y valores de decisión por sistema</h1>
<div class="note"><strong>Cómo leerlo:</strong> P2Rank filtra primero {distance_metric.upper()} ≤ {distance_cutoff:g} Å y después probability ≥ {probability_cutoff:g}. El pocket se considera detectado cuando supera ambos filtros. Confianza y localización también se muestran por separado. Las demás distancias y la distancia al docking son descriptores. Docking se acepta con RMSD ≤ 2 Å.</div>
{classifications}
<h2 id="detalle-sistema">Detalle por sistema</h2>
{panels}
</main><script>
function showSystem(id,scroll){{document.querySelectorAll('.tab-panel').forEach(x=>x.style.display='none');const panel=document.getElementById(id);panel.style.display='block';window.dispatchEvent(new Event('resize'));if(scroll){{document.getElementById('detalle-sistema').scrollIntoView({{behavior:'smooth',block:'start'}});}}}}
</script></body></html>"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(document, encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Crea un dashboard con clasificación y valores de decisión por sistema.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent.parent)
    parser.add_argument("--case", action="append", default=[], help="Caso a incluir; repetible")
    parser.add_argument(
        "--input-csv",
        type=Path,
        help="CSV combinado de entrada; evita buscar tablas dentro de cada sistema",
    )
    parser.add_argument("--output-csv", type=Path, help="Resumen combinado")
    parser.add_argument(
        "--output-system-summary",
        type=Path,
        help="CSV de una fila por sistema con distancias, RMSD y clasificación",
    )
    parser.add_argument("--output-html", type=Path, help="Dashboard HTML")
    parser.add_argument(
        "--interactions-root",
        type=Path,
        help="Resultados del wrapper Interactions Search (default: <root>/resultados-interactions)",
    )
    parser.add_argument(
        "--p2rank-probability-cutoff", type=float, default=0.7,
        help="Probability mínima usada para considerar detectado P2Rank",
    )
    parser.add_argument(
        "--p2rank-distance-cutoff", "--p2rank-dca-cutoff",
        dest="p2rank_distance_cutoff", type=float, default=4.0,
        help="Umbral de distancia usado para considerar detectado P2Rank (Å)",
    )
    parser.add_argument(
        "--p2rank-distance-metric", choices=("dca", "dcc", "dcc_real"), default="dca",
        help="Distancia usada para localizar P2Rank",
    )
    parser.add_argument(
        "--predictor-threshold",
        type=float,
        help=argparse.SUPPRESS,
    )
    return parser


def main(argv: Iterable[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        root = args.root.expanduser().resolve()
        if not 0.0 <= args.p2rank_probability_cutoff <= 1.0:
            raise ValueError("--p2rank-probability-cutoff debe estar entre 0 y 1")
        if args.p2rank_distance_cutoff <= 0:
            raise ValueError("--p2rank-distance-cutoff debe ser positivo")
        if args.predictor_threshold is not None:
            print(
                "AVISO: --predictor-threshold se ignora; P2Rank se clasifica por p2rank_localized.",
                file=sys.stderr,
            )
        if args.input_csv:
            input_csv = args.input_csv.expanduser().resolve()
            rows = read_summary(input_csv)
            if args.case:
                requested = set(args.case)
                available = {str(row["system"]) for row in rows}
                missing = requested - available
                if missing:
                    raise ValueError(
                        "No aparecen en el CSV de entrada: " + ", ".join(sorted(missing))
                    )
                rows = [row for row in rows if str(row["system"]) in requested]
        else:
            summaries = discover_summaries(root, args.case)
            rows = []
            for summary in summaries:
                rows.extend(read_summary(summary))
        rows.sort(
            key=lambda row: (
                str(row["system"]),
                STATE_ORDER[str(row["state"])],
                PROGRAM_ORDER[str(row["program"])],
            )
        )
        grouped: dict[str, list[dict[str, object]]] = {}
        for row in rows:
            grouped.setdefault(str(row["system"]), []).append(row)
        output_csv = (
            args.output_csv.expanduser().resolve()
            if args.output_csv
            else root / "resumen_pockets_docking_todos.csv"
        )
        output_html = (
            args.output_html.expanduser().resolve()
            if args.output_html
            else root / "dashboard_resumen_sistemas.html"
        )
        output_system_summary = (
            args.output_system_summary.expanduser().resolve()
            if args.output_system_summary
            else root / "resumen_sistemas_clasificacion.csv"
        )
        interactions_root = (
            args.interactions_root.expanduser().resolve()
            if args.interactions_root
            else root / "resultados-interactions"
        )
        write_combined(output_csv, rows)
        system_count = write_system_summary(
            output_system_summary,
            grouped,
            args.p2rank_distance_metric,
            args.p2rank_distance_cutoff,
            args.p2rank_probability_cutoff,
        )
        if os.environ.get("PIPELINE_CSV_ONLY") != "1":
            write_dashboard(
                output_html,
                grouped,
                interactions_root,
                args.p2rank_probability_cutoff,
                args.p2rank_distance_metric,
                args.p2rank_distance_cutoff,
            )
        print(f"Resumen combinado: {output_csv} ({len(rows)} filas, {len(grouped)} sistemas)")
        print(f"Resumen por sistema: {output_system_summary} ({system_count} filas)")
        if os.environ.get("PIPELINE_CSV_ONLY") != "1":
            print(f"Dashboard: {output_html}")
        return 0
    except (OSError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
