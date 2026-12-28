#!/usr/bin/env python3
"""Extrae y grafica la distribucion de druggability de resultados fpocket.

Ejemplo
-------
python pipeline/graficar_distribucion_druggability.py \
    resultados-fpocket \
    --salida resultados-fpocket/distribucion_druggability.png \
    --csv resultados-fpocket/valores_druggability.csv
"""

from __future__ import annotations

import argparse
import csv
import re
import statistics
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


POCKET_RE = re.compile(r"^\s*Pocket\s+(\d+)\s*:")
DRUGGABILITY_RE = re.compile(
    r"^\s*Druggability\s+Score\s*:\s*([-+]?\d+(?:\.\d*)?(?:[Ee][-+]?\d+)?)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class PocketValue:
    system: str
    state: str
    pocket: int
    druggability_score: float
    source: Path


def infer_state(path: Path) -> str:
    """Infiere apo/holo a partir de cualquier componente de la ruta."""
    components = (path.stem, *(parent.name for parent in path.parents))
    for component in components:
        lowered = component.lower()
        if "holo" in lowered:
            return "holo"
        if "apo" in lowered:
            return "apo"
    return "otro"


def infer_system(info_file: Path, root: Path) -> str:
    """Usa como sistema el primer directorio debajo de la raiz indicada."""
    try:
        relative = info_file.relative_to(root)
    except ValueError:
        return info_file.parent.name
    return relative.parts[0] if len(relative.parts) > 1 else info_file.parent.name


def parse_info_file(path: Path, root: Path) -> list[PocketValue]:
    values: list[PocketValue] = []
    current_pocket: int | None = None
    state = infer_state(path)
    system = infer_system(path, root)

    with path.open(encoding="utf-8", errors="replace") as handle:
        for line_number, line in enumerate(handle, 1):
            pocket_match = POCKET_RE.match(line)
            if pocket_match:
                current_pocket = int(pocket_match.group(1))
                continue

            score_match = DRUGGABILITY_RE.match(line)
            if not score_match:
                continue
            if current_pocket is None:
                raise ValueError(
                    f"{path}:{line_number}: Druggability Score sin numero de pocket"
                )
            score = float(score_match.group(1))
            if not 0.0 <= score <= 1.0:
                print(
                    f"AVISO: {path}:{line_number}: valor fuera de [0, 1]: {score}",
                    file=sys.stderr,
                )
            values.append(PocketValue(system, state, current_pocket, score, path))

    return values


def discover_values(root: Path) -> list[PocketValue]:
    if not root.exists():
        raise FileNotFoundError(f"No existe la ruta de resultados: {root}")
    info_files = [root] if root.is_file() else sorted(root.rglob("*_info.txt"))
    if not info_files:
        raise FileNotFoundError(f"No se encontraron archivos *_info.txt dentro de {root}")

    values: list[PocketValue] = []
    base = root.parent if root.is_file() else root
    for path in info_files:
        parsed = parse_info_file(path, base)
        if not parsed:
            print(f"AVISO: no se encontraron scores en {path}", file=sys.stderr)
        values.extend(parsed)
    if not values:
        raise ValueError("No se encontro ningun Druggability Score")
    return values


def filter_values(
    values: Iterable[PocketValue], state: str, system_pattern: str | None
) -> list[PocketValue]:
    selected = [value for value in values if state == "ambos" or value.state == state]
    if system_pattern:
        pattern = system_pattern.casefold()
        selected = [value for value in selected if pattern in value.system.casefold()]
    if not selected:
        raise ValueError("Los filtros no dejaron valores para graficar")
    return selected


def write_csv(path: Path, values: Iterable[PocketValue], root: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["system", "state", "pocket", "druggability_score", "source"])
        for value in values:
            try:
                source = value.source.relative_to(root)
            except ValueError:
                source = value.source
            writer.writerow(
                [
                    value.system,
                    value.state,
                    value.pocket,
                    f"{value.druggability_score:.6f}",
                    source,
                ]
            )


def describe(values: list[PocketValue], threshold: float) -> None:
    print(f"{'grupo':<9} {'n':>7} {'media':>9} {'mediana':>9} {'min':>9} {'max':>9} {'>= umbral':>12}")
    states = [state for state in ("apo", "holo", "otro") if any(v.state == state for v in values)]
    for label, group in [("total", values), *[(s, [v for v in values if v.state == s]) for s in states]]:
        scores = [value.druggability_score for value in group]
        above = sum(score >= threshold for score in scores)
        print(
            f"{label:<9} {len(scores):>7d} {statistics.fmean(scores):>9.3f} "
            f"{statistics.median(scores):>9.3f} {min(scores):>9.3f} "
            f"{max(scores):>9.3f} {above:>6d} ({above / len(scores):>5.1%})"
        )


def plot_distribution(
    path: Path,
    values: list[PocketValue],
    bins: int,
    threshold: float,
    dpi: int,
    y_scale: str,
) -> None:
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise RuntimeError(
            "Se requiere matplotlib. Instalalo con: python -m pip install matplotlib"
        ) from exc

    colors = {"apo": "#2563eb", "holo": "#dc2626", "otro": "#64748b"}
    present_states = [
        state for state in ("apo", "holo", "otro") if any(v.state == state for v in values)
    ]
    fig, ax = plt.subplots(figsize=(9, 5.5))
    bin_edges = [index / bins for index in range(bins + 1)]
    for state in present_states:
        scores = [v.druggability_score for v in values if v.state == state]
        ax.hist(
            scores,
            bins=bin_edges,
            alpha=0.48,
            color=colors[state],
            edgecolor="white",
            linewidth=0.6,
            label=f"{state} (n={len(scores)})",
        )

    ax.axvline(
        threshold,
        color="#111827",
        linestyle="--",
        linewidth=1.5,
        label=f"umbral = {threshold:g}",
    )
    ax.set(
        title="Distribucion de druggability en pockets de fpocket",
        xlabel="Druggability Score",
        ylabel=f"Numero de pockets{' (escala log)' if y_scale == 'log' else ''}",
        xlim=(0, 1),
    )
    ax.set_yscale(y_scale)
    ax.grid(axis="y", alpha=0.2)
    ax.legend(frameon=False)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def positive_int(raw: str) -> int:
    value = int(raw)
    if value <= 0:
        raise argparse.ArgumentTypeError("debe ser un entero positivo")
    return value


def unit_float(raw: str) -> float:
    value = float(raw)
    if not 0.0 <= value <= 1.0:
        raise argparse.ArgumentTypeError("debe estar entre 0 y 1")
    return value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Extrae Druggability Score de archivos *_info.txt de fpocket y "
            "grafica su distribucion separando resultados apo y holo."
        )
    )
    parser.add_argument(
        "resultados",
        nargs="?",
        type=Path,
        default=Path("resultados-fpocket"),
        help="archivo *_info.txt o directorio de resultados (default: resultados-fpocket)",
    )
    parser.add_argument(
        "--salida",
        type=Path,
        default=Path("distribucion_druggability.png"),
        help="imagen PNG de salida (default: distribucion_druggability.png)",
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=Path("valores_druggability.csv"),
        help="tabla CSV con los valores extraidos (default: valores_druggability.csv)",
    )
    parser.add_argument("--bins", type=positive_int, default=20, help="numero de intervalos (default: 20)")
    parser.add_argument(
        "--estado",
        choices=("ambos", "apo", "holo", "otro"),
        default="ambos",
        help="estado que se incluye (default: ambos)",
    )
    parser.add_argument(
        "--sistema",
        help="incluye solo sistemas cuyo nombre contenga este texto",
    )
    parser.add_argument(
        "--umbral",
        type=unit_float,
        default=0.2,
        help="linea de referencia y corte del resumen (default: 0.2)",
    )
    parser.add_argument(
        "--escala-y",
        choices=("log", "linear"),
        default="log",
        help="escala del eje de conteos (default: log)",
    )
    parser.add_argument("--dpi", type=positive_int, default=180, help="resolucion del PNG (default: 180)")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    try:
        root = args.resultados.resolve()
        values = filter_values(discover_values(root), args.estado, args.sistema)
        write_csv(args.csv, values, root if root.is_dir() else root.parent)
        plot_distribution(
            args.salida,
            values,
            args.bins,
            args.umbral,
            args.dpi,
            args.escala_y,
        )
        describe(values, args.umbral)
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    print(f"\nPNG: {args.salida.resolve()}")
    print(f"CSV: {args.csv.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
