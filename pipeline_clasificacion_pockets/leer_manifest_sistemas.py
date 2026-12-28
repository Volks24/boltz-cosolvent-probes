#!/usr/bin/env python3
"""Lee y valida manifests TSV con rutas de sistemas del pipeline."""

from __future__ import annotations

import argparse
import csv
import fnmatch
from pathlib import Path


HEADERS = {"system_path", "path", "ruta", "ruta_sistema"}


class ManifestError(ValueError):
    pass


def load_manifest(manifest: Path) -> list[Path]:
    manifest = manifest.expanduser().resolve()
    if not manifest.is_file():
        raise ManifestError(f"no existe el manifest: {manifest}")

    systems: list[Path] = []
    seen_paths: set[Path] = set()
    seen_names: dict[str, Path] = {}
    first_record = True

    with manifest.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.reader(handle, delimiter="\t")
        for line_number, row in enumerate(reader, start=1):
            if not row or not any(cell.strip() for cell in row):
                continue
            first = row[0].strip()
            if first.startswith("#"):
                continue
            if first_record and first.lower() in HEADERS:
                if any(cell.strip() for cell in row[1:]):
                    raise ManifestError(
                        f"línea {line_number}: el manifest debe tener una sola columna"
                    )
                first_record = False
                continue
            first_record = False
            if any(cell.strip() for cell in row[1:]):
                raise ManifestError(
                    f"línea {line_number}: el manifest debe tener una sola columna"
                )
            if not first:
                raise ManifestError(f"línea {line_number}: ruta vacía")

            system = Path(first).expanduser()
            if not system.is_absolute():
                system = manifest.parent / system
            system = system.resolve()
            if not system.is_dir():
                raise ManifestError(
                    f"línea {line_number}: no existe la carpeta del sistema: {system}"
                )
            if not fnmatch.fnmatchcase(system.name, "Clu*_Apo*_Holo*"):
                raise ManifestError(
                    f"línea {line_number}: nombre de sistema incompatible: {system.name}"
                )
            if system in seen_paths:
                raise ManifestError(
                    f"línea {line_number}: sistema repetido: {system}"
                )
            if system.name in seen_names:
                raise ManifestError(
                    "dos rutas usan el mismo nombre de sistema y colisionarían en el "
                    f"output: {seen_names[system.name]} y {system}"
                )
            seen_paths.add(system)
            seen_names[system.name] = system
            systems.append(system)

    if not systems:
        raise ManifestError(f"el manifest no contiene sistemas: {manifest}")
    return systems


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Valida un manifest TSV y devuelve las rutas de sus sistemas."
    )
    parser.add_argument("--manifest", required=True, type=Path)
    args = parser.parse_args()
    try:
        systems = load_manifest(args.manifest)
    except ManifestError as error:
        parser.error(str(error))
    for system in systems:
        print(system)


if __name__ == "__main__":
    main()
