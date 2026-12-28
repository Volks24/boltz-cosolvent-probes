#!/usr/bin/env python3
"""Copia la configuración de Interactions Search omitiendo sólo visualizaciones."""
from __future__ import annotations

import argparse
from pathlib import Path

import yaml


def prepare_config(source: Path, output: Path) -> None:
    config = yaml.safe_load(source.read_text(encoding="utf-8"))
    if not isinstance(config, dict) or not isinstance(config.get("options"), dict):
        raise ValueError("La configuración debe contener un mapa options")
    for option in ("ligand_plot", "vmd_output", "volume_plot"):
        config["options"][option] = "No"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(yaml.safe_dump(config, allow_unicode=True, sort_keys=False), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    source, output = args.input.resolve(), args.output.resolve()
    if source == output:
        parser.error("La configuración original y la copia deben ser archivos diferentes")
    try:
        prepare_config(source, output)
    except (OSError, ValueError, yaml.YAMLError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
