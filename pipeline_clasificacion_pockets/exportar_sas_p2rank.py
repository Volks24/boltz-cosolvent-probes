#!/usr/bin/env python3
"""Exporta SAS exactos con la API de P2Rank 2.5.1 sin modificar su instalación."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

from calcular_volumenes_p2rank import normalized_csv_rows


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_predictions(expected: Path, actual: Path) -> None:
    if normalized_csv_rows(expected) != normalized_csv_rows(actual):
        raise ValueError(
            'La predicción recalculada no coincide con la existente. No se reemplazan '
            'predicciones ni se publica el SAS exacto; compruebe target, versión, modelo y configuración.'
        )


def export_sas(target: Path, output: Path, p2rank_bin: Path, threads: int, java: str) -> None:
    install = p2rank_bin.resolve().parent
    jar = install / 'bin/p2rank.jar'
    if not jar.is_file():
        raise ValueError(f'No se encuentra {jar}')
    predictions = output / f'{target.name}_predictions.csv'
    exact = output / f'{target.name}_sas_exact.csv'
    metadata = output / f'{target.name}_sas_exact.json'
    if exact.is_file() and metadata.is_file() and predictions.is_file():
        recorded = json.loads(metadata.read_text())
        if all(recorded.get(key) == file_hash(path) for key, path in (
            ('target_sha256', target), ('predictions_sha256', predictions),
            ('sas_sha256', exact), ('p2rank_jar_sha256', jar),
        )):
            print(f'[SAS exacto: existe y validado] {exact}')
            return
    if predictions.exists():
        mode = 'existing'
    elif output.exists():
        raise ValueError(f'Resultado incompleto existente: {output}; no se sobrescribe')
    else:
        mode = 'new'
    java_command = shutil.which(java)
    if not java_command:
        raise ValueError('No se encuentra Java. Use --java o configure JAVA_HOME (Java 17–23).')
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.sas-exact-', dir=output.parent) as temporary:
        stage = Path(temporary)
        # New predictions and exact SAS are produced from the same in-memory prediction.
        subprocess.run([
            java_command, '-cp', f'{jar}{os.pathsep}{install / "bin/lib/*"}',
            'groovy.ui.GroovyMain', str(Path(__file__).with_suffix('.groovy')),
            str(install), str(target), str(stage), mode, str(threads), '3.5',
        ], check=True)
        generated_predictions = stage / ('exact_predictions.csv')
        if mode == 'existing':
            validate_predictions(predictions, generated_predictions)
        else:
            validate_predictions(stage / predictions.name, generated_predictions)
        # Validate counts, memberships and finite coordinates before publishing.
        from calcular_volumenes_p2rank import read_exact_sas_csv
        read_exact_sas_csv(stage / 'exact_sas.csv', normalized_csv_rows(generated_predictions))
        if mode == 'new':
            shutil.copytree(stage, output, ignore=shutil.ignore_patterns('exact_sas.csv', 'exact_predictions.csv'))
        staged_exact = stage / 'exact_sas.csv'
        data = {
            'format_version': 1, 'p2rank_version': '2.5.1',
            'method': 'p2rank_internal_sas', 'extended_pocket_cutoff_A': 3.5,
            'target_sha256': file_hash(target), 'predictions_sha256': file_hash(predictions),
            'sas_sha256': file_hash(staged_exact), 'p2rank_jar_sha256': file_hash(jar),
        }
        staged_metadata = stage / 'exact_sas.json'
        staged_metadata.write_text(json.dumps(data, indent=2) + '\n', encoding='utf-8')
        os.replace(staged_exact, exact)
        os.replace(staged_metadata, metadata)
    print(f'[SAS exacto: exportado] {exact}')


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--target', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--p2rank-bin', type=Path, required=True)
    parser.add_argument('--threads', type=int, default=1)
    parser.add_argument('--java', default=str(Path(os.environ['JAVA_HOME']) / 'bin/java')
                        if os.environ.get('JAVA_HOME') else 'java')
    args = parser.parse_args()
    if args.threads < 1:
        parser.error('--threads debe ser positivo')
    try:
        export_sas(args.target.resolve(), args.output_dir.resolve(), args.p2rank_bin,
                   args.threads, args.java)
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
