#!/usr/bin/env python3
"""Procesa sistemas con concurrencia limitada, CSV y checkpoints transaccionales."""
from __future__ import annotations

import argparse
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import sqlite3
import subprocess
import sys
import time

from leer_manifest_sistemas import load_manifest
from crear_reporte_no_procesados import original_input_problems, interaction_problems
from crear_dashboard_resumen_sistemas import (
    SYSTEM_SUMMARY_FIELDS,
    read_summary,
    system_classification_fields,
    system_panel_html,
    write_dashboard,
)
from calcular_volumenes_p2rank import volume_change_percent, volume_fold_change

SCRIPT_DIR = Path(__file__).resolve().parent
TABLES = (
    "resumen_sistemas_clasificacion.csv",
    "resumen_pockets_docking_todos.csv",
    "hallazgos_p2rank_docking_por_sistema.csv",
)


def fingerprint(case: Path, options: dict) -> str:
    # Stat only the inputs consumed by this pipeline; never scan docking maps.
    paths = [case / name for name in ("apo_aligned.pdb", "holo_protein.pdb")]
    for state in ("dock_apo", "redock_holo"):
        paths.extend(case / state / name for name in
                     ("receptor.pdb", "receptor.gpf", "ligand.pdb", "ligand_base.pdbqt", "ligand.dlg"))
    paths.extend(p for p in case.glob("*.pdb") if not p.name.startswith(("apo_", "holo_")))
    entries = []
    for path in sorted(set(paths)):
        try:
            stat = path.stat()
            entries.append((str(path.resolve()), stat.st_size, stat.st_mtime_ns))
        except FileNotFoundError:
            entries.append((str(path), None, None))
    return hashlib.sha256(json.dumps([str(case), options, entries], sort_keys=True).encode()).hexdigest()


def connect(path: Path) -> sqlite3.Connection:
    db = sqlite3.connect(path)
    db.execute("PRAGMA synchronous=FULL")
    db.execute("CREATE TABLE IF NOT EXISTS cases "
               "(name TEXT PRIMARY KEY, fingerprint TEXT NOT NULL, status TEXT NOT NULL, "
               "payload TEXT, error TEXT)")
    db.commit()
    return db


def read_results(work: Path, case_name: str) -> dict:
    problems = interaction_problems(work, case_name)
    if problems:
        raise ValueError("; ".join(problems))
    payload = {}
    for name in TABLES:
        with (work / name).open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            rows = list(reader)
            if not reader.fieldnames or not rows or any(row.get("system") != case_name for row in rows):
                raise ValueError(f"Resultado incompleto o ajeno al sistema: {name}")
            payload[name] = {"fields": reader.fieldnames, "rows": rows}
    if len(payload[TABLES[0]]["rows"]) != 1:
        raise ValueError("Se esperaba una clasificación por sistema")
    rows = read_summary(work / case_name / "resumen_pockets_docking.csv")
    payload["dashboard_rows"] = rows
    first = rows[0]
    probability = float(payload[TABLES[0]]["rows"][0]["p2rank_probability_cutoff"])
    payload["dashboard_panel"] = system_panel_html(
        case_name, rows, work / "resultados-interactions", probability,
        str(first["localization_metric"]),
    )
    return payload


def export_results(db: sqlite3.Connection, output: Path) -> None:
    # Streaming export: constant memory, atomic replacement, SQLite is authoritative.
    for name in TABLES:
        temporary = output / ("." + name + ".tmp")
        writer = None
        with temporary.open("w", newline="", encoding="utf-8") as handle:
            for (serialized,) in db.execute("SELECT payload FROM cases WHERE status='completed' ORDER BY name"):
                payload = json.loads(serialized)
                table = payload[name]
                if name == TABLES[0]:
                    fields = SYSTEM_SUMMARY_FIELDS
                else:
                    fields = list(table["fields"])
                if name == TABLES[1]:
                    for field in ("p2rank_volume_change_percent", "p2rank_volume_fold_change"):
                        if field not in fields:
                            fields.append(field)
                if writer is None:
                    writer = csv.DictWriter(handle, fieldnames=fields,
                                            extrasaction="ignore" if name == TABLES[0] else "raise")
                    writer.writeheader()
                for row in table["rows"]:
                    row = dict(row)
                    if name == TABLES[0]:
                        row.update(system_classification_fields(payload["dashboard_rows"]))
                    if name == TABLES[1]:
                        apo_volume = row.get("apo_selected_point_hull_volume_A3")
                        holo_volume = row.get("holo_selected_point_hull_volume_A3")
                        percent = volume_change_percent(apo_volume, holo_volume)
                        fold = volume_fold_change(apo_volume, holo_volume)
                        row["p2rank_volume_change_percent"] = "" if percent is None else f"{percent:.6f}"
                        row["p2rank_volume_fold_change"] = "" if fold is None else f"{fold:.6f}"
                    writer.writerow(row)
        os.replace(temporary, output / name)
    temporary = output / ".sistemas_no_procesados.csv.tmp"
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["system", "status", "reason"])
        writer.writerows(db.execute("SELECT name,status,error FROM cases WHERE status!='completed' ORDER BY name"))
    os.replace(temporary, output / "sistemas_no_procesados.csv")


def stop(_signum, _frame):
    raise KeyboardInterrupt


def export_dashboard(db: sqlite3.Connection, output: Path, args) -> None:
    grouped = {}
    for name, serialized in db.execute("SELECT name,payload FROM cases WHERE status='completed' ORDER BY name"):
        grouped[name] = json.loads(serialized)["dashboard_rows"]
    panels = (json.loads(payload)["dashboard_panel"] for (payload,) in
              db.execute("SELECT payload FROM cases WHERE status='completed' ORDER BY name"))
    temporary = output / ".dashboard_resumen_sistemas.html.tmp"
    write_dashboard(temporary, grouped, output / "resultados-interactions",
                    args.min_probability, args.p2rank_distance_metric,
                    args.p2rank_distance_cutoff, system_panels=panels)
    os.replace(temporary, output / "dashboard_resumen_sistemas.html")


def repair_interrupted_outputs(work: Path, name: str) -> None:
    # Remove only incomplete generated directories in this private workspace.
    # Original docking folders are symlinked elsewhere and never traversed here.
    for state in ("apo", "holo"):
        directory = work / "resultados-p2rank" / name / state
        markers = (directory / f"{state}_target.pdb_predictions.csv",
                   directory / "visualizations/data" / f"{state}_target.pdb_points.pdb.gz")
        if directory.exists() and not all(p.is_file() and p.stat().st_size for p in markers):
            shutil.rmtree(directory)
    base = work / "resultados-interactions" / name
    for state in ("crystal", "apo", "holo"):
        suffix = "crystal_ligand" if state == "crystal" else "best_rmsd_pose"
        directory = base / state / ("receptor_" + suffix)
        tables = list(directory.glob("Interaction_*_true.csv"))
        summary = directory / "summary.csv"
        if directory.exists() and not (summary.is_file() and summary.stat().st_size
                                        and any(p.stat().st_size for p in tables)):
            shutil.rmtree(directory)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--input", "--root", type=Path)
    source.add_argument("--manifest", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--compact", action="store_true")
    parser.add_argument("--min-probability", "--p2rank-probability-cutoff", type=float, default=0.7)
    parser.add_argument("--p2rank-distance-metric", choices=("dca", "dcc", "dcc_real"), default="dca")
    parser.add_argument("--p2rank-distance-cutoff", "--p2rank-dca-cutoff", type=float, default=4.0)
    parser.add_argument("--threads", "--hilos", type=int)
    parser.add_argument("--workers", type=int, default=1,
                        help="Sistemas simultáneos (default: 1). Cada uno usa hasta --threads hilos.")
    parser.add_argument("--no-dlg-cache", action="store_true",
                        help="Desactiva la caché temporal de lecturas DLG (activa por defecto).")
    parser.add_argument("--refresh-report", action="store_true",
                        help="Regenera CSV y dashboard desde SQLite, sin recalcular sistemas ni requerir entradas.")
    args = parser.parse_args(argv)
    if not args.refresh_report and not (args.input or args.manifest):
        parser.error("Debe indicar --input o --manifest")
    if not 0 <= args.min_probability <= 1 or not 0 < args.p2rank_distance_cutoff < float("inf"):
        parser.error("Umbrales inválidos")
    if args.threads is not None and args.threads < 1:
        parser.error("--threads debe ser positivo")
    if args.workers < 1:
        parser.error("--workers debe ser positivo")
    if args.workers > 1 and args.threads is None:
        args.threads = 1
    if args.input:
        root = args.input.expanduser().resolve()
        if not root.is_dir():
            parser.error(f"No existe {root}")
        cases = [p.resolve() for p in root.glob("Clu*_Apo*_Holo*") if p.is_dir()]
    elif args.manifest:
        cases = load_manifest(args.manifest.expanduser().resolve())
    else:
        cases = []
    if (not cases and not args.refresh_report) or len({p.name for p in cases}) != len(cases):
        parser.error("Selección vacía o nombres de sistemas duplicados")
    output = args.output.expanduser().resolve()
    if args.refresh_report and not (output / "progreso.sqlite3").is_file():
        parser.error("No existe progreso.sqlite3 en esa salida")
    if (args.input and output == root) or any(output == p or p in output.parents for p in cases):
        parser.error("La salida debe estar fuera de los sistemas originales y ser distinta de la entrada")
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".pipeline_compacto.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error("Ya hay una corrida compacta usando esta salida")
        return run(args, cases, output)


def launch_case(args, case: Path, work: Path, stamp: str, log_path: Path):
    problems = original_input_problems(case)
    if problems:
        raise ValueError("; ".join(problems))
    identity = work / ".fingerprint"
    if work.exists() and (not identity.exists() or identity.read_text() != stamp):
        shutil.rmtree(work)
    work.mkdir(exist_ok=True)
    identity.write_text(stamp)
    repair_interrupted_outputs(work, case.name)
    manifest = work / "sistema.tsv"
    manifest.write_text(f"system_path\n{case}\n")
    command = ["bash", str(SCRIPT_DIR / "pipeline_completo.sh"),
               "--manifest", str(manifest), "--output", str(work),
               "--min-probability", str(args.min_probability),
               "--p2rank-distance-metric", args.p2rank_distance_metric,
               "--p2rank-distance-cutoff", str(args.p2rank_distance_cutoff)]
    if args.threads:
        command.extend(["--threads", str(args.threads)])
    env = dict(os.environ, PIPELINE_CSV_ONLY="1")
    env.pop("PIPELINE_DLG_CACHE", None)
    if not args.no_dlg_cache:
        env["PIPELINE_DLG_CACHE"] = str(work / ".dlg-cache")
    log = log_path.open("w")
    try:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                   env=env, start_new_session=True)
    except BaseException:
        log.close()
        raise
    return process, log


def record_failure(db, case: Path, work: Path, error) -> None:
    with db:
        db.execute("UPDATE cases SET status='failed',error=? WHERE name=?", (str(error), case.name))
    print(f"[falló] {case.name}: {error}", file=sys.stderr, flush=True)
    if work.exists():
        shutil.rmtree(work)


def terminate_workers(active) -> None:
    # Signal every process group before waiting; grace period is shared by all.
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    for process, *_ in active.values():
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    deadline = time.monotonic() + 10
    for process, log, *_ in active.values():
        try:
            process.wait(timeout=max(0, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            pass
        # A wrapper can exit before its scientific child; terminate remaining children too.
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait()
        log.close()
    active.clear()


def run(args, cases: list[Path], output: Path) -> int:
    options = {"probability": args.min_probability, "metric": args.p2rank_distance_metric,
               "distance": args.p2rank_distance_cutoff,
               "code": hashlib.sha256(b"".join(p.read_bytes() for p in sorted(SCRIPT_DIR.iterdir())
                                              if p.suffix in (".py", ".sh", ".groovy"))).hexdigest()}
    compatible_path = SCRIPT_DIR / "fingerprints_compatibles.json"
    compatibility = json.loads(compatible_path.read_text()) if compatible_path.is_file() else {}
    compatible_codes = (compatibility.get("compatible_code_hashes", [])
                        if compatibility.get("valid_for_code_hash") == options["code"] else [])
    db = connect(output / "progreso.sqlite3")
    old_names = {row[0] for row in db.execute("SELECT name FROM cases")}
    if cases and old_names - {case.name for case in cases}:
        db.close()
        raise ValueError("La salida contiene sistemas fuera de la selección. Use otra salida "
                         "o incluya los sistemas anteriores para conservar el consolidado.")
    if args.refresh_report:
        try:
            settings = set()
            for (serialized,) in db.execute("SELECT payload FROM cases WHERE status='completed'"):
                row = json.loads(serialized)[TABLES[0]]["rows"][0]
                settings.add((float(row.get("p2rank_probability_cutoff", args.min_probability)),
                              row.get("localization_metric", args.p2rank_distance_metric),
                              float(row.get("localization_cutoff_A", args.p2rank_distance_cutoff))))
            if len(settings) > 1:
                raise ValueError("Los checkpoints tienen parámetros distintos; no se puede generar un reporte uniforme")
            if settings:
                args.min_probability, args.p2rank_distance_metric, args.p2rank_distance_cutoff = settings.pop()
            export_results(db, output)
            export_dashboard(db, output, args)
            print("CSV y dashboard actualizados desde SQLite; no se recalculó ningún sistema.")
        finally:
            db.close()
        return 0
    work_root = output / ".compact-work"
    work_root.mkdir(exist_ok=True)
    signal.signal(signal.SIGTERM, stop)
    status = output / "pipeline_todos.status"
    status.write_text("running\n")
    result = 0
    active = {}
    try:
        # Register all pending systems so an interruption also reports untouched ones.
        with db:
            for case in cases:
                stamp = fingerprint(case, options)
                previous = db.execute("SELECT fingerprint FROM cases WHERE name=?", (case.name,)).fetchone()
                # Explicitly validated implementation-only upgrades can reuse old
                # checkpoints; inputs and scientific settings must still match.
                accepted = {stamp, *(fingerprint(case, dict(options, code=code))
                                     for code in compatible_codes)}
                if previous is None or previous[0] not in accepted:
                    db.execute("INSERT OR REPLACE INTO cases VALUES (?,?, 'pending',NULL,NULL)", (case.name, stamp))
        pending = iter(enumerate(cases, 1))
        exhausted = False
        while active or not exhausted:
            # Start at most one subprocess per slot. Only this parent writes SQLite.
            while not exhausted and len(active) < args.workers:
                try:
                    index, case = next(pending)
                except StopIteration:
                    exhausted = True
                    break
                stamp, state = db.execute("SELECT fingerprint,status FROM cases WHERE name=?", (case.name,)).fetchone()
                work = work_root / case.name
                if state == "completed":
                    if work.exists():
                        shutil.rmtree(work)
                    print(f"[{index}/{len(cases)}] [ya terminado] {case.name}", flush=True)
                    continue
                slot = next(number for number in range(1, args.workers + 1) if number not in active)
                log_path = output / ("ultimo_sistema.log" if args.workers == 1 else f"worker_{slot}.log")
                try:
                    process, log = launch_case(args, case, work, stamp, log_path)
                    active[slot] = (process, log, case, work, log_path)
                    print(f"[{index}/{len(cases)}] [worker {slot}] {case.name}", flush=True)
                except (ValueError, OSError) as exc:
                    record_failure(db, case, work, exc)
                    result = 1
            finished = [slot for slot, (process, *_) in active.items() if process.poll() is not None]
            for slot in finished:
                process, log, case, work, log_path = active.pop(slot)
                log.close()
                try:
                    if process.returncode:
                        raise ValueError(f"Pipeline terminó con código {process.returncode}; ver {log_path.name}")
                    payload = read_results(work, case.name)
                    with db:
                        db.execute("UPDATE cases SET status='completed',payload=?,error=NULL WHERE name=?",
                                   (json.dumps(payload), case.name))
                    # Commit before cleanup; other workers cannot touch this workspace.
                    shutil.rmtree(work)
                    print(f"[terminado] {case.name}", flush=True)
                except (ValueError, OSError) as exc:
                    record_failure(db, case, work, exc)
                    result = 1
            if active and not finished:
                time.sleep(0.1)
        status.write_text("completed\n" if result == 0 else "completed_with_failures\n")
    except KeyboardInterrupt:
        terminate_workers(active)
        status.write_text("interrupted:130\n")
        print("Interrumpido. Vuelva a ejecutar el mismo comando para continuar.", flush=True)
        result = 130
    finally:
        try:
            if active:
                terminate_workers(active)
            export_results(db, output)
            export_dashboard(db, output, args)
        finally:
            db.close()
    return result


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, sqlite3.Error) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
