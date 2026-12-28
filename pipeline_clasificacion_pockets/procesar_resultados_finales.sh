#!/usr/bin/env bash

set -Eeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
INVOCATION_DIR="$PWD"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
MIN_PROBABILITY="0.7"
P2RANK_DISTANCE_METRIC="dca"
P2RANK_DISTANCE_CUTOFF="4.0"
POCKET_SPATIAL_CUTOFF="4.0"
POSE_SELECTION="best-rmsd"
FORCE=1
SKIP_MISSING=0
DRY_RUN=0
export PYTHON_BIN="${PYTHON_BIN:-python}"
P2RANK_BIN="${P2RANK_BIN:-/home/lorenzo/Escritorio/lucai/proteomica/p2rank_2.5.1/prank}"
SAS_THREADS=1
declare -a REQUESTED_CASES=()

usage() {
    cat <<'EOF'
Uso:
  ./procesar_resultados_finales.sh [opciones]

Procesa todos los sistemas y genera comparaciones, tablas y dashboards.

Opciones:
  --root DIR                 Carpeta que contiene los sistemas y resultados.
  --case NOMBRE              Procesa sólo un sistema; se puede repetir.
  --min-probability VALOR    Confianza P2Rank mínima. Por defecto: 0.7.
  --p2rank-probability-cutoff VALOR  Alias explícito de --min-probability.
  --p2rank-distance-metric M   Distancia P2Rank: dca, dcc o dcc_real. Por defecto: dca.
  --p2rank-distance-cutoff Å  Umbral de la distancia elegida. Por defecto: 4.0.
  --p2rank-dca-cutoff Å      Alias compatible del umbral de distancia.
  --pocket-spatial-cutoff Å  Cutoff atómico APO–HOLO. Por defecto: 4.0.
  --pose-selection MODO      best-rmsd, closest, best-energy o all.
  --reuse                    Conserva comparaciones existentes.
  --p2rank-bin RUTA          P2Rank 2.5.1 para exportar puntos SAS exactos faltantes.
  --threads N               Threads para la exportación SAS. Por defecto: 1.
  --skip-missing             Omite sistemas con entradas incompletas.
  --dry-run                  Valida y muestra la etapa de comparaciones.
  -h, --help                 Muestra esta ayuda.

Las comparaciones P2Rank se recalculan por defecto.
EOF
}

while (($#)); do
    case "$1" in
        --root) ROOT_DIR="$2"; shift 2 ;;
        --case) REQUESTED_CASES+=("$2"); shift 2 ;;
        --min-probability|--p2rank-probability-cutoff) MIN_PROBABILITY="$2"; shift 2 ;;
        --p2rank-distance-metric) P2RANK_DISTANCE_METRIC="$2"; shift 2 ;;
        --p2rank-distance-cutoff|--p2rank-dca-cutoff) P2RANK_DISTANCE_CUTOFF="$2"; shift 2 ;;
        --pocket-spatial-cutoff) POCKET_SPATIAL_CUTOFF="$2"; shift 2 ;;
        --pose-selection) POSE_SELECTION="$2"; shift 2 ;;
        --reuse) FORCE=0; shift ;;
        --p2rank-bin) P2RANK_BIN="$2"; shift 2 ;;
        --threads) SAS_THREADS="$2"; shift 2 ;;
        --skip-missing) SKIP_MISSING=1; shift ;;
        --dry-run) DRY_RUN=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "ERROR: opción desconocida: $1" >&2; usage >&2; exit 2 ;;
    esac
done

ROOT_DIR="$(cd "$ROOT_DIR" && pwd)"

# Check the interpreter before starting any exports or rewriting results.
if ! "$PYTHON_BIN" -c 'import sys; import scipy; import plotly; print("Python del pipeline:", sys.executable)'; then
    echo "ERROR: el Python seleccionado no tiene scipy/plotly. Active pockets y compruebe:" >&2
    echo '  python -c "import sys, scipy, plotly; print(sys.executable)"' >&2
    echo 'Puede fijarlo explícitamente: PYTHON_BIN="$(command -v python)" ./procesar_resultados_finales.sh ...' >&2
    exit 1
fi

comparison_command=(
    "$SCRIPT_DIR/ejecutar_comparaciones_docking.sh"
    --root "$ROOT_DIR"
    --program p2rank
    --state both
    --p2rank-distance-metric "$P2RANK_DISTANCE_METRIC"
    --p2rank-distance-cutoff "$P2RANK_DISTANCE_CUTOFF"
    --pose-selection "$POSE_SELECTION"
)
if [[ -n "$MIN_PROBABILITY" ]]; then
    comparison_command+=(--min-probability "$MIN_PROBABILITY")
fi
if [[ "$FORCE" -eq 1 ]]; then
    comparison_command+=(--force)
fi
if [[ "$SKIP_MISSING" -eq 1 ]]; then
    comparison_command+=(--skip-missing)
fi
if [[ "$DRY_RUN" -eq 1 ]]; then
    comparison_command+=(--dry-run)
fi
for case_name in "${REQUESTED_CASES[@]}"; do
    comparison_command+=(--case "$case_name")
done

"${comparison_command[@]}"

declare -a CASE_DIRS=()
if ((${#REQUESTED_CASES[@]})); then
    for requested in "${REQUESTED_CASES[@]}"; do
        requested_path="$requested"
        if [[ "$requested_path" == /* ]]; then
            :
        elif [[ "$requested_path" == */* ]]; then
            requested_path="$INVOCATION_DIR/$requested_path"
        else
            requested_path="$ROOT_DIR/$requested_path"
        fi
        CASE_DIRS+=("$(cd "$requested_path" && pwd)")
    done
else
    while IFS= read -r case_dir; do
        CASE_DIRS+=("$case_dir")
    done < <(find "$ROOT_DIR" -mindepth 1 -maxdepth 1 -type d \
        -name 'Clu*_Apo*_Holo*' -print | sort)
fi

if [[ "$DRY_RUN" -eq 1 ]]; then
    echo
    echo "Después de las comparaciones se generarían ${#CASE_DIRS[@]} dashboards individuales y el dashboard global."
    exit 0
fi

# Compact orchestration supplies one isolated system per worker. Reuse Python
# imports for SAS validation, volumes, summaries, classification and findings.
if [[ "${PIPELINE_CSV_ONLY:-0}" == "1" && "${#CASE_DIRS[@]}" -eq 1 ]]; then
    exec "$PYTHON_BIN" "$SCRIPT_DIR/procesar_caso_compacto.py" \
        --root "$ROOT_DIR" --case "$(basename "${CASE_DIRS[0]}")" \
        --p2rank-bin "$P2RANK_BIN" --threads "$SAS_THREADS" \
        --min-probability "$MIN_PROBABILITY" \
        --p2rank-distance-metric "$P2RANK_DISTANCE_METRIC" \
        --p2rank-distance-cutoff "$P2RANK_DISTANCE_CUTOFF" \
        --pocket-spatial-cutoff "$POCKET_SPATIAL_CUTOFF"
fi

declare -a COMPLETED_CASES=()
for case_dir in "${CASE_DIRS[@]}"; do
    case_name="$(basename "$case_dir")"
    missing=0
    for state in apo holo; do
        if [[ ! -s "$case_dir/comparacion_p2rank_docking_${state}.csv" ]]; then
            missing=1
        fi
    done
    if [[ "$missing" -eq 1 ]]; then
        if [[ "$SKIP_MISSING" -eq 1 ]]; then
            echo "[dashboard omitido] $case_name: faltan comparaciones" >&2
            continue
        fi
        echo "ERROR: faltan comparaciones para crear el dashboard de $case_name" >&2
        exit 1
    fi
    # Existing predictions are preserved; SAS are exported only after validation.
    sas_failed=0
    for state in apo holo; do
        if ! "$PYTHON_BIN" "$SCRIPT_DIR/exportar_sas_p2rank.py" \
            --target "$case_dir/${state}_target.pdb" \
            --output-dir "$ROOT_DIR/resultados-p2rank/$case_name/$state" \
            --p2rank-bin "$P2RANK_BIN" --threads "$SAS_THREADS"; then
            sas_failed=1
            break
        fi
    done
    if [[ "$sas_failed" -eq 1 ]]; then
        if [[ "$SKIP_MISSING" -eq 1 ]]; then
            echo "[dashboard omitido] $case_name: no se pudieron exportar SAS exactos" >&2
            continue
        fi
        exit 1
    fi
    if ! "$PYTHON_BIN" "$SCRIPT_DIR/crear_dashboard_pockets.py" \
        --root "$ROOT_DIR" --case "$case_name" --write-volume-tables \
        --p2rank-distance-metric "$P2RANK_DISTANCE_METRIC" \
        --p2rank-distance-cutoff "$P2RANK_DISTANCE_CUTOFF" \
        --p2rank-probability-cutoff "$MIN_PROBABILITY" \
        --pocket-spatial-cutoff "$POCKET_SPATIAL_CUTOFF"; then
        if [[ "$SKIP_MISSING" -eq 1 ]]; then
            echo "[dashboard omitido] $case_name: error al generarlo" >&2
            continue
        fi
        exit 1
    fi
    COMPLETED_CASES+=("$case_name")
done

if ((${#COMPLETED_CASES[@]} == 0)); then
    echo "ERROR: no se pudo completar ningún sistema." >&2
    exit 1
fi

summary_command=(
    "$PYTHON_BIN" "$SCRIPT_DIR/crear_dashboard_resumen_sistemas.py"
    --root "$ROOT_DIR"
    --p2rank-probability-cutoff "$MIN_PROBABILITY"
    --p2rank-distance-metric "$P2RANK_DISTANCE_METRIC"
    --p2rank-distance-cutoff "$P2RANK_DISTANCE_CUTOFF"
)
for case_name in "${COMPLETED_CASES[@]}"; do
    summary_command+=(--case "$case_name")
done
"${summary_command[@]}"

findings_command=(
    "$PYTHON_BIN" "$SCRIPT_DIR/crear_tabla_hallazgos_tres_metodos.py"
    --root "$ROOT_DIR"
    --p2rank-distance-metric "$P2RANK_DISTANCE_METRIC"
    --p2rank-distance-cutoff "$P2RANK_DISTANCE_CUTOFF"
    --docking-rmsd-cutoff 2.0
)
for case_name in "${COMPLETED_CASES[@]}"; do
    findings_command+=(--case "$case_name")
done
"${findings_command[@]}"

echo
echo "Proceso final terminado: ${#COMPLETED_CASES[@]} sistemas."
echo "Tabla global: $ROOT_DIR/resumen_pockets_docking_todos.csv"
echo "Resumen por sistema: $ROOT_DIR/resumen_sistemas_clasificacion.csv"
if [[ "${PIPELINE_CSV_ONLY:-0}" != "1" ]]; then
    echo "Dashboard global: $ROOT_DIR/dashboard_resumen_sistemas.html"
fi
echo "Tabla de hallazgos: $ROOT_DIR/hallazgos_p2rank_docking_por_sistema.csv"
