#!/usr/bin/env bash

set -Eeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPORT_SCRIPT="$SCRIPT_DIR/crear_reporte_no_procesados.py"
MANIFEST_READER="$SCRIPT_DIR/leer_manifest_sistemas.py"
INPUT=""
MANIFEST_INPUT=""
OUTPUT=""
MANIFEST_TMP=""
MIN_PROBABILITY="0.7"
P2RANK_DISTANCE_METRIC="dca"
P2RANK_DISTANCE_CUTOFF="4.0"
THREADS=""

usage() {
    cat <<'EOF'
Uso:
  bash pipeline_completo.sh --input DIR --output DIR
  bash pipeline_completo.sh --manifest MANIFEST.tsv --output DIR

Selección de sistemas (use exactamente una):
  --input DIR          Procesa todos los sistemas Clu*_Apo*_Holo* de DIR.
  --manifest ARCHIVO   Procesa únicamente las carpetas listadas en el TSV.
                       El TSV tiene una columna system_path; acepta rutas
                       absolutas o relativas a la carpeta del propio manifest.

Salida:
  --output DIR         Carpeta separada para todos los resultados.
  --compact            Conserva CSV, dashboard global y progreso SQLite; usa
                       temporales limitados y reanuda automáticamente.
  --workers N          Sistemas simultáneos en --compact (default: 1).
  --no-dlg-cache       Desactiva la caché temporal de DLG en --compact.
  --refresh-report     Con --compact, regenera CSV/dashboard desde SQLite
                       sin recalcular sistemas; sólo requiere --output.
  --min-probability N  Confianza mínima P2Rank entre 0 y 1 (default: 0.7).
  --p2rank-probability-cutoff N  Alias explícito de --min-probability.
  --p2rank-distance-metric M  Distancia: dca, dcc o dcc_real (default: dca).
  --p2rank-distance-cutoff Å  Umbral de esa distancia (default: 4.0).
  --threads N          Máximo de hilos de cómputo por proceso. Se pasa a
                       P2Rank y a las bibliotecas OpenMP/BLAS de Python.
                       Si se omite, cada herramienta usa su configuración.
  -h, --help           Muestra esta ayuda.

El wrapper crea en --output un workspace con enlaces simbólicos hacia las
entradas. No escribe resultados dentro de las carpetas originales. Los resultados
completos existentes en --output se reutilizan y los casos incompletos se omiten.
Al terminar se generan sistemas_no_procesados.csv y su resumen en --output.
EOF
}

# Show the complete help before validating inputs or loading compact dependencies.
for argument in "$@"; do
    if [[ "$argument" == "-h" || "$argument" == "--help" ]]; then
        usage
        exit 0
    fi
done

# Compact mode has its own bounded workspace and transactional checkpoints.
for argument in "$@"; do
    if [[ "$argument" == "--compact" ]]; then
        exec "${PYTHON_BIN:-/home/lorenzo/anaconda3/bin/python}" \
            "$SCRIPT_DIR/ejecutar_pipeline_compacto.py" "$@"
    fi
done

while (($#)); do
    case "$1" in
        --input)
            if (($# < 2)); then echo "ERROR: --input requiere una ruta." >&2; exit 2; fi
            INPUT="$2"
            shift 2
            ;;
        --manifest)
            if (($# < 2)); then echo "ERROR: --manifest requiere una ruta." >&2; exit 2; fi
            MANIFEST_INPUT="$2"
            shift 2
            ;;
        --output)
            if (($# < 2)); then echo "ERROR: --output requiere una ruta." >&2; exit 2; fi
            OUTPUT="$2"
            shift 2
            ;;
        --min-probability|--p2rank-probability-cutoff)
            if (($# < 2)); then echo "ERROR: el cutoff de probabilidad requiere un valor." >&2; exit 2; fi
            MIN_PROBABILITY="$2"
            shift 2
            ;;
        --p2rank-distance-metric)
            if (($# < 2)); then echo "ERROR: --p2rank-distance-metric requiere un valor." >&2; exit 2; fi
            P2RANK_DISTANCE_METRIC="$2"
            shift 2
            ;;
        --p2rank-distance-cutoff|--p2rank-dca-cutoff)
            if (($# < 2)); then echo "ERROR: --p2rank-distance-cutoff requiere un valor." >&2; exit 2; fi
            P2RANK_DISTANCE_CUTOFF="$2"
            shift 2
            ;;
        --threads|--hilos)
            if (($# < 2)); then echo "ERROR: --threads requiere un valor." >&2; exit 2; fi
            THREADS="$2"
            shift 2
            ;;
        --root)
            if (($# < 2)); then echo "ERROR: --root requiere una ruta." >&2; exit 2; fi
            echo "AVISO: --root está obsoleto; use --input." >&2
            INPUT="$2"
            shift 2
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "ERROR: opción desconocida: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

if [[ -z "$OUTPUT" ]]; then
    echo "ERROR: debe indicar --output." >&2
    usage >&2
    exit 2
fi
if [[ -n "$INPUT" && -n "$MANIFEST_INPUT" ]]; then
    echo "ERROR: use --input o --manifest, no ambos." >&2
    exit 2
fi
if [[ -z "$INPUT" && -z "$MANIFEST_INPUT" ]]; then
    echo "ERROR: debe indicar --input o --manifest." >&2
    usage >&2
    exit 2
fi
if [[ ! "$MIN_PROBABILITY" =~ ^([0-9]+([.][0-9]*)?|[.][0-9]+)$ ]] || \
   ! awk -v value="$MIN_PROBABILITY" 'BEGIN { exit !(value >= 0 && value <= 1) }'; then
    echo "ERROR: --min-probability debe ser un número entre 0 y 1." >&2
    exit 2
fi
if [[ "$P2RANK_DISTANCE_METRIC" != "dca" && "$P2RANK_DISTANCE_METRIC" != "dcc" && \
      "$P2RANK_DISTANCE_METRIC" != "dcc_real" ]]; then
    echo "ERROR: --p2rank-distance-metric debe ser dca, dcc o dcc_real." >&2
    exit 2
fi
if [[ ! "$P2RANK_DISTANCE_CUTOFF" =~ ^([0-9]+([.][0-9]*)?|[.][0-9]+)$ ]] || \
   ! awk -v value="$P2RANK_DISTANCE_CUTOFF" 'BEGIN { exit !(value > 0) }'; then
    echo "ERROR: --p2rank-distance-cutoff debe ser un número positivo." >&2
    exit 2
fi
if [[ -n "$THREADS" && ! "$THREADS" =~ ^[1-9][0-9]*$ ]]; then
    echo "ERROR: --threads debe ser un entero mayor que 0." >&2
    exit 2
fi

P2RANK_THREAD_ARGS=()
if [[ -n "$THREADS" ]]; then
    P2RANK_THREAD_ARGS=(--threads "$THREADS")
    export OMP_NUM_THREADS="$THREADS"
    export OPENBLAS_NUM_THREADS="$THREADS"
    export MKL_NUM_THREADS="$THREADS"
    export NUMEXPR_NUM_THREADS="$THREADS"
    export VECLIB_MAXIMUM_THREADS="$THREADS"
    echo "Hilos de cómputo configurados: $THREADS"
fi

if [[ -n "$INPUT" ]]; then
    if [[ ! -d "$INPUT" ]]; then
        echo "ERROR: no existe la carpeta de entrada: $INPUT" >&2
        exit 1
    fi
    INPUT="$(cd "$INPUT" && pwd)"
else
    if [[ ! -f "$MANIFEST_INPUT" ]]; then
        echo "ERROR: no existe el manifest: $MANIFEST_INPUT" >&2
        exit 1
    fi
    MANIFEST_INPUT="$(cd "$(dirname "$MANIFEST_INPUT")" && pwd)/$(basename "$MANIFEST_INPUT")"
fi

mkdir -p "$OUTPUT"
OUTPUT="$(cd "$OUTPUT" && pwd)"
if [[ -n "$INPUT" && "$INPUT" == "$OUTPUT" ]]; then
    echo "ERROR: --input y --output deben ser carpetas diferentes." >&2
    exit 1
fi

STATUS_FILE="$OUTPUT/pipeline_todos.status"

generate_failure_report() {
    local -a source_args
    if [[ -n "$MANIFEST_INPUT" ]]; then
        source_args=(--manifest "$MANIFEST_INPUT")
    else
        source_args=(--input "$INPUT")
    fi
    /home/lorenzo/anaconda3/bin/python "$REPORT_SCRIPT" \
        "${source_args[@]}" --output "$OUTPUT"
}
finalize() {
    local code=$?
    trap - EXIT
    set +e
    if [[ -n "$MANIFEST_TMP" && -e "$MANIFEST_TMP" ]]; then
        rm -f "$MANIFEST_TMP"
    fi
    if [[ "${PIPELINE_CSV_ONLY:-0}" != "1" ]]; then
        generate_failure_report || echo "AVISO: no se pudo generar el reporte de sistemas no procesados." >&2
    fi
    exit "$code"
}

trap finalize EXIT
trap 'code=$?; printf "failed:%s\n" "$code" > "$STATUS_FILE"; exit "$code"' ERR
trap 'printf "interrupted:130\n" > "$STATUS_FILE"; exit 130' INT
trap 'printf "terminated:143\n" > "$STATUS_FILE"; exit 143' TERM
printf 'running\n' > "$STATUS_FILE"

if [[ -n "$MANIFEST_INPUT" ]]; then
    if ! manifest_cases="$(
        /home/lorenzo/anaconda3/bin/python "$MANIFEST_READER" \
            --manifest "$MANIFEST_INPUT"
    )"; then
        exit 1
    fi
    mapfile -t INPUT_CASE_DIRS <<< "$manifest_cases"
else
    mapfile -t INPUT_CASE_DIRS < <(
        find "$INPUT" -mindepth 1 -maxdepth 1 -type d \
            -name 'Clu*_Apo*_Holo*' -print
    )
fi
if ((${#INPUT_CASE_DIRS[@]} == 0)); then
    echo "ERROR: no se seleccionó ningún sistema Clu*_Apo*_Holo*." >&2
    exit 1
fi

declare -A INPUT_CASE_NAMES=()
declare -a CASE_ARGS=()
for input_case in "${INPUT_CASE_DIRS[@]}"; do
    case_name="$(basename "$input_case")"
    if [[ -n "${INPUT_CASE_NAMES[$case_name]+x}" ]]; then
        echo "ERROR: dos sistemas seleccionados usan el mismo nombre: $case_name" >&2
        exit 1
    fi
    if [[ "$OUTPUT/$case_name" == "$input_case" ]]; then
        echo "ERROR: --output produciría resultados dentro del sistema original: $input_case" >&2
        exit 1
    fi
    INPUT_CASE_NAMES["$case_name"]=1
    CASE_ARGS+=(--case "$case_name")
done
while IFS= read -r output_case; do
    case_name="$(basename "$output_case")"
    if [[ -z "${INPUT_CASE_NAMES[$case_name]+x}" ]]; then
        echo "ERROR: $OUTPUT contiene un sistema que no está en la selección actual: $case_name" >&2
        echo "       Use otra carpeta de salida o mueva ese sistema obsoleto." >&2
        exit 1
    fi
done < <(
    find "$OUTPUT" -mindepth 1 -maxdepth 1 -type d \
        -name 'Clu*_Apo*_Holo*' -print | sort
)

link_input() {
    local source="$1"
    local destination="$2"
    local expected existing

    expected="$(readlink -f -- "$source")"
    if [[ -L "$destination" ]]; then
        existing="$(readlink -f -- "$destination" || true)"
        if [[ "$existing" != "$expected" ]]; then
            echo "ERROR: enlace de entrada apunta a otra ruta: $destination" >&2
            echo "       Actual: $existing" >&2
            echo "       Esperada: $expected" >&2
            return 1
        fi
        return
    fi
    if [[ -e "$destination" ]]; then
        echo "ERROR: la ruta reservada para una entrada ya existe y no es un enlace: $destination" >&2
        return 1
    fi
    ln -s -- "$source" "$destination"
}

printf '[%s] PREPARACIÓN: workspace de salida (%s sistemas)\n' \
    "$(date --iso-8601=seconds)" "${#INPUT_CASE_DIRS[@]}"
MANIFEST="$OUTPUT/input_output_manifest.csv"
MANIFEST_TMP="$(mktemp "$OUTPUT/.input_output_manifest.XXXXXX")"
printf 'case,input_case,output_case\n' > "$MANIFEST_TMP"

staged=0
for input_case in "${INPUT_CASE_DIRS[@]}"; do
    case_name="$(basename "$input_case")"
    output_case="$OUTPUT/$case_name"
    mkdir -p "$output_case"

    for name in apo_aligned.pdb holo_protein.pdb; do
        if [[ -e "$input_case/$name" ]]; then
            link_input "$input_case/$name" "$output_case/$name"
        fi
    done
    for name in dock_apo redock_holo; do
        if [[ -d "$input_case/$name" ]]; then
            link_input "$input_case/$name" "$output_case/$name"
        fi
    done
    while IFS= read -r ligand; do
        link_input "$ligand" "$output_case/$(basename "$ligand")"
    done < <(
        find "$input_case" -maxdepth 1 -type f -name '*.pdb' \
            ! -name 'apo_*' ! -name 'holo_*' -print | sort
    )

    printf '%s,%s,%s\n' "$case_name" "$input_case" "$output_case" >> "$MANIFEST_TMP"
    ((staged += 1))
done
mv "$MANIFEST_TMP" "$MANIFEST"
MANIFEST_TMP=""
echo "Workspace preparado: $staged sistemas"
echo "Manifiesto entrada/salida: $MANIFEST"

printf '[%s] ETAPA 1/3: targets + P2Rank\n' "$(date --iso-8601=seconds)"
bash "$SCRIPT_DIR/ejecutar_fpocket_p2rank_todos.sh" \
    --root "$OUTPUT" --program p2rank --docking-chains --skip-missing \
    "${P2RANK_THREAD_ARGS[@]}" \
    "${CASE_ARGS[@]}" \
    --p2rank-bin /home/lorenzo/Escritorio/lucai/proteomica/p2rank_2.5.1/prank

printf '[%s] ETAPA 2/3: Interactions Search\n' "$(date --iso-8601=seconds)"
bash "$SCRIPT_DIR/ejecutar_interactions_best_rmsd.sh" \
    --root "$OUTPUT" --state all \
    "${CASE_ARGS[@]}" \
    --interactions-dir /home/lorenzo/Escritorio/lucai/proteomica/Interactions-search-main \
    --python /home/lorenzo/anaconda3/envs/proteomica/bin/python \
    --skip-missing

printf '[%s] ETAPA 3/3: comparaciones + clasificación + dashboards\n' \
    "$(date --iso-8601=seconds)"
PYTHON_BIN=/home/lorenzo/anaconda3/bin/python \
bash "$SCRIPT_DIR/procesar_resultados_finales.sh" \
    --root "$OUTPUT" --min-probability "$MIN_PROBABILITY" \
    --p2rank-distance-metric "$P2RANK_DISTANCE_METRIC" \
    --p2rank-distance-cutoff "$P2RANK_DISTANCE_CUTOFF" \
    --pocket-spatial-cutoff 4.0 --pose-selection best-rmsd \
    "${P2RANK_THREAD_ARGS[@]}" \
    "${CASE_ARGS[@]}" \
    --skip-missing

printf '[%s] PIPELINE COMPLETADO\n' "$(date --iso-8601=seconds)"
printf 'completed\n' > "$STATUS_FILE"
