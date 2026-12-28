#!/usr/bin/env bash

set -Eeuo pipefail
PYTHON_BIN="${PYTHON_BIN:-python}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
INVOCATION_DIR="$PWD"
ROOT_DIR="$PROJECT_DIR"
PROGRAM="both"
STATE="both"
MIN_DRUGGABILITY="0.2"
MIN_PROBABILITY="0.7"
P2RANK_DISTANCE_METRIC="dca"
P2RANK_DISTANCE_CUTOFF="4.0"
POSE_SELECTION="best-rmsd"
DRY_RUN=0
FORCE=0
SKIP_MISSING=0

declare -a REQUESTED_CASES=()

usage() {
    cat <<'EOF'
Uso:
  ./ejecutar_comparaciones_docking.sh [opciones]

Genera, por cada caso, las cuatro tablas:
  comparacion_fpocket_docking_apo.csv
  comparacion_fpocket_docking_holo.csv
  comparacion_p2rank_docking_apo.csv
  comparacion_p2rank_docking_holo.csv

Opciones:
  --root DIR                Carpeta que contiene los casos y resultados.
                            Por defecto: carpeta padre de pipeline/.
  --case NOMBRE             Procesa un caso; se puede repetir.
                            Sin --case, intenta procesar todos los casos.
  --program PROGRAMA        both, fpocket o p2rank. Por defecto: both.
  --state ESTADO            both, apo o holo. Por defecto: both.
  --min-druggability VALOR  Corte fpocket inclusivo. Por defecto: 0.2.
  --min-probability VALOR   Confianza P2Rank mínima. Por defecto: 0.7.
  --p2rank-probability-cutoff VALOR  Alias explícito de --min-probability.
  --p2rank-distance-metric M  Distancia: dca, dcc o dcc_real. Por defecto: dca.
  --p2rank-distance-cutoff Å Umbral de la distancia elegida. Por defecto: 4.0.
  --p2rank-dca-cutoff Å     Alias compatible de --p2rank-distance-cutoff.
  --pose-selection MODO     best-rmsd, closest, best-energy o all.
                            Por defecto: best-rmsd.
  --force                   Recalcula y reemplaza los CSV existentes.
  --skip-missing            Omite combinaciones con entradas incompletas.
  --dry-run                 Valida y muestra comandos sin escribir archivos.
  -h, --help                Muestra esta ayuda.

Entradas para cada estado:
  <caso>/{apo,holo}_target.pdb
  el único ligando *.pdb de la carpeta del caso
  resultados-fpocket/<caso>/{apo,holo}_target_out/
  resultados-p2rank/<caso>/{apo,holo}/
  <caso>/dock_apo/ligand.dlg o <caso>/redock_holo/ligand.dlg

Si falta comparacion_{programa}_{estado}.csv, se genera automáticamente antes
de compararla con el docking.
EOF
}

while (($#)); do
    case "$1" in
        --root)
            ROOT_DIR="$2"
            shift 2
            ;;
        --case)
            REQUESTED_CASES+=("$2")
            shift 2
            ;;
        --program)
            PROGRAM="$2"
            shift 2
            ;;
        --state)
            STATE="$2"
            shift 2
            ;;
        --min-druggability)
            MIN_DRUGGABILITY="$2"
            shift 2
            ;;
        --min-probability|--p2rank-probability-cutoff)
            MIN_PROBABILITY="$2"
            shift 2
            ;;
        --p2rank-distance-metric)
            P2RANK_DISTANCE_METRIC="$2"
            shift 2
            ;;
        --p2rank-distance-cutoff|--p2rank-dca-cutoff)
            P2RANK_DISTANCE_CUTOFF="$2"
            shift 2
            ;;
        --pose-selection)
            POSE_SELECTION="$2"
            shift 2
            ;;
        --force)
            FORCE=1
            shift
            ;;
        --skip-missing)
            SKIP_MISSING=1
            shift
            ;;
        --dry-run)
            DRY_RUN=1
            shift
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

case "$PROGRAM" in
    both|fpocket|p2rank) ;;
    *) echo "ERROR: --program debe ser both, fpocket o p2rank." >&2; exit 2 ;;
esac
case "$STATE" in
    both|apo|holo) ;;
    *) echo "ERROR: --state debe ser both, apo o holo." >&2; exit 2 ;;
esac
case "$POSE_SELECTION" in
    best-rmsd|closest|best-energy|all) ;;
    *) echo "ERROR: --pose-selection no es válido: $POSE_SELECTION" >&2; exit 2 ;;
esac
case "$P2RANK_DISTANCE_METRIC" in
    dca|dcc|dcc_real) ;;
    *) echo "ERROR: --p2rank-distance-metric debe ser dca, dcc o dcc_real." >&2; exit 2 ;;
esac

validate_unit_interval() {
    local option="$1"
    local value="$2"
    if [[ ! "$value" =~ ^([0-9]+([.][0-9]*)?|[.][0-9]+)$ ]] ||
       ! awk -v value="$value" 'BEGIN {exit !(value >= 0 && value <= 1)}'; then
        echo "ERROR: $option debe ser un número entre 0 y 1." >&2
        exit 2
    fi
}
validate_unit_interval --min-druggability "$MIN_DRUGGABILITY"
validate_unit_interval --min-probability "$MIN_PROBABILITY"
if [[ ! "$P2RANK_DISTANCE_CUTOFF" =~ ^([0-9]+([.][0-9]*)?|[.][0-9]+)$ ]] ||
   ! awk -v value="$P2RANK_DISTANCE_CUTOFF" 'BEGIN {exit !(value > 0)}'; then
    echo "ERROR: --p2rank-distance-cutoff debe ser un número positivo." >&2
    exit 2
fi

if [[ ! -d "$ROOT_DIR" ]]; then
    echo "ERROR: no existe la carpeta raíz: $ROOT_DIR" >&2
    exit 1
fi
ROOT_DIR="$(cd "$ROOT_DIR" && pwd)"

COMPARE_LIGAND="$SCRIPT_DIR/comparar_fpocket_ligando.py"
COMPARE_P2RANK="$SCRIPT_DIR/comparar_p2rank_ligando.py"
COMPARE_DOCKING="$SCRIPT_DIR/comparar_pockets_docking.py"
for required in "$COMPARE_LIGAND" "$COMPARE_P2RANK" "$COMPARE_DOCKING"; do
    if [[ ! -s "$required" ]]; then
        echo "ERROR: falta el script Python: $required" >&2
        exit 1
    fi
done

print_command() {
    printf '  +'
    printf ' %q' "$@"
    printf '\n'
}

run_command() {
    if [[ "$DRY_RUN" -eq 1 ]]; then
        print_command "$@"
    else
        "$@"
    fi
}

missing_input() {
    local message="$1"
    if [[ "$SKIP_MISSING" -eq 1 ]]; then
        echo "  [omitido] $message" >&2
        return 0
    fi
    echo "ERROR: $message" >&2
    return 1
}

declare -a CASE_DIRS=()
if ((${#REQUESTED_CASES[@]})); then
    for requested in "${REQUESTED_CASES[@]}"; do
        if [[ "$requested" == /* ]]; then
            requested_dir="$requested"
        elif [[ "$requested" == */* ]]; then
            requested_dir="$INVOCATION_DIR/$requested"
        else
            requested_dir="$ROOT_DIR/$requested"
        fi
        if [[ ! -d "$requested_dir" ]]; then
            echo "ERROR: no existe el caso: $requested_dir" >&2
            exit 1
        fi
        CASE_DIRS+=("$(cd "$requested_dir" && pwd)")
    done
else
    while IFS= read -r directory; do
        CASE_DIRS+=("$directory")
    done < <(find "$ROOT_DIR" -mindepth 1 -maxdepth 1 -type d \
        -name 'Clu*_Apo*_Holo*' -print | sort)
fi
if ((${#CASE_DIRS[@]} == 0)); then
    echo "ERROR: no se encontraron carpetas Clu*_Apo*_Holo*." >&2
    exit 1
fi

declare -a PROGRAMS STATES
if [[ "$PROGRAM" == "both" ]]; then PROGRAMS=(fpocket p2rank); else PROGRAMS=("$PROGRAM"); fi
if [[ "$STATE" == "both" ]]; then STATES=(apo holo); else STATES=("$STATE"); fi

completed=0
skipped=0
for case_dir in "${CASE_DIRS[@]}"; do
    case_name="$(basename "$case_dir")"
    echo
    echo "=== $case_name ==="

    mapfile -t ligand_candidates < <(
        find "$case_dir" -maxdepth 1 -xtype f -name '*.pdb' \
            ! -name 'apo_*' ! -name 'holo_*' -print | sort
    )
    if ((${#ligand_candidates[@]} != 1)); then
        if missing_input "esperaba un único ligando PDB en $case_dir y encontré ${#ligand_candidates[@]}"; then
            ((skipped += ${#PROGRAMS[@]} * ${#STATES[@]}))
            continue
        else
            exit 1
        fi
    fi
    ligand="${ligand_candidates[0]}"
    echo "  Ligando: $(basename "$ligand")"

    for state in "${STATES[@]}"; do
        protein="$case_dir/${state}_target.pdb"
        if [[ "$state" == "apo" ]]; then
            docking_dlg="$case_dir/dock_apo/ligand.dlg"
        else
            docking_dlg="$case_dir/redock_holo/ligand.dlg"
        fi

        for program in "${PROGRAMS[@]}"; do
            base_csv="$case_dir/comparacion_${program}_${state}.csv"
            output_csv="$case_dir/comparacion_${program}_docking_${state}.csv"
            echo "  [$program $state]"

            if [[ -s "$output_csv" && "$FORCE" -eq 0 ]]; then
                echo "    [existe] $output_csv"
                ((skipped += 1))
                continue
            fi
            if [[ ! -s "$protein" ]]; then
                if missing_input "falta $protein"; then ((skipped += 1)); continue; else exit 1; fi
            fi
            if [[ ! -s "$docking_dlg" ]]; then
                if missing_input "falta $docking_dlg"; then ((skipped += 1)); continue; else exit 1; fi
            fi

            if [[ ! -s "$base_csv" || "$FORCE" -eq 1 ]]; then
                if [[ "$program" == "fpocket" ]]; then
                    result_dir="$ROOT_DIR/resultados-fpocket/$case_name/${state}_target_out"
                    marker="$result_dir/${state}_target_info.txt"
                    if [[ ! -s "$marker" ]]; then
                        if missing_input "faltan resultados fpocket: $marker"; then ((skipped += 1)); continue; else exit 1; fi
                    fi
                    if ! run_command "$PYTHON_BIN" "$COMPARE_LIGAND" \
                        --mode fpocket \
                        --protein "$protein" \
                        --ligand "$ligand" \
                        --fpocket-dir "$result_dir" \
                        --output "$base_csv"; then
                        if [[ "$SKIP_MISSING" -eq 1 ]]; then
                            echo "    [omitido] falló la comparación fpocket." >&2
                            ((skipped += 1))
                            continue
                        fi
                        exit 1
                    fi
                else
                    result_dir="$ROOT_DIR/resultados-p2rank/$case_name/$state"
                    marker="$result_dir/${state}_target.pdb_predictions.csv"
                    if [[ ! -s "$marker" ]]; then
                        if missing_input "faltan resultados P2Rank: $marker"; then ((skipped += 1)); continue; else exit 1; fi
                    fi
                    if ! run_command "$PYTHON_BIN" "$COMPARE_P2RANK" \
                        --protein "$protein" \
                        --real-pocket-protein "$case_dir/holo_target.pdb" \
                        --ligand "$ligand" \
                        --p2rank-dir "$result_dir" \
                        --p2rank-distance-metric "$P2RANK_DISTANCE_METRIC" \
                        --p2rank-distance-cutoff "$P2RANK_DISTANCE_CUTOFF" \
                        --p2rank-probability-cutoff "$MIN_PROBABILITY" \
                        --output "$base_csv"; then
                        if [[ "$SKIP_MISSING" -eq 1 ]]; then
                            echo "    [omitido] falló la comparación P2Rank." >&2
                            ((skipped += 1))
                            continue
                        fi
                        exit 1
                    fi
                fi
            else
                echo "    [base existente] $base_csv"
            fi

            docking_command=(
                "$PYTHON_BIN" "$COMPARE_DOCKING"
                --mode "$program"
                --pockets-csv "$base_csv"
                --docking-dlg "$docking_dlg"
                --pose-selection "$POSE_SELECTION"
                --output "$output_csv"
            )
            if [[ "$program" == "fpocket" ]]; then
                docking_command+=(
                    --min-druggability "$MIN_DRUGGABILITY"
                    --fpocket-dir "$ROOT_DIR/resultados-fpocket/$case_name/${state}_target_out"
                )
            fi
            if ! run_command "${docking_command[@]}"; then
                if [[ "$SKIP_MISSING" -eq 1 ]]; then
                    echo "    [omitido] falló la comparación con docking." >&2
                    ((skipped += 1))
                    continue
                fi
                exit 1
            fi
            ((completed += 1))
        done
    done
done

echo
echo "Comparaciones ejecutadas: $completed"
echo "Comparaciones omitidas: $skipped"
if [[ "$DRY_RUN" -eq 1 ]]; then
    echo "Modo dry-run: no se creó ni modificó ningún archivo."
fi
