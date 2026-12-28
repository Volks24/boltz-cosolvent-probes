#!/usr/bin/env bash

set -Eeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
INVOCATION_DIR="$PWD"

ROOT_DIR="$PROJECT_DIR"
OUTPUT_ROOT=""
INTERACTIONS_DIR="$PROJECT_DIR/../../Interactions-search-main"
PYTHON_BIN="${PYTHON_BIN:-python3}"
STATE="all"
RMSD_CUTOFF="2.0"
DRY_RUN=0
FORCE=0
SKIP_MISSING=0

declare -a REQUESTED_CASES=()

usage() {
    cat <<'EOF'
Uso:
  ./ejecutar_interactions_best_rmsd.sh [opciones]

Extrae de cada ligand.dlg la pose con menor Reference RMSD y ejecuta
Interactions Search para el cristal original y las mejores poses apo/holo.

Opciones:
  --root DIR              Carpeta que contiene Clu*_Apo*_Holo*.
                          Por defecto: carpeta padre de pipeline/.
  --case NOMBRE           Procesa un caso; se puede repetir.
                          Sin --case, procesa todos los casos de --root.
  --state ESTADO          all, crystal, both, apo o holo. Por defecto: all.
                          both conserva el comportamiento previo (apo+holo).
  --output-root DIR       Carpeta de resultados.
                          Por defecto: <root>/resultados-interactions.
  --interactions-dir DIR  Carpeta de Interactions-search-main.
  --python EJECUTABLE     Python que tiene sus dependencias instaladas.
                          Por defecto: PYTHON_BIN o python3.
  --rmsd-cutoff ANGSTROM  Umbral para docking_found. Por defecto: 2.0.
                          No impide analizar poses que superen el umbral.
  --force                 Reextrae la pose y vuelve a ejecutar el análisis.
  --skip-missing          Omite estados con entradas incompletas.
  --dry-run               Valida y muestra las acciones sin escribir.
  -h, --help              Muestra esta ayuda.

Entradas por caso:
  apo_target.pdb                    cadena apo seleccionada por la grilla
  holo_target.pdb                   cadena holo seleccionada por la grilla
  dock_apo/receptor.pdb
  dock_apo/ligand.pdb
  dock_apo/ligand_base.pdbqt
  dock_apo/ligand.dlg
  redock_holo/receptor.pdb
  redock_holo/ligand.pdb
  redock_holo/ligand_base.pdbqt
  redock_holo/ligand.dlg

Salidas por estado:
  <output-root>/<caso>/<estado>/best_rmsd_pose.pdb
  <output-root>/<caso>/<estado>/best_rmsd_pose.json
  <output-root>/<caso>/<estado>/receptor_best_rmsd_pose/
  <output-root>/<caso>/<estado>/interactions_search.log

Para crystal se usa redock_holo/receptor.pdb con el ligando PDB original,
copiado como crystal_ligand.pdb para que las salidas tengan nombres estables.

Resumen:
  <output-root>/interactions_best_rmsd_manifest.csv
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
        --state)
            STATE="$2"
            shift 2
            ;;
        --output-root)
            OUTPUT_ROOT="$2"
            shift 2
            ;;
        --interactions-dir)
            INTERACTIONS_DIR="$2"
            shift 2
            ;;
        --python)
            PYTHON_BIN="$2"
            shift 2
            ;;
        --rmsd-cutoff)
            RMSD_CUTOFF="$2"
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

case "$STATE" in
    all|crystal|both|apo|holo) ;;
    *) echo "ERROR: --state debe ser all, crystal, both, apo o holo." >&2; exit 2 ;;
esac
if [[ ! "$RMSD_CUTOFF" =~ ^([0-9]+([.][0-9]*)?|[.][0-9]+)$ ]] ||
   ! awk -v value="$RMSD_CUTOFF" 'BEGIN {exit !(value >= 0)}'; then
    echo "ERROR: --rmsd-cutoff debe ser un número mayor o igual a cero." >&2
    exit 2
fi
if [[ ! -d "$ROOT_DIR" ]]; then
    echo "ERROR: no existe la carpeta raíz: $ROOT_DIR" >&2
    exit 1
fi
ROOT_DIR="$(cd "$ROOT_DIR" && pwd)"

absolute_from_invocation() {
    local path="$1"
    if [[ "$path" == /* ]]; then
        printf '%s\n' "$path"
    else
        printf '%s/%s\n' "$INVOCATION_DIR" "$path"
    fi
}

if [[ -z "$OUTPUT_ROOT" ]]; then
    OUTPUT_ROOT="$ROOT_DIR/resultados-interactions"
else
    OUTPUT_ROOT="$(absolute_from_invocation "$OUTPUT_ROOT")"
fi
INTERACTIONS_DIR="$(absolute_from_invocation "$INTERACTIONS_DIR")"

EXTRACTOR="$SCRIPT_DIR/extraer_mejor_pose_dlg.py"
INTERACTIONS_SCRIPT="$INTERACTIONS_DIR/Interactions_search.py"
INTERACTIONS_CONFIG="$INTERACTIONS_DIR/Interacciones_variables.yml"
for required in "$EXTRACTOR" "$INTERACTIONS_SCRIPT" "$INTERACTIONS_CONFIG"; do
    if [[ ! -s "$required" ]]; then
        echo "ERROR: falta la entrada requerida: $required" >&2
        exit 1
    fi
done
if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
    echo "ERROR: no encuentro el ejecutable Python: $PYTHON_BIN" >&2
    exit 1
fi
INTERACTIONS_PYTHONPATH="$INTERACTIONS_DIR/src${PYTHONPATH:+:$PYTHONPATH}"
if [[ "$DRY_RUN" -eq 0 ]]; then
    if ! missing_modules="$(PYTHONPATH="$INTERACTIONS_PYTHONPATH" "$PYTHON_BIN" - <<'PY' 2>/dev/null
import importlib

modules = {
    "biopython": "Bio",
    "rdkit": "rdkit",
    "pandas": "pandas",
    "numpy": "numpy",
    "pyyaml": "yaml",
    "scipy": "scipy",
    "matplotlib": "matplotlib",
    "openbabel": "openbabel",
}
missing = []
for package, module in modules.items():
    try:
        importlib.import_module(module)
    except Exception:
        missing.append(package)
if missing:
    print(", ".join(missing))
    raise SystemExit(1)
PY
    )"; then
        echo "ERROR: $PYTHON_BIN no tiene todas las dependencias de Interactions Search." >&2
        echo "       Dependencias faltantes: $missing_modules" >&2
        echo "       Active su entorno o use --python /ruta/al/python correcto." >&2
        exit 1
    fi
fi

print_command() {
    printf '  +'
    printf ' %q' "$@"
    printf '\n'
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

unique_target_chain() {
    local target="$1"
    awk '
        substr($0,1,6) == "ATOM  " {seen[substr($0,22,1)] = 1}
        END {
            if (length(seen) != 1) exit 1
            for (chain in seen) print chain
        }
    ' "$target"
}

validate_receptor_chain() {
    local receptor="$1"
    local chain="$2"
    awk -v wanted="$chain" '
        substr($0,1,6) == "ATOM  " && substr($0,22,1) == wanted {found=1; exit}
        END {exit !found}
    ' "$receptor"
}

append_manifest_row() {
    local manifest="$1"
    local case_name="$2"
    local state="$3"
    local receptor="$4"
    local chain="$5"
    local metadata="$6"
    local interaction_output="$7"
    local status="$8"
    "$PYTHON_BIN" - "$manifest" "$case_name" "$state" "$receptor" "$chain" \
        "$metadata" "$interaction_output" "$status" <<'PY'
import csv
import json
import sys

manifest, case_name, state, receptor, chain, metadata_path, output, status = sys.argv[1:]
with open(metadata_path, encoding="utf-8") as handle:
    data = json.load(handle)
row = [
    case_name,
    state,
    receptor,
    chain,
    data["source_dlg"],
    data["pose_pdb"],
    data["model"],
    data["run"],
    data["reference_rmsd"],
    "Yes" if data["docking_found"] else "No",
    data["rmsd_cutoff"],
    data["energy"],
    data["cluster_rank"],
    data["cluster_subrank"],
    data["cluster_rmsd"],
    output,
    status,
]
with open(manifest, newline="", encoding="utf-8") as handle:
    rows = [existing for existing in csv.reader(handle)
            if len(existing) < 2 or existing[:2] != [case_name, state]]
with open(manifest, "w", newline="", encoding="utf-8") as handle:
    writer = csv.writer(handle)
    writer.writerows(rows)
    writer.writerow(row)
PY
}

append_crystal_manifest_row() {
    local manifest="$1"
    local case_name="$2"
    local receptor="$3"
    local chain="$4"
    local ligand="$5"
    local interaction_output="$6"
    local status="$7"
    "$PYTHON_BIN" - "$manifest" "$case_name" "$receptor" "$chain" \
        "$ligand" "$interaction_output" "$status" <<'PY'
import csv
import sys

manifest, case_name, receptor, chain, ligand, output, status = sys.argv[1:]
row = [case_name, "crystal", receptor, chain, "", ligand, "", "", 0.0,
       "Reference", "", "", "", "", "", output, status]
with open(manifest, newline="", encoding="utf-8") as handle:
    rows = [existing for existing in csv.reader(handle)
            if len(existing) < 2 or existing[:2] != [case_name, "crystal"]]
with open(manifest, "w", newline="", encoding="utf-8") as handle:
    writer = csv.writer(handle)
    writer.writerows(rows)
    writer.writerow(row)
PY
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
    echo "ERROR: no se encontraron carpetas Clu*_Apo*_Holo* en $ROOT_DIR" >&2
    exit 1
fi

if [[ "$STATE" == "all" ]]; then
    STATES=(crystal apo holo)
elif [[ "$STATE" == "both" ]]; then
    STATES=(apo holo)
else
    STATES=("$STATE")
fi

MANIFEST="$OUTPUT_ROOT/interactions_best_rmsd_manifest.csv"
if [[ "$DRY_RUN" -eq 0 ]]; then
    mkdir -p "$OUTPUT_ROOT"
    if [[ "${PIPELINE_CSV_ONLY:-0}" == "1" ]]; then
        compact_config="$OUTPUT_ROOT/.interactions_no_visuals.yml"
        "$PYTHON_BIN" "$SCRIPT_DIR/config_interactions_compacto.py" \
            --input "$INTERACTIONS_CONFIG" --output "$compact_config"
        INTERACTIONS_CONFIG="$compact_config"
        echo "Modo compacto: imágenes del ligando/volumen y VMD desactivados."
    fi
    if [[ ! -s "$MANIFEST" ]]; then
        printf '%s\n' \
            'case,state,receptor,chain,source_dlg,pose_pdb,model,run,reference_rmsd,docking_found,rmsd_cutoff,binding_energy,docking_cluster_rank,docking_cluster_subrank,cluster_rmsd,interactions_output,status' \
            > "$MANIFEST"
    fi
fi

completed=0
existing=0
skipped=0
for case_dir in "${CASE_DIRS[@]}"; do
    case_name="$(basename "$case_dir")"
    echo
    echo "=== $case_name ==="

    for state in "${STATES[@]}"; do
        if [[ "$state" == "crystal" ]]; then
            docking_dir="$case_dir/redock_holo"
            target="$case_dir/holo_target.pdb"
            receptor="$docking_dir/receptor.pdb"
            mapfile -t crystal_candidates < <(
                find "$case_dir" -maxdepth 1 -xtype f -name '*.pdb' \
                    ! -name 'apo_*' ! -name 'holo_*' -print | sort
            )
            if ((${#crystal_candidates[@]} != 1)); then
                if missing_input "$case_name: se esperaba un único ligando PDB original y se encontraron ${#crystal_candidates[@]}"; then
                    ((skipped += 1))
                    continue
                else
                    exit 1
                fi
            fi
            crystal_source="${crystal_candidates[0]}"
            state_output="$OUTPUT_ROOT/$case_name/crystal"
            pose="$state_output/crystal_ligand.pdb"
            interaction_output="$state_output/receptor_crystal_ligand"
            summary="$interaction_output/summary.csv"
            log="$state_output/interactions_search.log"

            echo "  [crystal]"
            for required in "$target" "$receptor" "$crystal_source"; do
                if [[ ! -s "$required" ]]; then
                    if missing_input "falta $required"; then
                        ((skipped += 1))
                        continue 2
                    else
                        exit 1
                    fi
                fi
            done
            chain="$(unique_target_chain "$target")" || {
                echo "ERROR: $target debe contener exactamente una cadena ATOM." >&2
                exit 1
            }
            if ! validate_receptor_chain "$receptor" "$chain"; then
                echo "ERROR: la cadena '$chain' de $target no existe en $receptor" >&2
                exit 1
            fi
            if [[ -s "$summary" && "$FORCE" -eq 0 ]]; then
                echo "    [existe] $interaction_output"
                if [[ "$DRY_RUN" -eq 0 ]]; then
                    append_crystal_manifest_row "$MANIFEST" "$case_name" "$receptor" \
                        "$chain" "$pose" "$interaction_output" "existing"
                fi
                ((existing += 1))
                continue
            fi
            if [[ "$DRY_RUN" -eq 1 ]]; then
                print_command mkdir -p "$state_output"
                print_command cp "$crystal_source" "$pose"
                printf '  + cd %q &&' "$state_output"
                printf ' %q' env "PYTHONPATH=$INTERACTIONS_PYTHONPATH" \
                    "$PYTHON_BIN" "$INTERACTIONS_SCRIPT" \
                    -r "$receptor" -l "$pose" -c "$chain" --config "$INTERACTIONS_CONFIG"
                printf '\n'
                ((completed += 1))
                continue
            fi
            mkdir -p "$state_output"
            cp "$crystal_source" "$pose"
            interaction_status=0
            if (
                cd "$state_output"
                export PYTHONPATH="$INTERACTIONS_PYTHONPATH"
                "$PYTHON_BIN" "$INTERACTIONS_SCRIPT" \
                    -r "$receptor" -l "$pose" -c "$chain" --config "$INTERACTIONS_CONFIG"
            ) 2>&1 | tee "$log"; then :; else interaction_status=$?; fi
            if [[ "$interaction_status" -ne 0 || ! -s "$summary" ]]; then
                if [[ "$SKIP_MISSING" -eq 1 ]]; then
                    append_crystal_manifest_row "$MANIFEST" "$case_name" "$receptor" \
                        "$chain" "$pose" "$interaction_output" "failed"
                    echo "    [omitido] falló Interactions Search para $case_name/crystal (código $interaction_status)" >&2
                    ((skipped += 1))
                    continue
                fi
                echo "ERROR: Interactions Search falló o no generó $summary" >&2
                exit "${interaction_status:-1}"
            fi
            append_crystal_manifest_row "$MANIFEST" "$case_name" "$receptor" \
                "$chain" "$pose" "$interaction_output" "completed"
            echo "    [terminado] $interaction_output"
            ((completed += 1))
            continue
        elif [[ "$state" == "apo" ]]; then
            docking_dir="$case_dir/dock_apo"
        else
            docking_dir="$case_dir/redock_holo"
        fi
        target="$case_dir/${state}_target.pdb"
        receptor="$docking_dir/receptor.pdb"
        ligand_template="$docking_dir/ligand.pdb"
        serial_template="$docking_dir/ligand_base.pdbqt"
        dlg="$docking_dir/ligand.dlg"
        state_output="$OUTPUT_ROOT/$case_name/$state"
        pose="$state_output/best_rmsd_pose.pdb"
        metadata="$state_output/best_rmsd_pose.json"
        interaction_output="$state_output/receptor_best_rmsd_pose"
        summary="$interaction_output/summary.csv"
        log="$state_output/interactions_search.log"

        echo "  [$state]"
        legacy_pose=0
        if [[ -s "$pose" ]] && ! grep -q '^CONECT' "$pose"; then
            legacy_pose=1
            echo "    [actualizará] pose previa sin conectividad explícita"
        fi
        missing=0
        for required in "$target" "$receptor" "$ligand_template" "$serial_template" "$dlg"; do
            if [[ ! -s "$required" ]]; then
                if missing_input "falta $required"; then
                    missing=1
                    break
                else
                    exit 1
                fi
            fi
        done
        if [[ "$missing" -eq 1 ]]; then
            ((skipped += 1))
            continue
        fi

        chain="$(unique_target_chain "$target")" || {
            echo "ERROR: $target debe contener exactamente una cadena ATOM." >&2
            exit 1
        }
        if ! validate_receptor_chain "$receptor" "$chain"; then
            echo "ERROR: la cadena '$chain' de $target no existe en $receptor" >&2
            exit 1
        fi
        echo "    Cadena: '${chain:-<vacía>}'"
        echo "    DLG: $dlg"

        if [[ -s "$summary" && "$FORCE" -eq 0 && "$legacy_pose" -eq 0 ]]; then
            echo "    [existe] $interaction_output"
            if [[ "$DRY_RUN" -eq 0 && -s "$metadata" ]]; then
                append_manifest_row "$MANIFEST" "$case_name" "$state" "$receptor" \
                    "$chain" "$metadata" "$interaction_output" "existing"
            fi
            ((existing += 1))
            continue
        fi

        extract_command=(
            "$PYTHON_BIN" "$EXTRACTOR"
            --dlg "$dlg"
            --output "$pose"
            --template-pdb "$ligand_template"
            --template-pdbqt "$serial_template"
            --metadata "$metadata"
            --rmsd-cutoff "$RMSD_CUTOFF"
        )
        if [[ "$FORCE" -eq 1 || "$legacy_pose" -eq 1 ]]; then
            extract_command+=(--force)
        fi

        if [[ "$DRY_RUN" -eq 1 ]]; then
            print_command mkdir -p "$state_output"
            print_command "${extract_command[@]}"
            printf '  + cd %q &&' "$state_output"
            printf ' %q' env "PYTHONPATH=$INTERACTIONS_PYTHONPATH" \
                "$PYTHON_BIN" "$INTERACTIONS_SCRIPT" \
                -r "$receptor" -l "$pose" -c "$chain" --config "$INTERACTIONS_CONFIG"
            printf '\n'
            ((completed += 1))
            continue
        fi

        mkdir -p "$state_output"
        extraction_status=0
        if [[ -e "$pose" || -e "$metadata" ]]; then
            if [[ "$FORCE" -eq 1 || "$legacy_pose" -eq 1 ]]; then
                if "${extract_command[@]}"; then :; else extraction_status=$?; fi
            elif [[ -s "$pose" && -s "$metadata" ]]; then
                echo "    [pose existente] $pose"
            else
                echo "    [reanudar] regenerando extracción incompleta"
                extract_command+=(--force)
                if "${extract_command[@]}"; then :; else extraction_status=$?; fi
            fi
        else
            if "${extract_command[@]}"; then :; else extraction_status=$?; fi
        fi
        if [[ "$extraction_status" -ne 0 ]]; then
            if [[ "$SKIP_MISSING" -eq 1 ]]; then
                echo "    [omitido] falló la extracción de $case_name/$state (código $extraction_status)" >&2
                ((skipped += 1))
                continue
            fi
            exit "$extraction_status"
        fi

        interaction_status=0
        if (
            cd "$state_output"
            export PYTHONPATH="$INTERACTIONS_PYTHONPATH"
            "$PYTHON_BIN" "$INTERACTIONS_SCRIPT" \
                -r "$receptor" \
                -l "$pose" \
                -c "$chain" \
                --config "$INTERACTIONS_CONFIG"
        ) 2>&1 | tee "$log"; then :; else interaction_status=$?; fi

        if [[ "$interaction_status" -ne 0 || ! -s "$summary" ]]; then
            if [[ "$SKIP_MISSING" -eq 1 ]]; then
                append_manifest_row "$MANIFEST" "$case_name" "$state" "$receptor" \
                    "$chain" "$metadata" "$interaction_output" "failed"
                echo "    [omitido] falló Interactions Search para $case_name/$state (código $interaction_status)" >&2
                ((skipped += 1))
                continue
            fi
            echo "ERROR: Interactions Search falló o no generó $summary" >&2
            exit "${interaction_status:-1}"
        fi
        append_manifest_row "$MANIFEST" "$case_name" "$state" "$receptor" \
            "$chain" "$metadata" "$interaction_output" "completed"
        echo "    [terminado] $interaction_output"
        ((completed += 1))
    done
done

echo
echo "Análisis ejecutados: $completed"
echo "Análisis ya existentes: $existing"
echo "Análisis omitidos: $skipped"
if [[ "$DRY_RUN" -eq 1 ]]; then
    echo "Modo dry-run: no se creó ni modificó ningún archivo."
else
    echo "Resumen: $MANIFEST"
fi
