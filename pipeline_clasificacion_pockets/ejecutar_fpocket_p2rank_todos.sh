#!/usr/bin/env bash

set -Eeuo pipefail
PYTHON_BIN="${PYTHON_BIN:-python}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
INVOCATION_DIR="$PWD"

ROOT_DIR="$PROJECT_DIR"
PROGRAM="both"
CASE_NAME=""
MIN_CHAIN_RESIDUES=50
CONTACT_CUTOFF=4.0
DRY_RUN=0
SKIP_MISSING=0
AUTO_CHAINS=0
DOCKING_CHAINS=0
CHAINS_FILE=""
THREADS=""

FPOCKET_BIN="${FPOCKET_BIN:-}"
P2RANK_BIN="${P2RANK_BIN:-$PROJECT_DIR/../p2rank_2.5.1/prank}"

usage() {
    cat <<'EOF'
Uso:
  bash ejecutar_fpocket_p2rank_todos.sh [opciones]

Opciones:
  --root DIR                 Carpeta que contiene Clu*_Apo*_Holo*.
                             Por defecto: carpeta del script.
  --program PROGRAMA         both, fpocket, p2rank o prepare.
                             Por defecto: both.
  --case NOMBRE              Procesa solamente una carpeta (se puede repetir).
  --chains-file CSV          Tabla con: case,apo_chain,holo_chain.
                             Por defecto: <root>/cadenas_target.csv.
  --auto-chains              Selecciona cadenas por proximidad al ligando.
                             Debe solicitarse explícitamente.
  --docking-chains           Selecciona las cadenas usando las grillas
                             dock_apo/receptor.gpf y redock_holo/receptor.gpf.
  --fpocket-bin RUTA         Ejecutable de fpocket. También acepta FPOCKET_BIN.
  --p2rank-bin RUTA          Ejecutable prank de P2Rank. También acepta P2RANK_BIN.
  --threads N                Hilos que utilizará P2Rank. Si se omite, P2Rank
                             usa su configuración predeterminada.
  --min-chain-residues N     Descarta cadenas menores al elegir el target.
                             Por defecto: 50.
  --contact-cutoff ANGSTROM  Corte para elegir la cadena próxima al ligando.
                             Por defecto: 4.0.
  --dry-run                  Muestra qué haría sin crear archivos ni ejecutar.
  --skip-missing             Omite sistemas con entradas incompletas.
  -h, --help                 Muestra esta ayuda.

Entradas esperadas por carpeta:
  apo_aligned.pdb
  holo_protein.pdb
  un PDB de ligando (el único *.pdb que no comienza con apo_ ni holo_)

Salidas:
  <caso>/apo_protein.pdb
  <caso>/apo_target.pdb
  <caso>/holo_target.pdb
  resultados-fpocket/<caso>/{apo_target_out,holo_target_out}
  resultados-p2rank/<caso>/{apo,holo}
  resultados-p2rank/<caso>/{apo,holo}/*_sas_exact.csv
  targets_manifest.csv

El script no reemplaza predicciones completas existentes. Si faltan puntos SAS
exactos, recalcula en memoria, valida la predicción y agrega sólo su exportación.
EOF
}

declare -a REQUESTED_CASES=()

while (($#)); do
    case "$1" in
        --root)
            ROOT_DIR="$2"
            shift 2
            ;;
        --program)
            PROGRAM="$2"
            shift 2
            ;;
        --case)
            REQUESTED_CASES+=("$2")
            shift 2
            ;;
        --chains-file)
            CHAINS_FILE="$2"
            shift 2
            ;;
        --auto-chains)
            AUTO_CHAINS=1
            shift
            ;;
        --docking-chains)
            DOCKING_CHAINS=1
            shift
            ;;
        --fpocket-bin)
            FPOCKET_BIN="$2"
            shift 2
            ;;
        --p2rank-bin)
            P2RANK_BIN="$2"
            shift 2
            ;;
        --threads|--hilos)
            if (($# < 2)); then echo "ERROR: --threads requiere un valor." >&2; exit 2; fi
            THREADS="$2"
            shift 2
            ;;
        --min-chain-residues)
            MIN_CHAIN_RESIDUES="$2"
            shift 2
            ;;
        --contact-cutoff)
            CONTACT_CUTOFF="$2"
            shift 2
            ;;
        --dry-run)
            DRY_RUN=1
            shift
            ;;
        --skip-missing)
            SKIP_MISSING=1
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
    both|fpocket|p2rank|prepare) ;;
    *)
        echo "ERROR: --program debe ser both, fpocket, p2rank o prepare." >&2
        exit 2
        ;;
esac

if [[ ! "$MIN_CHAIN_RESIDUES" =~ ^[1-9][0-9]*$ ]]; then
    echo "ERROR: --min-chain-residues debe ser un entero positivo." >&2
    exit 2
fi
if [[ -n "$THREADS" && ! "$THREADS" =~ ^[1-9][0-9]*$ ]]; then
    echo "ERROR: --threads debe ser un entero mayor que 0." >&2
    exit 2
fi
if [[ "$AUTO_CHAINS" -eq 1 && "$DOCKING_CHAINS" -eq 1 ]]; then
    echo "ERROR: use solamente uno de --auto-chains o --docking-chains." >&2
    exit 2
fi

ROOT_DIR="$(cd "$ROOT_DIR" && pwd)"

if [[ -z "$CHAINS_FILE" ]]; then
    CHAINS_FILE="$ROOT_DIR/cadenas_target.csv"
elif [[ "$CHAINS_FILE" != /* ]]; then
    CHAINS_FILE="$(cd "$(dirname "$CHAINS_FILE")" && pwd)/$(basename "$CHAINS_FILE")"
fi

if [[ "$AUTO_CHAINS" -eq 0 && "$DOCKING_CHAINS" -eq 0 && ! -s "$CHAINS_FILE" ]]; then
    echo "ERROR: no encuentro la tabla de cadenas: $CHAINS_FILE" >&2
    echo "       Use --chains-file, --auto-chains o --docking-chains." >&2
    exit 1
fi

if [[ -z "$FPOCKET_BIN" ]]; then
    FPOCKET_BIN="$(command -v fpocket || true)"
fi
if [[ -z "$FPOCKET_BIN" ]]; then
    FPOCKET_BIN="fpocket"
fi

if [[ "$DRY_RUN" -eq 0 && ("$PROGRAM" == "both" || "$PROGRAM" == "fpocket") ]]; then
    if [[ -z "$FPOCKET_BIN" || ! -x "$FPOCKET_BIN" ]]; then
        echo "ERROR: no encuentro fpocket. Use --fpocket-bin /ruta/a/fpocket" >&2
        echo "       o defina FPOCKET_BIN antes de ejecutar el script." >&2
        exit 1
    fi
fi

if [[ "$DRY_RUN" -eq 0 && ("$PROGRAM" == "both" || "$PROGRAM" == "p2rank") ]]; then
    if [[ ! -x "$P2RANK_BIN" ]]; then
        echo "ERROR: no encuentro P2Rank en: $P2RANK_BIN" >&2
        echo "       Use --p2rank-bin /ruta/a/prank." >&2
        exit 1
    fi
    if [[ -n "${JAVA_HOME:-}" ]]; then
        JAVA_COMMAND="$JAVA_HOME/bin/java"
    else
        JAVA_COMMAND="$(command -v java || true)"
    fi
    if [[ -z "$JAVA_COMMAND" || ! -x "$JAVA_COMMAND" ]]; then
        echo "ERROR: P2Rank necesita Java, pero no encuentro java en PATH ni JAVA_HOME." >&2
        echo "       Active el entorno donde ejecutó P2Rank o configure JAVA_HOME." >&2
        exit 1
    fi
fi

print_command() {
    printf '  +'
    printf ' %q' "$@"
    printf '\n'
}

write_protein_only() {
    local source_pdb="$1"
    local output_pdb="$2"

    if [[ -s "$output_pdb" ]]; then
        echo "  [existe] $(basename "$output_pdb")"
        return
    fi

    if [[ "$DRY_RUN" -eq 1 ]]; then
        echo "  [crearía] $output_pdb (solo registros ATOM de $(basename "$source_pdb"))"
        return
    fi

    awk 'substr($0,1,6) == "ATOM  " {print} END {print "END"}' \
        "$source_pdb" > "$output_pdb"
    echo "  [creado] $output_pdb"
}

select_target_chain() {
    local protein_pdb="$1"
    local ligand_pdb="$2"

    "$PYTHON_BIN" - "$protein_pdb" "$ligand_pdb" "$MIN_CHAIN_RESIDUES" "$CONTACT_CUTOFF" <<'PY'
import math
import sys
from collections import defaultdict

protein_path, ligand_path = sys.argv[1], sys.argv[2]
minimum_residues = int(sys.argv[3])
cutoff = float(sys.argv[4])

def element(line):
    value = line[76:78].strip().upper() if len(line) >= 78 else ""
    if value:
        return value
    name = line[12:16].strip()
    return "".join(c for c in name if c.isalpha())[:1].upper()

def coordinates(line):
    try:
        return float(line[30:38]), float(line[38:46]), float(line[46:54])
    except ValueError:
        return None

ligand_atoms = []
with open(ligand_path, encoding="utf-8", errors="replace") as handle:
    for line in handle:
        if line[:6] not in ("ATOM  ", "HETATM") or element(line) == "H":
            continue
        xyz = coordinates(line)
        if xyz is not None:
            ligand_atoms.append(xyz)

if not ligand_atoms:
    raise SystemExit(f"ERROR: el ligando no contiene átomos pesados: {ligand_path}")

chain_atoms = defaultdict(list)
chain_residues = defaultdict(set)
with open(protein_path, encoding="utf-8", errors="replace") as handle:
    for line in handle:
        if line[:6] != "ATOM  ":
            continue
        altloc = line[16:17]
        if altloc not in (" ", "A") or element(line) == "H":
            continue
        xyz = coordinates(line)
        if xyz is None:
            continue
        chain = line[21:22]
        chain_atoms[chain].append(xyz)
        chain_residues[chain].add((line[22:26], line[26:27]))

candidates = [
    chain for chain in chain_atoms
    if len(chain_residues[chain]) >= minimum_residues
]
if not candidates:
    available = ", ".join(
        f"{chain.strip() or '<vacía>'}:{len(chain_residues[chain])}"
        for chain in sorted(chain_atoms)
    )
    raise SystemExit(
        f"ERROR: ninguna cadena tiene al menos {minimum_residues} residuos "
        f"en {protein_path}. Cadenas: {available}"
    )

cutoff_sq = cutoff * cutoff
ranked = []
for chain in candidates:
    contacts = 0
    minimum_sq = math.inf
    for px, py, pz in chain_atoms[chain]:
        atom_minimum_sq = min(
            (px-lx)**2 + (py-ly)**2 + (pz-lz)**2
            for lx, ly, lz in ligand_atoms
        )
        minimum_sq = min(minimum_sq, atom_minimum_sq)
        if atom_minimum_sq <= cutoff_sq:
            contacts += 1
    ranked.append((-contacts, minimum_sq, -len(chain_residues[chain]), chain))

ranked.sort()
print(ranked[0][3])
PY
}

read_manual_chains() {
    local case_name="$1"

    awk -F',' -v wanted="$case_name" '
        function trim(value) {
            sub(/^[[:space:]]+/, "", value)
            sub(/[[:space:]\r]+$/, "", value)
            return value
        }
        NR == 1 {next}
        /^[[:space:]]*#/ || /^[[:space:]]*$/ {next}
        trim($1) == wanted {
            apo = trim($2)
            holo = trim($3)
            if (apo == "" || holo == "") {
                print "ERROR: faltan cadenas para " wanted " en " FILENAME > "/dev/stderr"
                exit 3
            }
            print apo "\t" holo
            found++
        }
        END {
            if (found == 0) {
                print "ERROR: no hay una fila para " wanted " en " FILENAME > "/dev/stderr"
                exit 4
            }
            if (found > 1) {
                print "ERROR: hay filas duplicadas para " wanted " en " FILENAME > "/dev/stderr"
                exit 5
            }
        }
    ' "$CHAINS_FILE"
}

write_target_chain() {
    local source_pdb="$1"
    local chain="$2"
    local output_pdb="$3"
    local existing_chains

    if [[ -s "$output_pdb" ]]; then
        existing_chains="$(awk 'substr($0,1,6) == "ATOM  " {seen[substr($0,22,1)]=1} END {for (c in seen) print c}' "$output_pdb")"
        if [[ "$existing_chains" != "$chain" ]]; then
            echo "ERROR: $output_pdb ya existe, pero no contiene únicamente la cadena '$chain'." >&2
            echo "       Cadenas encontradas: ${existing_chains//$'\n'/,}" >&2
            echo "       Revise o mueva ese target antes de ejecutar nuevamente." >&2
            return 1
        fi
        echo "  [existe] $(basename "$output_pdb") (cadena '${chain:-<vacía>}')"
        return
    fi

    if [[ "$DRY_RUN" -eq 1 ]]; then
        echo "  [crearía] $output_pdb (cadena '${chain:-<vacía>}')"
        return
    fi

    awk -v selected_chain="$chain" \
        'substr($0,1,6) == "ATOM  " && substr($0,22,1) == selected_chain {print} END {print "END"}' \
        "$source_pdb" > "$output_pdb"

    if ! grep -q '^ATOM  ' "$output_pdb"; then
        echo "ERROR: no se extrajeron átomos de la cadena '$chain' en $source_pdb" >&2
        return 1
    fi
    echo "  [creado] $output_pdb (cadena '${chain:-<vacía>}')"
}

run_fpocket() {
    local case_name="$1"
    local state="$2"
    local target_pdb="$3"
    local output_parent="$ROOT_DIR/resultados-fpocket/$case_name"
    local staged_input="$output_parent/${state}_target.pdb"
    local result_dir="$output_parent/${state}_target_out"
    local result_marker="$result_dir/${state}_target_info.txt"

    if [[ -s "$result_marker" ]]; then
        echo "  [fpocket $state: existe] $result_dir"
        return
    fi
    if [[ -e "$result_dir" ]]; then
        echo "ERROR: resultado fpocket incompleto ya existente: $result_dir" >&2
        echo "       Revíselo y muévalo antes de volver a ejecutar." >&2
        return 1
    fi

    if [[ "$DRY_RUN" -eq 1 ]]; then
        echo "  [fpocket $state: ejecutaría]"
        print_command mkdir -p "$output_parent"
        print_command cp "$target_pdb" "$staged_input"
        print_command "$FPOCKET_BIN" -f "$(basename "$staged_input")"
        return
    fi

    mkdir -p "$output_parent"
    cp "$target_pdb" "$staged_input"
    (
        cd "$output_parent"
        "$FPOCKET_BIN" -f "$(basename "$staged_input")"
    ) 2>&1 | tee "$output_parent/fpocket_${state}.log"

    if [[ ! -s "$result_marker" ]]; then
        echo "ERROR: fpocket terminó pero no generó $result_marker" >&2
        return 1
    fi
    echo "  [fpocket $state: terminado] $result_dir"
}

run_p2rank() {
    local case_name="$1"
    local state="$2"
    local target_pdb="$3"
    local result_dir="$ROOT_DIR/resultados-p2rank/$case_name/$state"
    local result_marker="$result_dir/$(basename "$target_pdb")_predictions.csv"
    local points_marker="$result_dir/visualizations/data/$(basename "$target_pdb")_points.pdb.gz"
    local -a p2rank_command=(
        "$PYTHON_BIN" "$SCRIPT_DIR/exportar_sas_p2rank.py"
        --target "$target_pdb" --output-dir "$result_dir" --p2rank-bin "$P2RANK_BIN"
    )
    if [[ -n "$THREADS" ]]; then
        p2rank_command+=(--threads "$THREADS")
    fi

    if [[ -e "$result_dir" && ( ! -s "$result_marker" || ! -s "$points_marker" ) ]]; then
        echo "ERROR: resultado P2Rank incompleto ya existente: $result_dir" >&2
        echo "       Revíselo y muévalo antes de volver a ejecutar." >&2
        return 1
    fi
    if [[ "$DRY_RUN" -eq 1 ]]; then
        echo "  [P2Rank $state + SAS exactos: validaría/exportaría]"
        print_command "${p2rank_command[@]}"
        return
    fi
    "${p2rank_command[@]}"
    if [[ ! -s "$result_marker" || ! -s "$points_marker" || \
          ! -s "$result_dir/$(basename "$target_pdb")_sas_exact.csv" ]]; then
        echo "ERROR: P2Rank no generó predicciones, visualización y SAS exactos en $result_dir" >&2
        return 1
    fi
    echo "  [P2Rank $state + SAS exactos: terminado] $result_dir"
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
            echo "ERROR: no existe la carpeta $requested_dir" >&2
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

MANIFEST="$ROOT_DIR/targets_manifest.csv"
MANIFEST_TMP=""
if [[ "$DRY_RUN" -eq 0 ]]; then
    MANIFEST_TMP="$(mktemp "$ROOT_DIR/.targets_manifest.XXXXXX")"
    trap '[[ -n "${MANIFEST_TMP:-}" && -e "$MANIFEST_TMP" ]] && rm -f "$MANIFEST_TMP"' EXIT
    echo 'case,ligand,apo_source,apo_chain,apo_target,holo_source,holo_chain,holo_target,fpocket_apo,fpocket_holo,p2rank_apo,p2rank_holo' > "$MANIFEST_TMP"
fi

processed=0
omitted=0
for case_dir in "${CASE_DIRS[@]}"; do
    case_name="$(basename "$case_dir")"
    apo_aligned="$case_dir/apo_aligned.pdb"
    apo_protein="$case_dir/apo_protein.pdb"
    holo_protein="$case_dir/holo_protein.pdb"
    apo_target="$case_dir/apo_target.pdb"
    holo_target="$case_dir/holo_target.pdb"

    echo
    echo "=== $case_name ==="

    missing_inputs=()
    for required in "$apo_aligned" "$holo_protein"; do
        if [[ ! -s "$required" ]]; then
            missing_inputs+=("$required")
        fi
    done

    if [[ "$DOCKING_CHAINS" -eq 1 ]]; then
        for required in "$case_dir/dock_apo/receptor.gpf" "$case_dir/redock_holo/receptor.gpf"; do
            if [[ ! -s "$required" ]]; then
                missing_inputs+=("$required")
            fi
        done
    fi

    if ((${#missing_inputs[@]})); then
        if [[ "$SKIP_MISSING" -eq 1 ]]; then
            echo "  [omitido] faltan entradas: ${missing_inputs[*]}" >&2
            ((omitted += 1))
            continue
        fi
        echo "ERROR: faltan entradas: ${missing_inputs[*]}" >&2
        exit 1
    fi

    mapfile -t ligand_candidates < <(
        find "$case_dir" -maxdepth 1 -xtype f -name '*.pdb' \
            ! -name 'apo_*' ! -name 'holo_*' -print | sort
    )
    if ((${#ligand_candidates[@]} != 1)); then
        if [[ "$SKIP_MISSING" -eq 1 ]]; then
            echo "  [omitido] esperaba un único PDB de ligando y encontré ${#ligand_candidates[@]}." >&2
            ((omitted += 1))
            continue
        fi
        echo "ERROR: esperaba un único PDB de ligando en $case_dir y encontré ${#ligand_candidates[@]}." >&2
        printf '  %s\n' "${ligand_candidates[@]}" >&2
        exit 1
    fi
    ligand="${ligand_candidates[0]}"
    echo "  Ligando: $(basename "$ligand")"

    if [[ "$DOCKING_CHAINS" -eq 1 ]]; then
        prepare_command=(
            "$SCRIPT_DIR/preparar_targets.sh"
            --root "$(dirname "$case_dir")"
            --case "$case_name"
            --docking-chains
            --min-chain-residues "$MIN_CHAIN_RESIDUES"
        )
        if [[ "$DRY_RUN" -eq 1 ]]; then
            prepare_command+=(--dry-run)
        fi
        if ! "${prepare_command[@]}"; then
            if [[ "$SKIP_MISSING" -eq 1 ]]; then
                echo "  [omitido] no se pudieron preparar los targets." >&2
                ((omitted += 1))
                continue
            fi
            exit 1
        fi
        if [[ "$DRY_RUN" -eq 1 ]]; then
            apo_chain="<grilla>"
            holo_chain="<grilla>"
        else
            if ! apo_chain="$(awk 'substr($0,1,6) == "ATOM  " {seen[substr($0,22,1)]=1} END {if (length(seen) != 1) exit 1; for (c in seen) print c}' "$apo_target")" ||
               ! holo_chain="$(awk 'substr($0,1,6) == "ATOM  " {seen[substr($0,22,1)]=1} END {if (length(seen) != 1) exit 1; for (c in seen) print c}' "$holo_target")"; then
                if [[ "$SKIP_MISSING" -eq 1 ]]; then
                    echo "  [omitido] los targets no contienen una única cadena." >&2
                    ((omitted += 1))
                    continue
                fi
                echo "ERROR: los targets de $case_name no contienen una única cadena." >&2
                exit 1
            fi
        fi
        chain_source="grillas de docking"
    else
        write_protein_only "$apo_aligned" "$apo_protein"
        if [[ "$AUTO_CHAINS" -eq 1 ]]; then
        apo_chain="$(select_target_chain "$apo_aligned" "$ligand")"
        holo_chain="$(select_target_chain "$holo_protein" "$ligand")"
        chain_source="selección espacial automática"
        else
            IFS=$'\t' read -r apo_chain holo_chain < <(read_manual_chains "$case_name")
            chain_source="tabla manual $(basename "$CHAINS_FILE")"
        fi

        write_target_chain "$apo_aligned" "$apo_chain" "$apo_target"
        write_target_chain "$holo_protein" "$holo_chain" "$holo_target"
    fi
    echo "  Cadenas target: apo='${apo_chain:-<vacía>}' holo='${holo_chain:-<vacía>}' ($chain_source)"

    if [[ "$PROGRAM" == "both" || "$PROGRAM" == "fpocket" ]]; then
        run_fpocket "$case_name" apo "$apo_target"
        run_fpocket "$case_name" holo "$holo_target"
    fi

    if [[ "$PROGRAM" == "both" || "$PROGRAM" == "p2rank" ]]; then
        if ! run_p2rank "$case_name" apo "$apo_target" ||
           ! run_p2rank "$case_name" holo "$holo_target"; then
            if [[ "$SKIP_MISSING" -eq 1 ]]; then
                echo "  [omitido] P2Rank no quedó completo para ambos estados." >&2
                ((omitted += 1))
                continue
            fi
            exit 1
        fi
    fi

    if [[ "$DRY_RUN" -eq 0 ]]; then
        printf '%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s\n' \
            "$case_name" "$(basename "$ligand")" "$apo_aligned" "$apo_chain" "$apo_target" \
            "$holo_protein" "$holo_chain" "$holo_target" \
            "$ROOT_DIR/resultados-fpocket/$case_name/apo_target_out" \
            "$ROOT_DIR/resultados-fpocket/$case_name/holo_target_out" \
            "$ROOT_DIR/resultados-p2rank/$case_name/apo" \
            "$ROOT_DIR/resultados-p2rank/$case_name/holo" >> "$MANIFEST_TMP"
    fi
    ((processed += 1))
done

if [[ "$DRY_RUN" -eq 0 ]]; then
    mv "$MANIFEST_TMP" "$MANIFEST"
    MANIFEST_TMP=""
    echo
    echo "Manifiesto: $MANIFEST"
fi

echo
echo "Casos procesados: $processed"
echo "Casos omitidos: $omitted"
if [[ "$DRY_RUN" -eq 1 ]]; then
    echo "Modo dry-run: no se creó ni modificó ningún archivo."
fi
