#!/usr/bin/env bash

set -Eeuo pipefail

# Prepara las entradas de proteina que consumen fpocket y P2Rank.
# Puede ejecutarse como programa independiente; no requiere ninguno de esos
# dos programas instalado.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$SCRIPT_DIR"
CHAINS_FILE=""
MANIFEST=""
MIN_CHAIN_RESIDUES=50
CONTACT_CUTOFF=4.0
AUTO_CHAINS=0
DOCKING_CHAINS=0
DRY_RUN=0

declare -a REQUESTED_CASES=()

usage() {
    cat <<'EOF'
Uso:
  bash preparar_targets.sh [opciones]

Opciones:
  --root DIR                 Carpeta que contiene Clu*_Apo*_Holo*.
                             Por defecto: carpeta del script.
  --case NOMBRE              Prepara solamente una carpeta (se puede repetir).
  --chains-file CSV          Tabla: case,apo_chain,holo_chain.
                             Por defecto: <root>/cadenas_target.csv.
  --auto-chains              Elige las cadenas por proximidad al ligando.
  --docking-chains           Elige las cadenas que intersectan la grilla de
                             dock_apo/receptor.gpf y redock_holo/receptor.gpf.
  --min-chain-residues N     Mínimo de residuos para una cadena target.
                             Por defecto: 50.
  --contact-cutoff ANGSTROM  Distancia de contacto con el ligando.
                             Por defecto: 4.0.
  --manifest CSV             Manifiesto de salida.
                             Por defecto: <root>/targets_preparados.csv.
  --dry-run                  Valida y muestra las acciones sin escribir.
  -h, --help                 Muestra esta ayuda.

Entradas requeridas siempre por caso:
  apo_aligned.pdb
  holo_protein.pdb

Entradas según el modo de selección:
  manual:             <root>/cadenas_target.csv
  --auto-chains:      un único PDB de ligando
  --docking-chains:   dock_apo/receptor.gpf y redock_holo/receptor.gpf

Salidas por caso:
  apo_protein.pdb  (todos los registros ATOM de apo_aligned.pdb)
  apo_target.pdb   (cadena apo seleccionada)
  holo_target.pdb  (cadena holo seleccionada)

Los archivos existentes no se reemplazan. Si un target existente contiene
otra cadena, el programa termina con error para evitar mezclar resultados.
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
        --min-chain-residues)
            MIN_CHAIN_RESIDUES="$2"
            shift 2
            ;;
        --contact-cutoff)
            CONTACT_CUTOFF="$2"
            shift 2
            ;;
        --manifest)
            MANIFEST="$2"
            shift 2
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

if [[ ! "$MIN_CHAIN_RESIDUES" =~ ^[1-9][0-9]*$ ]]; then
    echo "ERROR: --min-chain-residues debe ser un entero positivo." >&2
    exit 2
fi
if [[ "$AUTO_CHAINS" -eq 1 && "$DOCKING_CHAINS" -eq 1 ]]; then
    echo "ERROR: use solamente uno de --auto-chains o --docking-chains." >&2
    exit 2
fi
if [[ ! "$CONTACT_CUTOFF" =~ ^([0-9]+([.][0-9]*)?|[.][0-9]+)$ ]] ||
   ! awk -v value="$CONTACT_CUTOFF" 'BEGIN {exit !(value > 0)}'; then
    echo "ERROR: --contact-cutoff debe ser un número positivo." >&2
    exit 2
fi
if [[ ! -d "$ROOT_DIR" ]]; then
    echo "ERROR: no existe la carpeta raíz: $ROOT_DIR" >&2
    exit 1
fi
ROOT_DIR="$(cd "$ROOT_DIR" && pwd)"

absolute_path_from_root() {
    local path="$1"
    if [[ "$path" == /* ]]; then
        printf '%s\n' "$path"
    else
        printf '%s/%s\n' "$ROOT_DIR" "$path"
    fi
}

if [[ -z "$CHAINS_FILE" ]]; then
    CHAINS_FILE="$ROOT_DIR/cadenas_target.csv"
else
    CHAINS_FILE="$(absolute_path_from_root "$CHAINS_FILE")"
fi
if [[ -z "$MANIFEST" ]]; then
    MANIFEST="$ROOT_DIR/targets_preparados.csv"
else
    MANIFEST="$(absolute_path_from_root "$MANIFEST")"
fi

if [[ "$AUTO_CHAINS" -eq 0 && "$DOCKING_CHAINS" -eq 0 && ! -s "$CHAINS_FILE" ]]; then
    echo "ERROR: no encuentro la tabla de cadenas: $CHAINS_FILE" >&2
    echo "       Use --chains-file, --auto-chains o --docking-chains." >&2
    exit 1
fi

write_protein_only() {
    local source_pdb="$1"
    local output_pdb="$2"

    if [[ -s "$output_pdb" ]]; then
        echo "  [existe] $(basename "$output_pdb")"
        return
    fi
    if [[ "$DRY_RUN" -eq 1 ]]; then
        echo "  [crearía] $output_pdb (todos los registros ATOM)"
        return
    fi

    awk 'substr($0,1,6) == "ATOM  " {print} END {print "END"}' \
        "$source_pdb" > "$output_pdb"
    echo "  [creado] $output_pdb"
}

select_docking_chain() {
    local protein_pdb="$1"
    local grid_gpf="$2"

    python3 - "$protein_pdb" "$grid_gpf" "$MIN_CHAIN_RESIDUES" <<'PY'
import math
import sys
from collections import defaultdict

protein_path, grid_path = sys.argv[1], sys.argv[2]
minimum_residues = int(sys.argv[3])
center = npts = None
spacing = None

with open(grid_path, encoding="utf-8", errors="replace") as handle:
    for line in handle:
        fields = line.split()
        if not fields:
            continue
        if fields[0] == "gridcenter" and fields[1].lower() != "auto":
            center = tuple(float(value) for value in fields[1:4])
        elif fields[0] == "npts":
            npts = tuple(int(value) for value in fields[1:4])
        elif fields[0] == "spacing":
            spacing = float(fields[1])

if center is None or npts is None or spacing is None:
    raise SystemExit(
        f"ERROR: faltan gridcenter, npts o spacing explícitos en {grid_path}"
    )

half_size = tuple(points * spacing / 2.0 for points in npts)
chain_atoms = defaultdict(list)
chain_residues = defaultdict(set)
with open(protein_path, encoding="utf-8", errors="replace") as handle:
    for line in handle:
        if line[:6] != "ATOM  " or line[16:17] not in (" ", "A"):
            continue
        try:
            xyz = tuple(float(line[start:end]) for start, end in ((30, 38), (38, 46), (46, 54)))
        except ValueError:
            continue
        chain = line[21:22]
        chain_atoms[chain].append(xyz)
        chain_residues[chain].add((line[22:26], line[26:27]))

ranked = []
inside_by_chain = {}
for chain, atoms in chain_atoms.items():
    if len(chain_residues[chain]) < minimum_residues:
        continue
    inside = sum(
        all(abs(atom[i] - center[i]) <= half_size[i] for i in range(3))
        for atom in atoms
    )
    minimum_sq = min(
        sum((atom[i] - center[i]) ** 2 for i in range(3))
        for atom in atoms
    )
    inside_by_chain[chain] = inside
    ranked.append((-inside, minimum_sq, -len(chain_residues[chain]), chain))

if not ranked or max(inside_by_chain.values(), default=0) == 0:
    raise SystemExit(
        f"ERROR: ninguna cadena con al menos {minimum_residues} residuos "
        f"intersecta la grilla de docking de {grid_path}"
    )

ranked.sort()
selected = ranked[0][3]
selected_atoms = inside_by_chain[selected]
print(
    f"  Grilla {grid_path}: cadena {selected.strip() or '<vacía>'} "
    f"seleccionada ({selected_atoms} átomos dentro)",
    file=sys.stderr,
)
other_intersections = [
    f"{chain.strip() or '<vacía>'}:{count}"
    for chain, count in sorted(inside_by_chain.items())
    if chain != selected and count > 0
]
if other_intersections:
    print(
        "ADVERTENCIA: otras cadenas también intersectan la grilla ("
        + ", ".join(other_intersections)
        + "); revise si el bolsillo está en una interfaz.",
        file=sys.stderr,
    )
print(selected)
PY
}

select_target_chain() {
    local protein_pdb="$1"
    local ligand_pdb="$2"

    python3 - "$protein_pdb" "$ligand_pdb" "$MIN_CHAIN_RESIDUES" "$CONTACT_CUTOFF" <<'PY'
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
        if line[:6] != "ATOM  " or line[16:17] not in (" ", "A"):
            continue
        xyz = coordinates(line)
        if xyz is None or element(line) == "H":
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

    if ! awk -v selected_chain="$chain" \
        'substr($0,1,6) == "ATOM  " && substr($0,22,1) == selected_chain {found=1; exit} END {exit !found}' \
        "$source_pdb"; then
        echo "ERROR: la cadena '$chain' no contiene registros ATOM en $source_pdb" >&2
        return 1
    fi

    if [[ -s "$output_pdb" ]]; then
        existing_chains="$(awk 'substr($0,1,6) == "ATOM  " {seen[substr($0,22,1)]=1} END {for (c in seen) print c}' "$output_pdb")"
        if [[ "$existing_chains" != "$chain" ]]; then
            echo "ERROR: $output_pdb existe, pero no contiene únicamente la cadena '$chain'." >&2
            echo "       Cadenas encontradas: ${existing_chains//$'\n'/,}" >&2
            return 1
        fi
        echo "  [existe] $(basename "$output_pdb") (cadena '$chain')"
        return
    fi
    if [[ "$DRY_RUN" -eq 1 ]]; then
        echo "  [crearía] $output_pdb (cadena '$chain')"
        return
    fi

    awk -v selected_chain="$chain" \
        'substr($0,1,6) == "ATOM  " && substr($0,22,1) == selected_chain {print} END {print "END"}' \
        "$source_pdb" > "$output_pdb"
    echo "  [creado] $output_pdb (cadena '$chain')"
}

declare -a CASE_DIRS=()
if ((${#REQUESTED_CASES[@]})); then
    for requested in "${REQUESTED_CASES[@]}"; do
        if [[ ! -d "$ROOT_DIR/$requested" ]]; then
            echo "ERROR: no existe la carpeta $ROOT_DIR/$requested" >&2
            exit 1
        fi
        CASE_DIRS+=("$ROOT_DIR/$requested")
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

MANIFEST_TMP=""
if [[ "$DRY_RUN" -eq 0 ]]; then
    mkdir -p "$(dirname "$MANIFEST")"
    MANIFEST_TMP="$(mktemp "$(dirname "$MANIFEST")/.targets_preparados.XXXXXX")"
    trap '[[ -n "${MANIFEST_TMP:-}" && -e "$MANIFEST_TMP" ]] && rm -f "$MANIFEST_TMP"' EXIT
    echo 'case,ligand,apo_source,apo_chain,apo_target,holo_source,holo_chain,holo_target' > "$MANIFEST_TMP"
fi

processed=0
for case_dir in "${CASE_DIRS[@]}"; do
    case_name="$(basename "$case_dir")"
    apo_aligned="$case_dir/apo_aligned.pdb"
    holo_protein="$case_dir/holo_protein.pdb"
    apo_protein="$case_dir/apo_protein.pdb"
    apo_target="$case_dir/apo_target.pdb"
    holo_target="$case_dir/holo_target.pdb"
    apo_grid="$case_dir/dock_apo/receptor.gpf"
    holo_grid="$case_dir/redock_holo/receptor.gpf"

    echo
    echo "=== $case_name ==="
    for required in "$apo_aligned" "$holo_protein"; do
        if [[ ! -s "$required" ]]; then
            echo "ERROR: falta la entrada $required" >&2
            exit 1
        fi
    done

    ligand=""
    ligand_name=""
    mapfile -t ligand_candidates < <(
        find "$case_dir" -maxdepth 1 -xtype f -name '*.pdb' \
            ! -name 'apo_*' ! -name 'holo_*' -print | sort
    )
    if ((${#ligand_candidates[@]} == 1)); then
        ligand="${ligand_candidates[0]}"
        ligand_name="$(basename "$ligand")"
        echo "  Ligando de referencia: $ligand_name"
    elif [[ "$AUTO_CHAINS" -eq 1 ]]; then
        echo "ERROR: --auto-chains necesita un único PDB de ligando en $case_dir; encontré ${#ligand_candidates[@]}." >&2
        printf '  %s\n' "${ligand_candidates[@]}" >&2
        exit 1
    else
        echo "  Ligando de referencia: no requerido en este modo"
    fi

    if [[ "$DOCKING_CHAINS" -eq 1 ]]; then
        for required in "$apo_grid" "$holo_grid"; do
            if [[ ! -s "$required" ]]; then
                echo "ERROR: falta la grilla de docking $required" >&2
                exit 1
            fi
        done
        apo_chain="$(select_docking_chain "$apo_aligned" "$apo_grid")"
        holo_chain="$(select_docking_chain "$holo_protein" "$holo_grid")"
        chain_source="grillas de docking"
    elif [[ "$AUTO_CHAINS" -eq 1 ]]; then
        apo_chain="$(select_target_chain "$apo_aligned" "$ligand")"
        holo_chain="$(select_target_chain "$holo_protein" "$ligand")"
        chain_source="selección espacial automática"
    else
        IFS=$'\t' read -r apo_chain holo_chain < <(read_manual_chains "$case_name")
        chain_source="tabla manual $(basename "$CHAINS_FILE")"
    fi
    echo "  Cadenas target: apo='$apo_chain' holo='$holo_chain' ($chain_source)"

    write_protein_only "$apo_aligned" "$apo_protein"
    write_target_chain "$apo_aligned" "$apo_chain" "$apo_target"
    write_target_chain "$holo_protein" "$holo_chain" "$holo_target"

    if [[ "$DRY_RUN" -eq 0 ]]; then
        printf '%s,%s,%s,%s,%s,%s,%s,%s\n' \
            "$case_name" "$ligand_name" \
            "$apo_aligned" "$apo_chain" "$apo_target" \
            "$holo_protein" "$holo_chain" "$holo_target" >> "$MANIFEST_TMP"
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
echo "Casos preparados: $processed"
if [[ "$DRY_RUN" -eq 1 ]]; then
    echo "Modo dry-run: no se creó ni modificó ningún archivo."
fi
