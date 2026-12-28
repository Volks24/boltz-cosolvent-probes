#!/usr/bin/env bash

set -Eeuo pipefail

INPUT=""
COUNT=""
OUTPUT=""
MANIFEST_TMP=""

usage() {
    cat <<'EOF'
Uso:
  bash crear_manifest_sistemas.sh --input DIR --count N --output MANIFEST.tsv

Opciones:
  --input DIR          Carpeta que contiene los sistemas.
  --count N            Cantidad de sistemas que se incluirán (entero mayor que 0).
  --output ARCHIVO     Manifest TSV que se creará.
  -h, --help           Muestra esta ayuda.

Se seleccionan los primeros N directorios Clu*_Apo*_Holo* que contienen
resultados de docking APO y redocking HOLO no vacíos:
  dock_apo/ligand.dlg
  redock_holo/ligand.dlg
Se conserva el orden devuelto por la carpeta, sin reordenarlo por nombre.
El manifest contiene una columna system_path con rutas absolutas.
EOF
}

cleanup() {
    if [[ -n "$MANIFEST_TMP" && -e "$MANIFEST_TMP" ]]; then
        rm -f -- "$MANIFEST_TMP"
    fi
}
trap cleanup EXIT

while (($#)); do
    case "$1" in
        --input)
            if (($# < 2)); then echo "ERROR: --input requiere una ruta." >&2; exit 2; fi
            INPUT="$2"
            shift 2
            ;;
        --count|--cantidad)
            if (($# < 2)); then echo "ERROR: --count requiere un valor." >&2; exit 2; fi
            COUNT="$2"
            shift 2
            ;;
        --output)
            if (($# < 2)); then echo "ERROR: --output requiere una ruta." >&2; exit 2; fi
            OUTPUT="$2"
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

if [[ -z "$INPUT" || -z "$COUNT" || -z "$OUTPUT" ]]; then
    echo "ERROR: debe indicar --input, --count y --output." >&2
    usage >&2
    exit 2
fi
if [[ ! "$COUNT" =~ ^[1-9][0-9]*$ ]]; then
    echo "ERROR: --count debe ser un entero mayor que 0." >&2
    exit 2
fi
if [[ ! -d "$INPUT" ]]; then
    echo "ERROR: no existe la carpeta de entrada: $INPUT" >&2
    exit 1
fi

INPUT="$(cd "$INPUT" && pwd)"
mkdir -p -- "$(dirname "$OUTPUT")"
OUTPUT="$(cd "$(dirname "$OUTPUT")" && pwd)/$(basename "$OUTPUT")"

mapfile -d '' -t CANDIDATES < <(
    find "$INPUT" -mindepth 1 -maxdepth 1 -type d \
        -name 'Clu*_Apo*_Holo*' -print0
)

declare -a SYSTEMS=()
for system in "${CANDIDATES[@]}"; do
    if [[ -s "$system/dock_apo/ligand.dlg" && \
          -s "$system/redock_holo/ligand.dlg" ]]; then
        SYSTEMS+=("$system")
    fi
done

if ((${#SYSTEMS[@]} < COUNT)); then
    echo "ERROR: se solicitaron $COUNT sistemas con docking, pero sólo se encontraron ${#SYSTEMS[@]} de ${#CANDIDATES[@]} candidatos en $INPUT." >&2
    echo "       Cada sistema debe contener dock_apo/ligand.dlg y redock_holo/ligand.dlg no vacíos." >&2
    exit 1
fi

for ((index = 0; index < COUNT; index++)); do
    if [[ "${SYSTEMS[index]}" == *$'\t'* || "${SYSTEMS[index]}" == *$'\n'* ]]; then
        echo "ERROR: una ruta contiene tabulaciones o saltos de línea y no puede escribirse en TSV." >&2
        exit 1
    fi
done

MANIFEST_TMP="$(mktemp "$(dirname "$OUTPUT")/.manifest_sistemas.XXXXXX")"
printf 'system_path\n' > "$MANIFEST_TMP"
for ((index = 0; index < COUNT; index++)); do
    printf '%s\n' "${SYSTEMS[index]}" >> "$MANIFEST_TMP"
done
mv -- "$MANIFEST_TMP" "$OUTPUT"
MANIFEST_TMP=""

echo "Manifest creado: $OUTPUT"
echo "Sistemas incluidos: $COUNT de ${#SYSTEMS[@]} con docking (${#CANDIDATES[@]} candidatos totales)"
