# Boltz cosolvent-probe viewer

Visor 3D interactivo de sondas de cosolvente (**fenol** / **etanol**, ×1/×3/×5) predichas por
[Boltz](https://github.com/jwohlwend/boltz) y **superpuestas sobre la estructura cristalográfica**
de cada proteína, para ver si las sondas caen en el sitio de unión del ligando real.

**Live:** https://volks24.github.io/boltz-cosolvent-probes/

## Qué se ve

- `index.html` — grilla de 128 sistemas. Filtro por veredicto (confirmed / partial / miss) y
  buscador por PDB o ligando. Las 6 barritas de color = distancia mínima sonda→ligando por condición.
- `viewer.html?id=<PDBID>` — visor NGL: proteína del cristal (cartoon) + ligando cristalográfico
  (sticks) + sondas de Boltz de las 6 condiciones superpuestas. Controles: toggle por condición,
  slider "distancia máx. al ligando", tamaño de sonda, halo translúcido, superficie, tabla de
  distancias mínimas y tooltips.

## Métrica

Distancia **mínima átomo–átomo** entre cada molécula de sonda y cualquier ligando drug-like del
cristal (aguas / iones / crioprotectores / glicanos / buffers excluidos). `< 2.5 Å` = la sonda
solapa el ligando real → **CONFIRMED**. Resultado global: **102 / 122** proteínas confirmadas;
el fenol supera al etanol (80 % vs. 69 % con ×5) y más copias de sonda mejoran el acierto.

## Datos

- `data/<PDBID>/crystal.pdb` — proteína + ligando drug-like del cristal (frame cristalográfico).
- `data/<PDBID>/probes.pdb` — sondas de Boltz de las 6 condiciones, ya superpuestas.
  ResName = `PH1/PH3/PH5` (fenol ×1/×3/×5) o `ET1/ET3/ET5` (etanol); B-factor = distancia de esa
  molécula al ligando.
- `manifest.json` — metadatos por sistema.

## Correr localmente

```bash
python3 -m http.server 8765   # http://localhost:8765/  (fetch() no anda con file://)
```

NGL se carga desde jsDelivr. El pipeline de análisis (superposición, CSVs, heatmaps) vive en el
repo de trabajo, no acá.
