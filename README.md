# Visor web — Boltz cosolvent probes

Sitio estático (NGL 2.3.1, estilo mol-viewer) para inspeccionar las sondas de Boltz
superpuestas sobre cada cristal.

## Correr localmente
```bash
cd Boltz_Arcon/analysis/web
python3 -m http.server 8765
# abrir http://localhost:8765/
```
(Hace falta un servidor HTTP: `fetch()` no funciona con `file://`.)

## Estructura
- `index.html` — grilla de 128 sistemas, filtro por veredicto y buscador.
- `viewer.html` + `viewer.js` — visor 3D, se abre con `viewer.html?id=<PDBID>`.
- `manifest.json` — metadatos por sistema (ligando, distancia mínima por condición, veredicto).
- `data/<PDBID>/crystal.pdb` — proteína + ligando drug-like del cristal (frame cristalográfico).
- `data/<PDBID>/probes.pdb` — sondas de Boltz de las 6 condiciones, ya superpuestas.
  ResName = `PH1/PH3/PH5` (fenol ×1/×3/×5) o `ET1/ET3/ET5` (etanol); B-factor = distancia
  de esa molécula al ligando (usado por el slider "dist. máx.").

## Regenerar datos
```bash
python analysis/build_web.py     # env base (biopython); ~25 s
```

## Publicar en GitHub Pages
Copiar `web/` a `mol-viewer/docs/boltz_probes/` (o similar) y commitear. NGL se carga
desde jsDelivr; si preferís self-hosted, bajá `ngl.js` al repo y cambiá el `<script src>`
en `viewer.html`.
