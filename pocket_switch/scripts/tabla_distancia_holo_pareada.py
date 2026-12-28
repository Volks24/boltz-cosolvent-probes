#!/usr/bin/env python3
"""Tabla suplementaria: cuan lejos del cristal Holo estan las predicciones con la sonda en el pocket, en unidades
absolutas, solo con los sistemas que tienen prediccion para etanol y fenol (los mismos de tabla_pareada.py).
CLASIFICACION NUEVA (Clasificacion_nueva/clasificacion_nueva.csv); se excluyen discardable y unclassified (tambien de "all").
Copia de Set_Replicas/results_apo_holo_pareado/tabla_distancia_holo_pareada.py; solo cambian la clasificacion y las rutas.
Misma seleccion de modelos y mismas medidas que results_distancia_absoluta_holo/tabla_distancia_holo.py (no recalcula
distancias: lee los CSV por modelo ya generados). Por sistema x sonda: media de sus modelos.
Celda: media +- SD entre sistemas (arriba); mediana [IQR] (gris).
Salidas (solo pocket): tabla_distancia_holo_pareada.csv. La figura la dibuja tablas_solo_pocket.py.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

import switch_paths as paths
H = paths.OUTPUT / "tablas_finales"
ROOT = paths.OUTPUT
AH, DC = ROOT / "results_apo_o_holo", ROOT / "results_apo_o_holo_delta_chi"
CUT = 2.5
cls = pd.read_csv(paths.CLASSIFICATION).set_index("system").classification
m = pd.concat([pd.read_csv(AH / f) for f in ("modelos_apo_holo.csv", "modelos_apo_holo_distancia_sin_interaccion.csv",
                                              "modelos_apo_holo_dist_extra.csv")], ignore_index=True)
inv = pd.read_csv(paths.DATA / "results_apo_holo_interaction_pipeline/inventory.csv", usecols=["group_id", "state", "model", "run"], low_memory=False)
r = pd.concat([pd.read_csv(paths.ROC / f"results_{s}/probe_runs.csv",
                           usecols=["run", "model", "best_min_dist"], low_memory=False) for s in ("apo", "holo")])
m = m.drop_duplicates(["group_id", "state", "model"]).merge(inv, on=["group_id", "state", "model"]).merge(r, on=["run", "model"])
m = m[(m.best_min_dist <= CUT) & (m.status == "ok")]
dc = pd.read_csv(DC / "modelos_delta_chi.csv")
dc = dc[dc.status == "ok"][["group_id", "state", "model"] + [c for c in dc if "_dchi1_" in c]]
m = m.merge(dc, on=["group_id", "state", "model"], how="inner")
pair = set(pd.read_csv(H / "sistemas_pareados.csv").case_id)  # escrito por tabla_pareada.py (ya filtrado)
m = m[m.case_id.isin(pair)]
num = [c for c in m if c.endswith(("_PH", "_AH"))]
S = m.groupby(["case_id", "probe"])[num].mean().reset_index()
S["pocket_type"] = S.case_id.map(cls)
assert S.case_id.nunique() == len(pair) and (S.groupby("case_id").probe.nunique() == 2).all()
print("modelos", len(m), "| sistemas", S.case_id.nunique())

MET = [("backbone_rmsd", "Backbone RMSD", "Å", 2), ("sidechain_rmsd", "Side-chain RMSD", "Å", 2),
       ("dchi1", "χ1 angle difference (|Δχ1|)", "°", 1), ("phipsi_dev", "φ/ψ deviation", "°", 1)]
LEV = [("pocket", "Pocket (≤ 7 Å from the ligand center of mass)")]   # solo pocket
TYP = [("cryptic", "Cryptic"), ("flexible", "Flexible"), ("rigid", "Rigid")]
PR = [("ethanol", "Ethanol ×1", "#2a78d6"), ("phenol", "Phenol ×1", "#c9531f")]
COLS = [(p, t) for p, _, _ in PR for t, _ in TYP]
rows = []
for lvl, _ in LEV:
    for met, lab, unit, _ in MET:
        for p in ("ethanol", "phenol"):
            for t in ("cryptic", "flexible", "rigid", "all"):
                g = S[(S.probe == p) & ((S.pocket_type == t) | (t == "all"))]
                v, c = g[f"{lvl}_{met}_PH"], g[f"{lvl}_{met}_AH"]
                rows.append(dict(level=lvl, measure=lab, unit=unit, probe=p, pocket_type=t, n_systems=len(g),
                                 mean_to_holo=v.mean(), sd_to_holo=v.std(), median_to_holo=v.median(),
                                 q25_to_holo=v.quantile(.25), q75_to_holo=v.quantile(.75),
                                 mean_apo_vs_holo_crystals=c.mean(), median_apo_vs_holo_crystals=c.median()))
T = pd.DataFrame(rows)
T.round(6).to_csv(H / "tabla_distancia_holo_pareada.csv", index=False)
q = lambda lvl, lab, p, t: T[(T.level == lvl) & (T.measure == lab) & (T.probe == p) & (T.pocket_type == t)].iloc[0]

LINE, MUT = "#c9c7c1", "#5f5e59"
plt.rcParams.update({"font.size": 10, "pdf.fonttype": 42})
x0, w = .29, .1213
cx = [x0 + w * (i + .5) + (.012 if i >= 3 else 0) for i in range(6)]
nrow = 3 + sum(1 + len(MET) for _ in LEV)
fig = plt.figure(figsize=(13.2, .47 * nrow + 1.2))
a = fig.add_axes((.01, .12, .98, .87))
a.set_xlim(0, 1.01); a.set_ylim(nrow, 0); a.axis("off")
y = 0
for k, (p, lab, col) in enumerate(PR):
    xa, xb = x0 + w * 3 * k + (.012 if k else 0), x0 + w * 3 * (k + 1) + (.012 if k else 0)
    a.text((xa + xb) / 2, y + .5, lab, ha="center", va="center", fontweight="bold", fontsize=11, color=col)
    a.plot([xa + .005, xb - .005], [y + .95] * 2, color="#0b0b0b", lw=.8)
y += 1
for x, (p, t) in zip(cx, COLS):
    a.text(x, y + .5, dict(TYP)[t], ha="center", va="center", fontweight="bold", fontsize=9.6)
y += 1
a.text(.005, y + .5, "Systems (n)", va="center", color=MUT)
for x, (p, t) in zip(cx, COLS):
    a.text(x, y + .5, f"{int(q('pocket', MET[0][1], p, t).n_systems)}", ha="center", va="center", color=MUT, fontsize=9.4)
a.plot([0, 1.01], [y + 1, y + 1], color="#0b0b0b", lw=1.1)
y += 1
for lvl, llab in LEV:
    a.text(.005, y + .55, llab, va="center", fontweight="bold")
    y += 1
    for met, lab, unit, dec in MET:
        a.text(.02, y + .5, f"{lab} ({unit})", va="center")
        for x, (p, t) in zip(cx, COLS):
            v = q(lvl, lab, p, t)
            a.text(x, y + .34, f"{v.mean_to_holo:.{dec}f} ± {v.sd_to_holo:.{dec}f}", ha="center", va="center", fontsize=10)
            a.text(x, y + .74, f"{v.median_to_holo:.{dec}f} [{v.q25_to_holo:.{dec}f}–{v.q75_to_holo:.{dec}f}]",
                   ha="center", va="center", fontsize=8.2, color=MUT)
        y += 1
    a.plot([0, 1.01], [y, y], color=LINE if lvl == "pocket" else "#0b0b0b", lw=.8 if lvl == "pocket" else 1.1)
fig.text(.012, .012,
         "Deviation of the predicted structure from the Holo crystal structure when the probe is in the pocket: top, mean ± SD across systems; bottom (grey),\n"
         "median [interquartile range]. The distributions are right-skewed (a few systems deviate strongly), so the median is lower than the mean.\n"
         "Only systems with predictions for both probes (same systems for ethanol and phenol). Pocket type: new classification. Pocket: Holo residues\n"
         "with any heavy atom ≤ 7 Å from the ligand center of mass. Details in Methods.",
         fontsize=8.2, color=MUT, va="bottom")
for e in ("png", "pdf"):
    pass  # figura: tablas_solo_pocket.py (solo pocket)
pd.set_option("display.width", 250)
print(T[["level", "measure", "probe", "pocket_type", "n_systems", "mean_to_holo", "sd_to_holo", "median_to_holo", "q25_to_holo",
         "q75_to_holo", "mean_apo_vs_holo_crystals", "median_apo_vs_holo_crystals"]].round(2).to_string(index=False))
