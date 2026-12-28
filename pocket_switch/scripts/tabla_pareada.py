#!/usr/bin/env python3
"""Tabla Apo vs Holo resumida (solo Combined) + tabla suplementaria (todas las medidas), solo con los sistemas que
tienen prediccion con la sonda en el pocket tanto para etanol como para fenol (mismos sistemas en las dos sondas).
CLASIFICACION NUEVA: tipo de pocket de Clasificacion_nueva/clasificacion_nueva.csv (Pipeline_Clasificacion_Pockets/
resultados_nuevos); se excluyen discardable y unclassified (tambien de "all"). Copia de
Set_Replicas/results_apo_holo_pareado/tabla_pareada.py; solo cambian la clasificacion, el filtro y las rutas.
Lee results_apo_o_holo_delta_chi/sistemas_apo_holo_delta_chi.csv (no recalcula ninguna distancia).
Celda: mediana [IQR] entre sistemas de (d_Apo - d_Holo)/max x 100; * = Wilcoxon contra 0, p < 0,05.
Salidas (solo pocket): sistemas_pareados.csv, tabla_pareada.csv (incluye 'all' solo en el CSV).
Las figuras las dibuja tablas_solo_pocket.py.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import wilcoxon  # noqa: E402

import switch_paths as paths
H = paths.OUTPUT / "tablas_finales"
SR = paths.OUTPUT
S = pd.read_csv(SR / "results_apo_o_holo_delta_chi/sistemas_apo_holo_delta_chi.csv")
both = S.groupby("case_id").probe.nunique().loc[lambda s: s == 2].index
S = S[S.case_id.isin(both)].copy()
S["pocket_type_old"] = S.pocket_type
S["pocket_type"] = S.case_id.map(pd.read_csv(paths.CLASSIFICATION).set_index("system").classification)
print("pareados (clasificacion nueva):", S.drop_duplicates("case_id").pocket_type.value_counts(dropna=False).to_dict())
S = S[S.pocket_type.isin(("cryptic", "flexible", "rigid"))].copy()
S.drop(columns=[c for c in S if c.startswith("protein_")]).to_csv(H / "sistemas_pareados.csv", index=False)   # solo pocket
print("sistemas con ambas sondas:", len(both), "| con tipo cryptic/flexible/rigid:", S.case_id.nunique(), "| filas:", len(S))

ALLMET = [("backbone_rmsd", "Backbone RMSD"), ("sidechain_rmsd", "Side-chain RMSD"), ("dchi1", "χ1 angle difference (|Δχ1|)"),
          ("phipsi_dev", "φ/ψ deviation"), ("combined", "Combined (RMSD + χ1 + φ/ψ)")]
LEV = [("pocket", "Pocket (≤ 7 Å from the ligand center of mass)")]   # solo pocket
TYP = [("cryptic", "Cryptic"), ("flexible", "Flexible"), ("rigid", "Rigid")]
PR = [("ethanol", "Ethanol ×1", "#2a78d6"), ("phenol", "Phenol ×1", "#c9531f")]
COLS = [(p, t) for p, _, _ in PR for t, _ in TYP]
grp = lambda p, t: S[(S.probe == p) & ((S.pocket_type == t) | (t == "all"))]
rows, cell = [], {}
for lvl, _ in LEV:
    for met, lab in ALLMET:
        for p in ("ethanol", "phenol"):
            for t in ("cryptic", "flexible", "rigid", "all"):
                v = grp(p, t)[f"{lvl}_{met}_rel"].dropna()
                pv = wilcoxon(v).pvalue if (v != 0).sum() > 0 else 1.0
                q1, md, q3 = v.quantile([.25, .5, .75])
                cell[(lvl, met, p, t)] = (md, q1, q3, pv)
                rows.append(dict(level=lvl, measure=lab, metric=met, probe=p, pocket_type=t, n_systems=len(v),
                                 median_pct_closer_to_holo=round(md, 1), q25=round(q1, 1), q75=round(q3, 1),
                                 mean=round(v.mean(), 1), wilcoxon_p=pv,
                                 apo_holo_crystals_median_backbone_rmsd=round(grp(p, t)[f"{lvl}_backbone_rmsd_AH"].median(), 3)))
R = pd.DataFrame(rows)
R.to_csv(H / "tabla_pareada.csv", index=False)

POS, NEG, LINE, MUT = "#cfe8d8", "#f4d6d6", "#c9c7c1", "#5f5e59"
plt.rcParams.update({"font.size": 10, "pdf.fonttype": 42})
fmt = lambda v: f"{(round(v) + 0):+d}%"
NOTE_COMMON = (
    "Values: how much closer the predicted structure is to the Holo than to the Apo crystal structure, in % (positive = closer to Holo; 0 = equally close);\n"
    "median [interquartile range] across systems. * and shading: Wilcoxon signed-rank test vs 0, p < 0.05. Only systems with predictions for both probes\n"
    "(same systems for ethanol and phenol). Pocket type: new classification. Pocket: Holo residues with any heavy atom ≤ 7 Å from the ligand\n"
    "center of mass. Details in Methods.")


def draw(mets, name, show_ref, note):
    x0, w = .34, .108
    cx = [x0 + w * (i + .5) + (.012 if i >= 3 else 0) for i in range(6)]
    nrow = 3 + sum(1 + len(mets) + (1 if show_ref else 0) for _ in LEV)
    fig = plt.figure(figsize=(12, .5 * nrow + 1.1))
    a = fig.add_axes((.01, .9 / (.5 * nrow + 1.1) + .02, .98, 1 - (.9 / (.5 * nrow + 1.1) + .03)))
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
        a.text(x, y + .5, f"{len(grp(p, t))}", ha="center", va="center", color=MUT, fontsize=9.4)
    a.plot([0, 1.01], [y + 1, y + 1], color="#0b0b0b", lw=1.1)
    y += 1
    for lvl, llab in LEV:
        a.text(.005, y + .55, llab, va="center", fontweight="bold")
        y += 1
        for met, lab in mets:
            if met == "combined" and len(mets) > 1:
                a.plot([.015, 1.01], [y + .04, y + .04], color=LINE, lw=.6)
            a.text(.02, y + .5, lab, va="center", fontweight="bold" if met == "combined" else "normal")
            for x, (p, t) in zip(cx, COLS):
                md, q1, q3, pv = cell[(lvl, met, p, t)]
                sig = pv < .05
                if sig:
                    a.add_patch(plt.Rectangle((x - w / 2 + .004, y + .1), w - .008, .8, color=POS if md >= 0 else NEG, lw=0))
                a.text(x, y + .36, fmt(md) + ("*" if sig else ""), ha="center", va="center", fontsize=10, fontweight="bold" if sig else "normal")
                a.text(x, y + .74, f"[{fmt(q1)}, {fmt(q3)}]", ha="center", va="center", fontsize=7.6, color="#3b3a36")
            y += 1
        if show_ref:
            a.text(.02, y + .5, "Apo vs Holo crystals (median backbone RMSD)", va="center", color=MUT, fontsize=8.8)
            for x, (p, t) in zip(cx, COLS):
                a.text(x, y + .5, f"{grp(p, t)[f'{lvl}_backbone_rmsd_AH'].median():.2f} Å", ha="center", va="center", color=MUT, fontsize=8.8)
            y += 1
        a.plot([0, 1.01], [y, y], color=LINE if lvl == "pocket" else "#0b0b0b", lw=.8 if lvl == "pocket" else 1.1)
    fig.text(.012, .012, note, fontsize=8.2, color=MUT, va="bottom")
    for e in ("png", "pdf"):
        fig.savefig(H / f"{name}.{e}", dpi=300, facecolor="white")
    plt.close(fig)


if False:  # figuras: tablas_solo_pocket.py (solo pocket)
  draw([ALLMET[-1]], "tabla_principal_combined", True,
     "Combined: mean of RMSD (backbone and side chains), χ1 rotamer difference and φ/ψ deviation, equal weight.\n" + NOTE_COMMON)
  draw(ALLMET, "tabla_suplementaria_medidas", True, NOTE_COMMON)
pd.set_option("display.width", 250)
print(R[["level", "metric", "probe", "pocket_type", "n_systems", "median_pct_closer_to_holo", "q25", "q75", "wilcoxon_p",
         "apo_holo_crystals_median_backbone_rmsd"]].to_string(index=False))
