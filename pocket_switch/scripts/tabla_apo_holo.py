#!/usr/bin/env python3
"""Tabla: cuanto mas parecida al cristal Holo que al Apo es la proteina predicha cuando la sonda esta en el pocket.

Lee modelos_apo_holo.csv. Unidad: sistema x sonda (media de sus modelos con la sonda en el pocket; entradas Apo y Holo juntas).
Por sistema y medida: (d_Apo - d_Holo) / max(d_Apo, d_Holo) x 100 (d = RMSD, desviacion media phi/psi o % de residuos con
distinto estado chi1); positivo = mas cerca de Holo, 0 = igual de cerca. Combinado: media de RMSD (backbone y laterales
promediados), rotameros y phi/psi, con igual peso. Celda: mediana [IQR] entre sistemas; * y verde/rojo: Wilcoxon p < 0,05.
Salidas: tabla_apo_holo.png/.pdf, tabla_apo_holo.csv, sistemas_apo_holo.csv"""
from pathlib import Path
import warnings
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

warnings.filterwarnings("ignore", "Mean of empty slice")
import switch_paths as paths
H = paths.OUTPUT / "results_apo_o_holo"
import sys
CUT = float(sys.argv[sys.argv.index("--dist-cut") + 1]) if "--dist-cut" in sys.argv else None
SUF = f"_dist{CUT:g}" if CUT else ""
if CUT:
    # criterio de distancia: sonda a <= CUT A del ligando (best_min_dist de probe_runs), con o sin interaccion
    m = pd.concat([pd.read_csv(H / f) for f in ("modelos_apo_holo.csv", "modelos_apo_holo_distancia_sin_interaccion.csv", "modelos_apo_holo_dist_extra.csv")], ignore_index=True)
    inv = pd.read_csv(paths.DATA / "results_apo_holo_interaction_pipeline/inventory.csv", usecols=["group_id", "state", "model", "run"], low_memory=False)
    r = pd.concat([pd.read_csv(paths.ROC / f"results_{s}/probe_runs.csv", usecols=["run", "model", "best_min_dist"], low_memory=False) for s in ("apo", "holo")])
    m = m.drop_duplicates(["group_id", "state", "model"]).merge(inv, on=["group_id", "state", "model"]).merge(r, on=["run", "model"])
    m = m[m.best_min_dist <= CUT]
else:
    m = pd.read_csv(H / "modelos_apo_holo.csv")
m = m[m.status == "ok"]
print("modelos", len(m))
cls = pd.read_csv(paths.DATA / "results_tipo_pocket_boltz/clasificacion_sistemas_boltz.csv").set_index("system").classification
num = [c for c in m if c.endswith(("_PH", "_PA", "_AH"))]
S = m.groupby(["case_id", "probe"])[num].mean().join(m.groupby(["case_id", "probe"]).size().rename("n_models")).reset_index()
S["pocket_type"] = S.case_id.map(cls)


def rel(dA, dH):
    mx = np.maximum(dA, dH)
    out = np.where(mx > 0, 100 * (dA - dH) / np.where(mx > 0, mx, 1), 0.0)
    return np.where(np.isfinite(dA) & np.isfinite(dH), out, np.nan)


for lvl in ("pocket", "protein"):
    for met in ("backbone_rmsd", "sidechain_rmsd", "chi1_agree", "phipsi_dev"):
        dA, dH = S[f"{lvl}_{met}_PA"].to_numpy(float), S[f"{lvl}_{met}_PH"].to_numpy(float)
        if met == "chi1_agree":
            dA, dH = 100 - dA, 100 - dH
        S[f"{lvl}_{met}_rel"] = rel(dA, dH)
    S[f"{lvl}_combined_rel"] = pd.concat([(S[f"{lvl}_backbone_rmsd_rel"] + S[f"{lvl}_sidechain_rmsd_rel"]) / 2,
                                          S[f"{lvl}_chi1_agree_rel"], S[f"{lvl}_phipsi_dev_rel"]], axis=1).mean(axis=1, skipna=False)
S.to_csv(H / f"sistemas_apo_holo{SUF}.csv", index=False)

MET = [("backbone_rmsd", "Backbone RMSD"), ("sidechain_rmsd", "Side-chain RMSD"), ("chi1_agree", "χ1 rotamer state"),
       ("phipsi_dev", "φ/ψ deviation"), ("combined", "Combined (RMSD + rotamers + φ/ψ)")]
LEV = [("pocket", "Pocket (≤ 7 Å from the ligand center of mass)"), ("protein", "Whole protein")]
TYP = [("cryptic", "Cryptic"), ("flexible", "Flexible"), ("rigid", "Rigid"), ("all", "All")]
PR = [("ethanol", "Ethanol ×1", "#2a78d6"), ("phenol", "Phenol ×1", "#c9531f")]
COLS = [(p, t) for p, _, _ in PR for t, _ in TYP]
grp = lambda p, t: S[(S.probe == p) & ((S.pocket_type == t) | (t == "all"))]
rows, cell = [], {}
for lvl, _ in LEV:
    for met, lab in MET:
        for p, t in COLS:
            v = grp(p, t)[f"{lvl}_{met}_rel"].dropna()
            pv = wilcoxon(v).pvalue if (v != 0).sum() > 0 else 1.0
            q1, md, q3 = v.quantile([.25, .5, .75])
            cell[(lvl, met, p, t)] = (md, q1, q3, pv)
            rows.append(dict(level=lvl, measure=lab, probe=p, pocket_type=t, n_systems=len(v), median_pct_closer_to_holo=round(md, 1),
                             q25=round(q1, 1), q75=round(q3, 1), mean=round(v.mean(), 1), wilcoxon_p=round(pv, 4)))
pd.DataFrame(rows).to_csv(H / f"tabla_apo_holo{SUF}.csv", index=False)

POS, NEG, LINE, MUT = "#cfe8d8", "#f4d6d6", "#c9c7c1", "#5f5e59"
plt.rcParams.update({"font.size": 10, "pdf.fonttype": 42})
x0, w = .245, .0944
cx = [x0 + w * (i + .5) + (.012 if i >= 4 else 0) for i in range(8)]
fmt = lambda v: f"{(round(v) + 0):+d}%"
nrow = 3 + sum(1 + len(MET) + 1 for _ in LEV)
fig = plt.figure(figsize=(13.2, .47 * nrow + 1.7))
a = fig.add_axes((.01, .14, .98, .85))
a.set_xlim(0, 1.01); a.set_ylim(nrow, 0); a.axis("off")
y = 0
for k, (p, lab, col) in enumerate(PR):
    xa, xb = x0 + w * 4 * k + (.012 if k else 0), x0 + w * 4 * (k + 1) + (.012 if k else 0)
    a.text((xa + xb) / 2, y + .5, lab, ha="center", va="center", fontweight="bold", fontsize=11, color=col)
    a.plot([xa + .005, xb - .005], [y + .95] * 2, color="#0b0b0b", lw=.8)
y += 1
for x, (p, t) in zip(cx, COLS):
    a.text(x, y + .5, dict(TYP)[t], ha="center", va="center", fontweight="bold" if t != "all" else "normal", fontsize=9.6)
y += 1
a.text(.005, y + .5, "Systems (n)", va="center", color=MUT)
for x, (p, t) in zip(cx, COLS):
    a.text(x, y + .5, f"{len(grp(p, t))}", ha="center", va="center", color=MUT, fontsize=9.4)
a.plot([0, 1.01], [y + 1, y + 1], color="#0b0b0b", lw=1.1)
y += 1
for lvl, llab in LEV:
    a.text(.005, y + .55, llab, va="center", fontweight="bold")
    y += 1
    for met, lab in MET:
        if met == "combined":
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
    a.text(.02, y + .5, "Apo vs Holo crystals (median backbone RMSD)", va="center", color=MUT, fontsize=8.8)
    for x, (p, t) in zip(cx, COLS):
        a.text(x, y + .5, f"{grp(p, t)[f'{lvl}_backbone_rmsd_AH'].median():.2f} Å", ha="center", va="center", color=MUT, fontsize=8.8)
    y += 1
    a.plot([0, 1.01], [y, y], color=LINE if lvl == "pocket" else "#0b0b0b", lw=.8 if lvl == "pocket" else 1.1)
fig.text(.012, .012,
         "Values: how much closer the predicted structure is to the Holo than to the Apo crystal, (d_Apo − d_Holo) / max(d_Apo, d_Holo) × 100, where d = RMSD,\n"
         "mean φ/ψ deviation or % of residues with a different χ1 state (positive = closer to Holo; 0 = equally close); median [interquartile range] over systems.\n"
         "Combined: mean of RMSD (backbone and side chains averaged), rotamers and φ/ψ, with equal weight. * and shading: Wilcoxon signed-rank test p < 0.05\n"
         "(green, closer to Holo; red, closer to Apo). Pocket: Holo residues with any heavy atom ≤ 7 Å from the ligand center of mass. Boltz models in which\n"
         + ("the probe was placed in the crystallographic pocket (reproducing ≥ 1 ligand interaction), each compared with the Apo and Holo crystals of its own\n" if not CUT else
            f"a probe heavy atom was ≤ {CUT:g} Å from a crystal-ligand heavy atom (no interaction required), each compared with the Apo and Holo crystals of its own\n") +
         "system on the same residues and atoms; each system = mean of its models (Apo and Holo inputs pooled).",
         fontsize=8.2, color=MUT, va="bottom")
for e in ("png", "pdf"):
    fig.savefig(H / f"tabla_apo_holo{SUF}.{e}", dpi=300, facecolor="white")
R = pd.DataFrame(rows)
print(R[R.measure.str.startswith("Combined")].to_string())
