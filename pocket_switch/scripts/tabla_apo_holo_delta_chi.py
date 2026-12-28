#!/usr/bin/env python3
"""Tabla completa Apo vs Holo (mismo formato que results_apo_o_holo/tabla_apo_holo_dist2.5) con la fila de rotameros
como delta de angulo continuo |delta chi1| en lugar de % de residuos con distinto estado g+/trans/g-.

Backbone RMSD, side-chain RMSD, phi/psi y la fila Apo vs Holo salen sin recalcular de
results_apo_o_holo/sistemas_apo_holo_dist2.5.csv; delta chi1 de sistemas_delta_chi.csv (esta carpeta, mismos modelos).
Combinado = media de [(backbone + laterales)/2, delta chi1, phi/psi], igual peso.
Salidas: tabla_apo_holo_delta_chi.png/.pdf/.csv, sistemas_apo_holo_delta_chi.csv,
         volcano_apo_holo_delta_chi.png/.pdf (efecto = mediana, -log10 p Wilcoxon).
"""
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import wilcoxon  # noqa: E402

warnings.filterwarnings("ignore", "Mean of empty slice")
import switch_paths as paths
H = paths.OUTPUT / "results_apo_o_holo_delta_chi"
ROOT = H.parent
S = pd.read_csv(ROOT / "results_apo_o_holo/sistemas_apo_holo_dist2.5.csv")
D = pd.read_csv(H / "sistemas_delta_chi.csv")[["case_id", "probe", "pocket_dchi1_rel", "protein_dchi1_rel", "n_models"]]
S = S.merge(D, on=["case_id", "probe"], how="inner", suffixes=("", "_dchi"))
assert (S.n_models == S.n_models_dchi).all(), "los modelos por sistema no coinciden"
for lvl in ("pocket", "protein"):
    S[f"{lvl}_combined_rel"] = pd.concat([(S[f"{lvl}_backbone_rmsd_rel"] + S[f"{lvl}_sidechain_rmsd_rel"]) / 2,
                                          S[f"{lvl}_dchi1_rel"], S[f"{lvl}_phipsi_dev_rel"]], axis=1).mean(axis=1, skipna=False)
S.to_csv(H / "sistemas_apo_holo_delta_chi.csv", index=False)

MET = [("backbone_rmsd", "Backbone RMSD"), ("sidechain_rmsd", "Side-chain RMSD"), ("dchi1", "χ1 angle difference (|Δχ1|)"),
       ("phipsi_dev", "φ/ψ deviation"), ("combined", "Combined (RMSD + χ1 + φ/ψ)")]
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
            rows.append(dict(level=lvl, measure=lab, metric=met, probe=p, pocket_type=t, n_systems=len(v),
                             median_pct_closer_to_holo=round(md, 1), q25=round(q1, 1), q75=round(q3, 1),
                             mean=round(v.mean(), 1), wilcoxon_p=pv))
R = pd.DataFrame(rows)
R.to_csv(H / "tabla_apo_holo_delta_chi.csv", index=False)

# ---------------- tabla (mismo dibujo que tabla_apo_holo.py) ----------------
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
         "mean φ/ψ deviation or mean |Δχ1| in degrees (positive = closer to Holo; 0 = equally close); median [interquartile range] over systems; proline excluded from χ1.\n"
         "Combined: mean of RMSD (backbone and side chains averaged), χ1 and φ/ψ, with equal weight. * and shading: Wilcoxon signed-rank test p < 0.05\n"
         "(green, closer to Holo; red, closer to Apo). Pocket: Holo residues with any heavy atom ≤ 7 Å from the ligand center of mass. Boltz models in which\n"
         "a probe heavy atom was ≤ 2.5 Å from a crystal-ligand heavy atom (no interaction required), each compared with the Apo and Holo crystals of its own\n"
         "system on the same residues and atoms; each system = mean of its models (Apo and Holo inputs pooled).",
         fontsize=8.2, color=MUT, va="bottom")
for e in ("png", "pdf"):
    fig.savefig(H / f"tabla_apo_holo_delta_chi.{e}", dpi=300, facecolor="white")
plt.close(fig)

# ---------------- volcano ----------------
TCOL = {"cryptic": "#8e44ad", "flexible": "#1a9e8f", "rigid": "#d08c00", "all": "#4a4a4a"}
MMARK = {"backbone_rmsd": "o", "sidechain_rmsd": "s", "dchi1": "^", "phipsi_dev": "D", "combined": "*"}
R["mlog10p"] = -np.log10(R.wilcoxon_p.clip(lower=1e-300))
fig, axs = plt.subplots(1, 2, figsize=(12.5, 5.6), sharey=True)
ymax = R.mlog10p.max() * 1.08
for ax, (lvl, llab) in zip(axs, LEV):
    d = R[R.level == lvl]
    ax.axhline(-np.log10(0.05), color="#9a9890", lw=.9, ls="--", zorder=0)
    ax.axvline(0, color="#9a9890", lw=.9, zorder=0)
    for r in d.itertuples():
        filled = r.probe == "ethanol"
        ax.scatter(r.median_pct_closer_to_holo, r.mlog10p, marker=MMARK[r.metric], s=150 if r.metric == "combined" else 62,
                   facecolor=TCOL[r.pocket_type] if filled else "white", edgecolor=TCOL[r.pocket_type], lw=1.6, zorder=3)
    lim = max(abs(R.median_pct_closer_to_holo).max(), 5) * 1.15
    ax.set_xlim(-lim, lim)
    ax.set_ylim(0, ymax)
    ax.set_title(llab, fontsize=11, fontweight="bold", loc="left")
    ax.set_xlabel("Median % closer to Holo  (← closer to Apo   |   closer to Holo →)")
    ax.text(-lim * .97, -np.log10(0.05) + ymax * .012, "p = 0.05", fontsize=8, color="#6b6a64")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", color="#e6e4df", lw=.6)
axs[0].set_ylabel("−log10(Wilcoxon p)")
h1 = [Line2D([], [], marker="o", ls="", color=c, markersize=8, label=t.capitalize() if t != "all" else "All systems") for t, c in TCOL.items()]
h2 = [Line2D([], [], marker=MMARK[m], ls="", color="#555", markerfacecolor="white", markersize=13 if m == "combined" else 8, label=l)
      for m, l in MET]
h3 = [Line2D([], [], marker="o", ls="", color="#555", markersize=8, label="Ethanol ×1 (filled)"),
      Line2D([], [], marker="o", ls="", color="#555", markerfacecolor="white", markersize=8, label="Phenol ×1 (open)")]
fig.legend(handles=h1 + h2 + h3, loc="lower center", ncol=6, frameon=False, fontsize=8.8, bbox_to_anchor=(.5, -.01))
fig.suptitle("Is the predicted structure closer to the Holo or the Apo crystal when the probe is in the pocket?", fontsize=12, fontweight="bold")
fig.tight_layout(rect=(0, .12, 1, .95))
for e in ("png", "pdf"):
    fig.savefig(H / f"volcano_apo_holo_delta_chi.{e}", dpi=300, facecolor="white")
print(R[R.metric == "combined"][["level", "probe", "pocket_type", "n_systems", "median_pct_closer_to_holo", "wilcoxon_p"]].to_string(index=False))
