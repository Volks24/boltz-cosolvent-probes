#!/usr/bin/env python3
"""Tablas solo del pocket (sin Whole protein), clasificacion nueva.

No recalcula nada: lee tabla_pareada.csv y sistemas_pareados.csv (tabla_pareada.py) y tabla_distancia_holo_pareada.csv
(tabla_distancia_holo_pareada.py). La referencia Apo vs Holo de los cristales se muestra para cada componente usado:
  - principal (Combined = RMSD + chi1 + phi/psi): RMSD (backbone / laterales), |dchi1| y phi/psi, medianas entre sistemas;
  - suplementaria: la referencia de cada medida.
|dchi1| Apo-Holo: results_apo_o_holo_delta_chi/sistemas_delta_chi.csv (mismos sistemas y sonda; media de sus modelos).
Salidas: tabla_principal_combined_pocket, tabla_suplementaria_medidas_pocket, tabla_distancia_holo_pocket (.png/.pdf)
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

import switch_paths as paths
H = paths.OUTPUT / "tablas_finales"
R = pd.read_csv(H / "tabla_pareada.csv")
S = pd.read_csv(H / "sistemas_pareados.csv")
D = pd.read_csv(paths.OUTPUT / "results_apo_o_holo_delta_chi/sistemas_delta_chi.csv")[["case_id", "probe", "pocket_dchi1_AH"]]
S = S.merge(D, on=["case_id", "probe"], how="left", validate="one_to_one")
assert S.pocket_dchi1_AH.notna().all()
DH = pd.read_csv(H / "tabla_distancia_holo_pareada.csv")

TYP = [("cryptic", "Cryptic"), ("flexible", "Flexible"), ("rigid", "Rigid")]
PR = [("ethanol", "Ethanol ×1", "#2a78d6"), ("phenol", "Phenol ×1", "#c9531f")]
COLS = [(p, t) for p, _, _ in PR for t, _ in TYP]
MET = [("backbone_rmsd", "Backbone RMSD"), ("sidechain_rmsd", "Side-chain RMSD"), ("dchi1", "χ1 angle difference (|Δχ1|)"),
       ("phipsi_dev", "φ/ψ deviation"), ("combined", "Combined (RMSD + χ1 + φ/ψ)")]
med = lambda p, t, col: S[(S.probe == p) & (S.pocket_type == t)][col].median()
REF = {"backbone_rmsd": ("Backbone RMSD", lambda p, t: f"{med(p, t, 'pocket_backbone_rmsd_AH'):.2f} Å"),
       "sidechain_rmsd": ("Side-chain RMSD", lambda p, t: f"{med(p, t, 'pocket_sidechain_rmsd_AH'):.2f} Å"),
       "rmsd": ("RMSD (backbone / side chain)", lambda p, t: f"{med(p, t, 'pocket_backbone_rmsd_AH'):.2f} / {med(p, t, 'pocket_sidechain_rmsd_AH'):.2f} Å"),
       "dchi1": ("χ1 angle difference (|Δχ1|)", lambda p, t: f"{med(p, t, 'pocket_dchi1_AH'):.1f}°"),
       "phipsi_dev": ("φ/ψ deviation", lambda p, t: f"{med(p, t, 'pocket_phipsi_dev_AH'):.1f}°")}
POS, NEG, LINE, MUT = "#cfe8d8", "#f4d6d6", "#c9c7c1", "#5f5e59"
plt.rcParams.update({"font.size": 10, "pdf.fonttype": 42})
fmt = lambda v: f"{(round(v) + 0):+d}%"
x0, w, gap = .34, .108, .012
cx = [x0 + w * (i + .5) + gap * (i // 3) for i in range(6)]


def frame(nrow, note_lines, fsz=12):
    hgt = .5 * nrow + .25 * note_lines + .45
    fig = plt.figure(figsize=(fsz, hgt))
    b = (.25 * note_lines + .3) / hgt
    a = fig.add_axes((.01, b, .98, 1 - b - .01))
    a.set_xlim(0, 1.01); a.set_ylim(nrow, 0); a.axis("off")
    for k, (p, lab, col) in enumerate(PR):
        xa, xb = x0 + w * 3 * k + gap * k, x0 + w * 3 * (k + 1) + gap * k
        a.text((xa + xb) / 2, .5, lab, ha="center", va="center", fontweight="bold", fontsize=11, color=col)
        a.plot([xa + .005, xb - .005], [.95] * 2, color="#0b0b0b", lw=.8)
    for x, (p, t) in zip(cx, COLS):
        a.text(x, 1.5, dict(TYP)[t], ha="center", va="center", fontweight="bold", fontsize=9.6)
    a.text(.005, 2.5, "Systems (n)", va="center", color=MUT)
    for x, (p, t) in zip(cx, COLS):
        a.text(x, 2.5, f"{len(S[(S.probe == p) & (S.pocket_type == t)])}", ha="center", va="center", color=MUT, fontsize=9.4)
    a.plot([0, 1.01], [3, 3], color="#0b0b0b", lw=1.1)
    a.text(.005, 3.55, "Pocket (≤ 7 Å from the ligand center of mass)", va="center", fontweight="bold")
    return fig, a


def rel_rows(a, y, mets):
    for met, lab in mets:
        if met == "combined" and len(mets) > 1:
            a.plot([.015, 1.01], [y + .04, y + .04], color=LINE, lw=.6)
        a.text(.02, y + .5, lab, va="center", fontweight="bold" if met == "combined" else "normal")
        for x, (p, t) in zip(cx, COLS):
            r = R[(R.level == "pocket") & (R.metric == met) & (R.probe == p) & (R.pocket_type == t)].iloc[0]
            sig = r.wilcoxon_p < .05
            if sig:
                a.add_patch(plt.Rectangle((x - w / 2 + .004, y + .1), w - .008, .8, color=POS if r.median_pct_closer_to_holo >= 0 else NEG, lw=0))
            a.text(x, y + .36, fmt(r.median_pct_closer_to_holo) + ("*" if sig else ""), ha="center", va="center", fontsize=10,
                   fontweight="bold" if sig else "normal")
            a.text(x, y + .74, f"[{fmt(r.q25)}, {fmt(r.q75)}]", ha="center", va="center", fontsize=7.6, color="#3b3a36")
        y += 1
    return y


def ref_rows(a, y, keys):
    a.plot([.015, 1.01], [y + .04, y + .04], color=LINE, lw=.6)
    a.text(.02, y + .5, "Apo vs Holo crystals (median)", va="center", color=MUT, fontsize=9, fontstyle="italic")
    y += 1
    for k in keys:
        lab, f = REF[k]
        a.text(.035, y + .45, lab, va="center", color=MUT, fontsize=8.8)
        for x, (p, t) in zip(cx, COLS):
            a.text(x, y + .45, f(p, t), ha="center", va="center", color=MUT, fontsize=8.8)
        y += .9
    return y


def save(fig, a, y, name, note):
    a.plot([0, 1.01], [y + .05, y + .05], color="#0b0b0b", lw=1.1)
    fig.text(.012, .012, note, fontsize=8.2, color=MUT, va="bottom")
    for e in ("png", "pdf"):
        fig.savefig(H / f"{name}.{e}", dpi=300, facecolor="white")
    plt.close(fig)


NOTE = ("Values: how much closer the predicted structure is to the Holo than to the Apo crystal structure, in % (positive = closer to Holo;\n"
        "0 = equally close); median [interquartile range] across systems. * and shading: Wilcoxon signed-rank test vs 0, p < 0.05.\n"
        "Apo vs Holo crystals: median difference between the two crystal structures of the same systems, for each component used.\n"
        "Only systems with predictions for both probes (same systems for ethanol and phenol). Pocket type: new classification.\n"
        "Pocket: Holo residues with any heavy atom ≤ 7 Å from the ligand center of mass. Details in Methods.")

# 1) principal: Combined + referencia de sus 3 componentes
fig, a = frame(4 + 1 + 1 + 3 * .9 + .2, 6)
y = rel_rows(a, 4, [MET[-1]])
y = ref_rows(a, y, ["rmsd", "dchi1", "phipsi_dev"])
save(fig, a, y, "tabla_principal_combined_pocket",
     "Combined: mean of RMSD (backbone and side chains), χ1 rotamer difference and φ/ψ deviation, equal weight.\n" + NOTE)

# 2) suplementaria: las 5 filas + referencia de cada medida
fig, a = frame(4 + 5 + 1 + 4 * .9 + .2, 5)
y = rel_rows(a, 4, MET)
y = ref_rows(a, y, ["backbone_rmsd", "sidechain_rmsd", "dchi1", "phipsi_dev"])
save(fig, a, y, "tabla_suplementaria_medidas_pocket", NOTE)

# 3) distancia absoluta al Holo, solo pocket
MET3 = [("Backbone RMSD", "Å", 2), ("Side-chain RMSD", "Å", 2), ("χ1 angle difference (|Δχ1|)", "°", 1), ("φ/ψ deviation", "°", 1)]
fig, a = frame(4 + len(MET3) + .2, 4)
y = 4
for lab, unit, dec in MET3:
    a.text(.02, y + .5, f"{lab} ({unit})", va="center")
    for x, (p, t) in zip(cx, COLS):
        v = DH[(DH.level == "pocket") & (DH.measure == lab) & (DH.probe == p) & (DH.pocket_type == t)].iloc[0]
        a.text(x, y + .34, f"{v.mean_to_holo:.{dec}f} ± {v.sd_to_holo:.{dec}f}", ha="center", va="center", fontsize=10)
        a.text(x, y + .74, f"{v.median_to_holo:.{dec}f} [{v.q25_to_holo:.{dec}f}–{v.q75_to_holo:.{dec}f}]", ha="center", va="center",
               fontsize=8.2, color=MUT)
    y += 1
save(fig, a, y, "tabla_distancia_holo_pocket",
     "Deviation of the predicted structure from the Holo crystal structure when the probe is in the pocket: top, mean ± SD across systems;\n"
     "bottom (grey), median [interquartile range]. The distributions are right-skewed, so the median is lower than the mean. Only systems\n"
     "with predictions for both probes. Pocket type: new classification. Pocket: Holo residues with any heavy atom ≤ 7 Å from the ligand\n"
     "center of mass. Details in Methods.")
print("ok")
