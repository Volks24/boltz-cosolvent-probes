#!/usr/bin/env python3
"""Tabla con rotameros como delta de angulo continuo, comparada con la version por estados (g+/trans/g-).

Unidad: sistema x sonda (media de sus modelos), como tabla_apo_holo.py. Por sistema:
rel = (d_Apo - d_Holo) / max(d_Apo, d_Holo) x 100, con d = media de |delta chi| (grados) en el pocket o en la proteina.
Positivo = el modelo esta mas cerca de Holo. Celda: mediana [IQR] entre sistemas, Wilcoxon contra 0.
Filas: chi1 por estados (de results_apo_o_holo/sistemas_apo_holo_dist2.5.csv, sin recalcular), delta chi1, delta chi2.
Salidas: sistemas_delta_chi.csv, tabla_delta_chi.csv, tabla_delta_chi.png/.pdf
"""
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import wilcoxon  # noqa: E402

warnings.filterwarnings("ignore", "Mean of empty slice")
import switch_paths as paths
H = paths.OUTPUT / "results_apo_o_holo_delta_chi"
ROOT = H.parent
m = pd.read_csv(H / "modelos_delta_chi.csv")
m = m[m.status == "ok"]
num = [c for c in m if c.endswith(("_PH", "_PA", "_AH"))]
S = m.groupby(["case_id", "probe"])[num].mean().join(m.groupby(["case_id", "probe"]).size().rename("n_models")).reset_index()
cls = pd.read_csv(paths.DATA / "results_tipo_pocket_boltz/clasificacion_sistemas_boltz.csv").set_index("system").classification
S["pocket_type"] = S.case_id.map(cls)


def rel(dA, dH):
    mx = np.maximum(dA, dH)
    out = np.where(mx > 0, 100 * (dA - dH) / np.where(mx > 0, mx, 1), 0.0)
    return np.where(np.isfinite(dA) & np.isfinite(dH), out, np.nan)


for lvl in ("pocket", "protein"):
    for chi in ("chi1", "chi2"):
        S[f"{lvl}_d{chi}_rel"] = rel(S[f"{lvl}_d{chi}_PA"].to_numpy(float), S[f"{lvl}_d{chi}_PH"].to_numpy(float))
old = pd.read_csv(ROOT / "results_apo_o_holo/sistemas_apo_holo_dist2.5.csv")[["case_id", "probe", "pocket_chi1_agree_rel", "protein_chi1_agree_rel"]]
S = S.merge(old, on=["case_id", "probe"], how="left")
S.to_csv(H / "sistemas_delta_chi.csv", index=False)

MET = [("chi1_agree", "χ1 rotamer state (g+/trans/g−), as in the current table"),
       ("dchi1", "χ1 angle difference |Δχ1| (degrees)"),
       ("dchi2", "χ2 angle difference |Δχ2| (degrees)")]
LEV = [("pocket", "Pocket (≤ 7 Å from the ligand center of mass)"), ("protein", "Whole protein")]
TYP = [("cryptic", "Cryptic"), ("flexible", "Flexible"), ("rigid", "Rigid"), ("all", "All")]
PR = [("ethanol", "Ethanol ×1", "#2a78d6"), ("phenol", "Phenol ×1", "#c9531f")]
COLS = [(p, t) for p, _, _ in PR for t, _ in TYP]
rows, cell = [], {}
for lvl, _ in LEV:
    for met, lab in MET:
        for p, t in COLS:
            g = S[(S.probe == p) & ((S.pocket_type == t) | (t == "all"))]
            v = g[f"{lvl}_{met}_rel"].dropna()
            pv = wilcoxon(v).pvalue if (v != 0).sum() > 0 else 1.0
            q1, md, q3 = v.quantile([.25, .5, .75])
            cell[(lvl, met, p, t)] = (md, q1, q3, pv)
            rows.append(dict(level=lvl, measure=lab, probe=p, pocket_type=t, n_systems=len(v),
                             pct_systems_exact_tie=round(100 * (v == 0).mean(), 1),
                             median_pct_closer_to_holo=round(md, 1), q25=round(q1, 1), q75=round(q3, 1),
                             mean=round(v.mean(), 1), wilcoxon_p=round(pv, 4)))
T = pd.DataFrame(rows)
T.to_csv(H / "tabla_delta_chi.csv", index=False)

POS, NEG, LINE, MUT = "#cfe8d8", "#f4d6d6", "#c9c7c1", "#5f5e59"
fmt = lambda v: f"{(round(v) + 0):+d}%"
nrow = sum(1 + len(MET) for _ in LEV)
fig = plt.figure(figsize=(15.5, 0.42 * (nrow + 3) + 1.4))
a = fig.add_axes([0, 0.1, 1, 0.8])
a.set_xlim(0, 1)
a.set_ylim(nrow + 2.2, 0)
a.axis("off")
x0, w = 0.30, 0.0875
for k, (p, plab, pc) in enumerate(PR):
    a.text(x0 + w * (4 * k + 2), 0.3, plab, ha="center", va="center", fontweight="bold", color=pc, fontsize=11)
    for j, (_, tl) in enumerate(TYP):
        a.text(x0 + w * (4 * k + j + 0.5), 1.0, tl, ha="center", va="center", fontsize=10, color=MUT)
a.plot([0.01, 0.99], [1.45, 1.45], color=LINE, lw=1)
y = 1.6
for lvl, llab in LEV:
    a.text(0.01, y + 0.5, llab, va="center", fontweight="bold", fontsize=10.5)
    y += 1
    for met, lab in MET:
        a.text(0.02, y + 0.5, lab, va="center", fontsize=9.5, fontweight="bold" if met != "chi1_agree" else "normal")
        for k, (p, _, _) in enumerate(PR):
            for j, (t, _) in enumerate(TYP):
                md, q1, q3, pv = cell[(lvl, met, p, t)]
                xc = x0 + w * (4 * k + j + 0.5)
                if pv < 0.05:
                    a.add_patch(plt.Rectangle((xc - w / 2 + 0.003, y + 0.08), w - 0.006, 0.84, color=POS if md >= 0 else NEG, lw=0))
                a.text(xc, y + 0.38, fmt(md) + ("*" if pv < 0.05 else ""), ha="center", va="center", fontsize=10.5, fontweight="bold")
                a.text(xc, y + 0.74, f"[{fmt(q1)}, {fmt(q3)}]", ha="center", va="center", fontsize=7.5, color=MUT)
        y += 1
    a.plot([0.01, 0.99], [y + 0.05, y + 0.05], color=LINE, lw=0.6)
fig.text(0.5, 0.96, "Is the predicted structure closer to the Holo or the Apo crystal? Rotamers as states vs as angle differences",
         ha="center", fontsize=12.5, fontweight="bold")
fig.text(0.01, 0.035,
         "Models with the probe ≤ 2.5 Å from the crystal ligand. Per system: (d_Apo − d_Holo) / max(d_Apo, d_Holo) × 100, positive = closer to Holo; "
         "d = % of residues in a different χ1 state, or mean |Δχ| in degrees (χ2 symmetric for PHE, TYR, ASP; PRO excluded).\n"
         "Cells: median [IQR] across systems; * and green/red: Wilcoxon signed-rank p < 0.05.", fontsize=8.3, color=MUT, va="bottom")
fig.savefig(H / "tabla_delta_chi.png", dpi=200)
fig.savefig(H / "tabla_delta_chi.pdf")
print(T[T.level == "pocket"][["measure", "probe", "pocket_type", "n_systems", "pct_systems_exact_tie", "median_pct_closer_to_holo", "q25", "q75", "wilcoxon_p"]].to_string(index=False))
