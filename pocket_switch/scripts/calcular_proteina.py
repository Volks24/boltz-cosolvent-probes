#!/usr/bin/env python3
"""Geometria de TODA la proteina frente al cristal Holo, por residuo (etanol y fenol x1, 5 modelos, entradas Apo y Holo).

Replica el modo --pocket-conformation --all-cases --reference-target holo de scripts/09_ensemble_consistency.py, pero
sobre todos los residuos de la cadena Holo y no solo el pocket:
  - misma seleccion de modelos (pocket_all_predictions) y etiqueta correct (results_confidence_interactions);
  - misma superposicion (pocket_sequence_mapping: Kabsch robusto de Calfa de toda la proteina);
  - mismas medidas por residuo (pocket_atom_comparison: RMSD backbone/laterales con simetria;
    chi1-chi5, phi, psi; estado chi1 y concordancia de todos los chi <= 40 grados).
Los angulos se calculan con numpy (fast_angles) con las mismas definiciones que pocket_residue_angles
(chi de Interactions-search redondeados a 2 decimales; phi/psi con enlace peptidico 1,0-1,8 A); se validan con --validate.
Se guarda la distancia minima de cada residuo al ligando Holo para poder reproducir el resultado del pocket.
Salidas: model_metrics.csv, residue_metrics.csv, pocket_residues.csv (formato que lee scripts/10_conformation_switch.py).
"""
import importlib.util
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
import switch_paths as paths
H = paths.OUTPUT / "results_conformation_switch_proteina"
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools/Interactions-search/src"))
spec = importlib.util.spec_from_file_location("s09", ROOT / "scripts/09_ensemble_consistency.py")
S9 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(S9)
from silc_boltz import structures as st  # noqa: E402
from interactions_search.chi_angles import _CHI_ATOMS, _RESNAME_ALIASES  # noqa: E402
from interactions_search.geometry import dihedral_angle  # noqa: E402

REFS = paths.DATA / "data/references/holo"
OK = ("exact", "exact_otherchain", "remediated", "remediated_otherchain")
ANG = ["chi1", "chi2", "chi3", "chi4", "chi5", "phi", "psi"]
HALF = {("ASP", "chi2"), ("PHE", "chi2"), ("TYR", "chi2"), ("GLU", "chi3"), ("ARG", "chi5")}


def defined(pts):
    return np.linalg.norm(np.cross(pts[1] - pts[0], pts[2] - pts[1])) > 1e-10 and np.linalg.norm(np.cross(pts[2] - pts[1], pts[3] - pts[2])) > 1e-10


def fast_angles(residues, i, aliases=None):
    """Igual que S9.pocket_residue_angles(chain, residues[i], aliases), con la lista de residuos precalculada."""
    res = residues[i]
    al = aliases or {}
    heavy = {a.name for a in st.heavy_atoms(res)}
    out = {}
    defs = _CHI_ATOMS.get(_RESNAME_ALIASES.get(res.resname, res.resname), {})
    for chi in ANG[:5]:
        s = defs.get(chi)
        if s is None or any(n not in heavy for n in s):
            out[chi] = np.nan
            continue
        pts = [np.asarray(res[al.get(n, n)].coord, float) for n in s]
        out[chi] = round(float(dihedral_angle(*pts)), 2) if defined(pts) else np.nan

    def torsion(nb, kind):
        if nb is None:
            return np.nan
        try:
            prev, nxt = (nb, res) if kind == "phi" else (res, nb)
            if not 1.0 <= np.linalg.norm(prev["C"].coord - nxt["N"].coord) <= 1.8:
                return np.nan
            names = [prev["C"], res["N"], res["CA"], res["C"]] if kind == "phi" else [res["N"], res["CA"], res["C"], nxt["N"]]
            pts = [a.coord for a in names]
            return dihedral_angle(*pts) if defined(pts) else np.nan
        except KeyError:
            return np.nan
    out["phi"] = torsion(residues[i - 1] if i else None, "phi")
    out["psi"] = torsion(residues[i + 1] if i + 1 < len(residues) else None, "psi")
    return out


def chi1_state(v, resname):
    return ["g+", "trans", "g-"][int(np.argmin([S9.pocket_angle_delta(v, a) for a in [60, 180, -60]]))] if np.isfinite(v) and resname != "PRO" else None


def one_case(job):
    case, rows = job
    R, M, P = [], [], []
    try:
        hp = REFS / f"{case['holo'].upper()}.cif"
        hm = st.load_structure(hp)
        hc = hm[case["holo_chain"]]
        lig, _, match = st.find_ligand(hm, case["lig_resname"], int(case["lig_resseq"]), case["holo_chain"], cif_path=hp)
        if match not in OK:
            raise ValueError("Ligando Holo ambiguo")
        lxyz = st.ligand_xyz(lig)
        hres = [r for r in hc if st.is_aa(r) or st.is_modified_aa(r)]
        hidx = {r.id: k for k, r in enumerate(hres)}
        prot = [r for r in hres if "CA" in r]
        for r in prot:
            P.append(dict(case_id=case["case_id"], holo_resseq=r.id[1], holo_icode=r.id[2], holo_resname=r.resname,
                          min_ligand_distance_A=st.min_dist(st.heavy_xyz(r), lxyz)))
        ref_ang = {r.id: fast_angles(hres, hidx[r.id]) for r in prot}
    except Exception as e:
        return [], [dict(r, status="reference_error", error=type(e).__name__) for r in rows], []
    for row in rows:
        key = {k: row[k] for k in ["case_id", "probe", "state", "model", "group_id", "correct"]}
        try:
            pc = st.protein_chain(st.load_structure(paths.DATA / paths.prediction(row["pdb_path"])))
            mapping, fit = S9.pocket_sequence_mapping(hc, pc, require_fit_qc=False)
            pres = [r for r in pc if st.is_aa(r) or st.is_modified_aa(r)]
            pidx = {r.id: k for k, r in enumerate(pres)}
            local = 0
            for hr in prot:
                pr = mapping.get(hr.id)
                rec = dict(key, holo_resseq=hr.id[1], holo_icode=hr.id[2])
                if pr is None or pr.resname != hr.resname:
                    R.append(dict(rec, status="unmapped_or_mutated"))
                    continue
                c = S9.pocket_atom_comparison(hr, pr, fit)
                rec.update(status="ok", backbone_n_atoms=c["backbone_n_atoms"], backbone_sse=c["backbone_sse"],
                           sidechain_n_atoms=c["sidechain_n_atoms"], sidechain_sse=c["sidechain_sse"])
                ra, pa = ref_ang[hr.id], fast_angles(pres, pidx[pr.id], json.loads(c["symmetry_atom_mapping"]))
                d = {}
                for ang in ANG:
                    per = 180 if (hr.resname, ang) in HALF else 360
                    d[ang] = S9.pocket_angle_delta(ra[ang], pa[ang], per)
                rec["delta_phi_deg"], rec["delta_psi_deg"] = d["phi"], d["psi"]
                diffs = [d[k] for k in _CHI_ATOMS.get(hr.resname, {})]
                rec["sidechain_torsion_agreement_40deg"] = float(all(v <= 40 for v in diffs)) if diffs and all(np.isfinite(v) for v in diffs) else np.nan
                a, b = chi1_state(ra["chi1"], hr.resname), chi1_state(pa["chi1"], hr.resname)
                rec["chi1_state_agreement"] = float(a == b) if a is not None and b is not None else np.nan
                R.append(rec)
                local += 1
            st_ = "ok" if local >= .8 * len(prot) else "insufficient_coverage"
            M.append(dict(key, status=st_, n_residues=len(prot), n_matched=local, global_core_rmsd_A=fit["rmsd"], seq_identity=fit["identity"]))
        except Exception as e:
            M.append(dict(key, status="error", error=type(e).__name__))
    return R, M, P


def jobs():
    inv = pd.read_csv(paths.DATA / "results_apo_holo_interaction_pipeline/inventory.csv", low_memory=False)
    lab = pd.read_csv(paths.DATA / "results_confidence_interactions/predictions_labeled.csv", low_memory=False)
    sel = S9.pocket_all_predictions(inv, lab, ["ethanol", "phenol"])
    meta = ["case_id", "apo", "apo_chain", "holo", "holo_chain", "lig_resname", "lig_resseq"]
    sel = sel.copy()
    sel["pdb_path"] = sel.pdb_path.map(paths.prediction)
    cols = ["case_id", "probe", "state", "model", "group_id", "correct", "pdb_path"]
    return [(g.iloc[0][meta].to_dict(), g[cols].to_dict("records")) for _, g in sel.groupby("case_id")], len(sel)


def validate(n_cases=3):
    """fast_angles == pocket_residue_angles en residuos del cristal y de modelos."""
    J, _ = jobs()
    worst = 0.0
    for case, rows in J[:n_cases]:
        hm = st.load_structure(REFS / f"{case['holo'].upper()}.cif")
        hc = hm[case["holo_chain"]]
        pc = st.protein_chain(st.load_structure(paths.DATA / paths.prediction(rows[0]["pdb_path"])))
        for ch in (hc, pc):
            res = [r for r in ch if st.is_aa(r) or st.is_modified_aa(r)]
            for i, r in enumerate(res[:150]):
                a, b = S9.pocket_residue_angles(ch, r), fast_angles(res, i)
                for k in ANG:
                    x, y = a[k], b[k]
                    if np.isfinite(x) != np.isfinite(y):
                        raise SystemExit(f"distinto definido {case['case_id']} {r.id} {k}: {x} {y}")
                    if np.isfinite(x):
                        worst = max(worst, abs(x - y))
    print("validacion angulos: diferencia maxima", worst)


def main():
    if "--validate" in sys.argv:
        return validate()
    J, n = jobs()
    print(n, "modelos,", len(J), "sistemas", flush=True)
    R, M, P = [], [], []
    with ProcessPoolExecutor(10) as ex:
        for i, (r, m, p) in enumerate(ex.map(one_case, J, chunksize=1), 1):
            R += r; M += m; P += p
            if i % 50 == 0:
                print(i, "/", len(J), flush=True)
    pd.DataFrame(M).to_csv(H / "model_metrics.csv", index=False)
    pd.DataFrame(P).to_csv(H / "pocket_residues.csv", index=False)
    pd.DataFrame(R).to_csv(H / "residue_metrics.csv.gz", index=False)
    print(pd.DataFrame(M).status.value_counts().to_dict())


if __name__ == "__main__":
    main()
