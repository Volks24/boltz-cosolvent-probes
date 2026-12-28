#!/usr/bin/env python3
"""Rotameros como DELTA DE ANGULO continuo (grados) en lugar de estados g+/trans/g-.

Mismos modelos que tabla_apo_holo.py --dist-cut 2.5 (sonda a <= 2,5 A del ligando, status ok en los tres CSV de
results_apo_o_holo), mismos residuos (mapeo por secuencia, mismo residuo en Holo/Apo/modelo) y mismo pocket
(residuos Holo con algun atomo pesado a <= 7 A del centro de masa del ligando). Angulos con fast_angles.
Por residuo: |delta chi1| circular (0-180 grados); |delta chi2| con simetria de 180 grados para PHE, TYR (chi2) y ASP (chi2).
PRO excluida (igual que chi1_state). Los chi no dependen de la superposicion.
Salidas: modelos_delta_chi.csv (por modelo: media de |delta| vs Holo, vs Apo, Apo vs Holo, en pocket y proteina)
         residuos_delta_chi_pocket.csv (por modelo y residuo del pocket).
No modifica nada fuera de esta carpeta.
"""
import importlib.util
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
AH_DIR = ROOT / "scripts"
import switch_paths as paths
H = paths.OUTPUT / "results_apo_o_holo_delta_chi"
spec = importlib.util.spec_from_file_location("ca", AH_DIR / "calcular_apo_holo.py")
CA = importlib.util.module_from_spec(spec)
spec.loader.exec_module(CA)
CP, S9, st = CA.CP, CA.S9, CA.st
CUT = 2.5
SYM2 = {"PHE", "TYR", "ASP"}


def delta(a, b, sym=False):
    if not (np.isfinite(a) and np.isfinite(b)):
        return np.nan
    d = abs((a - b + 180) % 360 - 180)
    return min(d, 180 - d) if sym else d


def one_case(job):
    case, rows = job
    out, per_res = [], []
    try:
        hp, ap = CA.REFS / f"{case['holo'].upper()}.cif", CA.REFS / f"{case['apo'].upper()}.cif"
        hm = st.load_structure(hp)
        hc, ac = hm[case["holo_chain"]], st.load_structure(ap)[case["apo_chain"]]
        lig, _, match = st.find_ligand(hm, case["lig_resname"], int(case["lig_resseq"]), case["holo_chain"], cif_path=hp)
        if match not in CA.OK:
            raise ValueError("Ligando Holo ambiguo")
        amap, _ = S9.pocket_sequence_mapping(hc, ac, require_fit_qc=False)
        hres = [r for r in hc if st.is_aa(r) or st.is_modified_aa(r)]
        ares = [r for r in ac if st.is_aa(r) or st.is_modified_aa(r)]
        hidx, aidx = {r.id: k for k, r in enumerate(hres)}, {r.id: k for k, r in enumerate(ares)}
        latoms = [a for r in lig for a in r if a.element not in ("H", "D")]
        mass = np.array([a.mass for a in latoms], float)
        com = (np.array([a.coord for a in latoms], float) * mass[:, None]).sum(0) / mass.sum()
        pocket = {r.id for r in hres if len(st.heavy_xyz(r)) and np.linalg.norm(st.heavy_xyz(r) - com, axis=1).min() <= 7.0}
        HA = {h.id: CP.fast_angles(hres, hidx[h.id]) for h in hres}
    except Exception as e:  # noqa: BLE001
        return [dict(r, status="reference_error", error=type(e).__name__) for r in rows], []
    for r in rows:
        rec = dict(r, status="ok")
        try:
            pc = st.protein_chain(st.load_structure(paths.DATA / r["pdb_path"]))
            pmap, _ = S9.pocket_sequence_mapping(hc, pc, require_fit_qc=False)
            pres = [x for x in pc if st.is_aa(x) or st.is_modified_aa(x)]
            pidx = {x.id: k for k, x in enumerate(pres)}
            acc = {(lvl, chi, pair): [] for lvl in ("pocket", "protein") for chi in ("chi1", "chi2") for pair in ("PH", "PA", "AH")}
            for h in hres:
                a, p = amap.get(h.id), pmap.get(h.id)
                if a is None or p is None or "CA" not in h or "CA" not in a or "CA" not in p or not h.resname == a.resname == p.resname:
                    continue
                if h.resname == "PRO":
                    continue
                A = {"H": HA[h.id], "A": CP.fast_angles(ares, aidx[a.id]), "P": CP.fast_angles(pres, pidx[p.id])}
                lvls = (("pocket",) if h.id in pocket else ()) + ("protein",)
                d = {}
                for chi in ("chi1", "chi2"):
                    sym = chi == "chi2" and h.resname in SYM2
                    for pair in ("PH", "PA", "AH"):
                        d[(chi, pair)] = delta(A[pair[0]][chi], A[pair[1]][chi], sym)
                    if all(np.isfinite(d[(chi, pr)]) for pr in ("PH", "PA", "AH")):
                        for lvl in lvls:
                            for pair in ("PH", "PA", "AH"):
                                acc[(lvl, chi, pair)].append(d[(chi, pair)])
                if h.id in pocket and np.isfinite(d[("chi1", "PH")]) and np.isfinite(d[("chi1", "PA")]):
                    per_res.append(dict(case_id=r["case_id"], probe=r["probe"], state=r["state"], model=r["model"],
                                        resname=h.resname, holo_resseq=h.id[1],
                                        chi1_holo=A["H"]["chi1"], chi1_apo=A["A"]["chi1"], chi1_boltz=A["P"]["chi1"],
                                        dchi1_boltz_holo=d[("chi1", "PH")], dchi1_boltz_apo=d[("chi1", "PA")],
                                        dchi1_apo_holo=d[("chi1", "AH")],
                                        state_holo=CP.chi1_state(A["H"]["chi1"], h.resname),
                                        state_apo=CP.chi1_state(A["A"]["chi1"], h.resname),
                                        state_boltz=CP.chi1_state(A["P"]["chi1"], h.resname)))
            for (lvl, chi, pair), v in acc.items():
                rec[f"{lvl}_d{chi}_{pair}"] = float(np.mean(v)) if v else np.nan
                if pair == "PH":
                    rec[f"{lvl}_n_{chi}"] = len(v)
            if rec["pocket_n_chi1"] < 3:
                rec["status"] = "pocket_too_small"
        except Exception as e:  # noqa: BLE001
            rec.update(status="error", error=type(e).__name__)
        out.append(rec)
    return out, per_res


def main():
    # misma seleccion que tabla_apo_holo.py --dist-cut 2.5
    m = pd.concat([pd.read_csv(paths.OUTPUT / "results_apo_o_holo" / f) for f in ("modelos_apo_holo.csv", "modelos_apo_holo_distancia_sin_interaccion.csv",
                                                      "modelos_apo_holo_dist_extra.csv")], ignore_index=True)
    inv = pd.read_csv(paths.DATA / "results_apo_holo_interaction_pipeline/inventory.csv", low_memory=False)
    r = pd.concat([pd.read_csv(paths.ROC / f"results_{s}/probe_runs.csv",
                               usecols=["run", "model", "best_min_dist"], low_memory=False) for s in ("apo", "holo")])
    m = m.drop_duplicates(["group_id", "state", "model"]).merge(inv[["group_id", "state", "model", "run"]], on=["group_id", "state", "model"]).merge(r, on=["run", "model"])
    m = m[(m.best_min_dist <= CUT) & (m.status == "ok")]
    meta = ["case_id", "apo", "apo_chain", "holo", "holo_chain", "lig_resname", "lig_resseq"]
    cases = inv.drop_duplicates("case_id").set_index("case_id")[meta[1:]]
    cols = ["case_id", "probe", "state", "model", "group_id", "pdb_path"]
    jobs = [(dict(case_id=c, **cases.loc[c].to_dict()), g[cols].to_dict("records")) for c, g in m.groupby("case_id")]
    print(len(m), "modelos,", len(jobs), "sistemas", flush=True)
    R, P = [], []
    with ProcessPoolExecutor(10) as ex:
        for i, (o, pr) in enumerate(ex.map(one_case, jobs, chunksize=1), 1):
            R += o
            P += pr
            if i % 100 == 0:
                print(i, "/", len(jobs), flush=True)
    R = pd.DataFrame(R)
    R.to_csv(H / "modelos_delta_chi.csv", index=False)
    pd.DataFrame(P).to_csv(H / "residuos_delta_chi_pocket.csv", index=False)
    print(R.status.value_counts().to_dict())


if __name__ == "__main__":
    main()
