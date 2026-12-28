#!/usr/bin/env python3
"""¿A que cristal se parece mas la proteina predicha cuando la sonda esta en el pocket: Apo u Holo?

Modelos: etanol y fenol x1, 5 modelos, entradas Apo y Holo, solo correct=True (la sonda reproduce >=1 interaccion del
ligando; results_confidence_interactions). Cada modelo se compara con el cristal Apo y con el cristal Holo de su sistema
(y Apo con Holo, como referencia) sobre exactamente los mismos residuos y atomos:
  - residuos: cadena Holo con Calfa, mapeados por secuencia a Apo y al modelo (pocket_sequence_mapping del script 09), mismo residuo;
  - superposicion: para cada par se ajusta un Kabsch robusto sobre los Calfa de esos residuos (misma regla que
    silc_boltz.structures.superpose: 5 ciclos, descarta pares a > max(2 A, 2 RMSD));
  - atomos: interseccion de atomos pesados en los tres; RMSD con equivalencias simetricas (pocket_atom_comparison);
  - angulos: chi1 (estado g+/trans/g-) y phi/psi, con fast_angles (validado en results_conformation_switch_proteina).
Niveles: pocket = residuos Holo con algun atomo pesado a <=7 A del centro de masa del ligando (masas atomicas);
pocket_atoms = definicion anterior (<=7 A de cualquier atomo pesado del ligando), como comparacion; protein = toda la cadena. Salida: modelos_apo_holo.csv
"""
import importlib.util
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
import switch_paths as paths
H = paths.OUTPUT / "results_apo_o_holo"
spec = importlib.util.spec_from_file_location("cp", ROOT / "scripts/calcular_proteina.py")
CP = importlib.util.module_from_spec(spec)
spec.loader.exec_module(CP)
S9, st = CP.S9, CP.st
REFS, OK = CP.REFS, CP.OK


def robust_fit(mov, ref, cycles=5, cutoff=2.0):
    keep = np.ones(len(ref), bool)
    for _ in range(cycles):
        rot, tran = st._kabsch(mov[keep], ref[keep])
        d = np.linalg.norm(mov @ rot + tran - ref, axis=1)
        rmsd = float(np.sqrt(np.mean(d[keep] ** 2)))
        new = d <= max(cutoff, 2 * rmsd)
        if new.sum() < 30 or (new == keep).all():
            break
        keep = new
    rot, tran = st._kabsch(mov[keep], ref[keep])
    return dict(rot=rot, tran=tran)


def trimmed(res, names):
    c = res.copy()
    for n in list(c.child_dict):
        if n not in names:
            c.detach_child(n)
    return c


def one_case(job):
    case, rows = job
    out = []
    try:
        hp, ap = REFS / f"{case['holo'].upper()}.cif", REFS / f"{case['apo'].upper()}.cif"
        hm = st.load_structure(hp)
        hc, ac = hm[case["holo_chain"]], st.load_structure(ap)[case["apo_chain"]]
        lig, _, match = st.find_ligand(hm, case["lig_resname"], int(case["lig_resseq"]), case["holo_chain"], cif_path=hp)
        if match not in OK:
            raise ValueError("Ligando Holo ambiguo")
        lxyz = st.ligand_xyz(lig)
        amap, _ = S9.pocket_sequence_mapping(hc, ac, require_fit_qc=False)
        hres = [r for r in hc if st.is_aa(r) or st.is_modified_aa(r)]
        ares = [r for r in ac if st.is_aa(r) or st.is_modified_aa(r)]
        hidx, aidx = {r.id: k for k, r in enumerate(hres)}, {r.id: k for k, r in enumerate(ares)}
        pocket_atoms = {r.id for r in st.site_residues(hc, lxyz, np.nextafter(7.0, np.inf))}
        latoms = [a for r in lig for a in r if a.element not in ("H", "D")]
        mass = np.array([a.mass for a in latoms], float)
        com = (np.array([a.coord for a in latoms], float) * mass[:, None]).sum(0) / mass.sum()
        pocket = {r.id for r in hres if len(st.heavy_xyz(r)) and np.linalg.norm(st.heavy_xyz(r) - com, axis=1).min() <= 7.0}
    except Exception as e:
        return [dict(r, status="reference_error", error=type(e).__name__) for r in rows]
    for r in rows:
        rec = dict(r, status="ok")
        try:
            pc = st.protein_chain(st.load_structure(paths.DATA / r["pdb_path"]))
            pmap, _ = S9.pocket_sequence_mapping(hc, pc, require_fit_qc=False)
            pres = [x for x in pc if st.is_aa(x) or st.is_modified_aa(x)]
            pidx = {x.id: k for k, x in enumerate(pres)}
            trip = []
            for h in hres:
                a, p = amap.get(h.id), pmap.get(h.id)
                if a is None or p is None or "CA" not in h or "CA" not in a or "CA" not in p or not h.resname == a.resname == p.resname:
                    continue
                trip.append((h, a, p))
            if len(trip) < 30:
                raise ValueError("menos de 30 residuos comunes")
            ca = {k: np.array([t[i]["CA"].coord for t in trip], float) for i, k in enumerate("HAP")}
            fits = {"PH": robust_fit(ca["P"], ca["H"]), "PA": robust_fit(ca["P"], ca["A"]), "AH": robust_fit(ca["A"], ca["H"])}
            acc = {(lvl, kind, pair): 0.0 for lvl in ("pocket", "pocket_atoms", "protein") for kind in ("backbone_sse", "backbone_n", "sidechain_sse", "sidechain_n") for pair in fits}
            ang = {(lvl, m, pair): [] for lvl in ("pocket", "pocket_atoms", "protein") for m in ("chi1", "phipsi") for pair in fits}
            for h, a, p in trip:
                names = {x.name for x in st.heavy_atoms(h)} & {x.name for x in st.heavy_atoms(a)} & {x.name for x in st.heavy_atoms(p)}
                T = {"H": trimmed(h, names), "A": trimmed(a, names), "P": trimmed(p, names)}
                A = {"H": CP.fast_angles(hres, hidx[h.id]), "A": CP.fast_angles(ares, aidx[a.id]), "P": CP.fast_angles(pres, pidx[p.id])}
                lvls = (("pocket",) if h.id in pocket else ()) + (("pocket_atoms",) if h.id in pocket_atoms else ()) + ("protein",)
                for pair, f in fits.items():
                    mov, ref = pair[0], pair[1]
                    c = S9.pocket_atom_comparison(T[ref], T[mov], f)
                    s1, s2 = CP.chi1_state(A[ref]["chi1"], h.resname), CP.chi1_state(A[mov]["chi1"], h.resname)
                    dpp = [S9.pocket_angle_delta(A[ref][k], A[mov][k]) for k in ("phi", "psi")]
                    for lvl in lvls:
                        for kind in ("backbone", "sidechain"):
                            acc[(lvl, kind + "_sse", pair)] += c[kind + "_sse"]
                            acc[(lvl, kind + "_n", pair)] += c[kind + "_n_atoms"]
                        if s1 is not None and s2 is not None:
                            ang[(lvl, "chi1", pair)].append(float(s1 == s2))
                        ang[(lvl, "phipsi", pair)] += [v for v in dpp if np.isfinite(v)]
            rec["n_residues"], rec["n_pocket"] = len(trip), sum(h.id in pocket for h, _, _ in trip)
            rec["n_pocket_atoms"] = sum(h.id in pocket_atoms for h, _, _ in trip)
            for lvl in ("pocket", "pocket_atoms", "protein"):
                for pair in fits:
                    for kind in ("backbone", "sidechain"):
                        n = acc[(lvl, kind + "_n", pair)]
                        rec[f"{lvl}_{kind}_rmsd_{pair}"] = np.sqrt(acc[(lvl, kind + "_sse", pair)] / n) if n else np.nan
                    v = ang[(lvl, "chi1", pair)]
                    rec[f"{lvl}_chi1_agree_{pair}"] = 100 * np.mean(v) if v else np.nan
                    v = ang[(lvl, "phipsi", pair)]
                    rec[f"{lvl}_phipsi_dev_{pair}"] = np.mean(v) if v else np.nan
            if rec["n_pocket"] < 3:
                rec["status"] = "pocket_too_small"
        except Exception as e:
            rec.update(status="error", error=type(e).__name__)
        out.append(rec)
    return out


def main():
    inv = pd.read_csv(paths.DATA / "results_apo_holo_interaction_pipeline/inventory.csv", low_memory=False)
    lab = pd.read_csv(paths.DATA / "results_confidence_interactions/predictions_labeled.csv", low_memory=False)
    sel = S9.pocket_all_predictions(inv, lab, ["ethanol", "phenol"])
    if "--dist-cut" in sys.argv:
        # todos los modelos con la sonda a <= corte del ligando (best_min_dist), sin mirar la etiqueta de interaccion;
        # solo se calculan los que no estan en modelos_apo_holo.csv ni en modelos_apo_holo_distancia_sin_interaccion.csv
        cut = float(sys.argv[sys.argv.index("--dist-cut") + 1])
        r = pd.concat([pd.read_csv(paths.ROC / f"results_{s}/probe_runs.csv", usecols=["run", "model", "best_min_dist"], low_memory=False) for s in ("apo", "holo")])
        sel = sel.merge(r, on=["run", "model"], how="inner")
        sel = sel[sel.best_min_dist <= cut]
        done = pd.concat([pd.read_csv(H / f, usecols=["group_id", "state", "model"]) for f in ("modelos_apo_holo.csv", "modelos_apo_holo_distancia_sin_interaccion.csv")])
        k = ["group_id", "state", "model"]
        sel = sel[~pd.MultiIndex.from_frame(sel[k]).isin(pd.MultiIndex.from_frame(done[k]))]
    elif "--distancia" in sys.argv:
        # criterio alternativo: sonda a <= 2,5 A del ligando (best_min_dist, como en las ROC), solo los que no tienen interaccion
        r = pd.concat([pd.read_csv(paths.ROC / f"results_{s}/probe_runs.csv", usecols=["run", "model", "best_min_dist"], low_memory=False) for s in ("apo", "holo")])
        sel = sel.merge(r, on=["run", "model"], how="inner")
        sel = sel[(sel.best_min_dist <= 2.5) & ~sel.correct.astype(str).eq("True") & sel.correct.astype(str).isin(["True", "False"])]
    else:
        sel = sel[sel.correct.astype(str).eq("True")]
    sel = sel.copy()
    sel["pdb_path"] = sel.pdb_path.map(paths.prediction)
    meta = ["case_id", "apo", "apo_chain", "holo", "holo_chain", "lig_resname", "lig_resseq"]
    cols = ["case_id", "probe", "state", "model", "group_id", "pdb_path"]
    jobs = [(g.iloc[0][meta].to_dict(), g[cols].to_dict("records")) for _, g in sel.groupby("case_id")]
    if "--test" in sys.argv:
        jobs = jobs[:2]
    print(len(sel), "modelos,", len(jobs), "sistemas", flush=True)
    R = []
    with ProcessPoolExecutor(10) as ex:
        for i, o in enumerate(ex.map(one_case, jobs, chunksize=1), 1):
            R += o
            if i % 50 == 0:
                print(i, "/", len(jobs), flush=True)
    R = pd.DataFrame(R)
    R.to_csv(H / ("test.csv" if "--test" in sys.argv else "modelos_apo_holo_distancia_sin_interaccion.csv" if "--distancia" in sys.argv else "modelos_apo_holo_dist_extra.csv" if "--dist-cut" in sys.argv else "modelos_apo_holo.csv"), index=False)
    print(R.status.value_counts().to_dict())
    return R


if __name__ == "__main__":
    R = main()
    if "--test" in sys.argv:
        print(R.drop(columns=["pdb_path", "group_id"]).head(3).T.to_string())
