#!/usr/bin/env python3
"""Compara las cinco predicciones por corrida en el marco de la proteina.

Corrige intercambio de copias y simetrias de atomos de cada sonda. No usa el cristal
para agrupar/elegir: las distancias al ligando se consultan despues de la seleccion.
Usa la foto del paso 3; no modifica resultados anteriores.
"""
import argparse
import sys
import importlib.util
import itertools
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from rdkit import Chem
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import squareform

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('confidence_audit', ROOT/'scripts/08_confidence_audit.py')
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


def symmetry_template(path):
    """Automorfismos de elementos/conectividad del primer ligando de un PDB Boltz.

    Las ocho sondas actuales no tienen centros quirales; se conserva conectividad
    y elementos. Los CONECT sin orden de enlace permiten el intercambio de los dos
    oxigenos resonantes de acetate. No generalizar a ligandos nuevos sin validacion.
    """
    lines = Path(path).read_text().splitlines()
    atoms = [l for l in lines if l.startswith('HETATM')]
    chain = atoms[0][21]
    atoms = [l for l in atoms if l[21]==chain]
    serials = {int(l[6:11]) for l in atoms}
    con = []
    for line in lines:
        if not line.startswith('CONECT'):
            continue
        ids = [int(line[i:i+5]) for i in range(6, len(line.rstrip()), 5) if line[i:i+5].strip()]
        if ids and ids[0] in serials:
            con.append('CONECT'+''.join(f'{v:5d}' for v in ids if v in serials))
    mol = Chem.MolFromPDBBlock('\n'.join(atoms+con+['END'])+'\n', sanitize=False,
                               removeHs=False, proximityBonding=False)
    if mol is None or mol.GetNumBonds()==0:
        raise ValueError(f'Falta conectividad: {path}')
    mol.UpdatePropertyCache(strict=False)
    names = [a.GetPDBResidueInfo().GetName().strip() for a in mol.GetAtoms()]
    permutations = np.array(mol.GetSubstructMatches(mol, uniquify=False, maxMatches=1000), int)
    assert len(permutations)<1000, 'Automorfismos truncados'
    return names, permutations


def pose_distances(xyz, permutations):
    """RMSD pesado sin realinear sondas: min sobre simetrias en el marco proteico."""
    # xyz: copias x atomos x coordenadas; no Kabsch entre ligandos.
    d = np.full((len(xyz), len(xyz)), np.inf)
    for perm in permutations:
        delta = xyz[:, None, :, :] - xyz[None, :, perm, :]
        d = np.minimum(d, np.sqrt(np.mean(np.sum(delta**2, axis=-1), axis=-1)))
    d = (d+d.T)/2
    np.fill_diagonal(d, 0)
    return d


def consensus(d, models, confidence, threshold):
    """Complete linkage evita clusters largos unidos por cadenas de vecinos."""
    labels = fcluster(linkage(squareform(d, checks=True), method='complete'), threshold, criterion='distance')
    support = np.array([len(np.unique(models[labels==label])) for label in labels])
    candidates = []
    for label in np.unique(labels):
        members = np.flatnonzero(labels==label)
        unique = np.unique(models[members])
        # Cada modelo contribuye una vez a la confianza media del cluster.
        conf = np.mean([np.mean(confidence[members[models[members]==m]]) for m in unique])
        # Medoide real: minimiza distancia al miembro mas cercano de cada modelo.
        costs = [np.mean([d[i, members[models[members]==m]].min() for m in unique]) for i in members]
        medoid = sorted(zip(costs, -confidence[members], members))[0][2]
        candidates.append((-len(unique), -conf, int(medoid)))
    chosen = sorted(candidates)[0][2]
    return labels, support, chosen


def evaluate_run(g, atoms, names, permutations, thresholds):
    for column in ['run','case_id','probe','conc','set']:
        if column in g:
            assert g[column].nunique()==1, f'Comparacion mezcla {column}'
    g = g.sort_values(['model','probe_chain']).reset_index(drop=True)
    ag = {k: a.set_index('atom') for k,a in atoms.groupby(['model','probe_chain'], sort=False)}
    xyz = np.array([ag[(r.model,r.probe_chain)].loc[names, ['x','y','z']].to_numpy() for r in g.itertuples()])
    if not np.isfinite(xyz).all():
        raise ValueError('Coordenadas incompletas')
    d = pose_distances(xyz, permutations)
    models, conf = g.model.to_numpy(), g.probe_plddt.to_numpy()
    centers = xyz.mean(axis=1)
    pairs = []
    for a,b in itertools.combinations(range(5),2):
        ia, ib = np.flatnonzero(models==a), np.flatnonzero(models==b)
        row,col = linear_sum_assignment(d[np.ix_(ia,ib)])
        pairs.append(dict(model_a=a, model_b=b, mean_matched_pose_rmsd_A=d[ia[row],ib[col]].mean(),
                          mean_centroid_displacement_A=np.linalg.norm(centers[ia[row]]-centers[ib[col]],axis=1).mean(),
                          n_matched=len(row)))
    # La confianza global selecciona modelo; la local selecciona copia dentro de el.
    top_model = g.sort_values(['confidence_score','model'], ascending=[False,True]).iloc[0].model
    top = g[g.model.eq(top_model)].sort_values(['probe_plddt','probe_chain'], ascending=[False,True]).index[0]
    top_local = g.sort_values(['probe_plddt','model','probe_chain'],ascending=[False,True,True]).index[0]
    ref_dist = g.min_dist.to_numpy()
    rows, copies = [], []
    for threshold in thresholds:
        labels,support,chosen = consensus(d,models,conf,threshold)
        row = dict(cluster_threshold_A=threshold, n_models=5, n_copies_per_model=int(g.conc.iloc[0]),
                   consensus_support_models=int(support[chosen]), consensus_fraction=support[chosen]/5,
                   consensus_model=int(models[chosen]), consensus_chain=g.iloc[chosen].probe_chain,
                   consensus_plddt=float(conf[chosen]), consensus_distance_A=float(ref_dist[chosen]),
                   top_global_local_distance_A=float(ref_dist[top]), top_local_distance_A=float(ref_dist[top_local]),
                   global_top_model=int(top_model), mean_matched_pose_rmsd_A=np.mean([p['mean_matched_pose_rmsd_A'] for p in pairs]))
        for cut in [2,4]:
            hit = ref_dist<=cut
            row.update({f'consensus_hit_{cut}A':bool(hit[chosen]), f'top_global_local_hit_{cut}A':bool(hit[top]),
                        f'top_local_hit_{cut}A':bool(hit[top_local]), f'oracle_any_hit_{cut}A':bool(hit.any()),
                        f'oracle_model0_hit_{cut}A':bool(hit[models==0].any()),
                        f'random_expected_hit_{cut}A':float(hit.mean()),
                        f'n_models_any_hit_{cut}A':int(sum(hit[models==m].any() for m in range(5)))})
        rows.append(row)
        if threshold==2:
            copies = g.assign(cluster=labels, support_models=support).to_dict('records')
    return rows,pairs,copies


def pocket_angle_delta(a,b,period=360.):
    return abs((a-b+period/2)%period-period/2) if np.isfinite(a) and np.isfinite(b) else np.nan


def pocket_residue_angles(chain,residue,coordinate_aliases=None):
    from silc_boltz import structures as st
    import sys
    sys.path.insert(0,str(ROOT/'tools/Interactions-search/src'))
    from interactions_search.geometry import dihedral_angle
    from interactions_search.chi_angles import compute_residue_chi_angles,_CHI_ATOMS,_RESNAME_ALIASES
    aliases=coordinate_aliases or {}
    atoms=pd.DataFrame([dict(Pos=1,Residue=residue.resname,Atom=a.name,
        X=residue[aliases.get(a.name,a.name)].coord[0],Y=residue[aliases.get(a.name,a.name)].coord[1],Z=residue[aliases.get(a.name,a.name)].coord[2]) for a in st.heavy_atoms(residue)])
    result=compute_residue_chi_angles(atoms,1,residue.resname)
    result={k:float(v) if v is not None else np.nan for k,v in result.items()}
    def defined(points):
        return np.linalg.norm(np.cross(points[1]-points[0],points[2]-points[1]))>1e-10 and np.linalg.norm(np.cross(points[2]-points[1],points[3]-points[2]))>1e-10
    for name,atom_names in _CHI_ATOMS.get(_RESNAME_ALIASES.get(residue.resname,residue.resname),{}).items():
        if all(n in residue for n in atom_names):
            points=[np.asarray(residue[aliases.get(n,n)].coord,float) for n in atom_names]
            if not defined(points):result[name]=np.nan
    residues=[r for r in chain if st.is_aa(r) or st.is_modified_aa(r)]
    i=next(i for i,r in enumerate(residues) if r is residue)
    def torsion(res,neighbor,kind):
        if neighbor is None:return np.nan
        try:
            prev,nxt=(neighbor,res) if kind=='phi' else (res,neighbor)
            if not 1.0<=np.linalg.norm(prev['C'].coord-nxt['N'].coord)<=1.8:return np.nan
            names=[prev['C'],res['N'],res['CA'],res['C']] if kind=='phi' else [res['N'],res['CA'],res['C'],nxt['N']]
            points=[a.coord for a in names]
            return dihedral_angle(*points) if defined(points) else np.nan
        except KeyError:return np.nan
    result['phi']=torsion(residue,residues[i-1] if i else None,'phi')
    result['psi']=torsion(residue,residues[i+1] if i+1<len(residues) else None,'psi')
    return result


def pocket_sequence_mapping(reference,moving,require_fit_qc=True):
    from silc_boltz import structures as st
    r=[x for x in reference if (st.is_aa(x) or st.is_modified_aa(x)) and 'CA' in x]
    m=[x for x in moving if (st.is_aa(x) or st.is_modified_aa(x)) and 'CA' in x]
    rs,rca=st.seq_ca(reference);ms,mca=st.seq_ca(moving)
    fit=st.superpose(rs,rca,ms,mca,30)
    if fit is None or fit['identity']<.9 or (require_fit_qc and fit['rmsd']>2):
        raise ValueError('Alineamiento rechazado: CA >=30, identidad >=0.9 y RMSD nucleo <=2 A')
    alignment=st._ALIGNER.align(rs,ms)[0]
    mapping={r[i].id:m[j] for (a,b),(c,d) in zip(*alignment.aligned) for i,j in zip(range(a,b),range(c,d))}
    return mapping,fit


def pocket_atom_comparison(reference,moving,fit):
    """One rigid protein fit, symmetry of side chains; no pocket/side-chain refit."""
    backbone={'N','CA','C','O'}
    r={a.name:np.asarray(a.coord,float) for a in reference if a.element not in ('H','D')}
    m={a.name:np.asarray(a.coord,float)@fit['rot']+fit['tran'] for a in moving if a.element not in ('H','D')}
    sym={'ASP':[('OD1','OD2')],'GLU':[('OE1','OE2')],'ARG':[('NH1','NH2')],
         'PHE':[('CD1','CD2'),('CE1','CE2')],'TYR':[('CD1','CD2'),('CE1','CE2')],
         'VAL':[('CG1','CG2')],'LEU':[('CD1','CD2')]}
    common=sorted(set(r)&set(m));side=[n for n in common if n not in backbone]
    options=[{}]
    swaps=sym.get(reference.resname,[])
    if swaps and all(a in m and b in m for a,b in swaps):options.append({a:b for x,y in swaps for a,b in [(x,y),(y,x)]})
    perm=min(options,key=lambda p:sum(np.sum((r[n]-m[p.get(n,n)])**2) for n in side))
    result={}
    for kind,names in [('backbone',[n for n in common if n in backbone]),('sidechain',side)]:
        result[kind+'_n_atoms']=len(names)
        result[kind+'_expected_atoms']=sum(n in backbone if kind=='backbone' else n not in backbone for n in r)
        result[kind+'_sse']=sum(float(np.sum((r[n]-m[perm.get(n,n)])**2)) for n in names)
        result[kind+'_rmsd_A']=np.sqrt(result[kind+'_sse']/len(names)) if names else np.nan
    result['symmetry_swap']=bool(perm)
    result['symmetry_atom_mapping']=json.dumps(perm)
    return result


def pocket_all_predictions(inventory, labels, probes):
    """All observed x1 models; labels are optional annotations, never selection criteria."""
    selected=inventory[inventory.conc.eq(1)&inventory.probe.isin(probes)].copy()
    selected=selected[~selected.case_id.str.startswith('RNP_')]
    keys=['group_id','state','model']
    if selected.duplicated(keys).any():raise ValueError('Predicciones duplicadas en el inventario')
    return selected.merge(labels[keys+['correct','eligible']],on=keys,how='left',validate='one_to_one')


def run_pocket_conformation(args):
    import hashlib,subprocess,sys,yaml
    sys.path.insert(0,str(ROOT/'src'));sys.path.insert(0,str(ROOT/'tools/Interactions-search/src'))
    from silc_boltz import structures as st
    out=args.out;out.mkdir(parents=True,exist_ok=True)
    inventory=pd.read_csv(args.pocket_pipeline/'inventory.csv',low_memory=False)
    labels=pd.read_csv(args.pocket_labels/'predictions_labeled.csv',low_memory=False)
    if labels.case_id.str.startswith('RNP_').any():raise ValueError('Este modo es exclusivamente para el conjunto Apo/Holo original')
    metadata=inventory.drop_duplicates('case_id').set_index('case_id')
    selected_file=out/'selected_cases.csv'
    all_cases=getattr(args,'all_cases',False)
    reference_target=getattr(args,'reference_target','own')
    if all_cases:
        selected=pocket_all_predictions(inventory,labels,args.probes)
        metadata.loc[sorted(selected.case_id.unique())].reset_index().to_csv(selected_file,index=False)
    elif args.reselect or not selected_file.exists():
        subset=labels[labels.eligible & labels.conc.eq(1) & labels.probe.isin(args.probes)]
        available=[]
        for (case,probe,state),g in subset.groupby(['case_id','probe','state']):
            if sorted(g.model)==[0,1,2,3,4]:available.append((case,probe,state))
        sets=[{c for c,p,s in available if p==probe and s==state} for probe in args.probes for state in ['apo','holo']]
        common=sorted(set.intersection(*sets))
        if len(common)<args.n_cases:raise ValueError(f'Solo {len(common)} casos comunes con 5 modelos validos; se pidieron {args.n_cases}')
        chosen=sorted(np.random.default_rng(args.seed).choice(common,args.n_cases,replace=False))
        metadata.loc[chosen].reset_index().to_csv(selected_file,index=False)
    cases=pd.read_csv(selected_file,low_memory=False)
    if not all_cases and len(cases)!=args.n_cases:raise ValueError('selected_cases.csv tiene otro numero de casos; usar --reselect o una salida nueva')
    if (out/'manifest.json').exists() and not args.reselect:
        previous=json.loads((out/'manifest.json').read_text())
        if previous.get('reference_target','own')!=reference_target or previous.get('all_cases',False)!=all_cases or previous.get('seed')!=args.seed or previous.get('probes')!=args.probes:
            raise ValueError('Cambian semilla o sondas de una seleccion existente; usar --reselect o una salida nueva')
    if cases.case_id.duplicated().any():raise ValueError('Casos repetidos en selected_cases.csv')
    chosen=set(cases.case_id)
    if not all_cases:
        selected=inventory[inventory.case_id.isin(chosen)&inventory.conc.eq(1)&inventory.probe.isin(args.probes)].copy()
        selected=selected.merge(labels[['group_id','state','model','correct','eligible']],on=['group_id','state','model'],validate='one_to_one')
    selected.to_csv(out/'selected_predictions.csv',index=False)
    ids=sorted(set(cases.holo.str.upper()) if reference_target=='holo' else set(cases.apo.str.upper())|set(cases.holo.str.upper()))
    pd.DataFrame({'holo':ids}).to_csv(out/'reference_download_index.csv',index=False)
    config={'extends':str(ROOT/'config/base.yaml'),'results_dir':str(out.resolve()),'references_dir':str(args.references.resolve())}
    (out/'reference_download_config.yaml').write_text(yaml.safe_dump(config))
    missing=[p for p in ids if not (args.references/(p+'.cif')).exists()]
    pd.DataFrame({'pdb_id':ids,'available':[(args.references/(p+'.cif')).exists() for p in ids]}).to_csv(out/'reference_coverage.csv',index=False)
    manifest=dict(mode='Boltz Apo vs own Apo crystal; Boltz Holo vs own Holo crystal',probes=args.probes,copies=[1],n_cases=len(cases),seed=args.seed,
        pocket_cutoff_A=args.pocket_cutoff,selection='common cases with five eligible models per probe/state; seeded selection without conditioning on success',
        pocket='fixed holo experimental residue selection; transferred by global sequence alignment',
        rmsd='common heavy atoms after whole-protein robust CA fit; no local fit; symmetry-corrected side chains',
        angles='reused Interactions-search chi definitions and dihedral implementation; circular distances; phi/psi require C-N <=1.8 A',
        rotamers='operational chi1 nearest g+ (60), trans (180), g- (-60); PRO excluded; not a backbone-dependent rotamer library or an outlier assessment',
        angular_symmetry='chi2 ASP/PHE/TYR, chi3 GLU, chi5 ARG have period 180; other torsions period 360',
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        dependencies_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [ROOT/'src/silc_boltz/structures.py',ROOT/'tools/Interactions-search/src/interactions_search/geometry.py',ROOT/'tools/Interactions-search/src/interactions_search/chi_angles.py',ROOT/'tools/Interactions-search/src/interactions_search/data/chi_angles.json']},
        software=dict(numpy=np.__version__,pandas=pd.__version__),
        inputs={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [args.pocket_pipeline/'inventory.csv',args.pocket_labels/'predictions_labeled.csv',selected_file]},
        status='prepared',missing_references=missing)
    manifest['all_cases']=all_cases
    manifest['reference_target']=reference_target
    if reference_target=='holo':manifest.update(mode='Every Boltz prediction vs Holo crystal of its own system; input-state labels retained as metadata',pocket='fixed Holo experimental residues; identical selection for all predictions of each system')
    if all_cases:
        manifest.update(selection='all inventory predictions with selected probes and conc=1; no success, eligibility, model-count or paired-state filter',
            alignment_qc='>=30 aligned CA; sequence identity >=0.9; no RMSD exclusion; core RMSD and coverage retained',
            n_selected_predictions=len(selected),counts=selected.groupby(['probe','state']).size().reset_index(name='n_models').to_dict('records'))
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    if args.prepare_only:
        print(f'Preparado: {len(cases)} casos, {len(selected)} predicciones; faltan {len(missing)} referencias. Salida: {out}');return
    if missing and args.fetch_references:
        subprocess.run([args.download_python,str(ROOT/'scripts/02_fetch_references.py'),'--config',str(out/'reference_download_config.yaml'),'--index',str(out/'reference_download_index.csv')],check=True)
        missing=[p for p in ids if not (args.references/(p+'.cif')).exists()]
    if missing and not all_cases:raise SystemExit(f'Faltan {len(missing)} referencias. Usar --fetch-references o el descargador 02 con la configuracion e indice guardados en {out}')
    pd.DataFrame({'pdb_id':ids,'available':[(args.references/(p+'.cif')).exists() for p in ids]}).to_csv(out/'reference_coverage.csv',index=False)
    try:
        from interactions_search.chi_angles import compute_residue_chi_angles,_CHI_ATOMS
    except ImportError as exc:
        raise SystemExit(f'Faltan dependencias ({exc}). Ejecutar con el Python del entorno pockets y PYTHONPATH=src:results_direct_interactions_20261030/runtime_deps')
    residues=[];models=[];pockets=[];reference_hashes={}
    checkpoint_dir=out/'case_checkpoints'
    fingerprint=hashlib.sha256((json.dumps(manifest['inputs'],sort_keys=True)+manifest['script_sha256']+str(args.pocket_cutoff)+str(args.references.resolve())+str(all_cases)+reference_target).encode()).hexdigest()
    if all_cases:checkpoint_dir.mkdir(exist_ok=True)
    for number,case in enumerate(cases.to_dict('records'),1):
        cid=case['case_id']
        checkpoint=checkpoint_dir/(cid+'.json')
        if all_cases and checkpoint.exists() and not args.reselect:
            saved=json.loads(checkpoint.read_text())
            sources_unchanged=all(Path(path).exists() and hashlib.sha256(Path(path).read_bytes()).hexdigest()==digest for path,digest in saved.get('reference_hashes',{}).items())
            retry_reference=any(r.get('status') in ('reference_error','error') for r in saved.get('models',[]))
            if saved.get('fingerprint')==fingerprint and sources_unchanged and not retry_reference:
                residues.extend(saved['residues']);models.extend(saved['models']);pockets.extend(saved['pockets']);reference_hashes.update(saved['reference_hashes'])
                print(f'Pocket: {number}/{len(cases)} {cid} [cache]',flush=True);continue
        starts=len(residues),len(models),len(pockets)
        try:
            holo_path=args.references/(case['holo'].upper()+'.cif');hm=st.load_structure(holo_path);hc=hm[case['holo_chain']]
            lig,_,match=st.find_ligand(hm,case['lig_resname'],int(case['lig_resseq']),case['holo_chain'],cif_path=holo_path)
            if match not in ('exact','exact_otherchain','remediated','remediated_otherchain'):raise ValueError('Ligando Holo ambiguo')
            pocket=st.site_residues(hc,st.ligand_xyz(lig),np.nextafter(args.pocket_cutoff,np.inf))
            if not pocket:raise ValueError('Pocket Holo vacio')
            reference_hashes[str(holo_path)]=hashlib.sha256(holo_path.read_bytes()).hexdigest()
            native={};transferred={};native_errors={}
            for state in (['holo'] if reference_target=='holo' else sorted(set(selected.loc[selected.case_id.eq(cid),'state']))):
                try:
                    path=args.references/(case[state].upper()+'.cif');reference_hashes[str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()
                    nm=hm if state=='holo' else st.load_structure(path);nc=nm[case[state+'_chain']]
                    mapping,_=pocket_sequence_mapping(hc,nc,require_fit_qc=False);native[state]=nc;transferred[state]=mapping
                except Exception as exc:native_errors[state]=f'{type(exc).__name__}: {exc}'
            for r in pocket:
                for state in native:
                    nr=transferred[state].get(r.id)
                    pockets.append(dict(case_id=cid,state=state,holo_chain=hc.id,holo_resseq=r.id[1],holo_icode=r.id[2],holo_resname=r.resname,
                        reference_chain=native[state].id,reference_resseq=nr.id[1] if nr else None,reference_icode=nr.id[2] if nr else None,
                        reference_resname=nr.resname if nr else None,min_ligand_distance_A=st.min_dist(st.heavy_xyz(r),st.ligand_xyz(lig))))
            reference_angles={(state,r.id):pocket_residue_angles(native[state],nr) for state in native for r in pocket if (nr:=transferred[state].get(r.id)) is not None}
            for row in selected[selected.case_id.eq(cid)].to_dict('records'):
                refstate='holo' if reference_target=='holo' else row['state']
                key={k:row[k] for k in ['case_id','probe','conc','state','model','group_id','correct','eligible']}
                key.update(reference_pdb=case[refstate].upper(),reference_chain=case[refstate+'_chain'],prediction_pdb=row['pdb_path'])
                key['reference_state']=refstate
                try:
                    if refstate in native_errors:raise ValueError(native_errors[refstate])
                    nc=native[refstate];pm=st.load_structure(row['pdb_path']);pc=st.protein_chain(pm)
                    mapping,fit=pocket_sequence_mapping(nc,pc,require_fit_qc=not all_cases);local=[]
                    for hr in pocket:
                        nr=transferred[refstate].get(hr.id);pr=mapping.get(nr.id) if nr is not None else None
                        record=dict(key,holo_resseq=hr.id[1],holo_icode=hr.id[2],holo_resname=hr.resname)
                        if nr is None or pr is None or nr.resname!=pr.resname:
                            record['status']='unmapped_or_mutated';residues.append(record);continue
                        record.update(status='ok',reference_resseq=nr.id[1],reference_icode=nr.id[2],reference_resname=nr.resname,prediction_resseq=pr.id[1],prediction_icode=pr.id[2],prediction_resname=pr.resname)
                        record.update(pocket_atom_comparison(nr,pr,fit))
                        ra=reference_angles[refstate,hr.id];pa=pocket_residue_angles(pc,pr,json.loads(record['symmetry_atom_mapping']))
                        for angle in ['chi1','chi2','chi3','chi4','chi5','phi','psi']:
                            period=180 if (nr.resname,angle) in {('ASP','chi2'),('PHE','chi2'),('TYR','chi2'),('GLU','chi3'),('ARG','chi5')} else 360
                            record[angle+'_reference_deg']=ra[angle];record[angle+'_prediction_deg']=pa[angle]
                            record['delta_'+angle+'_deg']=pocket_angle_delta(ra[angle],pa[angle],period)
                        expected_chis=list(_CHI_ATOMS.get(nr.resname,{}))
                        differences=[record['delta_'+k+'_deg'] for k in expected_chis]
                        record['sidechain_torsion_agreement_40deg']=float(all(v<=40 for v in differences)) if differences and all(np.isfinite(v) for v in differences) else np.nan
                        def chi1_state(value):
                            return ['g+','trans','g-'][int(np.argmin([pocket_angle_delta(value,a) for a in [60,180,-60]]))] if np.isfinite(value) and nr.resname!='PRO' else None
                        record['chi1_state_reference']=chi1_state(ra['chi1']);record['chi1_state_prediction']=chi1_state(pa['chi1'])
                        record['chi1_state_agreement']=float(record['chi1_state_reference']==record['chi1_state_prediction']) if record['chi1_state_reference'] is not None and record['chi1_state_prediction'] is not None else np.nan
                        record['rotamer_definition']='nearest chi1 state; all-chi agreement <=40 deg; no library outlier classification'
                        residues.append(record);local.append(record)
                    table=pd.DataFrame(local)
                    result=dict(key,status='ok',global_core_rmsd_A=fit['rmsd'],seq_identity=fit['identity'],n_core=fit['n_core'],n_pocket_expected=len(pocket),n_pocket_matched=len(local))
                    for kind in ['backbone','sidechain']:
                        n=int(table[kind+'_n_atoms'].sum()) if len(table) else 0
                        expected=sum(sum((a.name in {'N','CA','C','O'}) if kind=='backbone' else (a.name not in {'N','CA','C','O'}) for a in st.heavy_atoms(nr)) for hr in pocket if (nr:=transferred[refstate].get(hr.id)) is not None)
                        result[kind+'_n_atoms']=n;result[kind+'_coverage']=n/expected if expected else np.nan
                        result[kind+'_rmsd_A']=np.sqrt(table[kind+'_sse'].sum()/n) if n else np.nan
                    for metric in ['delta_chi1_deg','delta_chi2_deg','delta_chi3_deg','delta_chi4_deg','delta_chi5_deg','delta_phi_deg','delta_psi_deg','chi1_state_agreement','sidechain_torsion_agreement_40deg']:
                        result[metric]=table[metric].mean() if len(table) else np.nan
                        result['n_'+metric]=int(table[metric].notna().sum()) if len(table) else 0
                    if len(local)<.8*len(pocket) or result['backbone_coverage']<.8 or not np.isfinite(result['backbone_rmsd_A']):result['status']='insufficient_pocket_coverage'
                    models.append(result)
                except Exception as exc:models.append(dict(key,status='error',error=f'{type(exc).__name__}: {exc}'))
        except Exception as exc:
            for row in selected[selected.case_id.eq(cid)].to_dict('records'):
                refstate='holo' if reference_target=='holo' else row['state']
                models.append(dict({k:row[k] for k in ['case_id','probe','conc','state','model','group_id','correct','eligible']},reference_state=refstate,reference_pdb=case[refstate].upper(),reference_chain=case[refstate+'_chain'],prediction_pdb=row['pdb_path'],status='reference_error',error=f'{type(exc).__name__}: {exc}'))
        if all_cases:
            saved=dict(fingerprint=fingerprint,reference_hashes={str(args.references/(case[s].upper()+'.cif')):reference_hashes[str(args.references/(case[s].upper()+'.cif'))] for s in ['apo','holo'] if str(args.references/(case[s].upper()+'.cif')) in reference_hashes},
                residues=json.loads(pd.DataFrame(residues[starts[0]:]).to_json(orient='records',double_precision=15)),models=json.loads(pd.DataFrame(models[starts[1]:]).to_json(orient='records',double_precision=15)),pockets=json.loads(pd.DataFrame(pockets[starts[2]:]).to_json(orient='records',double_precision=15)))
            temporary=checkpoint.with_suffix('.tmp');temporary.write_text(json.dumps(saved,allow_nan=False));temporary.replace(checkpoint)
        print(f'Pocket: {number}/{len(cases)} {cid}',flush=True)
    pd.DataFrame(pockets).to_csv(out/'pocket_residues.csv',index=False);pd.DataFrame(residues).to_csv(out/'residue_metrics.csv',index=False)
    frame=pd.DataFrame(models);frame.to_csv(out/'model_metrics.csv',index=False)
    valid=frame[frame.status.eq('ok')].copy();metrics=['backbone_rmsd_A','sidechain_rmsd_A','delta_chi1_deg','delta_chi2_deg','delta_chi3_deg','delta_chi4_deg','delta_chi5_deg','delta_phi_deg','delta_psi_deg','chi1_state_agreement','sidechain_torsion_agreement_40deg']
    if len(valid) and not all_cases:
        mean=valid.groupby(['case_id','probe','state','correct'])[metrics].mean().reset_index();mean.to_csv(out/'case_outcome_metrics.csv',index=False)
        effects=[];rng=np.random.default_rng(args.seed)
        for (probe,state),g in mean.groupby(['probe','state']):
            for metric in metrics:
                pivot=g.pivot(index='case_id',columns='correct',values=metric)
                if True not in pivot or False not in pivot:continue
                delta=(pivot[True]-pivot[False]).dropna().to_numpy();n=len(delta)
                ci=np.quantile(delta[rng.integers(0,n,(1000,n))].mean(axis=1),[.025,.975]) if n>=2 else [np.nan,np.nan]
                effects.append(dict(probe=probe,state=state,metric=metric,n_paired_cases=n,mean_correct_minus_incorrect=delta.mean() if n else np.nan,ci_low=ci[0],ci_high=ci[1]))
        pd.DataFrame(effects).to_csv(out/'paired_outcome_effects.csv',index=False)
        for metric in metrics:
            fig,axes=plt.subplots(1,2,figsize=(10,4),squeeze=False)
            for ax,state in zip(axes[0],['apo','holo']):
                arrays=[];ticks=[]
                for probe in args.probes:
                    for outcome in [False,True]:
                        vals=mean.loc[mean.state.eq(state)&mean.probe.eq(probe)&mean.correct.eq(outcome),metric].dropna()
                        if len(vals):arrays.append(vals.to_numpy());ticks.append(probe+'\n'+('correcta' if outcome else 'incorrecta'))
                if arrays:ax.boxplot(arrays,tick_labels=ticks,showfliers=False)
                ax.set_title(state.capitalize()+' vs su cristal');ax.set_ylabel(metric);ax.tick_params(axis='x',labelsize=8)
            fig.tight_layout();fig.savefig(out/(metric+'.png'),dpi=180);fig.savefig(out/(metric+'.pdf'));plt.close(fig)
    manifest.update(status='complete' if frame.status.eq('ok').all() else 'completed_with_exclusions',missing_references=missing,n_prediction_rows=len(frame),model_status=frame.status.value_counts().to_dict(),reference_sha256=reference_hashes)
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(frame.status.value_counts().to_string());print('Resultados:',out)
    if valid.empty:raise SystemExit('No quedaron comparaciones validas; revisar model_metrics.csv')
    if all_cases:
        frame.groupby(['probe','reference_state','status'],dropna=False).size().reset_index(name='n_models').to_csv(out/'coverage_summary.csv',index=False)
        valid.groupby(['case_id','probe','reference_state'])[metrics].mean().reset_index().to_csv(out/'case_metrics.csv',index=False)
        valid.groupby(['probe','reference_state'])[metrics].agg(['count','mean','median','std']).to_csv(out/'summary_metrics.csv')
        if reference_target=='holo':export_pocket_dashboard(out)
    else:export_pocket_dashboard(out)


def pocket_internal_distances(reference_xyz,prediction_xyz):
    """Corresponding unordered CA pairs; rigid-motion invariant, with missing pairs NA."""
    reference_xyz=np.asarray(reference_xyz,float);prediction_xyz=np.asarray(prediction_xyz,float)
    if reference_xyz.shape!=prediction_xyz.shape or reference_xyz.ndim!=2 or reference_xyz.shape[1]!=3:
        raise ValueError('Expected corresponding N x 3 coordinates')
    i,j=np.triu_indices(len(reference_xyz),1)
    return i,j,np.linalg.norm(prediction_xyz[i]-prediction_xyz[j],axis=1),np.linalg.norm(reference_xyz[i]-reference_xyz[j],axis=1)


def summarize_pocket_diagonals(args):
    """Supplement saved Holo comparisons with raw angular pairs and internal CA distances."""
    import base64,csv,gzip,hashlib,sys
    sys.path.insert(0,str(ROOT/'src'))
    from silc_boltz import structures as st
    out=args.out
    sources={name:hashlib.sha256((out/name).read_bytes()).hexdigest() for name in ['model_metrics.csv','residue_metrics.csv','pocket_residues.csv','manifest.json']}
    manifest=json.loads((out/'manifest.json').read_text())
    if manifest.get('reference_target')!='holo':raise ValueError('This supplement requires all predictions against their Holo crystal')
    models=pd.read_csv(out/'model_metrics.csv',low_memory=False);valid=models[models.status.eq('ok')].copy()
    keys=['group_id','state','model'];valid_keys=set(valid[keys].itertuples(index=False,name=None))
    states={'g+':0,'trans':1,'g-':2};angular={p:{'phi':[],'psi':[]} for p in ['ethanol','phenol']};rot={p:np.zeros((3,3),dtype=np.int64) for p in angular}
    cols=keys+['probe','status','chi1_state_prediction','chi1_state_reference']+[a+s for a in ['phi','psi'] for s in ['_prediction_deg','_reference_deg']]
    for chunk in pd.read_csv(out/'residue_metrics.csv',usecols=cols,chunksize=40000,low_memory=False):
        keep=np.array([k in valid_keys for k in chunk[keys].itertuples(index=False,name=None)])&chunk.status.eq('ok')
        for probe,g in chunk[keep].groupby('probe'):
            for (pred,ref),count in g[['chi1_state_prediction','chi1_state_reference']].dropna().value_counts().items():rot[probe][states[ref],states[pred]]+=int(count)
            for angle in ['phi','psi']:
                angular[probe][angle].append(g[[angle+'_prediction_deg',angle+'_reference_deg']].dropna().to_numpy(np.float32))
    def packed(values):
        a=np.asarray(values,dtype='<f4').reshape(-1,2)
        return dict(n=len(a),encoding='gzip/base64 float32 little-endian x=Boltz,y=crystal',data=base64.b64encode(gzip.compress(a.tobytes(),compresslevel=6,mtime=0)).decode())
    payload=dict(source_sha256=sources,reference='Holo of the same system',rotamer_states=['g+','trans','g-'],rotamers={p:a.tolist() for p,a in rot.items()},angles={p:{a:packed(np.concatenate(chunks) if chunks else np.empty((0,2))) for a,chunks in angles.items()} for p,angles in angular.items()})
    pockets=pd.read_csv(out/'pocket_residues.csv',low_memory=False)
    selected=pd.read_csv(out/'selected_predictions.csv',usecols=keys+['input_size','input_mtime_ns'])
    signatures={tuple(r[:3]):r[3:] for r in selected.itertuples(index=False,name=None)}
    distances={p:[] for p in angular};errors=[];coverage=[]
    case_groups=list(valid.groupby('case_id',sort=True))
    output=out/'internal_pocket_distances.csv.gz';temporary=out/'internal_pocket_distances.csv.gz.part'
    with gzip.open(temporary,'wt',newline='') as stream:
        writer=csv.writer(stream);writer.writerow(['case_id','probe','reference_pdb','reference_chain','reference_resseq_i','reference_icode_i','reference_resseq_j','reference_icode_j','boltz_mean_distance_A','crystal_distance_A','n_models'])
        for index,(cid,group) in enumerate(case_groups,1):
            first=group.iloc[0];pdb=str(first.reference_pdb);chain=str(first.reference_chain);path=args.references/(pdb.upper()+'.cif')
            expected=manifest.get('reference_sha256',{}).get(str(path))
            if expected and hashlib.sha256(path.read_bytes()).hexdigest()!=expected:raise ValueError(f'Reference changed: {path}')
            try:
                hc=st.load_structure(path)[chain];pocket=pockets[pockets.case_id.eq(cid)].drop_duplicates(['reference_resseq','reference_icode']).copy()
                entries=[]
                for r in pocket.itertuples():
                    if pd.isna(r.reference_resseq):continue
                    icode=str(r.reference_icode) if pd.notna(r.reference_icode) else ' '
                    rid=(' ',int(r.reference_resseq),icode)
                    if rid not in hc or 'CA' not in hc[rid]:continue
                    entries.append((int(r.holo_resseq),str(r.holo_icode) if pd.notna(r.holo_icode) else ' ',rid,hc[rid]['CA'].coord))
                if len(entries)<2:raise ValueError('Fewer than two pocket CA atoms')
                refxyz=np.array([r[3] for r in entries]);i,j,_,refdist=pocket_internal_distances(refxyz,refxyz)
                checkpoint=json.loads((out/'case_checkpoints'/(cid+'.json')).read_text())
                records={}
                for r in checkpoint['residues']:
                    if r.get('status')=='ok':records.setdefault((r['group_id'],r['state'],r['model']),{})[(int(r['holo_resseq']),str(r.get('holo_icode') or ' '))]=r
                for probe,pg in group.groupby('probe'):
                    sums=np.zeros(len(i));counts=np.zeros(len(i),dtype=int);n_used=0
                    for row in pg.itertuples():
                        key=(row.group_id,row.state,row.model)
                        try:
                            predpath=Path(row.prediction_pdb);stat=predpath.stat();size,mtime=signatures[key]
                            if stat.st_size!=int(size) or stat.st_mtime_ns!=int(mtime):raise ValueError('Prediction file changed since inventory')
                            pc=st.protein_chain(st.load_structure(predpath));coords=np.full_like(refxyz,np.nan,dtype=float);mapping=records.get(key,{})
                            for k,(hnum,hcode,rid,_) in enumerate(entries):
                                r=mapping.get((hnum,hcode))
                                if r is None:continue
                                predid=(' ',int(r['prediction_resseq']),str(r.get('prediction_icode') or ' '))
                                if predid in pc and 'CA' in pc[predid]:coords[k]=pc[predid]['CA'].coord
                            _,_,pred,ref=pocket_internal_distances(refxyz,coords);good=np.isfinite(pred)&np.isfinite(ref)
                            sums[good]+=pred[good];counts[good]+=1;n_used+=int(good.any())
                        except Exception as exc:errors.append(dict(case_id=cid,probe=probe,group_id=row.group_id,state=row.state,model=row.model,error=f'{type(exc).__name__}: {exc}'))
                    good=counts>0;means=np.divide(sums,counts,out=np.full_like(sums,np.nan),where=good);distances[probe].append(np.column_stack([means[good],refdist[good]]))
                    coverage.append(dict(case_id=cid,probe=probe,n_valid_source_models=len(pg),n_used_models=n_used,n_reference_CA=len(entries),n_pairs=int(good.sum())))
                    for k in np.flatnonzero(good):writer.writerow([cid,probe,pdb,chain,entries[i[k]][2][1],entries[i[k]][2][2],entries[j[k]][2][1],entries[j[k]][2][2],means[k],refdist[k],counts[k]])
            except Exception as exc:errors.append(dict(case_id=cid,error=f'{type(exc).__name__}: {exc}'))
            if index%25==0 or index==len(case_groups):print(f'Distancias internas: {index}/{len(case_groups)} casos',flush=True)
    temporary.replace(output)
    payload['distances']={p:packed(np.concatenate(v) if v else np.empty((0,2))) for p,v in distances.items()}
    payload['distance_definition']='All unordered pocket CA pairs; x = mean Boltz distance across valid models of same case/probe with both atoms; y = Holo distance. No local refit. Distances are invariant to rigid motion and are not RMSD.'
    payload['angle_definition']='All finite prediction/crystal angle pairs from saved ok residue rows and ok parent models; no circular averaging. Display packing float32; full precision retained in source CSV.'
    pd.DataFrame(coverage).to_csv(out/'internal_distance_coverage.csv',index=False)
    pd.DataFrame(errors,columns=['case_id','probe','group_id','state','model','error']).to_csv(out/'internal_distance_errors.csv',index=False)
    for name,digest in sources.items():
        if hashlib.sha256((out/name).read_bytes()).hexdigest()!=digest:raise ValueError(f'Source changed while computing: {name}')
    (out/'diagonal_payload.json').write_text(json.dumps(payload,separators=(',',':')))
    info=dict(source_sha256=sources,script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),rotamer_counts={p:int(a.sum()) for p,a in rot.items()},angular_counts={p:{a:b['n'] for a,b in v.items()} for p,v in payload['angles'].items()},distance_counts={p:a['n'] for p,a in payload['distances'].items()},n_distance_errors=len(errors),coordinate_definition='C alpha of the fixed pocket residues; mean predicted pair distance per case/probe',source_geometry_modified=False)
    (out/'diagonal_manifest.json').write_text(json.dumps(info,indent=2)+'\n')
    print('Datos para diagonales:',out/'diagonal_payload.json',flush=True)
    return payload


def pocket_diagonal_assets(out):
    """Rasterize all saved paired observations; vector axes remain in the exported SVG."""
    import base64,gzip,hashlib,io
    out=Path(out);path=out/'diagonal_payload.json'
    digest=hashlib.sha256(path.read_bytes()).hexdigest();cached=out/'diagonal_plot_assets.json'
    if cached.exists():
        previous=json.loads(cached.read_text())
        if previous.get('payload_sha256')==digest:return previous
    payload=json.loads(path.read_text())
    def unpack(block):
        result=np.frombuffer(gzip.decompress(base64.b64decode(block['data'])),dtype='<f4').reshape(-1,2)
        if len(result)!=block['n']:raise ValueError('Invalid paired-point payload')
        return result
    colors={'ethanol':'#127f72','phenol':'#805889'}
    def raster(points,limits,color):
        fig=plt.figure(figsize=(4,4),dpi=400);ax=fig.add_axes([0,0,1,1]);ax.set_xlim(*limits);ax.set_ylim(*limits);ax.axis('off')
        ax.scatter(points[:,0],points[:,1],s=.3,alpha=.12,c=color,linewidths=0,rasterized=True)
        stream=io.BytesIO();fig.savefig(stream,format='png',transparent=True,dpi=400);plt.close(fig)
        return 'data:image/png;base64,'+base64.b64encode(stream.getvalue()).decode()
    assets={'payload_sha256':digest,'source_sha256':payload['source_sha256'],'rotamer_states':payload['rotamer_states'],'rotamers':payload['rotamers'],'angles':{},'distances':{}}
    for probe,angles in payload['angles'].items():
        assets['angles'][probe]={}
        for angle,block in angles.items():
            points=unpack(block);delta=np.abs((points[:,0].astype(float)-points[:,1]+180)%360-180)
            assets['angles'][probe][angle]={'n':len(points),'png':raster(points,(-180,180),colors[probe]),'mean_circular_difference_deg':float(delta.mean()) if len(delta) else None}
    points_by_probe={probe:unpack(block) for probe,block in payload['distances'].items()}
    limit=max(1.,float(np.ceil(max((float(a.max()) for a in points_by_probe.values() if len(a)),default=1.))))
    assets['distance_limit_A']=limit
    for probe,points in points_by_probe.items():
        assets['distances'][probe]={'n':len(points),'png':raster(points,(0,limit),colors[probe]),'median_abs_difference_A':float(np.median(np.abs(points[:,0].astype(float)-points[:,1]))) if len(points) else None}
    cached.write_text(json.dumps(assets,separators=(',',':')))
    return assets


def pocket_rmsd_probe_pairs(models):
    """Case-level descriptive probe comparison, matched on the actual Holo reference."""
    keys=['case_id','reference_pdb','reference_chain'];parts=[]
    for metric in ['backbone_rmsd_A','sidechain_rmsd_A']:
        rows=models[models.status.eq('ok')&models.reference_state.eq('holo')&models.probe.isin(['ethanol','phenol'])&np.isfinite(models[metric])].copy()
        groups=rows.groupby(keys+['probe'],dropna=False).agg(mean=(metric,'mean'),n_models=(metric,'size'),input_states=('state',lambda s:','.join(sorted(set(s)))))
        e=groups.xs('ethanol',level='probe').rename(columns={'mean':'ethanol_mean','n_models':'n_ethanol','input_states':'ethanol_input_states'}) if 'ethanol' in groups.index.get_level_values('probe') else pd.DataFrame(columns=['ethanol_mean','n_ethanol','ethanol_input_states'],index=pd.MultiIndex.from_tuples([],names=keys))
        f=groups.xs('phenol',level='probe').rename(columns={'mean':'phenol_mean','n_models':'n_phenol','input_states':'phenol_input_states'}) if 'phenol' in groups.index.get_level_values('probe') else pd.DataFrame(columns=['phenol_mean','n_phenol','phenol_input_states'],index=pd.MultiIndex.from_tuples([],names=keys))
        pairs=e.join(f,how='inner',validate='one_to_one').reset_index();pairs['metric']=metric;pairs['difference_phenol_minus_ethanol']=pairs.phenol_mean-pairs.ethanol_mean;parts.append(pairs)
    return pd.concat(parts,ignore_index=True)


def export_all_pocket_dashboard(out):
    """Standalone full-cohort explorer; compressed detail loaded one case at a time."""
    import base64,gzip,hashlib
    out=Path(out)
    metric_names=['backbone_rmsd_A','sidechain_rmsd_A']+['delta_'+a+'_deg' for a in ['chi1','chi2','chi3','chi4','chi5','phi','psi']]+['chi1_state_agreement','sidechain_torsion_agreement_40deg']
    source_names=['model_metrics.csv','residue_metrics.csv','pocket_residues.csv','manifest.json']
    source_hashes={name:hashlib.sha256((out/name).read_bytes()).hexdigest() for name in source_names}
    models=pd.read_csv(out/'model_metrics.csv',low_memory=False)
    if models.duplicated(['group_id','state','model']).any():raise ValueError('Duplicate model keys')
    models['id']=np.arange(len(models))
    keys={(r.group_id,r.state,r.model):r.id for r in models.itertuples()}
    keep=['id','case_id','probe','state','model','reference_state','reference_pdb','reference_chain','status','error','n_pocket_expected','n_pocket_matched','backbone_coverage','sidechain_coverage','n_core','seq_identity','global_core_rmsd_A']+metric_names
    keep+=[c for c in models if c.startswith('n_delta_') or c.startswith('n_chi1_') or c.startswith('n_sidechain_torsion')]
    model_records=json.loads(models[[c for c in keep if c in models]].to_json(orient='records',double_precision=15))
    detail_cols=['holo_resseq','holo_icode','holo_resname','reference_resseq','reference_icode','reference_resname','prediction_resseq','prediction_icode','prediction_resname','status','backbone_rmsd_A','sidechain_rmsd_A','backbone_n_atoms','sidechain_n_atoms','symmetry_swap','chi1_state_reference','chi1_state_prediction','chi1_state_agreement','sidechain_torsion_agreement_40deg']
    for angle in ['chi1','chi2','chi3','chi4','chi5','phi','psi']:detail_cols.extend([angle+'_reference_deg',angle+'_prediction_deg','delta_'+angle+'_deg'])
    case_details={}
    read_cols=['case_id','group_id','state','model']+detail_cols
    for chunk in pd.read_csv(out/'residue_metrics.csv',usecols=lambda c:c in read_cols,chunksize=25000,low_memory=False):
        chunk['model_id']=[keys[tuple(row)] for row in chunk[['group_id','state','model']].itertuples(index=False,name=None)]
        for cid,group in chunk.groupby('case_id',sort=False):
            case_details.setdefault(cid,[]).extend(json.loads(group[['model_id']+detail_cols].to_json(orient='values',double_precision=15)))
    pockets=pd.read_csv(out/'pocket_residues.csv',low_memory=False)
    pocket_groups={cid:json.loads(g.to_json(orient='records',double_precision=15)) for cid,g in pockets.groupby('case_id',sort=False)}
    detail={}
    for cid in models.case_id.unique():
        raw=json.dumps({'residues':case_details.pop(cid,[]),'pockets':pocket_groups.get(cid,[])},ensure_ascii=False,allow_nan=False,separators=(',',':')).encode()
        detail[cid]=base64.b64encode(gzip.compress(raw,compresslevel=6,mtime=0)).decode()
    payload={'models':model_records,'residue_columns':['model_id']+detail_cols,'detail':detail,
        'manifest':json.loads((out/'manifest.json').read_text()),'source_hashes':source_hashes}
    if (out/'diagonal_payload.json').exists():
        payload['diagonal']=pocket_diagonal_assets(out)
        if payload['diagonal']['source_sha256']!=source_hashes:raise ValueError('Diagonal supplement has different source tables; regenerate --pocket-diagonal-summary')
    pairs=pocket_rmsd_probe_pairs(models)
    pairs.to_csv(out/'rmsd_ethanol_phenol_pairs.csv',index=False)
    payload['rmsd_probe_pairs']=json.loads(pairs.to_json(orient='records',double_precision=15))
    encoded=json.dumps(payload,ensure_ascii=False,allow_nan=False,separators=(',',':')).replace('<','\\u003c')
    template=r'''<!doctype html>
<html lang="es"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Cristal vs Boltz · Etanol y fenol ×1</title>
<style>
:root{--ink:#173342;--muted:#5f7480;--line:#d7e1e4;--green:#127f72;--purple:#805889;--bg:#f2f6f6}*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.5 system-ui,sans-serif}header{background:#173342;color:white;padding:34px max(22px,calc((100vw - 1380px)/2));border-bottom:4px solid #50aaa0}header p{color:#d5e4e8;max-width:1000px}.eyebrow{font-size:11px;letter-spacing:.17em;text-transform:uppercase;color:#a8d9d2}h1{font-size:31px;margin:7px 0}h2{font-size:20px;margin:0 0 8px}h3{font-size:15px;margin:0 0 8px}main{max-width:1424px;margin:auto;padding:22px}.panel{background:white;border:1px solid var(--line);border-radius:12px;padding:22px;margin:20px 0}.filters{display:flex;gap:14px;flex-wrap:wrap;align-items:end;padding:16px;background:#e9f0f1;border-radius:10px}label{display:flex;flex-direction:column;gap:5px;font-size:12px;color:var(--muted)}button,select,input{font:inherit;color:var(--ink);background:white;border:1px solid #b9cbd2;border-radius:6px;padding:7px 10px}button{cursor:pointer}button:disabled{opacity:.5;cursor:default}button:hover{background:#edf5f6}select{max-width:100%}.cards{display:grid;grid-template-columns:repeat(4,1fr);gap:14px;margin-top:18px}.card{background:white;border:1px solid var(--line);border-radius:9px;padding:15px;color:var(--muted);font-size:12px}.card strong{display:block;font-size:27px;color:var(--ink)}.split{display:grid;grid-template-columns:1fr 1fr;gap:24px}.note{color:var(--muted);font-size:12px}.table-wrap,.heat-wrap{overflow:auto;max-height:460px}table{border-collapse:collapse;width:100%;font-size:12px;white-space:nowrap}th,td{text-align:left;padding:9px;border-bottom:1px solid var(--line)}th{position:sticky;top:0;background:#f0f5f5;z-index:1}tr[data-model]{cursor:pointer}tr.selected{background:#e2f1ec}.toolbar{display:flex;gap:8px;align-items:center;flex-wrap:wrap;margin:12px 0}.chart svg{display:block;width:100%;height:auto}.heat td{padding:2px}.heat button{width:34px;height:29px;border-radius:3px;padding:0;font-size:10px}.heat th:first-child{left:0;z-index:2}.badge{font-size:11px;display:inline-block;border-radius:4px;padding:2px 6px;background:#edf4f5}.error{color:#a33736}.legend{display:flex;gap:15px;flex-wrap:wrap;font-size:12px}.swatch{display:inline-block;width:11px;height:11px;margin-right:5px;border-radius:2px}details p{max-width:1150px}footer{color:var(--muted);font-size:12px;padding:0 0 24px}.metric-card{border:1px solid var(--line);border-radius:8px;padding:14px;min-width:0;margin-bottom:16px}.metric-group{margin:22px 0 12px;font-size:17px}.case-select{flex:1;min-width:240px}.case-select select{width:100%}.link{color:#126b80}button:focus-visible,select:focus-visible,input:focus-visible{outline:3px solid #65b7af;outline-offset:2px}@media(max-width:800px){.split{grid-template-columns:1fr}.cards{grid-template-columns:repeat(2,1fr)}main{padding:12px}.panel{padding:15px}h1{font-size:25px}}
</style></head><body><header><div class="eyebrow">Conformación local · todos los casos ×1</div><h1>Cristal vs Boltz</h1><p>Etanol y fenol. RMSD del pocket, torsiones laterales y ángulos φ/ψ. Cada predicción se compara con su cristal correspondiente; el estado Apo/Holo identifica la referencia experimental.</p></header><main>
<div class="filters"><label>Sonda<select id="probe"><option value="all">Etanol y fenol</option value="ethanol">Etanol ×1</option><option value="phenol">Fenol ×1</option></select></label><label>Métrica para el detalle<select id="metric"></select></label><label>Unidad del resumen (RMSD y tablas)<select id="unit"><option value="case">Media por caso</option><option value="model">Predicción individual</option></select></label></div>
<div id="cards" class="cards"></div><p id="coverage-note" class="note"></p>
<section class="panel"><h2>Parecido con la Holo</h2><p id="overview-description" class="note"></p><div class="toolbar" style="display:none"><label><span id="range-label">Escala de los gráficos</span><select id="plot-range"><option value="p95">Zoom hasta el percentil 95</option><option value="p99">Zoom hasta el percentil 99</option><option value="full">Rango completo</option></select></label></div><p id="range-help" class="note" hidden></p><p id="diagonal-help" class="note">Los gráficos con diagonal comparan Boltz en X con Holo en Y. Rotámeros y φ/ψ usan pares residuo/modelo sin promediar ángulos; las distancias internas usan pares de residuos por caso y sonda. El selector de unidad se aplica al RMSD y a las tablas. Las diagonales muestran su rango completo y no usan el zoom del RMSD.</p><div id="metric-grid"></div><details style="margin-top:20px" hidden><summary>Resumen numérico de todas las métricas</summary><div id="summary-table" class="table-wrap"></div></details><p class="note">En el RMSD y el resumen numérico, la vista inicial da el mismo peso a cada caso y sonda: promedia sus modelos válidos, reuniendo las comparaciones con ambos estados del cristal. Cada predicción se compara con su propio cristal. La vista individual muestra modelos dependientes del mismo caso. No se filtra por confidence ni acierto.</p><div class="toolbar"><button id="export-summary">Todas las métricas CSV</button><button id="export-models">Modelos filtrados CSV</button></div></section>
<section class="panel"><h2>Explorar un sistema</h2><p class="note">El filtro de sonda se aplica a toda la página. El estado del cristal, caso y modelo seleccionados aquí afectan solo al detalle; los gráficos superiores reúnen ambos estados.</p><div class="toolbar"><label>Estado del cristal (detalle)<select id="state"><option value="all">Apo y Holo</option><option value="apo">Apo</option><option value="holo">Holo</option></select></label><label>Buscar caso<input id="case-search" placeholder="PDB, ligando o identificador"></label><label class="case-select">Caso<select id="case"></select></label></div><p id="case-info" class="note"></p><div class="table-wrap"><table><thead><tr><th>Predicción</th><th>Cristal</th><th>Estado</th><th>Métrica</th><th>Residuos</th><th>Cobertura backbone</th><th>Control</th></tr></thead><tbody id="models-table"></tbody></table></div><p id="detail-status" class="note" role="status" aria-live="polite"></p><h3>Mapa por residuo del pocket</h3><p class="note">Columnas: numeración Holo fija del pocket. Cada celda compara un modelo con su propio cristal. Gris: dato no disponible. Seleccioná una celda para ver el residuo.</p><div id="heatmap" class="heat-wrap"></div><div class="toolbar"><button id="export-residues">Residuos del caso CSV</button><button id="export-pocket">Definición del pocket CSV</button></div></section>
<section class="panel"><h2>Tabla comparativa: cristal y sondas</h2><p class="note">Valores del caso seleccionado, separados por cristal de referencia. Compara todas las sondas disponibles del caso, aunque el filtro superior de sonda muestre solo una. El filtro de estado Apo/Holo sí se aplica.</p><div class="toolbar"><label>Modelos de Boltz<select id="comparison-model"><option value="mean">Media ± desviación entre modelos</option><option value="0">Modelo 0</option><option value="1">Modelo 1</option><option value="2">Modelo 2</option><option value="3">Modelo 3</option><option value="4">Modelo 4</option></select></label><button id="comparison-export">Tabla comparativa CSV</button></div><p class="note">RMSD y diferencias angulares se calculan frente al cristal indicado; las concordancias son porcentajes. n = modelos válidos con esa métrica; la desviación es muestral y solo se muestra para n ≥ 2. No es un intervalo de confianza ni mide la variabilidad experimental. «Referencia» identifica el cristal, sin asignarle mediciones de una autocomparación. Acetamida no fue incluida en el cálculo actual: «No calculado» no significa cero.</p><div id="comparison-table"></div></section>
<section class="panel"><div class="split"><div><h2>Ramachandran: φ y ψ</h2><p id="rama-info" class="note"></p><div id="rama" class="chart"></div><p class="note">Círculo vacío: cristal; punto lleno: Boltz. Los segmentos unen el mismo residuo cuando no cruzan el borde periódico. No se clasifican regiones favorecidas ni outliers.</p><button id="export-rama">Ramachandran SVG</button></div><div><h2>Detalle del residuo</h2><p id="residue-info" class="note"></p><div id="angles-table" class="table-wrap"></div><p id="rotamer-info" class="note"></p></div></div></section>
<section class="panel"><h2>Cobertura y errores</h2><p class="note">Se incluyen todas las predicciones seleccionadas. Los resultados con control distinto de «ok» se conservan aquí y en la exportación de modelos, y no entran en las distribuciones. Las métricas indefinidas se excluyen únicamente de su propio resumen.</p><div id="status-table" class="table-wrap"></div><details><summary>Ver errores de los modelos filtrados</summary><div class="toolbar"><button id="prev-errors">Anterior</button><span id="errors-page"></span><button id="next-errors">Siguiente</button></div><div id="errors-table" class="table-wrap"></div></details></section>
<section class="panel"><h2>Definición del pocket y método</h2><p>El pocket está definido por aminoácidos de la cadena receptora Holo con algún átomo pesado a ≤<span id="cutoff"></span> Å de algún átomo pesado del ligando experimental identificado por nombre y número. Se usa el mismo conjunto de residuos, transferido por secuencia al cristal Apo cuando corresponde. No se selecciona alrededor de la posición predicha de la sonda. La exportación del pocket incluye las correspondencias y distancias al ligando.</p><div class="split"><div><h3>RMSD</h3><p>Una superposición robusta de Cα de toda la proteína; sin reajuste local del pocket. Backbone: N, Cα, C y O; cadenas laterales: otros átomos pesados comunes, con equivalencias atómicas. ≥30 Cα alineados e identidad ≥0,9. No se rechaza por RMSD alto. Se exige ≥80 % de residuos y cobertura del backbone para el resumen válido.</p><h3>Torsiones laterales y rotámeros</h3><p>χ1–χ5 de Interactions-search y diferencias circulares con simetrías terminales. Estados χ1: centro más próximo a +60°, 180° o −60°, excluyendo PRO. Concordancia torsional: todos los χ requeridos disponibles y diferencias ≤40°. Es una definición operacional; no una biblioteca de rotámeros dependiente del backbone.</p></div><div><h3>φ y ψ</h3><p>Diedros del backbone de cristal y Boltz; vecinos de la cadena completa y continuidad peptídica C–N entre 1,0 y 1,8 Å. Las diferencias son circulares. Ángulos o átomos faltantes quedan como NA, nunca cero.</p><h3>Lectura del análisis</h3><p>Menor RMSD o diferencia angular indica mayor semejanza al cristal. Mayor concordancia indica mayor semejanza. No se calcula una preferencia entre Apo y Holo, ni se infiere causalidad o una transición temporal. Se conserva la etiqueta del cristal para identificar y filtrar referencias.</p></div></div><details><summary>Archivos de origen y reproducibilidad</summary><p class="note">Generado a partir de model_metrics.csv, residue_metrics.csv, pocket_residues.csv y manifest.json, sin recalcular geometrías. Los CSV descargados conservan las métricas guardadas; las concordancias son proporciones 0–1 en CSV y porcentajes en pantalla. El resumen y todos los detalles están dentro de este HTML. Para abrir el detalle comprimido se requiere un navegador moderno con DecompressionStream.</p><pre id="sources" class="note" style="overflow:auto"></pre></details></section><footer id="footer"></footer></main>
<script id="all-pocket-data" type="application/json">__DATA__</script><script>
'use strict';
const DATA=JSON.parse(document.getElementById('all-pocket-data').textContent),M=DATA.models,$=id=>document.getElementById(id);
const META={backbone_rmsd_A:['RMSD del pocket: N, Cα, C y O','Å',false,'Desviación de los átomos del backbone del pocket.'],sidechain_rmsd_A:['RMSD del pocket: átomos laterales','Å',false,'Desviación de átomos pesados laterales con equivalencias de nombres.'],delta_chi1_deg:['Diferencia χ1','°',false,'Diferencia circular del primer ángulo lateral.'],delta_chi2_deg:['Diferencia χ2','°',false,'Diferencia circular del segundo ángulo lateral, con simetrías.'],delta_chi3_deg:['Diferencia χ3','°',false,'Solo residuos con χ3 definido.'],delta_chi4_deg:['Diferencia χ4','°',false,'Solo residuos con χ4 definido.'],delta_chi5_deg:['Diferencia χ5','°',false,'Solo residuos con χ5 definido.'],chi1_state_agreement:['Concordancia de estados χ1','%',true,'Coincidencia de estados χ1 simplificados.'],sidechain_torsion_agreement_40deg:['Concordancia torsional ≤40°','%',true,'Todos los χ requeridos deben estar disponibles y diferir ≤40°.'],delta_phi_deg:['Diferencia φ','°',false,'Diferencia circular de φ; requiere continuidad peptídica.'],delta_psi_deg:['Diferencia ψ','°',false,'Diferencia circular de ψ; requiere continuidad peptídica.']};
const esc=v=>String(v??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c])),finite=v=>typeof v==='number'&&Number.isFinite(v),fmt=v=>finite(v)?v.toLocaleString('es-AR',{maximumFractionDigits:3}):'—',pretty=p=>({ethanol:'Etanol',phenol:'Fenol'}[p]||p);
const S={metric:'backbone_rmsd_A',case:'',model:null,residue:'',detail:null,token:0,errorPage:0},CACHE=new Map(),BYID=new Map(M.map(m=>[m.id,m]));
const matches=m=>($('probe').value==='all'||m.probe===$('probe').value)&&($('state').value==='all'||m.state===$('state').value),filtered=()=>M.filter(matches),factor=()=>META[S.metric][2]?100:1,display=v=>finite(v)?fmt(v*factor())+' '+META[S.metric][1]:'—',reskey=r=>String(r.holo_resseq)+(r.holo_icode||'').trim(),modelName=m=>pretty(m.probe)+' · '+m.state+' · modelo '+m.model;
function quantile(a,q){if(!a.length)return null;let p=(a.length-1)*q,l=Math.floor(p),h=Math.ceil(p);return a[l]+(a[h]-a[l])*(p-l)}
function overviewFiltered(){return M.filter(m=>$('probe').value==='all'||m.probe===$('probe').value)}
function groups(metric=S.metric){let rows=overviewFiltered().filter(m=>m.status==='ok'&&finite(m[metric])),map=new Map();if($('unit').value==='case'){for(const m of rows){let k=m.case_id+'|'+m.probe;if(!map.has(k))map.set(k,{...m,values:[]});map.get(k).values.push(m[metric])}rows=[...map.values()].map(m=>({...m,v:m.values.reduce((a,b)=>a+b,0)/m.values.length}))}else rows=rows.map(m=>({...m,v:m[metric]}));return ['ethanol','phenol'].map(probe=>({probe,label:pretty(probe)+' ×1',points:rows.filter(m=>m.probe===probe).map(m=>({case_id:m.case_id,v:m.v*(META[metric][2]?100:1),...($('unit').value==='model'?{model_id:m.id,model:m.model}:{})})),values:rows.filter(m=>m.probe===probe).map(m=>m.v*(META[metric][2]?100:1)).sort((a,b)=>a-b)})).filter(g=>g.values.length)}
function summaries(metric=S.metric){return groups(metric).map(g=>({probe:g.probe,reference_scope:DATA.manifest.reference_target==='holo'?'holo_crystal_of_same_system':'own_crystal_all_states',metric:metric,unit:$('unit').value,n:g.values.length,mean:g.values.reduce((a,b)=>a+b,0)/g.values.length/(META[metric][2]?100:1),median:quantile(g.values,.5)/(META[metric][2]?100:1),q25:quantile(g.values,.25)/(META[metric][2]?100:1),q75:quantile(g.values,.75)/(META[metric][2]?100:1),p05:quantile(g.values,.05)/(META[metric][2]?100:1),p95:quantile(g.values,.95)/(META[metric][2]?100:1)}))}
function metricFigure(metric){
 const gs=groups(metric),colors={ethanol:'#127f72',phenol:'#805889'},agreement=META[metric][2],scale=agreement?100:1,pooled=gs.flatMap(g=>g.values).sort((a,b)=>a-b),mode=$('plot-range').value||'p95',q=mode==='p95'?.95:mode==='p99'?.99:1;
 if(!pooled.length)return `<article class="metric-card"><h3>${META[metric][0]}</h3><p class="note">Sin valores comparables.</p></article>`;
 let limit=agreement?100:quantile(pooled,q);if(!(limit>0))limit=Math.max(.001,pooled[pooled.length-1]||1);if(!agreement&&mode==='full')limit*=1.03;
 const caseIds=[...new Set(overviewFiltered().map(m=>m.case_id))].sort(),caseIndex=new Map(caseIds.map((id,i)=>[id,i+1])),w=620,h=300,l=75,t=24,pw=520,ph=205,x=v=>l+(v-1)/Math.max(1,caseIds.length-1)*pw,y=v=>t+ph-v/limit*ph;
 let svg=`<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${w} ${h}" role="img" aria-label="${META[metric][0]} por caso: cristal vs Boltz" font-family="Arial,sans-serif">`;
 for(const f of [0,.25,.5,.75,1]){const index=Math.round(1+f*Math.max(0,caseIds.length-1));svg+=`<line x1="${l}" x2="${l+pw}" y1="${y(limit*f)}" y2="${y(limit*f)}" stroke="#e2e9eb"/><text x="${l-8}" y="${y(limit*f)+4}" text-anchor="end" font-size="10">${fmt(limit*f)}</text><text x="${x(index)}" y="${t+ph+22}" text-anchor="middle" font-size="10">${index}</text>`}
 for(const g of gs)for(const p of g.points){if(p.v>limit)continue;svg+=`<circle data-case="${esc(p.case_id)}" data-probe="${g.probe}" data-value="${p.v}" ${p.model_id!==undefined?`data-model="${p.model_id}"`:''} cx="${x(caseIndex.get(p.case_id))}" cy="${y(p.v)}" r="${$('unit').value==='case'?2.6:1.8}" fill="${g.probe==='phenol'?'white':colors[g.probe]}" fill-opacity="${g.probe==='phenol'?.65:.55}" stroke="${colors[g.probe]}" stroke-width=".7" style="cursor:pointer"><title>${esc(p.case_id)}\n${g.label}: ${fmt(p.v)} ${META[metric][1]}${p.model_id!==undefined?' · modelo '+p.model:''}</title></circle>`}
 svg+=`<text x="${l}" y="13" font-size="10">${META[metric][0]} (${META[metric][1]})</text><text x="${l+pw/2}" y="${h-12}" text-anchor="middle" font-size="11">Caso (índice; identificador al pasar el cursor)</text></svg>`;
 const notes=gs.map(g=>{const n=g.values.filter(v=>v>limit).length;return `<span><i class="swatch" style="background:${colors[g.probe]}"></i>${g.label}: n=${g.values.length}; mediana ${fmt(quantile(g.values,.5))} ${META[metric][1]}; fuera de escala ${n} (${fmt(n/g.values.length*100)} %).</span>`}).join('<br>');
 return `<article class="metric-card" data-metric="${metric}"><div class="toolbar" style="justify-content:space-between"><h3>${META[metric][0]}</h3><button data-export-metric="${metric}">SVG</button></div><p class="note">${META[metric][3]} ${agreement?'Mayor = más semejanza al cristal.':'Menor = más semejanza al cristal.'}</p><div id="figure-${metric}" class="chart">${svg}</div><div class="note">${notes}</div></article>`;
}
const FIGURE_FAMILIES=[['rmsd','RMSD del pocket',['backbone_rmsd_A','sidechain_rmsd_A'],'Solo residuos del pocket: panel A, átomos N, Cα, C y O; panel B, átomos pesados laterales de esos mismos residuos. Se mide tras alinear las proteínas, sin reajustar localmente el pocket. Menor RMSD indica mayor semejanza al cristal.'],['rotamers','Rotámeros de los residuos del pocket',['chi1_state_agreement','sidechain_torsion_agreement_40deg'],'Concordancia de estados χ1 y concordancia de todas las torsiones a 40°. Mayor concordancia indica mayor semejanza. Las diferencias χ1–χ5 se conservan en las tablas y en el detalle por residuo.'],['ramachandran','Ramachandran de los residuos del pocket',['delta_phi_deg','delta_psi_deg'],'Diferencias circulares de φ y ψ entre cristal y Boltz. Menor diferencia indica mayor semejanza. El diagrama φ/ψ por residuo sigue disponible en el detalle del sistema.']];
function familyFigure([key,title,metrics,description]){
 let svg=`<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1280 425" role="img" aria-label="${title}: cristal vs Boltz" font-family="Arial,sans-serif"><rect width="1280" height="425" fill="white"/>`;
 metrics.forEach((metric,i)=>{const card=metricFigure(metric),match=card.match(/<svg[^>]*>([\s\S]*?)<\/svg>/),x=10+i*640;svg+=`<g data-metric="${metric}"><text x="${x+70}" y="25" font-size="16" fill="#173342">${String.fromCharCode(65+i)}. ${META[metric][0]}</text>`;if(match){svg+=`<g transform="translate(${x},45)">${match[1]}</g>`;const note=card.match(/<div class="note">([\s\S]*?)<\/div><\/article>/)?.[1]||'';note.split('<br>').forEach((line,j)=>{const plain=line.replace(/<[^>]*>/g,'');svg+=`<text x="${x+70}" y="${365+j*22}" font-size="11" fill="${plain.startsWith('Fenol')?'#805889':'#127f72'}">${esc(plain)}</text>`})}else svg+=`<text x="${x+70}" y="100" font-size="14">Sin valores comparables.</text>`;svg+='</g>'});svg+='</svg>';
 return `<article class="metric-card" data-family="${key}"><div class="toolbar" style="justify-content:space-between"><h3>${title}</h3><button data-export-family="${key}">Descargar figura SVG</button></div><p class="note">${description}</p><div id="family-${key}" class="chart">${svg}</div></article>`;
}

function rmsdFigure(){
 const colors={ethanol:'#127f72',phenol:'#805889'},mode=$('plot-range').value||'p95',q=mode==='p95'?.95:mode==='p99'?.99:1,bb=groups('backbone_rmsd_A'),sc=groups('sidechain_rmsd_A'),pts=[];
 for(const g of bb){const other=sc.find(s=>s.probe===g.probe),side=new Map((other?other.points:[]).map(p=>[p.model_id??p.case_id,p.v]));for(const p of g.points){const k=p.model_id??p.case_id;if(side.has(k))pts.push({...p,probe:g.probe,label:g.label,x:p.v,y:side.get(k)})}}
 if(!pts.length)return `<article class="metric-card" data-family="rmsd"><h3>RMSD del pocket</h3><p class="note">Sin valores comparables.</p></article>`;
 const lim=vals=>{let v=quantile(vals.sort((a,b)=>a-b),q);if(!(v>0))v=1;return mode==='full'?v*1.03:v},limX=lim(pts.map(p=>p.x)),limY=lim(pts.map(p=>p.y)),w=640,l=105,t=40,size=420,x=v=>l+v/limX*size,y=v=>t+size-v/limY*size,probes=['ethanol','phenol'].filter(p=>pts.some(r=>r.probe===p)),h=t+size+80+probes.length*21;
 let svg=`<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${w} ${h}" style="max-width:760px;margin:auto" role="img" aria-label="RMSD del pocket: backbone vs átomos laterales frente a Holo" font-family="Arial,sans-serif"><rect width="${w}" height="${h}" fill="white"/><rect x="${l}" y="${t}" width="${size}" height="${size}" fill="#f8fafb" stroke="#cad8dd"/>`;
 for(const f of [0,.25,.5,.75,1])svg+=`<path d="M${x(f*limX)},${t}V${t+size}M${l},${y(f*limY)}H${l+size}" stroke="#e1e9ec"/><text x="${x(f*limX)}" y="${t+size+23}" text-anchor="middle" font-size="11">${fmt(f*limX)}</text><text x="${l-12}" y="${y(f*limY)+4}" text-anchor="end" font-size="11">${fmt(f*limY)}</text>`;
 for(const p of pts){if(p.x>limX||p.y>limY)continue;svg+=`<circle data-case="${esc(p.case_id)}" data-probe="${p.probe}" ${p.model_id!==undefined?`data-model="${p.model_id}"`:''} cx="${x(p.x)}" cy="${y(p.y)}" r="${$('unit').value==='case'?2.8:1.9}" fill="${p.probe==='phenol'?'white':colors[p.probe]}" fill-opacity="${p.probe==='phenol'?.65:.55}" stroke="${colors[p.probe]}" stroke-width=".8" style="cursor:pointer"><title>${esc(p.case_id)}\n${p.label}${p.model_id!==undefined?' · modelo '+p.model:''}\nBackbone: ${fmt(p.x)} Å\nLaterales: ${fmt(p.y)} Å</title></circle>`}
 svg+=`<text x="${l+size/2}" y="${t+size+53}" text-anchor="middle" font-size="13">RMSD backbone del pocket: N, Cα, C y O (Å)</text><text transform="translate(27,${t+size/2}) rotate(-90)" text-anchor="middle" font-size="13">RMSD átomos laterales del pocket (Å)</text>`;
 probes.forEach((probe,j)=>{const r=pts.filter(p=>p.probe===probe),out=r.filter(p=>p.x>limX||p.y>limY).length,mx=r.map(p=>p.x).sort((a,b)=>a-b),my=r.map(p=>p.y).sort((a,b)=>a-b);svg+=`<text x="${l}" y="${t+size+82+j*21}" font-size="11" fill="${colors[probe]}">${probe==='phenol'?'○':'●'} ${pretty(probe)} ×1: n=${r.length}; mediana backbone ${fmt(quantile(mx,.5))} Å, laterales ${fmt(quantile(my,.5))} Å; fuera de escala ${out}.</text>`});
 svg+='</svg>';
 return `<article class="metric-card" data-family="rmsd"><div class="toolbar" style="justify-content:space-between"><h3>RMSD del pocket frente a Holo</h3><button data-export-family="rmsd">Descargar figura SVG</button></div><p class="note">Un solo gráfico con los dos componentes del RMSD del pocket: cada punto es un ${$('unit').value==='case'?'caso y sonda (media de sus modelos válidos)':'modelo individual'}; X = RMSD de los átomos del backbone (N, Cα, C, O) e Y = RMSD de los átomos pesados laterales de los mismos residuos. Se mide tras alinear las proteínas, sin reajustar localmente el pocket. Más cerca del origen = más semejanza al cristal en ambos componentes. Solo se incluyen puntos con ambos componentes definidos. Etanol: círculos verdes rellenos; fenol: círculos violetas abiertos. El zoom se aplica a cada eje por su percentil y se cuentan los puntos fuera de escala.</p><div id="family-rmsd" class="chart">${svg}</div></article>`;
}

function rotamerTable(){
 const D=DATA.diagonal,probes=['ethanol','phenol'].filter(p=>$('probe').value==='all'||$('probe').value===p),colors={ethanol:'#127f72',phenol:'#805889'},states=D.rotamer_states.map(s=>s.replace('g-','g−')),totals=Object.fromEntries(probes.map(p=>[p,D.rotamers[p].flat().reduce((a,b)=>a+b,0)]));
 const pct=(n,T)=>T?n/T*100:null,cell=(ref,pred)=>probes.map(p=>{const n=D.rotamers[p][ref][pred];return `<div style="color:${colors[p]}">${pretty(p)}: <strong>${fmt(pct(n,totals[p]))} %</strong> <span class="note">(${n.toLocaleString('es-AR')})</span></div>`}).join('');
 let html=`<div class="table-wrap" id="family-rotamers"><table><thead><tr><th>Cristal Holo ↓ · Boltz →</th>${states.map(s=>`<th>${s}</th>`).join('')}</tr></thead><tbody>`;
 states.forEach((s,ref)=>{html+=`<tr><th>${s}</th>${states.map((_,pred)=>`<td style="${pred===ref?'background:#e2f1ec':''}">${cell(ref,pred)}</td>`).join('')}</tr>`});
 html+=`<tr><th>Coincidencia χ1 (diagonal)</th><td colspan="3">${probes.map(p=>{const m=D.rotamers[p],agree=m.reduce((n,row,i)=>n+row[i],0);return `<span style="color:${colors[p]};margin-right:22px">${pretty(p)} ×1: <strong>${fmt(pct(agree,totals[p]))} %</strong> de ${totals[p].toLocaleString('es-AR')} pares residuo/modelo</span>`}).join('')}</td></tr></tbody></table></div>`;
 return `<article class="metric-card" data-family="rotamers"><div class="toolbar" style="justify-content:space-between"><h3>Rotámeros: estado χ1 en Boltz vs cristal Holo</h3><button data-export-rotamers>Tabla CSV</button></div><p class="note">Una sola tabla para ambas sondas. Filas: estado χ1 en el cristal Holo; columnas: estado χ1 en Boltz. Cada celda da el porcentaje (y número) de pares residuo/modelo de cada sonda con esa combinación; los porcentajes suman 100 % por sonda. Las celdas sombreadas (diagonal) son estados iguales. Los residuos sin estado χ1 comparable no se incluyen. Los pares comparten residuos y modelos: no son casos experimentales independientes.</p>${html}</article>`;
}
function rotamerRows(){const D=DATA.diagonal,states=D.rotamer_states;return ['ethanol','phenol'].filter(p=>$('probe').value==='all'||$('probe').value===p).flatMap(p=>{const m=D.rotamers[p],T=m.flat().reduce((a,b)=>a+b,0);return m.flatMap((row,ref)=>row.map((n,pred)=>({probe:p,holo_chi1_state:states[ref],boltz_chi1_state:states[pred],n_residue_model_pairs:n,percent_of_probe:T?n/T*100:null})))})}

function diagonalFigure(key){
 const D=DATA.diagonal,probes=['ethanol','phenol'].filter(p=>$('probe').value==='all'||$('probe').value===p),colors={ethanol:'#127f72',phenol:'#805889'},isDistance=key==='distances',titles={ramachandran:'Ramachandran: ángulos φ y ψ de Boltz vs cristal Holo',distances:'Figura extra: distancias internas del pocket'};
 const w=640,l=105,t=40,size=420,min=isDistance?0:-180,max=isDistance?D.distance_limit_A:180,x=v=>l+(v-min)/(max-min)*size,y=v=>t+size-(v-min)/(max-min)*size,h=t+size+80+probes.length*21,label=isDistance?'Distancia Cα–Cα (Å)':'Ángulo φ o ψ (°)';
 let svg=`<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${w} ${h}" style="max-width:760px;margin:auto" role="img" aria-label="${titles[key]}" font-family="Arial,sans-serif"><rect width="${w}" height="${h}" fill="white"/><g data-diagonal="${key}"><rect x="${l}" y="${t}" width="${size}" height="${size}" fill="#f8fafb" stroke="#cad8dd"/>`;
 (isDistance?[0,.25,.5,.75,1].map(f=>max*f):[-180,-90,0,90,180]).forEach(v=>{svg+=`<path d="M${x(v)},${t}V${t+size}M${l},${y(v)}H${l+size}" stroke="#e1e9ec"/><text x="${x(v)}" y="${t+size+23}" text-anchor="middle" font-size="11">${fmt(v)}</text><text x="${l-12}" y="${y(v)+4}" text-anchor="end" font-size="11">${fmt(v)}</text>`});
 probes.forEach((probe,j)=>{const blocks=isDistance?[D.distances[probe]]:[D.angles[probe].phi,D.angles[probe].psi];blocks.forEach(b=>{svg+=`<image x="${l}" y="${t}" width="${size}" height="${size}" href="${b.png}"/>`});
  const text=isDistance?`n=${D.distances[probe].n} pares de residuos por caso/sonda; mediana |Boltz − Holo| ${fmt(D.distances[probe].median_abs_difference_A)} Å.`:`φ: n=${D.angles[probe].phi.n}, diferencia circular media ${fmt(D.angles[probe].phi.mean_circular_difference_deg)}°; ψ: n=${D.angles[probe].psi.n}, ${fmt(D.angles[probe].psi.mean_circular_difference_deg)}°.`;
  svg+=`<text x="${l}" y="${t+size+82+j*21}" font-size="11" fill="${colors[probe]}">${pretty(probe)} ×1: ${text}</text>`});
 svg+=`<path d="M${x(min)},${y(min)}L${x(max)},${y(max)}" stroke="#425967" stroke-width="1.3" stroke-dasharray="5 4"/><text x="${l+size/2}" y="${t+size+53}" text-anchor="middle" font-size="13">${label} · Boltz</text><text transform="translate(27,${t+size/2}) rotate(-90)" text-anchor="middle" font-size="13">${label} · cristal Holo</text></g></svg>`;
 const note=isDistance?'Un solo gráfico con ambas sondas superpuestas (etanol verde, fenol violeta). Cada punto compara el mismo par de Cα de dos residuos del pocket: X = media de sus distancias en los modelos válidos del caso y sonda; Y = distancia en el cristal Holo. La diagonal indica igualdad. Se usan todos los pares con ambos átomos disponibles; no se muestrea. Por encima de la diagonal, ese par está más cerca en Boltz que en Holo; por debajo, más separado. Estas distancias describen la geometría interna y no cambian con una rotación o traslación rígida del pocket. No son RMSD.':'Un solo gráfico para los dos ángulos del backbone: φ y ψ se superponen en los mismos ejes porque ambos comparan el ángulo de Boltz (X) con el del cristal Holo (Y); el color identifica la sonda (etanol verde, fenol violeta) y las estadísticas de cada ángulo se dan por separado debajo. Se muestran todos los pares finitos de modelos y residuos válidos, sin promediar ángulos ni muestrear. La diagonal indica igualdad numérica. Atención: +180° y −180° son equivalentes; puntos próximos a esas esquinas pueden tener diferencias circulares pequeñas.';
 return `<article class="metric-card" data-family="${key}"><div class="toolbar" style="justify-content:space-between"><h3>${titles[key]}</h3><button data-export-family="${key}">Descargar figura SVG</button></div><p class="note">${note} Los pares comparten residuos y modelos: estos conteos no representan casos experimentales independientes.</p><div id="family-${key}" class="chart">${svg}</div></article>`;
}

function rmsdProbeFigure(){
 const rows=DATA.rmsd_probe_pairs||[],metrics=['backbone_rmsd_A','sidechain_rmsd_A'],w=640,l=105,t=40,size=420,mode=$('plot-range').value||'p95',q=mode==='p95'?.95:mode==='p99'?.99:1,h=t+size+80+metrics.length*21+21;
 const values=rows.flatMap(r=>[r.ethanol_mean,r.phenol_mean]).sort((a,b)=>a-b);let limit=quantile(values,q);if(!(limit>0))limit=1;if(mode==='full')limit*=1.03;
 const x=v=>l+v/limit*size,y=v=>t+size-v/limit*size,shape={backbone_rmsd_A:'●',sidechain_rmsd_A:'■'};
 let svg=`<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${w} ${h}" style="max-width:760px;margin:auto" role="img" aria-label="RMSD del pocket: etanol vs fenol frente al mismo Holo" font-family="Arial,sans-serif"><rect width="${w}" height="${h}" fill="white"/><rect x="${l}" y="${t}" width="${size}" height="${size}" fill="#f8fafb" stroke="#cad8dd"/>`;
 for(const f of [0,.25,.5,.75,1]){const v=f*limit;svg+=`<path d="M${x(v)},${t}V${t+size}M${l},${y(v)}H${l+size}" stroke="#e1e9ec"/><text x="${x(v)}" y="${t+size+23}" text-anchor="middle" font-size="11">${fmt(v)}</text><text x="${l-12}" y="${y(v)+4}" text-anchor="end" font-size="11">${fmt(v)}</text>`}
 svg+=`<path d="M${x(0)},${y(0)}L${x(limit)},${y(limit)}" stroke="#425967" stroke-width="1.3" stroke-dasharray="5 4"/>`;
 metrics.forEach((metric,j)=>{const pairs=rows.filter(r=>r.metric===metric),shown=pairs.filter(r=>r.ethanol_mean<=limit&&r.phenol_mean<=limit);
  for(const r of shown){const color=r.phenol_mean<r.ethanol_mean?'#805889':r.phenol_mean>r.ethanol_mean?'#127f72':'#647780',cx=x(r.ethanol_mean),cy=y(r.phenol_mean),attrs=`data-case="${esc(r.case_id)}" data-metric="${metric}" data-ethanol="${r.ethanol_mean}" data-phenol="${r.phenol_mean}" fill="${color}" fill-opacity=".6" style="cursor:pointer"`,tip=`<title>${esc(r.case_id)} · ${META[metric][0]}\nHolo ${esc(r.reference_pdb)}:${esc(r.reference_chain)}\nEtanol: ${fmt(r.ethanol_mean)} Å (${r.n_ethanol} modelos; ${esc(r.ethanol_input_states)})\nFenol: ${fmt(r.phenol_mean)} Å (${r.n_phenol} modelos; ${esc(r.phenol_input_states)})</title>`;
   svg+=metric==='backbone_rmsd_A'?`<circle ${attrs} cx="${cx}" cy="${cy}" r="3">${tip}</circle>`:`<rect ${attrs} x="${cx-2.8}" y="${cy-2.8}" width="5.6" height="5.6">${tip}</rect>`}
  svg+=`<text x="${l}" y="${t+size+82+j*21}" font-size="11">${shape[metric]} ${META[metric][0]}: n=${pairs.length} sistemas pareados; visibles ${shown.length}; fuera de escala ${pairs.length-shown.length}.</text>`});
 svg+=`<text x="${l}" y="${t+size+82+metrics.length*21}" font-size="11"><tspan fill="#127f72">Verde: etanol menor RMSD</tspan> · <tspan fill="#805889">violeta: fenol menor RMSD</tspan></text><text x="${l+size/2}" y="${t+size+53}" text-anchor="middle" font-size="12">RMSD con etanol frente a Holo (Å)</text><text transform="translate(27,${t+size/2}) rotate(-90)" text-anchor="middle" font-size="12">RMSD con fenol frente a Holo (Å)</text></svg>`;
 return `<article class="metric-card" data-family="rmsd-probes"><div class="toolbar" style="justify-content:space-between"><h3>Figura extra: RMSD del pocket con etanol vs fenol</h3><button data-export-family="rmsd-probes">Descargar figura SVG</button><button data-export-rmsd-pairs>Datos CSV</button></div><p class="note">Un solo gráfico con los dos componentes del RMSD del pocket: círculos = backbone (N, Cα, C, O); cuadrados = átomos laterales. Cada marca es el mismo sistema, comparado con el mismo cristal Holo y cadena: X = RMSD medio con etanol ×1; Y = RMSD medio con fenol ×1. Debajo de la diagonal, fenol tiene menor RMSD (violeta); encima, etanol tiene menor RMSD (verde). La diagonal indica igualdad; los colores no representan significación estadística. Se incluyen únicamente sistemas con ambas sondas válidas y el promedio usa sus modelos disponibles, reuniendo orígenes Apo/Holo. El número de modelos y el soporte comparable pueden diferir; esta comparación es descriptiva. Esta figura siempre compara ambas sondas y usa medias por caso, independientemente del filtro de sonda o de la vista individual. El zoom del RMSD se aplica por igual a X e Y; «Rango completo» muestra todos los pares.</p><div id="family-rmsd-probes" class="chart">${svg}</div></article>`;
}

function similarityRows(){
 const probes=['ethanol','phenol'].filter(p=>$('probe').value==='all'||$('probe').value===p),D=DATA.diagonal,unitLabel=$('unit').value==='case'?'caso/sonda (media de sus modelos válidos)':'modelo';
 const fam=[['Backbone del pocket',['backbone_rmsd_A','delta_phi_deg','delta_psi_deg','distances']],['Cadenas laterales del pocket',['sidechain_rmsd_A','chi1_state_agreement','sidechain_torsion_agreement_40deg','delta_chi1_deg','delta_chi2_deg','delta_chi3_deg','delta_chi4_deg','delta_chi5_deg']]];
 const rows=[];
 for(const [family,metrics] of fam)for(const metric of metrics){
  if(metric==='distances'){if(!D||!D.distances)continue;const r={family,metric:'internal_ca_distance_abs_difference_A',label:'|Distancia Cα–Cα Boltz − Holo|',unit:'Å',better:'menor',basis:'pares de residuos por caso/sonda (mediana sobre pares)'};for(const p of probes){const b=D.distances[p];r[p]={n:b.n,median:b.median_abs_difference_A,q25:null,q75:null}}rows.push(r);continue}
  const scale=META[metric][2]?100:1,r={family,metric,label:META[metric][0],unit:META[metric][1],better:META[metric][2]?'mayor':'menor',basis:unitLabel};
  for(const g of summaries(metric))if(probes.includes(g.probe))r[g.probe]={n:g.n,median:g.median*scale,q25:g.q25*scale,q75:g.q75*scale};
  if(probes.some(p=>r[p]))rows.push(r)}
 return {probes,rows};
}
function similarityTable(){
 const {probes,rows}=similarityRows(),colors={ethanol:'#127f72',phenol:'#805889'};let last='';
 let html=`<div class="table-wrap" id="family-similarity" style="max-height:none"><table><thead><tr><th>Dimensión del parecido</th><th>Más parecido</th>${probes.map(p=>`<th style="color:${colors[p]}">${pretty(p)} ×1<br><span class="note">mediana [P25–P75] · n</span></th>`).join('')}</tr></thead><tbody>`;
 for(const r of rows){if(r.family!==last){html+=`<tr><th colspan="${2+probes.length}" style="background:#e9f0f1">${r.family}</th></tr>`;last=r.family}
  html+=`<tr><td>${esc(r.label)} (${r.unit})<br><span class="note">por ${esc(r.basis)}</span></td><td>${r.better==='menor'?'↓ menor':'↑ mayor'}</td>${probes.map(p=>{const v=r[p];if(!v)return '<td>—</td>';return `<td style="color:${colors[p]}"><strong>${fmt(v.median)}</strong>${finite(v.q25)?` [${fmt(v.q25)}–${fmt(v.q75)}]`:''} <span class="note">n=${v.n.toLocaleString('es-AR')}</span></td>`}).join('')}</tr>`}
 html+='</tbody></table></div>';
 return `<article class="metric-card" data-family="similarity"><div class="toolbar" style="justify-content:space-between"><h3>Parecido del pocket de Boltz con el cristal Holo</h3><button data-export-similarity>Tabla CSV</button></div><p class="note">Una sola tabla para todo el concepto. Referencia: cristal Holo del mismo sistema, para predicciones de origen Apo y Holo reunidas. RMSD y ángulos se miden solo en residuos del pocket (≤7 Å del ligando Holo) tras alinear la proteína completa, sin reajuste local. Las filas de RMSD, concordancias y diferencias angulares usan la unidad elegida arriba (${$('unit').value==='case'?'media por caso y sonda':'modelo individual'}); la fila de distancias internas usa pares de residuos y solo informa su mediana. Las métricas indefinidas se excluyen solo de su fila. Descriptivo: no implica significación estadística ni un umbral de «parecido».</p>${html}</article>`;
}
function similarityCSV(){const {probes,rows}=similarityRows();return rows.flatMap(r=>probes.filter(p=>r[p]).map(p=>({family:r.family,metric:r.metric,label:r.label,unit:r.unit,more_similar_when:r.better,basis:r.basis,probe:p,n:r[p].n,median:r[p].median,q25:r[p].q25,q75:r[p].q75})))}
function renderOverview(){
 $('overview-description').textContent='Todas las métricas del pocket se integran en un único concepto: cuánto se parece cada predicción de Boltz a su cristal Holo. Cada fila es una dimensión de ese parecido; la flecha indica qué dirección significa más parecido. No se combinan en un puntaje ni se aplican umbrales.';
 $('diagonal-help').hidden=true;
 const rows=overviewFiltered(),ok=rows.filter(m=>m.status==='ok'),cards=[['Casos únicos',new Set(rows.map(m=>m.case_id)).size],['Predicciones',rows.length],['Comparaciones válidas',ok.length],['Errores / cobertura insuficiente',rows.length-ok.length]];
 $('cards').innerHTML=cards.map(([k,v])=>`<div class="card">${k}<strong>${v.toLocaleString('es-AR')}</strong></div>`).join('');$('coverage-note').textContent='Cada fila de la tabla indica su propio n de valores disponibles. Un ángulo indefinido no se considera cero. Los casos pueden estar presentes en ambas sondas.';
 $('metric-grid').innerHTML=similarityTable();
 $('summary-table').innerHTML='<table><thead><tr><th>Métrica</th><th>Sonda</th><th>N</th><th>Media</th><th>Mediana</th><th>P25</th><th>P75</th></tr></thead><tbody>'+allSummaries().map(r=>`<tr><td>${META[r.metric][0]}</td><td>${pretty(r.probe)} ×1</td><td>${r.n}</td>${['mean','median','q25','q75'].map(k=>`<td>${fmt(r[k]*(META[r.metric][2]?100:1))} ${META[r.metric][1]}</td>`).join('')}</tr>`).join('')+'</tbody></table>';
}
function allSummaries(){return Object.keys(META).flatMap(metric=>summaries(metric))}

function caseOptions(){const q=$('case-search').value.toLowerCase(),cases=[...new Set(filtered().map(m=>m.case_id))].filter(c=>c.toLowerCase().includes(q)).sort();if(!cases.includes(S.case))S.case=cases[0]||'';$('case').innerHTML=cases.map(c=>`<option value="${esc(c)}">${esc(c)}</option>`).join('');$('case').value=S.case;return cases}
function selectedModels(){return filtered().filter(m=>m.case_id===S.case)}
const COMPARISON_METRICS=[['RMSD del pocket','backbone_rmsd_A'],['RMSD del pocket','sidechain_rmsd_A'],['Rotámeros / torsiones','chi1_state_agreement'],['Rotámeros / torsiones','sidechain_torsion_agreement_40deg'],...['chi1','chi2','chi3','chi4','chi5'].map(a=>['Rotámeros / torsiones','delta_'+a+'_deg']),['Ramachandran','delta_phi_deg'],['Ramachandran','delta_psi_deg']];
function comparisonRows(){
 const scope=M.filter(m=>m.case_id===S.case&&($('state').value==='all'||m.state===$('state').value)),mode=$('comparison-model').value||'mean',referenceMap=new Map();
 for(const m of scope){const key=[m.reference_state||m.state,m.reference_pdb,m.reference_chain].join('|');if(!referenceMap.has(key))referenceMap.set(key,{state:m.reference_state||m.state,pdb:m.reference_pdb,chain:m.reference_chain})}
 const refs=[...referenceMap.values()].sort((a,b)=>a.state.localeCompare(b.state)||String(a.pdb).localeCompare(String(b.pdb)));
 return refs.flatMap(ref=>COMPARISON_METRICS.flatMap(([category,metric])=>['ethanol','phenol','acetamide'].map(probe=>{
  const found=scope.filter(m=>m.probe===probe&&(m.reference_state||m.state)===ref.state&&m.reference_pdb===ref.pdb&&m.reference_chain===ref.chain&&(mode==='mean'||m.model===Number(mode))),valid=found.filter(m=>m.status==='ok'&&finite(m[metric])),values=valid.map(m=>m[metric]),n=values.length,mean=n?values.reduce((a,b)=>a+b,0)/n:null,sd=n>1?Math.sqrt(values.reduce((a,b)=>a+(b-mean)**2,0)/(n-1)):null;
  return {case_id:S.case,reference_state:ref.state,reference_pdb:ref.pdb,reference_chain:ref.chain,category,metric,probe,model_selection:mode,n_models_present:found.length,n_valid_models:n,mean,sd,unit:META[metric][2]?'proportion':META[metric][1],status:!M.some(m=>m.probe===probe)?'not_calculated':!found.length?'no_prediction':!n?'no_valid_value':'ok'};
 })));
}
function renderComparisonTable(){
 const rows=comparisonRows(),refs=[...new Map(rows.map(r=>[[r.reference_state,r.reference_pdb,r.reference_chain].join('|'),r])).values()];
 $('comparison-export').disabled=!rows.length;
 if(!refs.length){$('comparison-table').innerHTML='<p class="note">Sin cristal para el caso y estado seleccionados.</p>';return}
 let html='';for(const ref of refs){const scope=rows.filter(r=>r.reference_state===ref.reference_state&&r.reference_pdb===ref.reference_pdb&&r.reference_chain===ref.reference_chain);html+=`<h3 style="margin-top:16px">Cristal ${esc(ref.reference_state.toUpperCase())} · ${esc(ref.reference_pdb)} · cadena ${esc(ref.reference_chain)}</h3><div class="table-wrap"><table><thead><tr><th>Medida</th><th>Métrica</th><th>Cristal (${esc(ref.reference_state.toUpperCase())})</th><th>Boltz Etanol ×1</th><th>Boltz Fenol ×1</th><th>Boltz Acetamida ×1</th></tr></thead><tbody>`;
 for(const [category,metric] of COMPARISON_METRICS){html+=`<tr><td>${category}</td><td>${META[metric][0]}</td><td title="Estructura de referencia de la comparación">${esc(ref.reference_pdb)}:${esc(ref.reference_chain)} · referencia</td>`;for(const probe of ['ethanol','phenol','acetamide']){const r=scope.find(r=>r.metric===metric&&r.probe===probe),scale=META[metric][2]?100:1,unit=META[metric][1];let text=r.status==='not_calculated'?'No calculado':r.status==='no_prediction'?'Sin predicción':r.status==='no_valid_value'?'Sin valor válido':`${fmt(r.mean*scale)}${finite(r.sd)?' ± '+fmt(r.sd*scale):''} ${unit} (n=${r.n_valid_models})`;html+=`<td>${text}</td>`}html+='</tr>'}html+='</tbody></table></div>'}
 $('comparison-table').innerHTML=html;
}

function renderModelTable(){let ms=selectedModels();if(!ms.some(m=>m.id===S.model))S.model=ms.find(m=>m.status==='ok')?.id??ms[0]?.id??null;$('models-table').innerHTML=ms.map(m=>`<tr data-model="${m.id}" class="${m.id===S.model?'selected':''}" tabindex="0"><td>${modelName(m)}</td><td>${esc(m.reference_pdb)}:${esc(m.reference_chain)}</td><td>${esc(m.reference_state)}</td><td>${display(m[S.metric])}</td><td>${m.n_pocket_matched??'—'}/${m.n_pocket_expected??'—'}</td><td>${fmt(finite(m.backbone_coverage)?m.backbone_coverage*100:null)} %</td><td>${esc(m.status)}</td></tr>`).join('');$('case-info').textContent=S.case||'Sin casos para esta búsqueda.';renderComparisonTable()}
async function loadCase(){const token=++S.token,cid=S.case;S.detail=null;$('heatmap').innerHTML='';$('rama').innerHTML='';$('angles-table').innerHTML='';$('residue-info').textContent=$('rotamer-info').textContent=$('rama-info').textContent='';$('export-residues').disabled=$('export-pocket').disabled=true;if(!cid){$('detail-status').textContent='Sin caso seleccionado.';return}if(CACHE.has(cid)){S.detail=CACHE.get(cid);renderDetail();return}$('detail-status').textContent='Abriendo datos por residuo del caso…';try{if(typeof DecompressionStream==='undefined')throw Error('Este navegador no admite DecompressionStream. Abrí el HTML con una versión reciente de Chrome, Firefox o Edge.');const bytes=Uint8Array.from(atob(DATA.detail[cid]),c=>c.charCodeAt(0)),stream=new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip')),d=JSON.parse(await new Response(stream).text());d.residues=d.residues.map(values=>Object.fromEntries(DATA.residue_columns.map((k,i)=>[k,values[i]])));if(token!==S.token)return;CACHE.set(cid,d);if(CACHE.size>3)CACHE.delete(CACHE.keys().next().value);S.detail=d;renderDetail()}catch(e){if(token===S.token)$('detail-status').textContent='No se pudo abrir el detalle: '+e.message}}
function renderDetail(){if(!S.detail)return;const ms=selectedModels(),allowed=new Set(ms.map(m=>m.id)),rows=S.detail.residues.filter(r=>allowed.has(r.model_id)),rs=[...new Map(rows.map(r=>[reskey(r),r])).values()].sort((a,b)=>a.holo_resseq-b.holo_resseq||reskey(a).localeCompare(reskey(b)));$('detail-status').textContent=`${rows.length} registros de residuos guardados para ${ms.length} modelos del caso. Los errores de modelo se conservan en la tabla superior.`;$('export-residues').disabled=$('export-pocket').disabled=false;let max=META[S.metric][2]?100:Math.max(.001,...rows.map(r=>finite(r[S.metric])?r[S.metric]*factor():0));let lookup=new Map(rows.map(r=>[r.model_id+'|'+reskey(r),r]));let table='<table class="heat"><thead><tr><th>Modelo / residuo Holo</th>'+rs.map(r=>`<th title="${esc(r.holo_resname)}">${esc(reskey(r))}</th>`).join('')+'</tr></thead><tbody>';for(const m of ms){table+=`<tr><th>${modelName(m)}</th>`;for(const ref of rs){let key=reskey(ref),r=lookup.get(m.id+'|'+key),v=r?.[S.metric],ratio=finite(v)?Math.min(1,v*factor()/max):0,color=finite(v)?`hsl(${META[S.metric][2]?20+ratio*140:160-ratio*140} 48% 77%)`:'#e5e9eb';table+=`<td><button data-model="${m.id}" data-residue="${esc(key)}" style="background:${color}" title="${esc(ref.holo_resname+' '+key+' · '+display(v))}">${finite(v)?fmt(v*factor()):'—'}</button></td>`}table+='</tr>'}table+='</tbody></table>';$('heatmap').innerHTML=table;const current=rows.filter(r=>r.model_id===S.model);if(!current.some(r=>reskey(r)===S.residue))S.residue=reskey(current[0]||{holo_resseq:''});renderAngles();renderRama()}
function renderAngles(){const m=BYID.get(S.model),r=S.detail?.residues.find(r=>r.model_id===S.model&&reskey(r)===S.residue);if(!r){$('residue-info').textContent='Sin geometría por residuo para este modelo.';$('angles-table').innerHTML='';$('rotamer-info').textContent='';return}$('residue-info').textContent=`${modelName(m)} · ${r.holo_resname} · Holo ${reskey(r)} → cristal ${r.reference_resseq??'NA'}${(r.reference_icode||'').trim()} → Boltz ${r.prediction_resseq??'NA'}${(r.prediction_icode||'').trim()} · ${r.status}`;$('angles-table').innerHTML='<table><thead><tr><th>Ángulo / métrica</th><th>Cristal</th><th>Boltz</th><th>Diferencia</th></tr></thead><tbody>'+['chi1','chi2','chi3','chi4','chi5','phi','psi'].map(a=>`<tr><td>${a.replace('chi','χ').replace('phi','φ').replace('psi','ψ')}</td><td>${fmt(r[a+'_reference_deg'])}</td><td>${fmt(r[a+'_prediction_deg'])}</td><td>${fmt(r['delta_'+a+'_deg'])} °</td></tr>`).join('')+`<tr><td>RMSD backbone</td><td colspan="2">${r.backbone_n_atoms??'—'} átomos</td><td>${fmt(r.backbone_rmsd_A)} Å</td></tr><tr><td>RMSD lateral</td><td colspan="2">${r.sidechain_n_atoms??'—'} átomos</td><td>${fmt(r.sidechain_rmsd_A)} Å</td></tr></tbody></table>`;$('rotamer-info').textContent=`Estado χ1: cristal ${r.chi1_state_reference??'NA'}; Boltz ${r.chi1_state_prediction??'NA'}. Concordancia de todos los χ a 40°: ${finite(r.sidechain_torsion_agreement_40deg)?(r.sidechain_torsion_agreement_40deg?'sí':'no'):'NA'}. ${r.symmetry_swap?'Se aplicó una equivalencia de nombres atómicos.':''}`}
function renderRama(){const m=BYID.get(S.model),rows=(S.detail?.residues||[]).filter(r=>r.model_id===S.model&&['phi_reference_deg','psi_reference_deg','phi_prediction_deg','psi_prediction_deg'].every(k=>finite(r[k])));$('rama-info').textContent=m?`${modelName(m)} · cristal ${m.reference_pdb}:${m.reference_chain} (${m.reference_state}) · ${rows.length} pares completos φ/ψ.`:'Sin modelo seleccionado.';const w=560,h=400,l=60,t=20,size=310,x=v=>l+(v+180)/360*size,y=v=>t+(180-v)/360*size;let svg=`<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${w} ${h}" role="img" aria-label="Ramachandran cristal vs Boltz"><rect x="${l}" y="${t}" width="${size}" height="${size}" fill="#f8fafb" stroke="#c2d1d7"/>`;for(const v of [-180,-90,0,90,180])svg+=`<path d="M${x(v)},${t}V${t+size}M${l},${y(v)}H${l+size}" stroke="#e0e8eb"/><text x="${x(v)}" y="${t+size+18}" text-anchor="middle" font-size="10">${v}</text><text x="${l-10}" y="${y(v)+4}" text-anchor="end" font-size="10">${v}</text>`;for(const r of rows){let selected=reskey(r)===S.residue,color=selected?'#c65d26':'#127f72';svg+=`<g data-model="${r.model_id}" data-residue="${esc(reskey(r))}" style="cursor:pointer"><title>${r.holo_resname} ${reskey(r)}\nCristal ${fmt(r.phi_reference_deg)}, ${fmt(r.psi_reference_deg)}\nBoltz ${fmt(r.phi_prediction_deg)}, ${fmt(r.psi_prediction_deg)}</title>`;if(Math.abs(r.phi_reference_deg-r.phi_prediction_deg)<=180&&Math.abs(r.psi_reference_deg-r.psi_prediction_deg)<=180)svg+=`<line x1="${x(r.phi_reference_deg)}" x2="${x(r.phi_prediction_deg)}" y1="${y(r.psi_reference_deg)}" y2="${y(r.psi_prediction_deg)}" stroke="${color}" stroke-opacity=".4"/>`;svg+=`<circle cx="${x(r.phi_reference_deg)}" cy="${y(r.psi_reference_deg)}" r="${selected?5:3.5}" fill="white" stroke="${color}"/><circle cx="${x(r.phi_prediction_deg)}" cy="${y(r.psi_prediction_deg)}" r="${selected?4:2.5}" fill="${color}"/></g>`}svg+=`<text x="${l+size/2}" y="${t+size+45}" text-anchor="middle" font-size="12">φ (°)</text><text x="15" y="${t+size/2}" font-size="12">ψ (°)</text></svg>`;$('rama').innerHTML=svg}
function renderErrors(){const rows=filtered(),groups=new Map();for(const m of rows){let k=m.probe+'|'+m.state+'|'+m.status;if(!groups.has(k))groups.set(k,{probe:m.probe,state:m.state,status:m.status,n:0});groups.get(k).n++}$('status-table').innerHTML='<table><thead><tr><th>Sonda</th><th>Cristal</th><th>Control</th><th>Modelos</th></tr></thead><tbody>'+[...groups.values()].map(g=>`<tr><td>${pretty(g.probe)}</td><td>${g.state}</td><td>${esc(g.status)}</td><td>${g.n}</td></tr>`).join('')+'</tbody></table>';const bad=rows.filter(m=>m.status!=='ok'),pages=Math.max(1,Math.ceil(bad.length/40));S.errorPage=Math.min(S.errorPage,pages-1);$('errors-page').textContent=`Página ${S.errorPage+1}/${pages} · ${bad.length} modelos`;$('prev-errors').disabled=S.errorPage===0;$('next-errors').disabled=S.errorPage===pages-1;$('errors-table').innerHTML='<table><thead><tr><th>Caso</th><th>Modelo</th><th>Control</th><th>Error</th></tr></thead><tbody>'+bad.slice(S.errorPage*40,(S.errorPage+1)*40).map(m=>`<tr><td>${esc(m.case_id)}</td><td>${modelName(m)}</td><td>${esc(m.status)}</td><td>${esc(m.error||'Cobertura del pocket insuficiente para el resumen válido.')}</td></tr>`).join('')+'</tbody></table>'}
function download(text,name,type='text/csv;charset=utf-8'){const url=URL.createObjectURL(new Blob([text],{type})),a=document.createElement('a');a.href=url;a.download=name;a.click();setTimeout(()=>URL.revokeObjectURL(url),1000)}
function csv(rows){const cols=[...new Set(rows.flatMap(Object.keys))],cell=v=>'"'+String(v??'').replace(/"/g,'""')+'"';return '\ufeff'+[cols.map(cell).join(','),...rows.map(r=>cols.map(c=>cell(r[c])).join(','))].join('\r\n')}
function exportSVG(id,name){const s=$(id).querySelector('svg');if(s)download(s.outerHTML,name,'image/svg+xml;charset=utf-8')}
function render(){S.metric=$('metric').value;renderOverview();caseOptions();renderModelTable();renderErrors();loadCase()}
$('metric').innerHTML=Object.entries(META).map(([k,v])=>`<option value="${k}">${v[0]}</option>`).join('');$('metric').value=S.metric;
for(const id of ['probe','state','metric','unit'])$(id).addEventListener('change',()=>{S.errorPage=0;render()});$('case-search').addEventListener('input',()=>{caseOptions();renderModelTable();loadCase()});$('case').addEventListener('change',()=>{S.case=$('case').value;S.residue='';renderModelTable();loadCase()});
function activate(e){const target=e.target.closest('[data-model]');if(!target)return;S.model=Number(target.dataset.model);if(target.dataset.residue!==undefined)S.residue=target.dataset.residue;renderModelTable();renderDetail()}
for(const id of ['models-table','heatmap','rama']){$(id).addEventListener('click',activate);$(id).addEventListener('keydown',e=>{if(e.key==='Enter'&&e.target.tagName.toLowerCase()!=='button')activate(e)})}
$('plot-range').addEventListener('change',renderOverview);$('metric-grid').addEventListener('click',e=>{if(e.target.closest('[data-export-similarity]')){download(csv(similarityCSV()),'parecido_con_holo.csv');return}if(e.target.closest('[data-export-rotamers]')){download(csv(rotamerRows()),'rotameros_chi1_cristal_boltz.csv');return}const pairsButton=e.target.closest('[data-export-rmsd-pairs]');if(pairsButton){download(csv(DATA.rmsd_probe_pairs||[]),'rmsd_ethanol_phenol_pairs.csv');return}const target=e.target.closest('[data-export-family]');if(target){exportSVG('family-'+target.dataset.exportFamily,target.dataset.exportFamily+'_cristal_boltz.svg');return}const point=e.target.closest('[data-case]');if(point){$('state').value='all';$('case-search').value='';S.case=point.dataset.case;caseOptions();if(point.dataset.model!==undefined)S.model=Number(point.dataset.model);renderModelTable();renderErrors();loadCase()}});
$('comparison-model').addEventListener('change',renderComparisonTable);$('comparison-export').addEventListener('click',()=>download(csv(comparisonRows()),'cristal_sondas_tabla_comparativa.csv'));
$('prev-errors').addEventListener('click',()=>{S.errorPage=Math.max(0,S.errorPage-1);renderErrors()});$('next-errors').addEventListener('click',()=>{S.errorPage++;renderErrors()});
$('export-models').addEventListener('click',()=>download(csv(filtered()),'cristal_boltz_modelos.csv'));$('export-summary').addEventListener('click',()=>download(csv(allSummaries()),'cristal_boltz_resumen.csv'));$('export-residues').addEventListener('click',()=>{if(S.detail){const ids=new Set(selectedModels().map(m=>m.id));download(csv(S.detail.residues.filter(r=>ids.has(r.model_id)).map(r=>({...BYID.get(r.model_id),...r}))),'cristal_boltz_residuos.csv')}});$('export-pocket').addEventListener('click',()=>{if(S.detail)download(csv(S.detail.pockets.filter(r=>DATA.manifest.reference_target==='holo'||$('state').value==='all'||r.state===$('state').value)),'definicion_pocket.csv')});$('export-rama').addEventListener('click',()=>exportSVG('rama','ramachandran_cristal_boltz.svg'));
$('cutoff').textContent=DATA.manifest.pocket_cutoff_A;$('sources').textContent=JSON.stringify(DATA.source_hashes,null,2);$('footer').textContent=`HTML autocontenido · sin conexión ni bibliotecas externas · ${M.length.toLocaleString('es-AR')} predicciones · todos los casos seleccionados de etanol y fenol ×1. RNP no incluido.`;render();
</script></body></html>'''
    if payload['manifest'].get('reference_target')=='holo':
        template=template.replace('Cristal vs Boltz','Cristal Holo vs Boltz')
        template=template.replace('Cada predicción se compara con su cristal correspondiente; el estado Apo/Holo identifica la referencia experimental.','Todas las predicciones se comparan exclusivamente con el cristal Holo de su propio sistema. La etiqueta Apo/Holo de origen se conserva como metadato de la predicción.')
        template=template.replace('Estado del cristal (detalle)','Origen de la predicción (detalle)')
        template=template.replace('El estado del cristal, caso y modelo seleccionados aquí afectan solo al detalle; los gráficos superiores reúnen ambos estados.','El origen de la predicción, caso y modelo seleccionados aquí afectan solo al detalle; todos los valores se calculan frente al cristal Holo.')
        template=template.replace('Cada predicción se compara con su propio cristal.','Cada predicción se compara con el cristal Holo del mismo sistema.')
        template=template.replace('promedia sus modelos válidos, reuniendo las comparaciones con ambos estados del cristal.','promedia sus modelos válidos de todos los orígenes, siempre comparados contra el cristal Holo.')
        template=template.replace('Se conserva la etiqueta del cristal para identificar y filtrar referencias.','La referencia experimental siempre es Holo; el origen Apo/Holo de la predicción se conserva como metadato.')
        template=template.replace('Se usa el mismo conjunto de residuos, transferido por secuencia al cristal Apo cuando corresponde.','Se usa exactamente ese conjunto de residuos Holo, mapeado por secuencia a cada predicción. No se necesita el cristal Apo para calcular estas medidas.')
        template=template.replace('El filtro de estado Apo/Holo sí se aplica.','El filtro de origen Apo/Holo de la predicción sí se aplica; la referencia siempre es Holo.')
    path=out/'dashboard_pocket.html'
    path.write_text(template.replace('__DATA__',encoded))
    metadata=dict(html=str(path.resolve()),html_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),source_sha256=source_hashes,n_models=len(models),n_valid=int(models.status.eq('ok').sum()),n_cases=models.case_id.nunique(),n_detail_cases=len(detail),geometry_recalculated=False,detail_encoding='per-case gzip/base64; browser DecompressionStream')
    metadata['overview_grouping']={'groups':'probe only; Apo/Holo pooled','case_unit':'one mean per case_id/probe across all valid own-reference models','state_filter':'detail only'}
    metadata['distribution_charts']={'layout':'3 composite scatter figures: RMSD, rotamers, Ramachandran; 2 panels each','groups':'ethanol x1 and phenol x1, all states pooled','default_range':'per-metric pooled P95; full 0-100 for agreement','other_ranges':['per-metric pooled P99','full'],'x_axis':'shared case index; no biological ordering','y_axis':'pocket metric value'}
    if 'diagonal' in payload:
        metadata['diagonal_supplement']={'payload_sha256':payload['diagonal']['payload_sha256'],'distance_points':{p:b['n'] for p,b in payload['diagonal']['distances'].items()},'reference':'Holo of same system','display':'all pairs rasterized; vector axes and diagonal'}
        metadata['distribution_charts']['layout']='RMSD plus direct rotamer/angle comparisons and extra internal-distance figure'
        metadata['distribution_charts']['x_axis']='RMSD: case index; other figures: Boltz property'
        metadata['distribution_charts']['y_axis']='RMSD: error; other figures: same property in Holo crystal'
    metadata['rmsd_probe_comparison']={'unit':'mean per case/probe; matched Holo PDB and chain','n_pairs':pairs.groupby('metric').size().to_dict()}
    (out/'dashboard_manifest.json').write_text(json.dumps(metadata,indent=2)+'\n')
    print('Dashboard:',path,flush=True)
    return path


def export_pocket_dashboard(out):
    """Offline explorer; only renders saved metrics, never changes scientific results."""
    import hashlib
    out=Path(out)
    if json.loads((out/'manifest.json').read_text()).get('all_cases'):
        return export_all_pocket_dashboard(out)
    names=['model_metrics','residue_metrics','case_outcome_metrics','paired_outcome_effects','selected_cases','pocket_residues']
    frames={name:pd.read_csv(out/(name+'.csv'),low_memory=False) for name in names}
    model=frames['model_metrics'].reset_index(drop=True)
    residue=frames['residue_metrics']
    key=['group_id','state','model']
    lookup={tuple(row):i for i,row in enumerate(model[key].itertuples(index=False,name=None))}
    if len(lookup)!=len(model):raise ValueError('Modelos duplicados')
    shared=[c for c in ['case_id','probe','conc','state','model','group_id','correct','eligible','reference_pdb','reference_chain','prediction_pdb'] if c in model and c in residue]
    columns=[c for c in residue if c not in shared]
    packed=[]
    for values in residue.itertuples(index=False,name=None):
        row=dict(zip(residue.columns,values));i=lookup[tuple(row[k] for k in key)]
        packed.append([i]+[None if pd.isna(row[c]) else row[c] for c in columns])
    payload={'models':json.loads(model.to_json(orient='records',double_precision=15)),
             'residue_columns':['model_id']+columns,'residues':packed,'residue_shared_columns':shared,
             'case_means':json.loads(frames['case_outcome_metrics'].to_json(orient='records',double_precision=15)),
             'effects':json.loads(frames['paired_outcome_effects'].to_json(orient='records',double_precision=15)),
             'cases':json.loads(frames['selected_cases'].to_json(orient='records',double_precision=15)),
             'pockets':json.loads(frames['pocket_residues'].to_json(orient='records',double_precision=15)),
             'manifest':json.loads((out/'manifest.json').read_text())}
    encoded=json.dumps(payload,ensure_ascii=False,allow_nan=False,separators=(',',':')).replace('<','\\u003c')
    template=r'''<!doctype html>
<html lang="es"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Conformación del pocket · Apo / Holo</title>
<style>
:root{--ink:#173342;--muted:#607582;--line:#d8e1e5;--paper:#f3f6f6;--blue:#225a82;--teal:#127f72;--orange:#b65a31}*{box-sizing:border-box}body{margin:0;background:var(--paper);color:var(--ink);font:14px/1.5 system-ui,-apple-system,sans-serif}button,select{font:inherit}button,a,select{touch-action:manipulation}button,select{border:1px solid #bdcdd4;border-radius:7px;background:white;padding:7px 10px;color:var(--ink)}button{cursor:pointer}button:hover{background:#edf5f6}a{color:var(--blue)}header{background:#173342;color:white;padding:34px max(24px,calc((100vw - 1400px)/2));border-bottom:4px solid #54a59a}.eyebrow{text-transform:uppercase;letter-spacing:.18em;font-size:10px;font-weight:700;color:#abd9d3}h1{font-size:32px;letter-spacing:-.035em;margin:7px 0 10px}header p{color:#d4e1e5;max-width:950px;margin:0}nav{display:flex;gap:18px;margin-top:20px;flex-wrap:wrap}nav a{color:#d4e1e5;text-decoration:none;font-size:12px}main{max-width:1450px;padding:24px;margin:auto}h2{font-size:20px;letter-spacing:-.02em;margin:0}h3{font-size:15px;margin:0 0 10px}p{margin:8px 0 12px}.muted,.note{color:var(--muted);font-size:12px}.filters{position:sticky;top:0;background:#f3f6f6f5;backdrop-filter:blur(9px);z-index:5;border-bottom:1px solid var(--line);padding:12px 0;display:flex;gap:15px;align-items:end;flex-wrap:wrap}.filters label,.case-controls label{font-size:11px;font-weight:600;color:var(--muted);display:flex;flex-direction:column;gap:5px}.filters select{min-width:125px}.filters #metric{min-width:280px}.cards{display:grid;grid-template-columns:repeat(4,1fr);gap:14px;margin:20px 0}.card,.panel{background:white;border:1px solid var(--line);border-radius:12px}.card{padding:16px 18px}.card strong{display:block;font-size:29px;font-weight:650;letter-spacing:-.03em}.card small{color:var(--muted);font-size:11px}.card span{font-size:11px;color:var(--muted);font-weight:600}.panel{padding:22px;margin:18px 0;scroll-margin-top:110px}.panel-head{display:flex;align-items:center;justify-content:space-between;gap:16px;margin-bottom:10px}.actions{display:flex;gap:7px;flex-wrap:wrap}.actions button{font-size:11px;padding:6px 9px}.legend{display:flex;gap:16px;flex-wrap:wrap;font-size:11px;color:var(--muted);margin:8px 0}.legend i{width:9px;height:9px;border-radius:50%;display:inline-block;margin-right:5px}.good{color:var(--teal)}.bad{color:var(--orange)}.chart{width:100%;overflow:auto}.chart svg{display:block;width:100%;min-width:640px;height:auto}.chart text{font-family:system-ui,sans-serif;fill:var(--ink)}.chart [data-case],.chart [data-residue]{cursor:pointer}.chart [tabindex]:focus{outline:2px solid #286c90}.chart .grid{stroke:#e4ebee;stroke-width:1}.case-controls{display:grid;grid-template-columns:minmax(240px,2fr) minmax(240px,1fr);gap:18px;margin-top:15px}.case-controls select{width:100%}.case-reference{padding:10px 14px;background:#edf4f6;border-radius:7px;font-size:12px;margin:14px 0}.table-wrap{overflow:auto;max-height:350px;border:1px solid var(--line);border-radius:7px}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}th,td{padding:8px 10px;border-bottom:1px solid #e5ecef;text-align:right;font-size:12px;white-space:nowrap}th{font-size:10px;background:#edf3f5;position:sticky;top:0;z-index:1;text-transform:uppercase;letter-spacing:.04em}td:first-child,th:first-child{text-align:left}tbody tr[data-model]{cursor:pointer}tbody tr[data-model]:hover,tbody tr.selected{background:#eaf5f4}tbody tr.selected{box-shadow:inset 3px 0 var(--teal)}.pill{display:inline-block;padding:2px 6px;border-radius:4px;font-size:10px;background:#edf4f4}.pill.ok{color:var(--teal)}.pill.no{color:var(--orange)}.heat-wrap{overflow:auto;max-height:620px;border:1px solid var(--line);border-radius:8px;margin-top:12px}.heat{width:max-content;min-width:100%}.heat td{padding:0;border:2px solid white}.heat th{font-size:9px;padding:8px 5px;text-transform:none}.heat td:first-child,.heat th:first-child{position:sticky;left:0;background:#f3f7f8;z-index:2;padding:6px 10px;font-size:11px}.heat thead th:first-child{z-index:3}.heat button{border:0;border-radius:3px;padding:6px 3px;min-width:48px;width:100%;font-size:10px;color:#173342;background:transparent}.heat button:focus{outline:2px solid #0b263d;outline-offset:-2px}.heat .active-cell{outline:2px solid #163e52;outline-offset:-2px}.split{display:grid;grid-template-columns:1.1fr 1fr;gap:20px}.split .chart svg{min-width:320px}.methods{display:grid;grid-template-columns:repeat(2,1fr);gap:16px}.methods article{padding:16px;background:#f5f8f9;border-radius:8px}.methods article p{font-size:12px}.empty{padding:25px;text-align:center;color:var(--muted)}details summary{cursor:pointer;font-weight:600}code{font-size:11px;overflow-wrap:anywhere}footer{padding:15px 0 28px;color:var(--muted);font-size:11px}.sr{position:absolute;left:-9999px}@media(max-width:850px){main{padding:14px}.cards{grid-template-columns:repeat(2,1fr)}.split,.methods{grid-template-columns:1fr}.panel{padding:16px}.case-controls{grid-template-columns:1fr}.filters{position:static}.panel-head{align-items:start;flex-direction:column}header{padding:25px 20px}h1{font-size:27px}.filters #metric{min-width:230px;max-width:95vw}}@media print{.filters,nav,button,.case-controls{display:none!important}.panel{break-inside:avoid;box-shadow:none}.heat-wrap,.table-wrap{max-height:none;overflow:visible}.chart svg{min-width:0}body{background:white}.split{display:block}header{background:white;color:#173342}header p{color:#173342}.cards{grid-template-columns:repeat(4,1fr)}@page{size:A4 landscape;margin:10mm}}
</style></head><body>
<header><div class="eyebrow">ANÁLISIS ESTRUCTURAL · POCKET EXPERIMENTAL</div><h1>Conformación local del pocket</h1><p>Boltz Apo frente a su cristal Apo · Boltz Holo frente a su cristal Holo. <span id="cohort-description">Etanol y fenol ×1, pocket definido a 7 Å del ligando Holo y residuos homólogos fijos.</span></p><nav><a href="#overview">Vista general</a><a href="#effects">Comparación pareada</a><a href="#case-section">Explorar un caso</a><a href="#methods">Cómo leer las métricas</a></nav></header>
<main><div class="filters" aria-label="Filtros generales"><label>Sonda<select id="probe"><option value="all">Ambas sondas</option><option value="ethanol">Etanol</option><option value="phenol">Fenol</option></select></label><label>Estado de entrada<select id="state"><option value="all">Apo y Holo</option><option value="apo">Apo</option><option value="holo">Holo</option></select></label><label>Interacción de la sonda<select id="outcome"><option value="all">Correctas e incorrectas</option><option value="true">Correctas</option><option value="false">Incorrectas</option></select></label><label>Métrica<select id="metric"></select></label><button id="reset">Restablecer</button></div>
<div class="cards" id="cards" aria-live="polite"></div>
<section class="panel" id="overview"><div class="panel-head"><h2>Desviación respecto del cristal correspondiente</h2><div class="actions"><button id="download-models">CSV · modelos filtrados</button><button id="download-means">CSV · medias por caso</button><button id="download-overview">SVG · gráfico</button></div></div><p id="metric-help" class="note"></p><div class="legend"><span><i style="background:var(--teal)"></i>Sonda correcta: ≥1 interacción equivalente</span><span><i style="background:white;border:2px solid var(--orange)"></i>Sonda incorrecta</span></div><div class="chart" id="overview-chart"></div><p class="note">Cada punto es una media por caso y desenlace; los cinco modelos no se tratan como casos independientes. Caja: P25–P75; línea: mediana; bigotes: P10–P90. Seleccioná un punto para explorar su caso.</p></section>
<section class="panel" id="effects"><div class="panel-head"><h2>Dentro del mismo caso: correctas − incorrectas</h2><div class="actions"><button id="download-effects">CSV · efectos pareados</button><button id="download-effect-svg">SVG · gráfico</button></div></div><div class="chart" id="effect-chart"></div><p id="effect-help" class="note"></p></section>
<section class="panel" id="case-section"><div class="panel-head"><h2>Explorar un caso</h2><div class="actions"><button id="download-residues">CSV · residuos del caso</button><button id="download-pockets">CSV · definición del pocket</button></div></div><div class="case-controls"><label>Sistema experimental<select id="case"></select></label><label>Predicción para detalle angular<select id="model"></select></label></div><div class="case-reference" id="case-reference"></div><div class="table-wrap"><table><thead><tr><th>Estado · sonda · modelo</th><th>Interacción</th><th>Referencia</th><th id="model-metric-title">Métrica</th><th>Residuos</th><th>Cobertura backbone</th><th>Control</th></tr></thead><tbody id="model-table"></tbody></table></div><h3 style="margin-top:23px">Mapa por residuo del pocket</h3><p id="heat-help" class="note"></p><div class="heat-wrap" id="heatmap"></div><p class="note">Las filas usan la numeración Holo para identificar los mismos residuos. Cada celda compara un modelo con su propia referencia. Gris / —: no comparable o sin ángulo definido. Seleccioná una celda para ver sus ángulos.</p></section>
<section class="panel"><div class="split"><div><div class="panel-head"><h2>φ / ψ: cristal y Boltz</h2><button id="download-rama">SVG</button></div><p id="rama-reference" class="note"></p><div class="chart" id="rama"></div><p class="note">Círculo vacío: cristal. Punto lleno: Boltz. Los segmentos no atraviesan los bordes periódicos. No se clasifican regiones favorecidas ni outliers de Ramachandran.</p></div><div><h2>Detalle de un residuo</h2><p id="residue-title" class="note"></p><div class="table-wrap"><table><thead><tr><th>Ángulo</th><th>Cristal</th><th>Boltz</th><th>Diferencia circular</th></tr></thead><tbody id="angle-table"></tbody></table></div><div id="residue-notes" class="note"></div></div></div></section>
<section class="panel" id="methods"><h2>Cómo leer las métricas</h2><div class="methods" style="margin-top:16px"><article><h3>RMSD: distancia entre átomos</h3><p>Backbone: N, Cα, C y O. Cadenas laterales: los demás átomos pesados. Se aplica el ajuste de toda la proteína; no se reajusta localmente el pocket. Menor RMSD (Å) indica mayor semejanza al cristal del mismo estado.</p></article><article><h3>χ1–χ5: giros de las cadenas laterales</h3><p>Son ángulos de torsión. Cada aminoácido tiene un número diferente de χ. Se comparan mediante distancias circulares y simetrías: 179° y −179° difieren en 2°. Menor diferencia significa mayor semejanza.</p></article><article><h3>Concordancia: dos definiciones operacionales</h3><p>Estados χ1: centro más próximo entre gauche+ (+60°), trans (180°) y gauche− (−60°); PRO excluida. Concordancia torsional: todos los χ requeridos deben estar disponibles y diferir ≤40°. Mayor porcentaje indica mayor semejanza. No es una biblioteca de rotámeros dependiente del backbone ni una evaluación de estados favorecidos. Las concordancias se muestran en %; los CSV conservan proporciones de 0 a 1.</p></article><article><h3>φ / ψ: giros del backbone</h3><p>Describen la conformación local del esqueleto proteico. Se exige continuidad peptídica y átomos presentes. Se comparan como ángulos circulares; un ángulo indefinido queda como NA, nunca como cero.</p></article></div><details style="margin-top:18px"><summary>Selección, controles y límites</summary><p class="note" id="method-summary"></p><p class="note">El pocket se fija desde el ligando Holo y se transfiere por secuencia al sistema Apo. Correcta significa recuperar al menos una interacción; no valida una pose completa. Se conserva una sola transformación proteica y se contemplan equivalencias de nombres de átomos. Las diferencias pareadas usan casos con ambos desenlaces y 1.000 bootstrap de casos. No son efectos causales ni pruebas corregidas por multiplicidad. Los resultados están restringidos a la cohorte seleccionada y los controles de cobertura del análisis.</p></details></section>
<footer id="footer"></footer></main>
<script id="pocket-data" type="application/json">__DATA__</script>
<script>
'use strict';
const DATA=JSON.parse(document.getElementById('pocket-data').textContent);
const METRICS={backbone_rmsd_A:['RMSD backbone','Å','lower',4,'Cuánto difiere el backbone del pocket respecto del cristal. Menor = mayor semejanza.'],sidechain_rmsd_A:['RMSD cadenas laterales','Å','lower',4,'Desviación de átomos de cadenas laterales, con equivalencias de nombres. Menor = mayor semejanza.'],delta_chi1_deg:['Diferencia χ1','°','lower',180,'Diferencia circular de χ1. Menor = mayor semejanza.'],delta_chi2_deg:['Diferencia χ2','°','lower',180,'Diferencia circular de χ2, contemplando simetrías terminales.'],delta_chi3_deg:['Diferencia χ3','°','lower',180,'Diferencia circular de χ3; solo residuos con ese ángulo definido.'],delta_chi4_deg:['Diferencia χ4','°','lower',180,'Diferencia circular de χ4; solo residuos con ese ángulo definido.'],delta_chi5_deg:['Diferencia χ5','°','lower',180,'Diferencia circular de χ5; solo residuos con ese ángulo definido.'],delta_phi_deg:['Diferencia φ','°','lower',180,'Cambio circular de φ del backbone. Menor = mayor semejanza.'],delta_psi_deg:['Diferencia ψ','°','lower',180,'Cambio circular de ψ del backbone. Menor = mayor semejanza.'],chi1_state_agreement:['Concordancia de estados χ1','%','higher',1,'Porcentaje con el mismo estado χ1 simplificado. Mayor = mayor semejanza.'],sidechain_torsion_agreement_40deg:['Concordancia torsional ≤40°','%','higher',1,'Porcentaje de residuos con todos sus χ requeridos presentes y diferencias ≤40°. Mayor = mayor semejanza.']};
const M=DATA.models.map((m,i)=>({...m,id:i}));
const R=DATA.residues.map(values=>{let r={};DATA.residue_columns.forEach((c,i)=>r[c]=values[i]);return r});
const RBM=new Map();R.forEach(r=>{if(!RBM.has(r.model_id))RBM.set(r.model_id,[]);RBM.get(r.model_id).push(r)});
const CASES=new Map(DATA.cases.map(c=>[c.case_id,c]));
const $=id=>document.getElementById(id),finite=v=>typeof v==='number'&&Number.isFinite(v);
const esc=s=>String(s??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const fmt=(v,d=3)=>finite(v)?v.toLocaleString('es-AR',{minimumFractionDigits:d,maximumFractionDigits:d}):'—';
const PROBES=[...new Set(DATA.models.map(m=>m.probe))].sort();
const probeName=p=>({ethanol:'Etanol',phenol:'Fenol',acetamide:'Acetamida',acetate:'Acetato',acetonitrile:'Acetonitrilo',benzene:'Benceno',isopropanol:'Isopropanol',methylammonium:'Metilamonio'}[p]||p);
const stateName=s=>s==='apo'?'Apo':'Holo';
let S={probe:'all',state:'all',outcome:'all',metric:'backbone_rmsd_A',case:DATA.cases[0]?.case_id,model:0,residue:null};
function matches(r){return(S.probe==='all'||r.probe===S.probe)&&(S.state==='all'||r.state===S.state)&&(S.outcome==='all'||String(r.correct)===S.outcome)}
function unitValue(v){return finite(v)?v*(METRICS[S.metric][1]==='%'?100:1):null}
function labelValue(v){const x=unitValue(v);return finite(x)?fmt(x,METRICS[S.metric][1]==='%'?1:3)+' '+METRICS[S.metric][1]:'—'}
function shortCase(id){const c=CASES.get(id);return c?`${id.split('_')[0]} · Apo ${c.apo}:${c.apo_chain} / Holo ${c.holo}:${c.holo_chain}`:id}
function residueID(r){return `${r.holo_resseq}|${String(r.holo_icode??'').trim()}`}
function residueName(r){return `${r.holo_resname} ${r.holo_resseq}${String(r.holo_icode??'').trim()}`}
function modelName(m){return `${stateName(m.state)} · ${probeName(m.probe)} · modelo ${m.model} · ${m.correct?'correcta':'incorrecta'}`}
function quantile(a,p){if(!a.length)return null;let b=[...a].sort((x,y)=>x-y),i=(b.length-1)*p,l=Math.floor(i);return b[l]+(b[Math.ceil(i)]-b[l])*(i-l)}
function svgStart(w,h,label){return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${w} ${h}" role="img" aria-label="${esc(label)}">`}
function jitter(id){let v=0;for(const c of id)v=(v*31+c.charCodeAt(0))>>>0;return(v%1000)/1000-.5}
function chartOverview(){
 const rows=DATA.case_means.filter(matches).filter(r=>finite(r[S.metric]));if(!rows.length)return '<div class="empty">Sin valores comparables para esta selección.</div>';
 const groups=[];for(const p of PROBES)for(const s of ['apo','holo'])for(const c of [false,true]){let vals=rows.filter(r=>r.probe===p&&r.state===s&&r.correct===c);if(vals.length)groups.push({p,s,c,rows:vals})}
 const w=1120,h=340,left=72,right=22,top=25,bottom=85,ph=h-top-bottom;
 let maximum=METRICS[S.metric][1]==='%'?100:Math.max(...rows.map(r=>unitValue(r[S.metric])))*1.1;if(maximum===0)maximum=1;
 const y=v=>top+ph*(1-v/maximum);let svg=svgStart(w,h,METRICS[S.metric][0]);
 for(let i=0;i<=4;i++){let v=maximum*i/4;svg+=`<line class="grid" x1="${left}" x2="${w-right}" y1="${y(v)}" y2="${y(v)}"/><text x="${left-10}" y="${y(v)+4}" text-anchor="end" font-size="11">${fmt(v,maximum>10?0:2)}</text>`}
 svg+=`<text x="14" y="15" font-size="11">${METRICS[S.metric][1]}</text>`;
 const step=(w-left-right)/groups.length;
 groups.forEach((g,i)=>{let x=left+step*(i+.5),color=g.c?'#127f72':'#b65a31',vals=g.rows.map(r=>unitValue(r[S.metric])),lo=quantile(vals,.1),q1=quantile(vals,.25),med=quantile(vals,.5),q3=quantile(vals,.75),hi=quantile(vals,.9);
  svg+=`<line x1="${x}" x2="${x}" y1="${y(lo)}" y2="${y(hi)}" stroke="${color}"/><rect x="${x-19}" y="${y(q3)}" width="38" height="${Math.max(.5,y(q1)-y(q3))}" fill="${color}" fill-opacity=".12" stroke="${color}"/><line x1="${x-19}" x2="${x+19}" y1="${y(med)}" y2="${y(med)}" stroke="${color}" stroke-width="2"/>`;
  g.rows.forEach(r=>{svg+=`<g tabindex="0" data-case="${esc(r.case_id)}" data-probe="${g.p}" data-state="${g.s}" data-outcome="${g.c}"><title>${esc(shortCase(r.case_id))}\n${g.c?'Correctas':'Incorrectas'}: ${labelValue(r[S.metric])}</title><circle cx="${x+jitter(r.case_id)*47}" cy="${y(unitValue(r[S.metric]))}" r="4" fill="${g.c?color:'white'}" stroke="${color}" opacity=".85"/></g>`});
  svg+=`<text x="${x}" y="${h-bottom+21}" text-anchor="middle" font-size="11">${probeName(g.p)} · ${stateName(g.s)}</text><text x="${x}" y="${h-bottom+38}" text-anchor="middle" font-size="10">${g.c?'Correctas':'Incorrectas'} · n=${g.rows.length} casos</text>`;
 });return svg+'</svg>';
}
function effectRows(){return DATA.effects.filter(r=>(S.probe==='all'||r.probe===S.probe)&&(S.state==='all'||r.state===S.state)&&r.metric===S.metric)}
function chartEffects(){
 if(S.outcome!=='all')return '<div class="empty">Elegí «Correctas e incorrectas» para consultar la comparación pareada.</div>';
 const rows=effectRows();if(!rows.length)return '<div class="empty">Sin contrastes pareados disponibles.</div>';
 const values=rows.flatMap(r=>[r.mean_correct_minus_incorrect,r.ci_low,r.ci_high]).filter(finite).map(unitValue);let lim=Math.max(...values.map(Math.abs),.001)*1.18;
 const w=1000,h=rows.length*49+70,left=245,right=120,top=25,x=v=>left+(v+lim)/(2*lim)*(w-left-right);let svg=svgStart(w,h,'Diferencia pareada correcta menos incorrecta');
 svg+=`<line x1="${x(0)}" x2="${x(0)}" y1="10" y2="${h-40}" stroke="#82939c" stroke-dasharray="4 4"/>`;
 rows.forEach((r,i)=>{let y=top+i*49,delta=unitValue(r.mean_correct_minus_incorrect),lo=unitValue(r.ci_low),hi=unitValue(r.ci_high),color=finite(lo)&&finite(hi)&&(hi<0||lo>0)?'#225a82':'#788d97';svg+=`<text x="${left-16}" y="${y+4}" text-anchor="end" font-size="12">${probeName(r.probe)} · ${stateName(r.state)} · n=${r.n_paired_cases}</text>`;if(finite(lo)&&finite(hi))svg+=`<line x1="${x(lo)}" x2="${x(hi)}" y1="${y}" y2="${y}" stroke="${color}" stroke-width="3"/>`;if(finite(delta))svg+=`<circle cx="${x(delta)}" cy="${y}" r="5" fill="${color}"><title>Δ=${fmt(delta)}; IC95% ${fmt(lo)} a ${fmt(hi)}; ${r.n_paired_cases} casos pareados</title></circle><text x="${w-right+12}" y="${y+4}" font-size="11">${fmt(delta)}</text>`;});
 for(let v of [-lim,0,lim])svg+=`<text x="${x(v)}" y="${h-16}" text-anchor="middle" font-size="10">${fmt(v)} ${METRICS[S.metric][1]==='%'?'pp':METRICS[S.metric][1]}</text>`;
 return svg+'</svg>';
}
function heatColor(v){if(!finite(v))return '#e7ebee';let t=Math.min(1,Math.max(0,v/METRICS[S.metric][3]));if(METRICS[S.metric][2]==='higher')t=1-t;const a=[220,240,239],b=[233,155,112];return `rgb(${a.map((x,i)=>Math.round(x+(b[i]-x)*t)).join(',')})`}
function renderHeatmap(models){
 const records=models.flatMap(m=>RBM.get(m.id)||[]),ids=new Map();records.forEach(r=>ids.set(residueID(r),r));const rows=[...ids.values()].sort((a,b)=>a.holo_resseq-b.holo_resseq||String(a.holo_icode??'').localeCompare(String(b.holo_icode??'')));
 if(!rows.length){$('heatmap').innerHTML='<div class="empty">Sin residuos para esta selección.</div>';return}
 if(!rows.some(r=>residueID(r)===S.residue))S.residue=residueID(rows[0]);
 let table='<table class="heat"><thead><tr><th>Residuo Holo</th>'+models.map(m=>`<th title="${esc(modelName(m))}">${stateName(m.state)}<br>${m.probe==='ethanol'?'EtOH':probeName(m.probe)} · m${m.model}<br><span class="${m.correct?'good':'bad'}">${m.correct?'✓':'×'}</span></th>`).join('')+'</tr></thead><tbody>';
 const indexed=new Map(records.map(r=>[r.model_id+'|'+residueID(r),r]));
 rows.forEach(base=>{let rid=residueID(base);table+=`<tr><td>${esc(residueName(base))}</td>`;models.forEach(m=>{let r=indexed.get(m.id+'|'+rid),value=r?.status==='ok'?r[S.metric]:null,title=r?`${residueName(r)} · ${modelName(m)}\n${labelValue(value)}\nReferencia ${m.reference_pdb}:${m.reference_chain}, residuo ${r.reference_resseq??'NA'}${String(r.reference_icode??'').trim()} / Boltz ${r.prediction_resseq??'NA'}\nEstado: ${r.status}`:'Sin registro';table+=`<td style="background:${heatColor(value)}"><button data-model="${m.id}" data-residue="${esc(rid)}" class="${S.model===m.id&&S.residue===rid?'active-cell':''}" title="${esc(title)}" aria-label="${esc(title)}">${finite(value)?fmt(unitValue(value),METRICS[S.metric][1]==='%'?0:1):'—'}</button></td>`});table+='</tr>'});
 $('heatmap').innerHTML=table+'</tbody></table>';
 $('heat-help').textContent=`${METRICS[S.metric][0]} · ${METRICS[S.metric][2]==='higher'?'mayor concordancia = más semejanza':'menor desviación = más semejanza'}. Color: azul verdoso = más semejante; naranja = menos semejante. Escala fija ${METRICS[S.metric][1]==='%'?'0–100 %':`0–${METRICS[S.metric][3]}${METRICS[S.metric][1]}; saturación a partir de ese límite`}. El valor numérico conserva la magnitud real.`;
}
function renderAngles(){
 const model=M[S.model];if(!model)return;
 const all=(RBM.get(model.id)||[]),points=all.filter(r=>r.status==='ok'&&['phi_reference_deg','psi_reference_deg','phi_prediction_deg','psi_prediction_deg'].every(k=>finite(r[k])));
 $('rama-reference').textContent=`${modelName(model)} · cristal ${model.reference_pdb}, cadena ${model.reference_chain} · ${points.length} pares φ/ψ completos.`;
 const w=500,h=410,l=55,t=20,size=340,x=v=>l+(v+180)/360*size,y=v=>t+(180-v)/360*size;
 let svg=svgStart(w,h,'Ramachandran: referencia y predicción');
 for(let v of [-180,-90,0,90,180])svg+=`<line class="grid" x1="${x(v)}" x2="${x(v)}" y1="${t}" y2="${t+size}"/><line class="grid" x1="${l}" x2="${l+size}" y1="${y(v)}" y2="${y(v)}"/><text x="${x(v)}" y="${t+size+19}" font-size="10" text-anchor="middle">${v}</text><text x="${l-9}" y="${y(v)+4}" font-size="10" text-anchor="end">${v}</text>`;
 svg+=`<text x="${l+size/2}" y="${h-10}" text-anchor="middle" font-size="12">φ (°)</text><text x="10" y="${t+size/2}" font-size="12">ψ</text>`;
 points.forEach(r=>{let rid=residueID(r),chosen=rid===S.residue,color=chosen?'#952f48':'#127f72';svg+=`<g tabindex="0" data-residue="${esc(rid)}"><title>${esc(residueName(r))}\nCristal: φ ${fmt(r.phi_reference_deg,1)}, ψ ${fmt(r.psi_reference_deg,1)}\nBoltz: φ ${fmt(r.phi_prediction_deg,1)}, ψ ${fmt(r.psi_prediction_deg,1)}</title>`;if(Math.abs(r.phi_prediction_deg-r.phi_reference_deg)<=180&&Math.abs(r.psi_prediction_deg-r.psi_reference_deg)<=180)svg+=`<line x1="${x(r.phi_reference_deg)}" x2="${x(r.phi_prediction_deg)}" y1="${y(r.psi_reference_deg)}" y2="${y(r.psi_prediction_deg)}" stroke="${color}" opacity=".35"/>`;svg+=`<circle cx="${x(r.phi_reference_deg)}" cy="${y(r.psi_reference_deg)}" r="${chosen?6:4}" fill="white" stroke="#5c6f7b"/><circle cx="${x(r.phi_prediction_deg)}" cy="${y(r.psi_prediction_deg)}" r="${chosen?5:3}" fill="${color}"/></g>`});
 $('rama').innerHTML=svg+'</svg>';
 const r=all.find(r=>residueID(r)===S.residue);if(!r){$('angle-table').innerHTML='';$('residue-title').textContent='Sin residuo seleccionado.';return}
 $('residue-title').textContent=`${residueName(r)} (identificador Holo) · referencia ${model.reference_pdb}:${model.reference_chain}, residuo ${r.reference_resseq??'NA'}${String(r.reference_icode??'').trim()} · Boltz ${r.prediction_resseq??'NA'}`;
 $('angle-table').innerHTML=['chi1','chi2','chi3','chi4','chi5','phi','psi'].map(k=>`<tr><td>${k.replace('chi','χ').replace('phi','φ').replace('psi','ψ')}</td><td>${fmt(r[k+'_reference_deg'],2)}°</td><td>${fmt(r[k+'_prediction_deg'],2)}°</td><td>${fmt(r['delta_'+k+'_deg'],2)}°</td></tr>`).join('');
 $('residue-notes').textContent=`Estado del residuo: ${r.status}. Estados χ1: cristal ${r.chi1_state_reference??'NA'} / Boltz ${r.chi1_state_prediction??'NA'}. Concordancia torsional ≤40°: ${finite(r.sidechain_torsion_agreement_40deg)?(r.sidechain_torsion_agreement_40deg?'sí':'no'):'NA'}. ${r.symmetry_swap?'Se aplicó una permutación de átomos equivalentes antes de comparar la cadena lateral.':''}`;
}
function selectedModels(){return M.filter(matches).filter(m=>m.case_id===S.case)}
function render(){
 $('download-effects').disabled=S.outcome!=='all';$('download-effect-svg').disabled=S.outcome!=='all';
 for(const id of ['probe','state','outcome','metric'])$(id).value=S[id];
 const filtered=M.filter(matches),valid=filtered.filter(m=>m.status==='ok'),res=valid.flatMap(m=>RBM.get(m.id)||[]);
 const availableCases=[...new Set(filtered.map(m=>m.case_id))].sort();if(!availableCases.includes(S.case))S.case=availableCases[0];
 $('case').innerHTML=availableCases.map(c=>`<option value="${esc(c)}">${esc(shortCase(c))}</option>`).join('');$('case').value=S.case??'';
 $('cards').innerHTML=[['Casos disponibles',availableCases.length,'Según los filtros actuales'],['Modelos comparables',valid.length,`${filtered.length} modelos; ${filtered.length-valid.length} excluidos`],['Sonda correcta',valid.filter(m=>m.correct).length,'Recupera ≥1 interacción de referencia'],['Residuos comparables',res.filter(r=>r.status==='ok').length,`${res.filter(r=>r.status!=='ok').length} registros no comparables`]].map(([name,value,note])=>`<div class="card"><span>${name}</span><strong>${value.toLocaleString('es-AR')}</strong><small>${note}</small></div>`).join('');
 $('metric-help').textContent=METRICS[S.metric][4];$('overview-chart').innerHTML=chartOverview();$('effect-chart').innerHTML=chartEffects();
 $('effect-help').textContent=`${METRICS[S.metric][2]==='lower'?'Una diferencia negativa indica menor desviación entre modelos correctos.':'Una diferencia positiva indica mayor concordancia entre modelos correctos; pp = puntos porcentuales.'} Punto: diferencia de medias por caso. Segmento: IC 95 % de 1.000 bootstrap de casos; n cuenta solo casos con ambos desenlaces. Si el IC incluye cero, la dirección no es concluyente con este análisis. No se aplicó corrección por multiplicidad.`;
 const models=selectedModels().sort((a,b)=>a.state.localeCompare(b.state)||a.probe.localeCompare(b.probe)||a.model-b.model);
 if(!models.some(m=>m.id===S.model))S.model=models[0]?.id;
 $('model').innerHTML=models.map(m=>`<option value="${m.id}">${esc(modelName(m))}</option>`).join('');$('model').value=String(S.model);
 $('case-reference').textContent=S.case?`${S.case} · Pocket experimental Holo a ${DATA.manifest.pocket_cutoff_A} Å; numeración homóloga fija. La selección de caso afecta solo el detalle, no la comparación poblacional superior.`:'Sin casos disponibles.';
 $('model-metric-title').textContent=METRICS[S.metric][0];
 $('model-table').innerHTML=models.map(m=>`<tr data-model="${m.id}" class="${m.id===S.model?'selected':''}" tabindex="0"><td>${esc(modelName(m))}</td><td><span class="pill ${m.correct?'ok':'no'}">${m.correct?'Correcta':'Incorrecta'}</span></td><td>${esc(m.reference_pdb)}:${esc(m.reference_chain)}</td><td>${labelValue(m[S.metric])}</td><td>${m.n_pocket_matched??'—'}/${m.n_pocket_expected??'—'}</td><td>${finite(m.backbone_coverage)?fmt(100*m.backbone_coverage,1)+' %':'—'}</td><td>${esc(m.status)}</td></tr>`).join('');
 renderHeatmap(models);renderAngles();
 $('method-summary').textContent=`${DATA.cases.length} casos; ${M.length} modelos; ${R.length} registros de residuos. Semilla ${DATA.manifest.seed}. Selección común de casos con cinco modelos previamente elegibles por sonda/estado, sin condicionar al acierto. Controles: ≥30 Cα, identidad ≥90 %, RMSD global del núcleo ≤2 Å; ≥80 % de residuos comparables y cobertura de backbone. Las ausencias angulares tienen denominadores propios, disponibles en los CSV.`;
 $('footer').textContent=`HTML autocontenido · sin conexión ni dependencias externas. Fuente: tablas guardadas del análisis de conformación del pocket. ${DATA.manifest.mode}. Los resultados de RNP no se incluyen.`;
}
function csv(rows,columns){if(!columns)columns=rows.length?Object.keys(rows[0]):[];const cell=v=>{if(v===null||v===undefined)return '';let s=typeof v==='object'?JSON.stringify(v):String(v);if(/^[=+@]/.test(s))s="'"+s;return '"'+s.replace(/"/g,'""')+'"'};return '\ufeff'+[columns.map(cell).join(','),...rows.map(r=>columns.map(c=>cell(r[c])).join(','))].join('\r\n')}
function download(text,name,type='text/csv;charset=utf-8'){const url=URL.createObjectURL(new Blob([text],{type})),a=document.createElement('a');a.href=url;a.download=name;a.click();setTimeout(()=>URL.revokeObjectURL(url),1000)}
function expandResidue(r){let row={};DATA.residue_shared_columns.forEach(c=>row[c]=M[r.model_id][c]);DATA.residue_columns.slice(1).forEach(c=>row[c]=r[c]);return row}
function downloadSVG(id,name){const svg=$(id).querySelector('svg');if(!svg)return;const clone=svg.cloneNode(true),style=document.createElementNS('http://www.w3.org/2000/svg','style');style.textContent='text{font-family:Arial,sans-serif;fill:#173342}.grid{stroke:#e4ebee;stroke-width:1}';clone.insertBefore(style,clone.firstChild);download(clone.outerHTML,name,'image/svg+xml;charset=utf-8')}
for(const id of ['probe','state','outcome','metric'])$(id).addEventListener('change',e=>{S[id]=e.target.value;render()});
$('probe').innerHTML='<option value="all">Todas las sondas</option>'+PROBES.map(p=>`<option value="${esc(p)}">${esc(probeName(p))}</option>`).join('');
$('cohort-description').textContent=PROBES.map(probeName).join(' y ')+` ×1; pocket a ${DATA.manifest.pocket_cutoff_A} Å del ligando Holo y residuos homólogos fijos.`;
$('metric').innerHTML=Object.entries(METRICS).map(([k,v])=>`<option value="${k}">${v[0]} (${v[1]})</option>`).join('');
$('case').addEventListener('change',e=>{S.case=e.target.value;S.residue=null;render()});$('model').addEventListener('change',e=>{S.model=Number(e.target.value);render()});
$('reset').addEventListener('click',()=>{S={probe:'all',state:'all',outcome:'all',metric:'backbone_rmsd_A',case:DATA.cases[0]?.case_id,model:0,residue:null};render()});
function activate(event){const target=event.target.closest('[data-case],[data-model],[data-residue]');if(!target)return;if(target.dataset.case){S.case=target.dataset.case;const m=M.find(m=>m.case_id===S.case&&m.probe===target.dataset.probe&&m.state===target.dataset.state&&String(m.correct)===target.dataset.outcome);if(m)S.model=m.id;S.residue=null}if(target.dataset.model!==undefined)S.model=Number(target.dataset.model);if(target.dataset.residue!==undefined)S.residue=target.dataset.residue;render()}
for(const id of ['overview-chart','model-table','heatmap','rama']){$(id).addEventListener('click',activate);$(id).addEventListener('keydown',e=>{if(e.key==='Enter'&&e.target.tagName.toLowerCase()!=='button'){e.preventDefault();activate(e)}})}
$('download-models').addEventListener('click',()=>download(csv(M.filter(matches).map(({id,...m})=>m)),'pocket_modelos_filtrados.csv'));
$('download-means').addEventListener('click',()=>download(csv(DATA.case_means.filter(matches)),'pocket_medias_por_caso.csv'));
$('download-effects').addEventListener('click',()=>download(csv(effectRows()),'pocket_efectos_pareados.csv'));
$('download-residues').addEventListener('click',()=>download(csv(selectedModels().flatMap(m=>RBM.get(m.id)||[]).map(expandResidue)),'pocket_residuos_del_caso.csv'));
$('download-pockets').addEventListener('click',()=>download(csv(DATA.pockets.filter(r=>r.case_id===S.case&&(S.state==='all'||r.state===S.state))),'pocket_definicion_del_caso.csv'));
$('download-overview').addEventListener('click',()=>downloadSVG('overview-chart','pocket_resumen.svg'));$('download-effect-svg').addEventListener('click',()=>downloadSVG('effect-chart','pocket_efectos.svg'));$('download-rama').addEventListener('click',()=>downloadSVG('rama','pocket_ramachandran.svg'));
render();
</script></body></html>'''
    dest=out/'dashboard_pocket.html';dest.write_text(template.replace('__DATA__',encoded))
    metadata=dict(status='generated',html=str(dest.resolve()),n_models=len(model),n_residue_records=len(residue),n_cases=len(frames['selected_cases']),
                  inputs={name:hashlib.sha256((out/(name+'.csv')).read_bytes()).hexdigest() for name in names},
                  source_manifest_sha256=hashlib.sha256((out/'manifest.json').read_bytes()).hexdigest(),
                  script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),html_sha256=hashlib.sha256(dest.read_bytes()).hexdigest(),
                  offline=True,scientific_metrics_recomputed=False)
    (out/'dashboard_manifest.json').write_text(json.dumps(metadata,indent=2)+'\n')
    print(f'Dashboard local: {dest} ({dest.stat().st_size/1024/1024:.2f} MiB)')
    return dest


def pocket_triplet_metrics(holo,apo,pred,fit_apo,fit_pred):
    """Identical atom support in a single scaffold frame for the two comparisons."""
    from silc_boltz import structures as st
    if len({holo.resname,apo.resname,pred.resname})!=1:raise ValueError('Residuo mutado entre las tres estructuras')
    common=set(a.name for a in st.heavy_atoms(holo))&set(a.name for a in st.heavy_atoms(apo))&set(a.name for a in st.heavy_atoms(pred))
    copies=[]
    for source,fit in [(holo,None),(apo,fit_apo),(pred,fit_pred)]:
        copied=source.copy()
        for name in list(copied.child_dict):
            if name not in common:copied.detach_child(name)
        if fit is not None:
            for atom in copied:atom.coord=np.asarray(atom.coord,float)@fit['rot']+fit['tran']
        copies.append(copied)
    h,a,p=copies;identity={'rot':np.eye(3),'tran':np.zeros(3)}
    return {'apo':pocket_atom_comparison(a,p,identity),'holo':pocket_atom_comparison(h,p,identity),
            'native':pocket_atom_comparison(h,a,identity),'atom_names':sorted(common)}


def pocket_scaffold_frame(holo_chain,apo_chain,pred_chain,pocket):
    """Same CA triplets, outside the pocket, with no reference-dependent refit."""
    from silc_boltz import structures as st
    am,_=pocket_sequence_mapping(holo_chain,apo_chain,require_fit_qc=False)
    pm,_=pocket_sequence_mapping(holo_chain,pred_chain,require_fit_qc=False)
    excluded={r.id for r in pocket};triples=[]
    for h in holo_chain:
        a=am.get(h.id);p=pm.get(h.id)
        if h.id not in excluded and a is not None and p is not None and 'CA' in h and 'CA' in a and 'CA' in p and h.resname==a.resname==p.resname:
            triples.append((h['CA'].coord,a['CA'].coord,p['CA'].coord))
    if len(triples)<30:raise ValueError('Menos de 30 CA comunes fuera del pocket')
    xyz=np.asarray(triples,float);fits=[]
    for k in [1,2]:
        rot,tran=st._kabsch(xyz[:,k],xyz[:,0])
        fits.append(dict(rot=rot,tran=tran,rmsd=float(np.sqrt(np.mean(np.sum((xyz[:,k]@rot+tran-xyz[:,0])**2,axis=1)))),n_ca=len(triples)))
    return am,pm,fits[0],fits[1]


def run_pocket_reference_preference(args):
    import sys,hashlib,subprocess,yaml
    sys.path.insert(0,str(ROOT/'src'));sys.path.insert(0,str(ROOT/'tools/Interactions-search/src'))
    from silc_boltz import structures as st
    out=args.out;out.mkdir(parents=True,exist_ok=True)
    inventory=pd.read_csv(args.pocket_pipeline/'inventory.csv',low_memory=False)
    labels=pd.read_csv(args.pocket_labels/'predictions_labeled.csv',low_memory=False)
    if labels.case_id.str.startswith('RNP_').any():raise ValueError('RNP no pertenece a este analisis')
    if len(set(args.probes))!=len(args.probes):raise ValueError('Sondas repetidas')
    selected_file=out/'selected_cases.csv'
    metadata=inventory.drop_duplicates('case_id')[['case_id','cluster','apo','apo_chain','holo','holo_chain','lig_resname','lig_resseq']].set_index('case_id')
    reference_table=pd.read_csv(args.pocket_pipeline/'crystal_references.csv',low_memory=False)
    unique_ligand_cases=set(reference_table.loc[reference_table.lig_match.isin(['exact','exact_otherchain','remediated','remediated_otherchain']),'case_id'])
    if args.reselect or not selected_file.exists():
        valid=inventory[inventory.conc.eq(1)&inventory.probe.isin(args.probes)&inventory.case_id.isin(unique_ligand_cases)]
        complete=valid.groupby(['case_id','probe','state']).model.apply(lambda v:sorted(v)==[0,1,2,3,4])
        rng=np.random.default_rng(args.seed);used=set();cohorts=[]
        for probe in args.probes:
            sets=[{c for c,p,s in complete[complete].index if p==probe and s==state} for state in ['apo','holo']]
            candidates=sorted(set.intersection(*sets)-used)
            if len(candidates)<args.n_cases:raise ValueError(f'{probe}: solo {len(candidates)} candidatos disjuntos')
            chosen=sorted(rng.choice(candidates,args.n_cases,replace=False));used.update(chosen)
            frame=metadata.loc[chosen].reset_index();frame['probe']=probe;cohorts.append(frame)
        pd.concat(cohorts,ignore_index=True).to_csv(selected_file,index=False)
    cases=pd.read_csv(selected_file,low_memory=False)
    if cases.case_id.duplicated().any() or cases.groupby('probe').size().to_dict()!={p:args.n_cases for p in args.probes}:raise ValueError('La seleccion guardada no coincide con los parametros; usar nueva salida o --reselect')
    if (out/'manifest.json').exists() and not args.reselect:
        previous=json.loads((out/'manifest.json').read_text())
        if previous.get('seed')!=args.seed or previous.get('probes')!=args.probes:raise ValueError('Seleccion incompatible; usar nueva salida o --reselect')
    selected=inventory[inventory.conc.eq(1)].merge(cases[['case_id','probe']],on=['case_id','probe'],validate='many_to_one')
    selected=selected.merge(labels[['group_id','state','model','correct','eligible']],on=['group_id','state','model'],validate='one_to_one')
    if len(selected)!=args.n_cases*len(args.probes)*10:raise ValueError('Cohorte incompleta')
    selected.to_csv(out/'selected_predictions.csv',index=False)
    ids=sorted(set(cases.apo.str.upper())|set(cases.holo.str.upper()))
    pd.DataFrame({'holo':ids}).to_csv(out/'reference_download_index.csv',index=False)
    (out/'reference_download_config.yaml').write_text(yaml.safe_dump(dict(extends=str(ROOT/'config/base.yaml'),results_dir=str(out.resolve()),references_dir=str(args.references.resolve()))))
    missing=[p for p in ids if not (args.references/(p+'.cif')).exists()]
    manifest=dict(mode='each Boltz prediction vs both own-system Apo and Holo crystals',probes=args.probes,copies=[1],n_cases_per_probe=args.n_cases,n_distinct_cases=len(cases),seed=args.seed,pocket_cutoff_A=args.pocket_cutoff,
        selection='independent disjoint cohorts per probe; unique experimental Holo ligand; both input states and five available models; no prior eligibility, success, RMSD or conformational selection',
        alignment='one common scaffold frame; identical CA triplets outside fixed Holo pocket; native Apo and Boltz each fitted to Holo on that mask; no pocket refit',
        comparison='same residues and intersection of heavy atoms in Apo/Holo/Boltz; same angular support for both references; symmetric atom equivalences',
        interpretation='positive preference scores = closer to Holo; negative = closer to Apo; metrics may disagree; near-identical native references limit interpretation',
        status='prepared',n_predictions=len(selected),n_reference_comparisons=2*len(selected),missing_references=missing,
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        inputs={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [args.pocket_pipeline/'inventory.csv',args.pocket_pipeline/'crystal_references.csv',args.pocket_labels/'predictions_labeled.csv',selected_file]})
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    pd.DataFrame({'pdb_id':ids,'available':[(args.references/(p+'.cif')).exists() for p in ids]}).to_csv(out/'reference_coverage.csv',index=False)
    if args.prepare_only:print(f'Preparado: {args.n_cases} casos por sonda; {len(cases)} casos distintos; {len(selected)} predicciones; {2*len(selected)} comparaciones; faltan {len(missing)} referencias. {out}');return
    if missing and args.fetch_references:
        subprocess.run([args.download_python,str(ROOT/'scripts/02_fetch_references.py'),'--config',str(out/'reference_download_config.yaml'),'--index',str(out/'reference_download_index.csv')],check=True)
    missing=[p for p in ids if not (args.references/(p+'.cif')).exists()]
    if missing:raise SystemExit(f'Faltan {len(missing)} referencias experimentales; usar --fetch-references')
    from interactions_search.chi_angles import _CHI_ATOMS
    pd.DataFrame({'pdb_id':ids,'available':True}).to_csv(out/'reference_coverage.csv',index=False)
    residue_rows=[];model_rows=[];comparisons=[];pocket_rows=[];hashes={}
    angle_names=['chi1','chi2','chi3','chi4','chi5','phi','psi']
    metrics=['backbone_rmsd_A','sidechain_rmsd_A']+['delta_'+k+'_deg' for k in angle_names]+['chi1_state_agreement','sidechain_torsion_agreement_40deg']
    agreement_metrics={'chi1_state_agreement','sidechain_torsion_agreement_40deg'}
    for number,case in enumerate(cases.to_dict('records'),1):
        rows=selected[(selected.case_id==case['case_id'])&(selected.probe==case['probe'])]
        try:
            natives={}
            for state in ['apo','holo']:
                path=args.references/(case[state].upper()+'.cif');hashes[str(path)]=hashlib.sha256(path.read_bytes()).hexdigest();natives[state]=st.load_structure(path)
            hc=natives['holo'][case['holo_chain']];ac=natives['apo'][case['apo_chain']]
            lig,_,match=st.find_ligand(natives['holo'],case['lig_resname'],int(case['lig_resseq']),case['holo_chain'],cif_path=args.references/(case['holo'].upper()+'.cif'))
            if match not in ('exact','exact_otherchain','remediated','remediated_otherchain'):raise ValueError('Ligando Holo ambiguo')
            pocket=st.site_residues(hc,st.ligand_xyz(lig),args.pocket_cutoff)
            if not pocket:raise ValueError('Pocket vacio')
            apo_mapping,_=pocket_sequence_mapping(hc,ac,require_fit_qc=False)
            native_angles={('holo',r.id):pocket_residue_angles(hc,r) for r in pocket}
            native_angles.update({('apo',r.id):pocket_residue_angles(ac,apo_mapping[r.id]) for r in pocket if r.id in apo_mapping})
            for h in pocket:
                a=apo_mapping.get(h.id);pocket_rows.append(dict(case_id=case['case_id'],probe=case['probe'],holo_pdb=case['holo'],apo_pdb=case['apo'],holo_chain=hc.id,holo_resseq=h.id[1],holo_icode=h.id[2],holo_resname=h.resname,apo_chain=ac.id,apo_resseq=a.id[1] if a is not None else None,apo_resname=a.resname if a is not None else None))
            for row in rows.to_dict('records'):
                key={k:row[k] for k in ['case_id','probe','state','model','group_id','correct','eligible']}
                key.update(apo_pdb=case['apo'],apo_chain=case['apo_chain'],holo_pdb=case['holo'],holo_chain=case['holo_chain'])
                try:
                    pc=st.protein_chain(st.load_structure(row['pdb_path']));am,pm,fa,fp=pocket_scaffold_frame(hc,ac,pc,pocket);local=[]
                    for h in pocket:
                        a=am.get(h.id);p=pm.get(h.id);record=dict(key,holo_resseq=h.id[1],holo_icode=h.id[2],resname=h.resname)
                        if a is None or p is None or not h.resname==a.resname==p.resname:
                            residue_rows.append(dict(record,status='unmapped_or_mutated'));continue
                        triple=pocket_triplet_metrics(h,a,p,fa,fp)
                        record.update(status='ok',apo_resseq=a.id[1],prediction_resseq=p.id[1],common_atoms=json.dumps(triple['atom_names']),native_backbone_rmsd_A=triple['native']['backbone_rmsd_A'],native_sidechain_rmsd_A=triple['native']['sidechain_rmsd_A'])
                        pred_angles={ref:pocket_residue_angles(pc,p,json.loads(triple[ref]['symmetry_atom_mapping'])) for ref in ['apo','holo']}
                        for ref in ['apo','holo']:
                            for k,v in triple[ref].items():record[k+'_'+ref]=v
                        for angle in angle_names:
                            period=180 if (h.resname,angle) in {('ASP','chi2'),('PHE','chi2'),('TYR','chi2'),('GLU','chi3'),('ARG','chi5')} else 360
                            available=all(np.isfinite(native_angles[ref,h.id][angle]) and np.isfinite(pred_angles[ref][angle]) for ref in ['apo','holo'])
                            for ref in ['apo','holo']:
                                record[angle+'_reference_'+ref]=native_angles[ref,h.id][angle];record[angle+'_prediction_'+ref]=pred_angles[ref][angle]
                                record['delta_'+angle+'_deg_'+ref]=pocket_angle_delta(native_angles[ref,h.id][angle],pred_angles[ref][angle],period) if available else np.nan
                        def bin_chi(value):return int(np.argmin([pocket_angle_delta(value,v) for v in [60,180,-60]]))
                        for ref in ['apo','holo']:
                            d=[record['delta_'+k+'_deg_'+ref] for k in _CHI_ATOMS.get(h.resname,{})]
                            record['sidechain_torsion_agreement_40deg_'+ref]=float(all(v<=40 for v in d)) if d and all(np.isfinite(v) for v in d) else np.nan
                            record['chi1_state_agreement_'+ref]=float(bin_chi(native_angles[ref,h.id]['chi1'])==bin_chi(pred_angles[ref]['chi1'])) if h.resname!='PRO' and np.isfinite(record['delta_chi1_deg_'+ref]) else np.nan
                        for metric in metrics:
                            av=record[metric+'_apo'];hv=record[metric+'_holo'];record['preference_'+metric]=(hv-av if metric in agreement_metrics else av-hv) if np.isfinite(av) and np.isfinite(hv) else np.nan
                        local.append(record);residue_rows.append(record)
                    table=pd.DataFrame(local);result=dict(key,status='ok',n_pocket_expected=len(pocket),n_pocket_matched=len(local),n_scaffold_ca=fp['n_ca'],scaffold_rmsd_apo_to_holo_A=fa['rmsd'],scaffold_rmsd_prediction_to_holo_A=fp['rmsd'])
                    for kind in ['backbone','sidechain']:
                        n=int(table[kind+'_n_atoms_apo'].sum()) if len(table) else 0
                        expected=sum(len([x for x in st.heavy_atoms(h) if (x.name in {'N','CA','C','O'})==(kind=='backbone')]) for h in pocket)
                        result[kind+'_n_atoms']=n;result[kind+'_coverage']=n/expected if expected else np.nan
                        for ref in ['apo','holo']:result[kind+'_rmsd_A_'+ref]=float(np.sqrt(table[kind+'_sse_'+ref].sum()/n)) if n else np.nan
                        result['native_'+kind+'_rmsd_A']=float(np.sqrt(np.sum(table['native_'+kind+'_rmsd_A']**2*table[kind+'_n_atoms_apo'])/n)) if n else np.nan
                    for metric in metrics:
                        if metric not in ['backbone_rmsd_A','sidechain_rmsd_A']:
                            for ref in ['apo','holo']:result[metric+'_'+ref]=table[metric+'_'+ref].mean() if len(table) else np.nan
                        result['n_'+metric]=int(table['preference_'+metric].notna().sum()) if len(table) else 0
                        av=result[metric+'_apo'];hv=result[metric+'_holo'];result['preference_'+metric]=(hv-av if metric in agreement_metrics else av-hv) if np.isfinite(av) and np.isfinite(hv) else np.nan
                    result['normalized_backbone_preference']=result['preference_backbone_rmsd_A']/(result['backbone_rmsd_A_apo']+result['backbone_rmsd_A_holo']) if result['backbone_rmsd_A_apo']+result['backbone_rmsd_A_holo']>0 else np.nan
                    if len(local)<.8*len(pocket) or not result['backbone_coverage']>=.8:result['status']='insufficient_common_coverage'
                    model_rows.append(result)
                    for ref in ['apo','holo']:comparisons.append(dict(key,reference_state=ref,reference_pdb=case[ref],status=result['status'],**{metric:result[metric+'_'+ref] for metric in metrics}))
                except Exception as exc:
                    failed=dict(key,status='error',error=str(exc));model_rows.append(failed)
                    comparisons.extend(dict(failed,reference_state=ref,reference_pdb=case[ref]) for ref in ['apo','holo'])
        except Exception as exc:
            for r in rows.to_dict('records'):
                failed=dict({k:r[k] for k in ['case_id','probe','state','model','group_id','correct']},apo_pdb=case['apo'],apo_chain=case['apo_chain'],holo_pdb=case['holo'],holo_chain=case['holo_chain'],status='reference_error',error=str(exc))
                model_rows.append(failed)
                comparisons.extend(dict(failed,reference_state=ref,reference_pdb=case[ref]) for ref in ['apo','holo'])
        print(f'Preferencia Apo/Holo: {number}/{len(cases)} {case["probe"]} {case["case_id"]}',flush=True)
    f=pd.DataFrame(model_rows);f.to_csv(out/'model_preferences.csv',index=False);pd.DataFrame(residue_rows).to_csv(out/'residue_preferences.csv',index=False)
    pd.DataFrame(comparisons).to_csv(out/'reference_comparisons.csv',index=False);pd.DataFrame(pocket_rows).to_csv(out/'pocket_residues.csv',index=False)
    good=f[f.status.eq('ok')];numeric=[c for c in f if c.startswith(('preference_','native_','normalized_')) or c.endswith(('_A_apo','_A_holo','_deg_apo','_deg_holo'))]
    means=good.groupby(['case_id','probe','state'])[numeric].mean().reset_index() if len(good) else pd.DataFrame()
    means.to_csv(out/'case_preferences.csv',index=False)
    summaries=[];rng=np.random.default_rng(args.seed)
    if len(means):
        for (probe,state),g in means.groupby(['probe','state']):
            for metric in metrics:
                values=g['preference_'+metric].dropna().to_numpy();n=len(values)
                ci=np.quantile(values[rng.integers(0,n,(1000,n))].mean(axis=1),[.025,.975]) if n>=2 else [np.nan,np.nan]
                summaries.append(dict(probe=probe,state=state,metric=metric,n_cases=n,mean_preference=values.mean() if n else np.nan,median_preference=np.median(values) if n else np.nan,ci_low=ci[0],ci_high=ci[1]))
    pd.DataFrame(summaries).to_csv(out/'preference_summary.csv',index=False)
    if len(good):
        for metric in ['backbone_rmsd_A','sidechain_rmsd_A']:
            fig,axes=plt.subplots(len(args.probes),2,figsize=(10,4.2*len(args.probes)),squeeze=False)
            for i,probe in enumerate(args.probes):
                for j,state in enumerate(['apo','holo']):
                    ax=axes[i,j];g=means[(means.probe==probe)&(means.state==state)]
                    g=g[np.isfinite(g[metric+'_apo'])&np.isfinite(g[metric+'_holo'])]
                    if g.empty:
                        ax.text(.5,.5,'Sin comparaciones válidas',ha='center',transform=ax.transAxes);ax.set_title(f'{probe} · entrada {state}');continue
                    x=g[metric+'_apo'];y=g[metric+'_holo'];limit=max(x.max(),y.max(),.1)*1.08
                    ax.scatter(x,y,color='#247c87',s=24);ax.plot([0,limit],[0,limit],'--',color='gray');ax.set(xlabel='RMSD vs cristal Apo (Å)',ylabel='RMSD vs cristal Holo (Å)',title=f'{probe} · entrada {state} · n={len(g)} casos',xlim=(0,limit),ylim=(0,limit));ax.set_aspect('equal');ax.grid(alpha=.15)
            fig.suptitle('Cada punto: media de 5 modelos del caso. Debajo de la diagonal: más cercano a Holo.');fig.tight_layout()
            fig.savefig(out/(metric+'_apo_vs_holo.png'),dpi=180);fig.savefig(out/(metric+'_apo_vs_holo.pdf'));plt.close(fig)
    manifest.update(status='complete' if f.status.eq('ok').all() else 'completed_with_exclusions',missing_references=[],model_status=f.status.value_counts().to_dict(),n_valid_models=len(good),n_reference_comparison_rows=len(comparisons),n_valid_reference_comparisons=2*len(good),reference_sha256=hashes,bootstrap=dict(unit='case means; all five models together',n=1000,seed=args.seed))
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    if good.empty:raise SystemExit('Sin comparaciones validas; revisar model_preferences.csv')
    summarize_pocket_switch(out)
    export_pocket_preference_dashboard(out)
    print('Resultados:',out)


def summarize_pocket_switch(out,bootstrap=1000,seed=20261110):
    """Within-case success/failure association, using saved geometry and fixed support."""
    import hashlib
    out=Path(out);model_path=out/'model_preferences.csv';residue_path=out/'residue_preferences.csv'
    source_hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [model_path,residue_path]}
    model=pd.read_csv(model_path,low_memory=False)
    if model.duplicated(['case_id','probe','state','model']).any():raise ValueError('Modelos repetidos en el contraste pareado')
    metrics=['backbone_rmsd_A','sidechain_rmsd_A']+['delta_'+k+'_deg' for k in ['chi1','chi2','chi3','chi4','chi5','phi','psi']]+['chi1_state_agreement','sidechain_torsion_agreement_40deg']
    agrees={'chi1_state_agreement','sidechain_torsion_agreement_40deg'}
    use=['group_id','state','model','holo_resseq','holo_icode','status','common_atoms']+[m+'_'+r for m in metrics for r in ['apo','holo']]
    residue=pd.read_csv(residue_path,usecols=use,low_memory=False)
    support={}
    for key,g in residue.groupby(['group_id','state','model'],sort=False):
        for metric in metrics:
            comparable=g[g.status.eq('ok')&np.isfinite(g[metric+'_apo'])&np.isfinite(g[metric+'_holo'])]
            atoms=[]
            for row in comparable.to_dict('records'):
                identity=(int(row['holo_resseq']),str(row['holo_icode']).strip() if pd.notna(row['holo_icode']) else '')
                if metric in ['backbone_rmsd_A','sidechain_rmsd_A']:
                    names=tuple(sorted(n for n in json.loads(row['common_atoms']) if (n in {'N','CA','C','O'})==(metric=='backbone_rmsd_A')))
                    if not names:continue
                    atoms.append(identity+(names,))
                else:atoms.append(identity)
            support[key,metric]=(hashlib.sha256(json.dumps(sorted(atoms)).encode()).hexdigest(),len(atoms))
    pairs=[];coverage=[]
    for (case,probe,state),all_rows in model.groupby(['case_id','probe','state'],sort=True):
        rows=all_rows[all_rows.status.eq('ok')&all_rows.correct.isin([True,False])]
        for metric in metrics:
            g=rows[np.isfinite(rows[metric+'_apo'])&np.isfinite(rows[metric+'_holo'])&np.isfinite(rows['preference_'+metric])].copy()
            signatures=[support.get(((r.group_id,r.state,r.model),metric),(None,0)) for r in g.itertuples()]
            nc=int(g.correct.eq(True).sum());ni=int(g.correct.eq(False).sum())
            reason='paired' if nc and ni else 'missing_one_outcome_or_metric'
            if nc and ni and (any(n==0 for s,n in signatures) or len({s for s,n in signatures})!=1):reason='variable_or_missing_support'
            coverage.append(dict(case_id=case,probe=probe,state=state,metric=metric,n_selected_models=len(all_rows),n_valid_models=int(all_rows.status.eq('ok').sum()),n_known_outcome_models=len(rows),n_correct_metric=nc,n_incorrect_metric=ni,status=reason))
            if reason!='paired':continue
            correct=g[g.correct.eq(True)];incorrect=g[g.correct.eq(False)]
            record=dict(case_id=case,probe=probe,state=state,metric=metric,n_correct=nc,n_incorrect=ni,n_supported_residues=signatures[0][1],support_sha256=signatures[0][0],higher_is_better=metric in agrees)
            for ref in ['apo','holo']:
                record[ref+'_correct']=correct[metric+'_'+ref].mean();record[ref+'_incorrect']=incorrect[metric+'_'+ref].mean()
                record['delta_'+ref]=record[ref+'_correct']-record[ref+'_incorrect']
            record['holo_improvement']=record['delta_holo']*(1 if metric in agrees else -1)
            record['preference_correct']=correct['preference_'+metric].mean();record['preference_incorrect']=incorrect['preference_'+metric].mean()
            record['delta_preference']=record['preference_correct']-record['preference_incorrect']
            record['native_backbone_rmsd_A']=g.native_backbone_rmsd_A.mean();record['native_sidechain_rmsd_A']=g.native_sidechain_rmsd_A.mean()
            pairs.append(record)
    pair_frame=pd.DataFrame(pairs);pd.DataFrame(coverage).to_csv(out/'switch_coverage.csv',index=False)
    pair_frame.to_csv(out/'switch_case_pairs.csv',index=False)
    rng=np.random.default_rng(seed);summaries=[]
    if len(pair_frame):
        for (probe,state,metric),g in pair_frame.groupby(['probe','state','metric'],sort=True):
            n=len(g);record=dict(probe=probe,state=state,metric=metric,n_paired_cases=n,n_correct_models=int(g.n_correct.sum()),n_incorrect_models=int(g.n_incorrect.sum()))
            draws=rng.integers(0,n,(bootstrap,n)) if n>=2 else None
            for column in ['holo_correct','holo_incorrect','apo_correct','apo_incorrect','delta_holo','delta_apo','holo_improvement','delta_preference']:
                values=g[column].to_numpy(float);record['mean_'+column]=values.mean()
                ci=np.quantile(values[draws].mean(axis=1),[.025,.975]) if draws is not None else [np.nan,np.nan]
                record[column+'_ci_low']=ci[0];record[column+'_ci_high']=ci[1]
            summaries.append(record)
    summary=pd.DataFrame(summaries);summary.to_csv(out/'switch_summary.csv',index=False)
    labels={'backbone_rmsd_A':'RMSD backbone (Å)','sidechain_rmsd_A':'RMSD cadenas laterales (Å)','delta_phi_deg':'Diferencia φ (°)','delta_psi_deg':'Diferencia ψ (°)','delta_chi1_deg':'Diferencia χ1 (°)','delta_chi2_deg':'Diferencia χ2 (°)','chi1_state_agreement':'Concordancia χ1 (%)','sidechain_torsion_agreement_40deg':'Concordancia torsional (%)'}
    for metric,title in labels.items():
        fig,axes=plt.subplots(2,2,figsize=(10,8),squeeze=False)
        for i,probe in enumerate(sorted(model.probe.unique())):
            if i>=2:break
            for j,state in enumerate(['apo','holo']):
                ax=axes[i,j];g=pair_frame[(pair_frame.probe==probe)&(pair_frame.state==state)&(pair_frame.metric==metric)] if len(pair_frame) else pd.DataFrame()
                scale=100 if metric in agrees else 1
                if len(g):
                    for row in g.itertuples():ax.plot([0,1],[row.holo_incorrect*scale,row.holo_correct*scale],'-o',color='#247f83',alpha=.55,ms=4,lw=1)
                    ax.plot([0,1],[g.holo_incorrect.mean()*scale,g.holo_correct.mean()*scale],'-D',color='#173342',ms=6,lw=2,label='Media entre casos');ax.legend(fontsize=8)
                else:ax.text(.5,.5,'Sin pares comparables',ha='center',transform=ax.transAxes)
                ax.set_xticks([0,1],['Sonda incorrecta','Sonda correcta']);ax.set_ylabel(title);ax.set_title(f'{probe} · entrada {state} · n={len(g)} casos');ax.grid(axis='y',alpha=.15)
        fig.suptitle('Comparación pareada con el cristal Holo\nCada línea une el mismo caso; medias de sus modelos por desenlace.',fontsize=12)
        fig.tight_layout(rect=(0,0,1,.93))
        for ext in ['png','pdf']:fig.savefig(out/f'switch_paired_{metric}.{ext}',dpi=180)
        plt.close(fig)
    manifest=dict(analysis='Within-case association of probe success with Holo similarity and Apo/Holo preference',unit='case; means of models within each outcome; input states and probes separate',bootstrap=bootstrap,seed=seed,
        positive_holo_improvement='closer to Holo, correcting direction for distance vs agreement',positive_delta_preference='greater preference for Holo among correct models',
        support='identical pocket residue/atom or angular support in all included models of each pair; mismatches excluded per metric',
        unknown_labels='excluded, never classified as incorrect',rotamers='operational chi1 and torsional agreement; not backbone-dependent rotamer library',
        causal_claim=False,multiple_testing_correction=False,cluster='case, not protein family',source_sha256=source_hashes,
        n_metric_case_pairs=len(pair_frame),n_case_pairs_per_primary_metric=pair_frame[pair_frame.metric.eq('backbone_rmsd_A')].groupby(['probe','state']).size().to_dict() if len(pair_frame) else {})
    # JSON keys cannot be tuple-valued.
    manifest['n_case_pairs_per_primary_metric']=[dict(probe=p,state=s,n_cases=int(n)) for (p,s),n in manifest['n_case_pairs_per_primary_metric'].items()] if manifest['n_case_pairs_per_primary_metric'] else []
    assert all(hashlib.sha256((out/name).read_bytes()).hexdigest()==sha for name,sha in source_hashes.items())
    (out/'switch_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print('Análisis pareado:',manifest['n_case_pairs_per_primary_metric'],flush=True)
    return pair_frame,summary


def export_pocket_preference_dashboard(out):
    """Dual-reference explorer: the same prediction and support on both axes."""
    import hashlib
    out=Path(out);f=pd.read_csv(out/'model_preferences.csv',low_memory=False)
    manifest=json.loads((out/'manifest.json').read_text())
    data=dict(models=json.loads(f.to_json(orient='records',double_precision=15)),manifest=manifest)
    for field,name in [('switch_pairs','switch_case_pairs'),('switch_summary','switch_summary')]:
        data[field]=json.loads(pd.read_csv(out/(name+'.csv')).to_json(orient='records',double_precision=15)) if (out/(name+'.csv')).exists() and (out/(name+'.csv')).stat().st_size>1 else []
    payload=json.dumps(data,ensure_ascii=False,allow_nan=False,separators=(',',':')).replace('<','\\u003c')
    html=r'''<!doctype html><html lang="es"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Preferencia conformacional · Apo o Holo</title><style>
*{box-sizing:border-box}body{margin:0;background:#f2f6f6;color:#173342;font:14px/1.5 system-ui,sans-serif}header{padding:30px max(20px,calc((100vw - 1280px)/2));background:#173342;color:white}h1{margin:0;font-size:29px}header p{color:#d4e2e6}main{max-width:1320px;margin:auto;padding:22px}.panel{padding:22px;margin:18px 0;border:1px solid #d5e1e4;border-radius:12px;background:white}h2{font-size:19px;margin:0 0 10px}.filters{display:flex;flex-wrap:wrap;gap:15px;align-items:end}label{display:flex;flex-direction:column;gap:5px;font-size:11px;color:#536f7d}select,button{padding:8px 10px;border:1px solid #bccfd5;border-radius:7px;background:white;color:#173342;font:inherit}button{cursor:pointer}.cards{display:grid;grid-template-columns:repeat(4,1fr);gap:14px}.card{background:white;padding:16px;border:1px solid #d5e1e4;border-radius:10px}.card strong{display:block;font-size:27px}.note{font-size:12px;color:#5c7582}.chart{overflow:auto}.chart svg{width:100%;min-width:550px;max-height:520px;display:block}table{border-collapse:collapse;width:100%;white-space:nowrap;font-variant-numeric:tabular-nums}td,th{padding:8px 10px;border-bottom:1px solid #e0e9ec;text-align:right;font-size:12px}th{position:sticky;top:0;background:#eef4f6;font-size:10px}td:first-child,th:first-child{text-align:left}.table-wrap{max-height:520px;overflow:auto}.positive{color:#127f72}.negative{color:#b35b36}.split{display:grid;grid-template-columns:1.1fr 1fr;gap:20px}.tools{display:flex;gap:10px;flex-wrap:wrap;margin:12px 0}details p{max-width:1050px}@media(max-width:850px){.split{grid-template-columns:1fr}.cards{grid-template-columns:repeat(2,1fr)}main{padding:12px}.panel{padding:15px}}@media print{button,select,.filters{display:none}.table-wrap{max-height:none}.split{display:block}}
</style></head><body><header><h1>¿El pocket predicho se parece más a Apo o a Holo?</h1><p id="cohort"></p><p>La misma predicción se compara con los dos cristales de su propio sistema. Se conserva por separado el estado de la secuencia de entrada de Boltz.</p></header><main><section class="panel filters"><label>Sonda<select id="probe"></select></label><label>Entrada Boltz<select id="state"><option value="all">Apo y Holo</option><option value="apo">Apo</option><option value="holo">Holo</option></select></label><label>Sonda colocada<select id="outcome"><option value="all">Correcta e incorrecta</option><option value="true">Correcta</option><option value="false">Incorrecta</option></select></label><label>Métrica<select id="metric"></select></label><label>Cada punto representa<select id="level"><option value="model">Una predicción Boltz</option><option value="case">Media por caso y entrada</option></select></label><label>Escala de RMSD<select id="axis"><option value="auto">Completa</option><option value="2">0–2 Å</option><option value="4">0–4 Å</option></select></label></section><div class="cards" id="cards"></div><section class="panel"><h2 id="comparison-title">RMSD de la predicción: cristal Apo vs. cristal Holo</h2><p class="note" id="guide"></p><div class="chart" id="scatter"></div><p class="note" id="point-help"></p><button id="svg">Descargar SVG</button></section><section class="panel" id="switch-section"><h2>¿El pocket se acerca a Holo cuando la sonda acierta?</h2><p class="note" id="switch-definition"></p><div class="split"><div><h3>Comparación con Holo dentro de cada caso</h3><div class="chart" id="switch-holo"></div></div><div><h3>Cambio en preferencia por Holo al acertar</h3><div class="chart" id="switch-preference"></div></div></div><p class="note" id="switch-counts"></p><div class="table-wrap" id="switch-summary-table"></div><p class="note">Izquierda: cada línea une las medias de los modelos incorrectos y correctos del mismo caso. Verde = etanol; violeta = fenol; discontinua = entrada Apo, continua = entrada Holo. Derecha: correcta − incorrecta en la preferencia por Holo; valores positivos indican mayor preferencia Holo. Segmentos: IC 95 % de 1.000 bootstrap de casos. Si incluyen cero, la dirección no queda resuelta por este contraste.</p><p class="note">Para apoyar acercamiento a Holo deben observarse conjuntamente menor error (o mayor concordancia) frente a Holo y mayor preferencia relativa por Holo. Las dos medidas pueden discrepar. Hay pocos casos con ambos desenlaces: resultado exploratorio, sin interpretación causal ni corrección por múltiples comparaciones. La concordancia χ1 es simplificada, no una biblioteca rotamérica.</p><div class="tools"><button id="switch-pairs-csv">CSV · pares del mismo caso</button><button id="switch-summary-csv">CSV · efectos e intervalos</button></div></section><section class="panel"><h2>Resultados por predicción</h2><div class="tools"><label>Caso para la tabla<select id="case"></select></label><button id="csv">CSV · modelos filtrados</button><a href="residue_preferences.csv" download>Tabla completa de residuos (CSV)</a><a href="preference_summary.csv" download>Resumen e IC por casos (CSV)</a></div><div class="table-wrap"><table><thead><tr><th>Caso</th><th>Sonda</th><th>Entrada</th><th>Modelo</th><th>Interacción</th><th>Contra Apo</th><th>Contra Holo</th><th>Preferencia (+ Holo / − Apo)</th><th>Apo–Holo nativo, RMSD backbone</th><th>Residuos comunes</th><th>Control</th></tr></thead><tbody id="table"></tbody></table></div></section><section class="panel"><h2>Cómo interpretar la comparación</h2><p>Para RMSD y diferencias angulares: <b>preferencia = distancia a Apo − distancia a Holo</b>. Para concordancias: <b>preferencia = concordancia con Holo − concordancia con Apo</b>. En todas las métricas, un valor positivo favorece Holo y uno negativo favorece Apo.</p><p>No se combinan métricas con unidades diferentes en una clasificación única. Backbone, cadenas laterales y torsiones pueden dar preferencias distintas. El resultado es descriptivo: una diferencia pequeña, especialmente si los dos cristales ya son muy similares, no demuestra una preferencia conformacional inequívoca.</p><details><summary>Definición, alineamiento y límites</summary><p class="note">Pocket fijo: residuos a 7 Å del ligando Holo, trasladados por secuencia al cristal Apo y a Boltz. Los dos RMSD usan exactamente la misma intersección de átomos Apo/Holo/Boltz. Las torsiones usan la misma cobertura angular para ambas referencias. Se superponen Apo y Boltz en un único marco Holo mediante los mismos Cα del scaffold fuera del pocket, sin ajustes locales separados. Se requiere identidad ≥90 % y al menos 30 Cα comunes fuera del pocket; no se excluye una estructura por estar lejos de Holo. Cobertura mínima: 80 % de residuos y backbone del pocket.</p><p class="note">Se reutilizan las equivalencias atómicas y las diferencias circulares del script de conformación. La concordancia χ1 es una clasificación simplificada, no una biblioteca de rotámeros dependiente del backbone. Las cohortes por sonda son disjuntas y no permiten atribuir sus diferencias a la química de la sonda sin controlar la composición de casos. La etiqueta correcta significa ≥1 interacción equivalente y no intervino en la selección de casos ni en el ajuste de proteínas.</p></details></section><footer class="note">Dashboard de resumen autocontenido. Para compartir también la tabla detallada por residuo, adjuntar residue_preferences.csv junto al HTML. No incluye RNP.</footer></main><script id="data" type="application/json">__DATA__</script><script>
'use strict';const D=JSON.parse(document.getElementById('data').textContent),M=D.models,$=id=>document.getElementById(id);const META={backbone_rmsd_A:['RMSD backbone','Å',false],sidechain_rmsd_A:['RMSD cadenas laterales','Å',false],delta_chi1_deg:['Diferencia χ1','°',false],delta_chi2_deg:['Diferencia χ2','°',false],delta_chi3_deg:['Diferencia χ3','°',false],delta_chi4_deg:['Diferencia χ4','°',false],delta_chi5_deg:['Diferencia χ5','°',false],delta_phi_deg:['Diferencia φ','°',false],delta_psi_deg:['Diferencia ψ','°',false],chi1_state_agreement:['Concordancia χ1','%',true],sidechain_torsion_agreement_40deg:['Concordancia torsional ≤40°','%',true]};
const esc=s=>String(s??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c])),finite=x=>typeof x==='number'&&Number.isFinite(x),fmt=x=>finite(x)?x.toLocaleString('es-AR',{maximumFractionDigits:3}):'—';const pretty=p=>({ethanol:'Etanol',phenol:'Fenol'}[p]||p);
let metric='backbone_rmsd_A';function filtered(){return M.filter(r=>($('probe').value==='all'||r.probe===$('probe').value)&&($('state').value==='all'||r.state===$('state').value)&&($('outcome').value==='all'||String(r.correct)===$('outcome').value))}function value(v){return finite(v)?v*(META[metric][2]?100:1):null}
function switchRows(){return(D.switch_pairs||[]).filter(r=>r.metric===metric&&($('probe').value==='all'||r.probe===$('probe').value)&&($('state').value==='all'||r.state===$('state').value))}
function switchSummaryRows(){return(D.switch_summary||[]).filter(r=>r.metric===metric&&($('probe').value==='all'||r.probe===$('probe').value)&&($('state').value==='all'||r.state===$('state').value))}
function renderSwitch(){
 $('switch-pairs-csv').disabled=$('outcome').value!=='all';$('switch-summary-csv').disabled=$('outcome').value!=='all';$('switch-summary-table').innerHTML='';
 const paired=switchRows(),summary=switchSummaryRows(),agreement=META[metric][2];
 $('switch-definition').textContent=`Mismo caso, misma sonda y entrada, mismo soporte de residuos/átomos. ${agreement?'Mayor concordancia con Holo indica más semejanza.':'Menor error frente a Holo indica más semejanza.'} Los modelos con etiqueta de interacción desconocida no se convierten en incorrectos.`;
 if($('outcome').value!=='all'){$('switch-holo').innerHTML='Para comparar desenlaces, elegí «Correcta e incorrecta» en el filtro.';$('switch-preference').innerHTML='';$('switch-counts').textContent='';return}
 if(!paired.length){$('switch-holo').innerHTML='Sin casos pareados comparables para esta métrica.';$('switch-preference').innerHTML='';$('switch-counts').textContent='';return}
 const w=570,h=350,l=65,t=24,ph=245,x0=170,x1=400,scale=agreement?100:1,maximum=agreement?100:Math.max(.01,...paired.flatMap(r=>[r.holo_correct,r.holo_incorrect]))*scale*1.12,y=v=>t+ph-v*scale/maximum*ph;
 let svg=`<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${w} ${h}" role="img" aria-label="Cambio frente a Holo al acertar">`;
 for(let i=0;i<=4;i++){let val=maximum*i/4;svg+=`<line x1="${l}" x2="${w-20}" y1="${t+ph-val/maximum*ph}" y2="${t+ph-val/maximum*ph}" stroke="#e2eaed"/><text x="${l-10}" y="${t+ph-val/maximum*ph+4}" text-anchor="end" font-size="10">${fmt(val)}</text>`}
 paired.forEach(r=>{const color=r.probe==='ethanol'?'#167f74':'#805889';svg+=`<g data-case="${esc(r.case_id)}"><title>${esc(r.case_id)} · ${pretty(r.probe)} · entrada ${r.state}\n${r.n_incorrect} modelos incorrectos / ${r.n_correct} correctos\nHolo: ${fmt(r.holo_incorrect*scale)} → ${fmt(r.holo_correct*scale)}</title><line x1="${x0}" x2="${x1}" y1="${y(r.holo_incorrect)}" y2="${y(r.holo_correct)}" stroke="${color}" stroke-opacity=".55" ${r.state==='apo'?'stroke-dasharray="4 3"':''}/><circle cx="${x0}" cy="${y(r.holo_incorrect)}" r="4" fill="white" stroke="${color}"/><circle cx="${x1}" cy="${y(r.holo_correct)}" r="4" fill="${color}"/></g>`});
 svg+=`<text x="${x0}" y="${t+ph+25}" text-anchor="middle" font-size="12">Sonda incorrecta</text><text x="${x1}" y="${t+ph+25}" text-anchor="middle" font-size="12">Sonda correcta</text><text x="12" y="16" font-size="11">${META[metric][1]}</text></svg>`;$('switch-holo').innerHTML=svg;
 let limit=Math.max(.001,...summary.flatMap(r=>[r.mean_delta_preference,r.delta_preference_ci_low,r.delta_preference_ci_high]).filter(finite).map(v=>Math.abs(v*scale)))*1.2;
 const width=630,height=Math.max(200,summary.length*50+60),left=220,right=60,x=v=>left+(v*scale+limit)/(2*limit)*(width-left-right);svg=`<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${width} ${height}" role="img" aria-label="Cambio de preferencia Holo entre correctas e incorrectas"><line x1="${x(0)}" x2="${x(0)}" y1="10" y2="${height-35}" stroke="#80939d" stroke-dasharray="4 4"/>`;
 summary.forEach((r,i)=>{const yy=30+i*50;svg+=`<text x="${left-12}" y="${yy+4}" text-anchor="end" font-size="11">${pretty(r.probe)} · ${r.state} · n=${r.n_paired_cases}</text>`;if(finite(r.delta_preference_ci_low)&&finite(r.delta_preference_ci_high))svg+=`<line x1="${x(r.delta_preference_ci_low)}" x2="${x(r.delta_preference_ci_high)}" y1="${yy}" y2="${yy}" stroke="#557c92" stroke-width="3"/>`;if(finite(r.mean_delta_preference))svg+=`<circle cx="${x(r.mean_delta_preference)}" cy="${yy}" r="5" fill="#173342"><title>Δpreferencia ${fmt(r.mean_delta_preference*scale)}; IC95% ${fmt(r.delta_preference_ci_low===null?null:r.delta_preference_ci_low*scale)} a ${fmt(r.delta_preference_ci_high===null?null:r.delta_preference_ci_high*scale)}</title></circle>`});
 for(const val of [-limit,0,limit])svg+=`<text x="${x(val/scale)}" y="${height-12}" text-anchor="middle" font-size="10">${fmt(val)} ${agreement?'pp':META[metric][1]}</text>`;
 $('switch-preference').innerHTML=svg+'</svg>';
 const unit=agreement?'pp':META[metric][1],show=v=>finite(v)?fmt(v*scale):'—';
 $('switch-summary-table').innerHTML='<table><thead><tr><th>Sonda / entrada</th><th>Casos pareados</th><th>Acercamiento a Holo (+ mejor)</th><th>IC 95 %</th><th>Cambio de preferencia Holo (+ más Holo)</th><th>IC 95 %</th></tr></thead><tbody>'+summary.map(r=>`<tr><td>${pretty(r.probe)} / ${r.state}</td><td>${r.n_paired_cases}</td><td>${show(r.mean_holo_improvement)} ${unit}</td><td>[${show(r.holo_improvement_ci_low)}, ${show(r.holo_improvement_ci_high)}]</td><td>${show(r.mean_delta_preference)} ${unit}</td><td>[${show(r.delta_preference_ci_low)}, ${show(r.delta_preference_ci_high)}]</td></tr>`).join('')+'</tbody></table>';
 $('switch-counts').textContent=summary.map(r=>`${pretty(r.probe)} / entrada ${r.state}: ${r.n_paired_cases} casos (${r.n_correct_models} modelos correctos, ${r.n_incorrect_models} incorrectos)`).join(' · ');
}
function switchCSV(rows,name){const columns=[...new Set(rows.flatMap(Object.keys))],cell=v=>'"'+String(v??'').replace(/"/g,'""')+'"';download('\ufeff'+[columns.map(cell).join(','),...rows.map(r=>columns.map(c=>cell(r[c])).join(','))].join('\r\n'),name,'text/csv;charset=utf-8')}

function render(){metric=$('metric').value;$('comparison-title').textContent=META[metric][0]+': predicción frente a Apo y Holo';let rows=filtered(),good=rows.filter(r=>r.status==='ok'&&finite(r[metric+'_apo'])&&finite(r[metric+'_holo']));$('cards').innerHTML=[['Casos',new Set(rows.map(r=>r.case_id)).size],['Modelos comparables',good.length],['Comparaciones de referencia',2*good.length],['Excluidos o sin métrica',rows.length-good.length]].map(([a,b])=>`<div class="card">${a}<strong>${b}</strong></div>`).join('');
let grouped=new Map();for(const r of good){let key=r.case_id+'|'+r.state;if(!grouped.has(key))grouped.set(key,[]);grouped.get(key).push(r)}let points=[...grouped.values()].map(g=>({case:g[0].case_id,probe:g[0].probe,state:g[0].state,n:g.length,a:g.reduce((s,r)=>s+value(r[metric+'_apo']),0)/g.length,h:g.reduce((s,r)=>s+value(r[metric+'_holo']),0)/g.length}));if($('level').value==='model')points=good.map(r=>({case:r.case_id,probe:r.probe,state:r.state,model:r.model,correct:r.correct,n:1,a:value(r[metric+'_apo']),h:value(r[metric+'_holo'])}));$('point-help').textContent=($('level').value==='model'?'Cada punto es una predicción individual de Boltz. Los cinco modelos de un caso son dependientes; no se interpretan como cinco casos independientes. ':'Cada punto es la media de los modelos filtrados de un caso y estado de entrada. ')+`${points.length} puntos comparables. Pasá el cursor para identificar el caso y seleccioná un punto para abrir su tabla.`;let w=840,h=470,l=75,t=25,size=370,max=Math.max(.1,...points.flatMap(p=>[p.a,p.h]))*1.08;const totalPoints=points.length;$('axis').disabled=META[metric][1]!=='Å';const forced=META[metric][1]==='Å'?Number($('axis').value):NaN;if(forced>0){max=forced;points=points.filter(p=>p.a<=max&&p.h<=max);$('point-help').textContent+=` Escala 0–${max} Å: ${points.length} de ${totalPoints} puntos visibles; ${totalPoints-points.length} fuera de vista.`;}const x=v=>l+v/max*size,y=v=>t+size-v/max*size;let svg=`<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${w} ${h}" role="img" aria-label="Distancia a Apo y Holo"><rect x="${l}" y="${t}" width="${size}" height="${size}" fill="#f7fafb"/><path d="M${x(0)} ${y(0)}L${x(max)} ${y(max)}" stroke="#78909b" stroke-dasharray="4 4"/>`;
for(let i=0;i<=4;i++){let v=max*i/4;svg+=`<text x="${x(v)}" y="${t+size+20}" font-size="10" text-anchor="middle">${fmt(v)}</text><text x="${l-10}" y="${y(v)+4}" text-anchor="end" font-size="10">${fmt(v)}</text>`}for(const p of points){let color=p.probe==='ethanol'?'#167f74':'#805889';svg+=`<circle data-case="${esc(p.case)}" cx="${x(p.a)}" cy="${y(p.h)}" r="${$('level').value==='model'?3.5:5}" fill="${p.state==='apo'?'white':color}" stroke="${color}" stroke-width="1.5"><title>${esc(p.case)} · ${pretty(p.probe)} · entrada ${p.state} · ${p.model!==undefined?'modelo '+p.model:p.n+' modelos'}\nApo ${fmt(p.a)} / Holo ${fmt(p.h)}\n${p.correct===true?'Sonda correcta':p.correct===false?'Sonda incorrecta':''}</title></circle>`}svg+=`<text x="${l+size/2}" y="${h-16}" text-anchor="middle" font-size="12">Contra cristal Apo (${META[metric][1]})</text><text x="15" y="${t+size/2}" transform="rotate(-90 15 ${t+size/2})" text-anchor="middle" font-size="12">Contra cristal Holo (${META[metric][1]})</text><text x="500" y="80" font-size="12">Círculo vacío: entrada Apo</text><text x="500" y="105" font-size="12">Círculo lleno: entrada Holo</text><text x="500" y="145" font-size="12" fill="#167f74">Verde: etanol</text><text x="500" y="170" font-size="12" fill="#805889">Violeta: fenol</text><text x="500" y="210" font-size="12">${points.length} / ${totalPoints} puntos visibles</text></svg>`;$('scatter').innerHTML=points.length?svg:'Sin puntos dentro de la escala o selección actual.';
renderSwitch();$('guide').textContent=META[metric][2]?'Mayor concordancia = más semejanza. Encima de la diagonal: más semejanza con Holo; debajo: más semejanza con Apo.':'Menor distancia = más semejanza. Debajo de la diagonal: más semejanza con Holo; encima: más semejanza con Apo.';
let ids=[...new Set(rows.map(r=>r.case_id))].sort(),old=$('case').value;$('case').innerHTML='<option value="all">Todos los casos</option>'+ids.map(c=>`<option>${esc(c)}</option>`).join('');if(ids.includes(old))$('case').value=old;else $('case').value='all';renderTable()}
function renderTable(){let rows=filtered().filter(r=>$('case').value==='all'||r.case_id===$('case').value);$('table').innerHTML=rows.map(r=>{let p=value(r['preference_'+metric]);return `<tr><td title="${esc(r.case_id)}">${esc(r.case_id.split('_')[0])} · ${esc(r.apo_pdb)} / ${esc(r.holo_pdb)}</td><td>${pretty(r.probe)}</td><td>${esc(r.state)}</td><td>${r.model}</td><td>${r.correct===true?'Correcta':r.correct===false?'Incorrecta':'No evaluable'}</td><td>${fmt(value(r[metric+'_apo']))}</td><td>${fmt(value(r[metric+'_holo']))}</td><td class="${finite(p)&&p>0?'positive':'negative'}">${fmt(p)}${META[metric][2]?' pp':''}</td><td>${fmt(r.native_backbone_rmsd_A)} Å</td><td>${r.n_pocket_matched??'—'}/${r.n_pocket_expected??'—'}</td><td>${esc(r.status)}</td></tr>`}).join('')}
function download(content,name,type){let a=document.createElement('a'),url=URL.createObjectURL(new Blob([content],{type}));a.href=url;a.download=name;a.click();setTimeout(()=>URL.revokeObjectURL(url),1000)}$('csv').onclick=()=>{let rows=filtered().filter(r=>$('case').value==='all'||r.case_id===$('case').value),cols=[...new Set(rows.flatMap(Object.keys))],cell=v=>'"'+String(v??'').replace(/"/g,'""')+'"';download('\ufeff'+[cols.map(cell).join(','),...rows.map(r=>cols.map(c=>cell(r[c])).join(','))].join('\r\n'),'preferencia_apo_holo.csv','text/csv;charset=utf-8')};$('svg').onclick=()=>{let s=$('scatter').querySelector('svg');if(s)download(s.outerHTML,'apo_vs_holo.svg','image/svg+xml;charset=utf-8')};
$('switch-pairs-csv').onclick=()=>switchCSV(switchRows(),'switch_pares_filtrados.csv');$('switch-summary-csv').onclick=()=>switchCSV(switchSummaryRows(),'switch_resumen_filtrado.csv');
$('probe').innerHTML='<option value="all">Todas</option>'+D.manifest.probes.map(p=>`<option value="${p}">${pretty(p)}</option>`).join('');$('metric').innerHTML=Object.entries(META).map(([k,v])=>`<option value="${k}">${v[0]} (${v[1]})</option>`).join('');for(const id of ['probe','state','outcome','metric','level','axis'])$(id).onchange=render;for(const chart of ['scatter','switch-holo'])$(chart).onclick=e=>{const target=e.target.closest('[data-case]');if(target){$('case').value=target.dataset.case;renderTable()}};$('case').onchange=renderTable;$('cohort').textContent=`${D.manifest.n_cases_per_probe} casos por sonda, ${D.manifest.n_distinct_cases} casos distintos. Sondas ×1; ambas entradas Boltz y cinco modelos por caso. Cohortes seleccionadas sin mirar el acierto ni el RMSD previo a Holo.`;render();
</script></body></html>'''.replace('__DATA__',payload)
    path=out/'dashboard_preference.html';path.write_text(html)
    valid=f[f.status.eq('ok')]
    for metric,part in [('backbone_rmsd_A','backbone'),('sidechain_rmsd_A','sidechains')]:
        paired=valid[np.isfinite(valid[metric+'_apo'])&np.isfinite(valid[metric+'_holo'])]
        if paired.empty:continue
        limit=max(paired[metric+'_apo'].max(),paired[metric+'_holo'].max(),.1)*1.08
        fig,axes=plt.subplots(len(manifest['probes']),2,figsize=(10,4.5*len(manifest['probes'])),squeeze=False)
        for i,probe in enumerate(manifest['probes']):
            for j,state in enumerate(['apo','holo']):
                ax=axes[i,j];g=paired[(paired.probe==probe)&(paired.state==state)]
                color='#167f74' if probe=='ethanol' else '#805889'
                ax.fill([0,limit,limit],[0,0,limit],color='#127f72',alpha=.045)
                ax.fill([0,0,limit],[0,limit,limit],color='#b65a31',alpha=.045)
                ax.scatter(g[metric+'_apo'],g[metric+'_holo'],s=22,facecolors='none' if state=='apo' else color,edgecolors=color,alpha=.65)
                ax.plot([0,limit],[0,limit],'--',color='#607582',lw=1)
                ax.set(xlim=(0,limit),ylim=(0,limit),xlabel='RMSD predicción vs cristal Apo (Å)',ylabel='RMSD predicción vs cristal Holo (Å)',title=f'{probe} · entrada {state} · {len(g)} modelos')
                ax.set_aspect('equal');ax.grid(alpha=.15)
        fig.suptitle(f'RMSD del pocket · {part}\nDebajo de la diagonal: más cercano a Holo; encima: más cercano a Apo',fontsize=12)
        fig.text(.5,.01,'Cada punto es una predicción; los cinco modelos del mismo caso son dependientes.',ha='center',fontsize=9)
        fig.tight_layout(rect=(0,.035,1,.94))
        for ext in ['png','pdf']:fig.savefig(out/f'rmsd_predictions_vs_apo_holo_{part}.{ext}',dpi=190)
        plt.close(fig)
    (out/'dashboard_manifest.json').write_text(json.dumps(dict(html_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),source_sha256=hashlib.sha256((out/'model_preferences.csv').read_bytes()).hexdigest(),n_models=len(f),scientific_results_modified=False),indent=2)+'\n')
    return path


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path,default=ROOT/'results_ensemble_consistency')
    ap.add_argument('--summarize-existing',action='store_true',help='Reagrupar resultados geometricos ya calculados')
    ap.add_argument('--pocket-conformation',action='store_true')
    ap.add_argument('--all-cases',action='store_true',help='Todos los modelos x1 de las sondas elegidas, contra su propio cristal; sin muestreo ni filtros de acierto')
    ap.add_argument('--reference-target',choices=['own','holo'],default='own',help='Referencia del pocket: cristal de su estado (own) o siempre Holo del mismo sistema (holo)')
    ap.add_argument('--pocket-diagonal-summary',action='store_true',help='Añade ángulos cristal/Boltz y distancias internas del pocket como suplemento')
    ap.add_argument('--pocket-switch-summary',action='store_true',help='Comparacion pareada de aciertos y errores con geometria ya calculada')
    ap.add_argument('--pocket-reference-preference',action='store_true',help='Cohortes disjuntas por sonda; cada modelo contra ambas referencias Apo y Holo')
    ap.add_argument('--pocket-preference-dashboard-only',action='store_true',help='Redibuja el dashboard de preferencia Apo/Holo sin recalcular geometria')
    ap.add_argument('--pocket-dashboard-only',action='store_true',help='HTML autocontenido de los resultados existentes; no recalcula geometria')
    ap.add_argument('--pocket-pipeline',type=Path,default=ROOT/'results_apo_holo_interaction_pipeline')
    ap.add_argument('--pocket-labels',type=Path,default=ROOT/'results_confidence_interactions')
    ap.add_argument('--probes',nargs='+',default=['ethanol','phenol'])
    ap.add_argument('--n-cases',type=int,default=30)
    ap.add_argument('--seed',type=int,default=20261110)
    ap.add_argument('--pocket-cutoff',type=float,default=7.)
    ap.add_argument('--references',type=Path,default=ROOT/'data/references/holo')
    ap.add_argument('--prepare-only',action='store_true')
    ap.add_argument('--fetch-references',action='store_true')
    ap.add_argument('--download-python',default=sys.executable)
    ap.add_argument('--reselect',action='store_true')
    args=ap.parse_args()
    if args.all_cases and not args.pocket_conformation:ap.error('--all-cases requiere --pocket-conformation')
    if args.reference_target!='own' and not (args.pocket_conformation and args.all_cases):ap.error('--reference-target holo requiere --pocket-conformation --all-cases')
    if args.pocket_diagonal_summary:
        if args.out==ROOT/'results_ensemble_consistency':args.out=ROOT/'results_all_ethanol_phenol_x1_vs_holo'
        summarize_pocket_diagonals(args);export_pocket_dashboard(args.out);return
    if args.pocket_switch_summary:
        if args.out==ROOT/'results_ensemble_consistency':args.out=ROOT/'results_pocket_apo_holo_preference'
        summarize_pocket_switch(args.out);export_pocket_preference_dashboard(args.out);return
    if args.pocket_preference_dashboard_only:
        if args.out==ROOT/'results_ensemble_consistency':args.out=ROOT/'results_pocket_apo_holo_preference'
        export_pocket_preference_dashboard(args.out);return
    if args.pocket_reference_preference:
        if args.out==ROOT/'results_ensemble_consistency':args.out=ROOT/'results_pocket_apo_holo_preference'
        if args.n_cases<1 or args.pocket_cutoff<=0:ap.error('n-cases y pocket-cutoff deben ser positivos')
        run_pocket_reference_preference(args);return
    if args.pocket_dashboard_only:
        if args.out==ROOT/'results_ensemble_consistency':args.out=ROOT/'results_apo_holo_pocket_conformation'
        export_pocket_dashboard(args.out);return
    if args.pocket_conformation:
        if args.out==ROOT/'results_ensemble_consistency':args.out=ROOT/('results_all_ethanol_phenol_x1_vs_holo' if args.reference_target=='holo' else 'results_all_ethanol_phenol_x1_conformation' if args.all_cases else 'results_apo_holo_pocket_conformation')
        if args.n_cases<1 or args.pocket_cutoff<=0:ap.error('n-cases y pocket-cutoff deben ser positivos')
        run_pocket_conformation(args);return
    args.out.mkdir(parents=True,exist_ok=True)
    if args.summarize_existing:
        runs=pd.read_csv(args.out/'runs.csv')
        coverage=json.loads((args.out/'manifest.json').read_text())['coverage']
        summarize(runs,coverage,args.out)
        return
    runrows,pairrows,copyrows,coverage,templates=[],[],[],[],{}
    for state in ['apo','holo']:
        data,qc,manifest,sites=audit.load(state)
        atoms=pd.read_csv(ROOT/f'results_{state}/probe_atoms.csv.gz')
        index=pd.read_csv(ROOT/f'results_{state}/index.csv')
        for probe,g in index.groupby('probe'):
            if probe not in templates:
                templates[probe]=symmetry_template(ROOT/g.iloc[0].pdb_path)
        by_atoms={r:a for r,a in atoms.groupby('run',sort=False)}
        all_runs=pd.read_csv(ROOT/f'results_{state}/probe_runs.csv')
        eligible=0
        for run,g in data.groupby('run',sort=True):
            counts=g.groupby('model').size()
            if set(counts.index)!=set(range(5)) or not counts.eq(g.conc.iloc[0]).all():
                continue
            eligible+=1
            meta=dict(set=state,run=run,case_id=g.case_id.iloc[0],probe=g.probe.iloc[0],conc=int(g.conc.iloc[0]))
            rr,pp,cc=evaluate_run(g,by_atoms[run],*templates[meta['probe']],thresholds=[1,2,3])
            runrows.extend(dict(meta,**r) for r in rr)
            pairrows.extend(dict(meta,**p) for p in pp)
            copyrows.extend(dict(c,set=state) for c in cc)
        coverage.append(dict(set=state,n_runs_measured=all_runs.run.nunique(), n_runs_five_complete_qc=eligible,
                             n_runs_excluded=all_runs.run.nunique()-eligible, source_manifest=manifest))
        print(state,eligible,'corridas con cinco modelos completos y QC',flush=True)
    runs,pairs,copies=map(pd.DataFrame,[runrows,pairrows,copyrows])
    runs.to_csv(args.out/'runs.csv',index=False)
    pairs.to_csv(args.out/'model_pairs.csv.gz',index=False)
    copies.to_csv(args.out/'copies.csv.gz',index=False)
    (args.out/'manifest.json').write_text(json.dumps(dict(coverage=coverage,
        symmetry_counts={k:len(v[1]) for k,v in templates.items()}, thresholds_A=[1,2,3]),indent=2)+'\n')
    summarize(runs,coverage,args.out)


def summarize(runs,coverage,out):
    for _,g in runs.groupby(['set','run']):
        assert g.probe.nunique()==1 and g.case_id.nunique()==1 and g.conc.nunique()==1
    manifest_path=out/'manifest.json'
    if manifest_path.exists():
        manifest=json.loads(manifest_path.read_text())
        manifest.update(analysis_groups=['set','probe','conc'],pooled_probes=False)
        manifest_path.write_text(json.dumps(manifest,indent=2)+'\n')
    summary=[]
    rng=np.random.default_rng(20261030)
    for (state,probe,conc,threshold),g in runs.groupby(['set','probe','conc','cluster_threshold_A']):
        for support in [0,3,4,5]:
            sub=g if support==0 else g[g.consensus_support_models.ge(support)]
            for cut in [2,4]:
                for strategy in ['consensus','top_global_local','top_local','oracle_any','oracle_model0','random_expected']:
                    y=sub[f'{strategy}_hit_{cut}A']
                    lo,hi=audit.cluster_ci(sub,y,1000,rng)
                    summary.append(dict(set=state,probe=probe,conc=int(conc),cluster_threshold_A=threshold,
                                        min_support_models=support,cutoff_A=cut,strategy=strategy,n_runs=len(sub),
                                        n_cases=sub.case_id.nunique(),hit_rate=y.mean(),ci_low=lo,ci_high=hi,
                                        median_pair_rmsd_A=sub.mean_matched_pose_rmsd_A.median()))
    pd.DataFrame(summary).to_csv(out/'summary.csv',index=False)
    render_by_probe(runs,pd.DataFrame(summary),coverage,out)


def render_by_probe(runs,summary,coverage,out):
    links=['# Analisis separado por sonda','','Cada comparacion usa un unico caso, sonda, estado Apo/Holo y numero de copias. Las tasas, IC, filtros y figuras se calculan por sonda. No se calculan promedios de acierto entre sondas.','']
    confidence_tables,support_tables=[],[]
    for probe,g in runs.groupby('probe'):
        folder=out/'by_probe'/probe
        folder.mkdir(parents=True,exist_ok=True)
        subsummary=summary[summary.probe.eq(probe)]
        subcoverage=[]
        for c in coverage:
            measured=pd.read_csv(ROOT/f'results_{c["set"]}/probe_runs.csv')
            total=measured[measured.probe.eq(probe)].run.nunique()
            eligible=g[g['set'].eq(c['set'])].run.nunique()
            subcoverage.append(dict(c,n_runs_measured=total,n_runs_five_complete_qc=eligible,n_runs_excluded=total-eligible))
        write_report(g,subsummary,subcoverage,folder)
        confidence_support(g,folder)
        plot(g,folder)
        subsummary.to_csv(folder/'summary.csv',index=False)
        confidence_tables.append(pd.read_csv(folder/'confidence_support.csv'))
        support_tables.append(pd.read_csv(folder/'support_rates.csv'))
        links.append(f'- [{probe}](by_probe/{probe}/informe.md)')
    pd.concat(confidence_tables,ignore_index=True).to_csv(out/'confidence_support.csv',index=False)
    pd.concat(support_tables,ignore_index=True).to_csv(out/'support_rates.csv',index=False)
    links+=['','Los CSV conjuntos conservan la columna probe; cada fila de resumen pertenece a una unica sonda. runs.csv, copies.csv.gz y model_pairs.csv.gz contienen observaciones individuales, sin mezclar identidades.','',
            'Se usan las mediciones guardadas del paso 3 (27/10/2026). Los porcentajes agrupados entre sondas del informe anterior quedan sustituidos por estos informes separados.','']
    (out/'informe.md').write_text('\n'.join(links))
    (out/'consenso_vs_acierto.png').unlink(missing_ok=True)


def confidence_support(runs,out):
    """Fiabilidad al exigir simultaneamente confianza local y repetibilidad."""
    assert runs.probe.nunique()==1, 'No mezclar sondas'
    probe=runs.probe.iloc[0]
    rows=[]
    rng=np.random.default_rng(20261030)
    for (state,conc),g in runs[runs.cluster_threshold_A.eq(2)].groupby(['set','conc']):
        for support in [0,4,5]:
            for plddt in [0,70,90]:
                selected=g[g.consensus_support_models.ge(support)&g.consensus_plddt.ge(plddt)]
                y=selected.consensus_hit_2A
                lo,hi=audit.cluster_ci(selected,y,1000,rng)
                rows.append(dict(set=state,probe=probe,conc=conc,min_support_models=support,min_plddt=plddt,
                                 n_available=len(g),n_selected=len(selected),n_cases=selected.case_id.nunique(),
                                 coverage=len(selected)/len(g),hit_rate=y.mean(),ci_low=lo,ci_high=hi))
    result=pd.DataFrame(rows)
    result.to_csv(out/'confidence_support.csv',index=False)
    lines=['','## Combinar confianza local y repetibilidad','',
        'Comparacion descriptiva sobre el representante del consenso (RMSD 2 A). Se muestra precision para cercania <= 2 A y n de corridas seleccionadas. Los umbrales son ilustrativos, sin optimizacion ni validacion externa. Hay que considerar simultaneamente precision y cobertura; una precision alta con pocas corridas no prueba una regla general.','',
        '| Set | Copias | Sin filtro | pLDDT >= 70 | Soporte >= 4/5 | Ambos |',
        '|---|---:|---:|---:|---:|---:|']
    for (state,conc),g in result.groupby(['set','conc']):
        v=g.set_index(['min_support_models','min_plddt'])
        cells=[f'{100*v.loc[k,"hit_rate"]:.1f}% ({int(v.loc[k,"n_selected"])})' for k in [(0,0),(0,70),(4,0),(4,70)]]
        lines.append(f'| {state.capitalize()} | x{conc} | '+' | '.join(cells)+' |')
    lines+=['','confidence_support.csv incluye tambien pLDDT >= 90, soporte 5/5, cobertura e IC por bootstrap de casos.','']
    with (out/'informe.md').open('a') as handle:
        handle.write('\n'.join(lines))


def plot(runs,out):
    assert runs.probe.nunique()==1, 'No mezclar sondas'
    probe=runs.probe.iloc[0]
    fig,axes=plt.subplots(1,3,figsize=(12,4),sharey=True)
    g=runs[runs.cluster_threshold_A.eq(2)]
    rng=np.random.default_rng(20261030)
    rate_rows=[]
    for ax,conc in zip(axes,[1,3,5]):
        for state,color in [('apo','#c65829'),('holo','#216bb1')]:
            sub=g[(g['set']==state)&g.conc.eq(conc)]
            t=sub.groupby('consensus_support_models').consensus_hit_2A.agg(['mean','size'])
            intervals=[]
            for support in t.index:
                selected=sub[sub.consensus_support_models.eq(support)]
                lo,hi=audit.cluster_ci(selected,selected.consensus_hit_2A,1000,rng)
                intervals.append([lo,hi])
                rate_rows.append(dict(set=state,probe=probe,conc=conc,support_models=int(support),n_runs=len(selected),
                                      n_cases=selected.case_id.nunique(),hit_rate=selected.consensus_hit_2A.mean(),
                                      ci_low=lo,ci_high=hi))
            intervals=np.array(intervals)*100
            y=t['mean'].to_numpy()*100
            errors=np.vstack([y-intervals[:,0],intervals[:,1]-y])
            ax.errorbar(t.index+(-.05 if state=='apo' else .05),y,yerr=errors,
                        fmt='o',capsize=3,label=state.capitalize(),color=color)
            for x,y,n in zip(t.index,t['mean']*100,t['size']):
                ax.annotate(str(n),(x,y),xytext=(0,10 if state=='holo' else -13),textcoords='offset points',ha='center',fontsize=7,color=color)
        ax.set_title(f'x{conc}');ax.set_xticks(range(1,6));ax.set_ylim(-5,105);ax.grid(alpha=.2);ax.legend()
        ax.set_xlabel('Modelos distintos en el cluster elegido (de 5)')
    axes[0].set_ylabel('Posicion de consenso a <= 2 A del ligando (%)')
    fig.suptitle(probe+' — Repetibilidad frente a localizacion experimental\nClusters RMSD <= 2 A; IC 95% por casos; numeros = corridas')
    fig.tight_layout();fig.savefig(out/'consenso_vs_acierto.png',dpi=180);plt.close(fig)
    pd.DataFrame(rate_rows).to_csv(out/'support_rates.csv',index=False)


def write_report(runs,summary,coverage,out):
    assert runs.probe.nunique()==1 and summary.probe.nunique()==1, 'No mezclar sondas'
    probe=runs.probe.iloc[0]
    lines=[f'# {probe}: repetibilidad de las cinco predicciones de Boltz','','Todas las comparaciones de este informe corresponden exclusivamente a esta sonda.','',
        'Analisis complementario de la foto del paso 3: solo corridas con modelos 0-4 completos, igual numero de copias y QC en los cinco. Esta seleccion puede favorecer casos faciles; no comparar sus porcentajes directamente con el informe anterior sin igualar el universo.','',
        '## Como se comparan','',
        'Los atomos ya estan en el marco del cristal tras superponer la proteina. No se realinean las sondas entre si: eso ocultaria desplazamientos. RMSD pesado corregido por simetrias de las ocho sondas (elementos y conectividad del PDB). Para comparar los conjuntos de copias de dos modelos se usa asignacion optima de costo RMSD (Hungarian): B no tiene por que corresponder a B. Se guardan los 10 pares de modelos por corrida.','',
        'Se agrupan las 5 x k poses con complete linkage: todos los pares de un cluster deben estar a <= umbral de RMSD (1, 2 y 3 A). El soporte cuenta modelos distintos, no copias: cinco copias del mismo modelo aportan un voto. Se elige el cluster con mas modelos; los empates se resuelven por pLDDT medio con igual peso por modelo. Su representante es un medoide real que minimiza la distancia a cada modelo; los empates usan pLDDT y orden determinista. No se usa la distancia al ligando para seleccionar.','',
        'Este consenso mide repetibilidad de salidas de Boltz, no probabilidad termodinamica, afinidad, tiempo de residencia ni validacion experimental. Los cinco archivos no demuestran cinco entrenamientos independientes o cinco semillas independientes.','',
        'El cristal contiene un ligando que puede ser distinto de la sonda y no define una pose nativa unica para esta. Por tanto, lejos del ligando significa desacuerdo con el sitio objetivo de este benchmark, no demostracion de que la sonda no pueda unirse en otro sitio. Validar una pose exacta de sonda requeriria una referencia experimental de esa sonda o un mapeo quimico justificable.','',
        '## Comparacion de estrategias','',
        'Acierto: distancia minima sonda-ligando <= 2 A. Consenso: representante del cluster mas respaldado con umbral RMSD 2 A. Top global/local: modelo con mayor confidence_score y su copia con mayor pLDDT. Top local: mayor pLDDT entre todas las copias de los cinco modelos. Oraculo: mejor copia consultando el cristal, solo techo retrospectivo.','',
        '| Set | Copias | Corridas | Top global/local | Top local | Consenso | Oraculo 5 modelos |',
        '|---|---:|---:|---:|---:|---:|---:|']
    s=summary[(summary.cluster_threshold_A==2)&summary.min_support_models.eq(0)&summary.cutoff_A.eq(2)]
    for (state,conc),g in s.groupby(['set','conc']):
        v=g.set_index('strategy')
        lines.append(f'| {state.capitalize()} | x{conc} | {int(v.iloc[0].n_runs)} | '+' | '.join(f'{100*v.loc[m,"hit_rate"]:.1f}%' for m in ['top_global_local','top_local','consensus','oracle_any'])+' |')
    lines+=['','## Cuando las cinco predicciones repiten una posicion','',
        '| Set | Copias | Corridas con soporte 5/5 | Consenso cerca del ligando | Consenso lejos (>2 A) |',
        '|---|---:|---:|---:|---:|']
    s=summary[(summary.cluster_threshold_A==2)&summary.min_support_models.eq(5)&summary.cutoff_A.eq(2)&summary.strategy.eq('consensus')]
    for r in s.itertuples():
        lines.append(f'| {r.set.capitalize()} | x{r.conc} | {r.n_runs} | {100*r.hit_rate:.1f}% | {100*(1-r.hit_rate):.1f}% |')
    lines+=['','## Que aportan los papers disponibles','',
        '- [Arcon et al., 2017: Molecular Dynamics in Mixed Solvents Reveals Protein-Ligand Interactions, Improves Docking, and Allows Accurate Binding Free Energy Predictions]: agrupa posiciones de grupos de sonda; limita a una contribucion por snapshot y compara grupos compatibles con interacciones cristalograficas a <1.5 A. Esto respalda complementar el RMSD de molecula completa con recurrencia de grupos funcionales y precision/cobertura de interacciones, como en el paso 7. Adaptacion propuesta: un voto por prediccion. Los umbrales de abundancia respecto del solvente y las energias libres de MD no se trasladan a cinco salidas de Boltz.','',
        '- [Arcon et al., 2019: Cosolvent-Based Protein Pharmacophore for Ligand Enrichment in Virtual Screening]: incluye agrupamiento de poses de docking por RMSD pesado 2 A y considera poblacion y energia para elegir resultados. Aqui se adapta la idea de repetibilidad con pLDDT para desempatar, sin equiparar pLDDT con energia.','',
        '- [Boltz-1, seccion 4](https://gcorso.github.io/assets/boltz1.pdf): compara top-1 por confianza con best/oracle de cinco muestras. Los L-RMSD del paper comparan el mismo ligando; no son equivalentes a la distancia minima sonda-ligando de este repositorio.','',
        '- [Documentacion oficial Boltz](https://github.com/jwohlwend/boltz/blob/main/docs/prediction.md): archivos ordenados por confidence_score. En todos los grupos de cinco de los CSV originales, model0 tiene el mayor score; model0 no es una muestra aleatoria. El audit anterior usaba model0 como salida principal; aqui se compara con las otras cuatro.','',
        '- [PoseBusters](https://pmc.ncbi.nlm.nih.gov/articles/PMC10901501/): controles de quimica, geometria y choques complementan la proximidad/RMSD. No se ejecutaron esos controles en este paso.','',
        '## Comprobaciones adicionales recomendadas','',
        '1. Repetibilidad por grupo funcional: orientaciones diferentes pueden conservar el OH o cambiarlo aunque el centroide molecular no se mueva. Medir soporte por grupo quimico y direccion de enlaces de H/anillos, no solo de molecula completa.','2. Contactos e interacciones receptor-sonda: similitud de residuos contactados (Jaccard) y precision/recall de interacciones con mismos residuos y tipos; no solo cercania a un atomo del ligando.','3. Scores de interfaz por copia: pair_chains_iptm y PAE/PDE sonda-receptor, manteniendo direccion y el mismo vecindario cuando se comparan modelos. La PAE local actual usa vecinos de la propia pose: una sonda lejos del sitio objetivo puede tener confianza alta en otro sitio.','4. Ranking dentro de cada corrida: acierto top1 frente a oraculo, y si confianza local y soporte predicen cual pose acierta. Una AUC conjunta entre proteinas no sustituye este analisis.','5. Plausibilidad: choques con receptor y entre sondas, enlaces/angulos, planitud de anillos y protonacion; usar geometria o PoseBusters con identidad quimica valida.','6. Robustez: mas semillas/corridas independientes y controles de entradas, MSA y potenciales cuando se conozca como se generaron estas corridas. No llamar estabilidad dinamica a la repetibilidad estatica.','7. Validacion: actualizar pasos 01-03, comparar Apo/Holo y x1/x3/x5 en pares comunes, usar bootstrap por caso y validar cualquier combinacion confianza+soporte dejando fuera familias/proteinas completas. Para calibrar probabilidades, definir el evento y estimar P(acierto|scores, soporte) con predicciones fuera de muestra.','',
        '## Cobertura y archivos','']
    for c in coverage:
        lines.append(f'- {c["set"]}: {c["n_runs_five_complete_qc"]}/{c["n_runs_measured"]} corridas con cinco modelos completos y QC. No se incorporan las nuevas corridas aun sin medicion del paso 3.')
    lines+=['','runs.csv: corrida por umbral. model_pairs.csv.gz: asignacion entre modelos. copies.csv.gz: cluster y soporte por copia a 2 A. summary.csv: tasas e IC por bootstrap de casos completos (1000), incluida sensibilidad de umbrales. Los IC con pocos casos pueden ser imprecisos o degenerados.','',
        'Las cifras son exploratorias; cinco muestras dan soporte muy discreto. Coordenadas del paso 3 redondeadas a 0.001 A. Alineamiento global de nucleo CA: un ajuste local al bolsillo es una sensibilidad pendiente; un ajuste local distinto puede modificar los RMSD. Ninguna de estas mediciones prueba que las sondas sean ligandos experimentales.','',
        'Reproducir: `python scripts/09_ensemble_consistency.py`.','']
    (out/'informe.md').write_text('\n'.join(lines))


if __name__=='__main__':
    main()
