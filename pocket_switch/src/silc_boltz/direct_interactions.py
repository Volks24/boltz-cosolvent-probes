"""Adaptador de Interactions-search para lotes; conserva sus detectores y filtros.

Extrae el nucleo de analyze_pair y evita graficos, pockets, chi, archivos auxiliares
por par y recalculo del parseo del mismo receptor. No cambia criterios quimicos.
"""
import ast
from functools import lru_cache
import inspect
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'tools/Interactions-search/src'))
from Bio.PDB import PDBParser
from interactions_search import pipeline as pipeline
from interactions_search.geometry import center_of_mass,get_aromatic_coord


@lru_cache(maxsize=3)
def cached_receptor(path):
    return PDBParser(QUIET=True).get_structure('pdb',str(path))


def active_site_fast(structure,center,chain,radius,ligand):
    cols=['Serial','Pos','Residue','Atom','X','Y','Z','CM X','CM Y','CM Z']
    rows=[]
    for res in structure[0][chain]:
        cm=list(center_of_mass(res))
        if np.linalg.norm(np.array(center)-cm)>=radius or res.resname in ('HOH',ligand):
            continue
        for atom in res:
            rows.append([atom.serial_number,res.id[1],res.resname,atom.name,
                         *[round(float(x),3) for x in atom.coord],*[round(float(x),3) for x in cm]])
    return pd.DataFrame(rows,columns=cols)


def receptor_points_fast(acceptors,donors,site):
    cols=['Type','Pos','Residue','Atom','X','Y','Z']
    rows=[]
    records=list(site.itertuples(index=False,name=None))
    for kind,definitions in [('Aceptor',acceptors),('Dador',donors)]:
        for r in records:
            if r[3] in definitions.get(r[2],[]):
                rows.append([kind,r[1],r[2],r[3],*r[4:7]])
    # Mismo orden que el primer atomo de cada residuo en el algoritmo original.
    for pos,g in site.groupby('Pos',sort=False):
        name=g.Residue.iloc[0]
        if name in ('TYR','PHE','TRP'):
            xyz=get_aromatic_coord(name,g)
            if np.isfinite(xyz).all():
                rows.append(['aromatic',pos,name,'center',*xyz])
    return pd.DataFrame(rows,columns=cols)


def build_core(fast=True):
    """Compila las mismas instrucciones de deteccion/validacion de analyze_pair."""
    tree=ast.parse(inspect.getsource(pipeline.analyze_pair.__wrapped__))
    fun=tree.body[0];fun.decorator_list=[];fun.name='compute_pair'
    body=[]
    for stmt in fun.body:
        # El primer CSV marca el fin del nucleo. No se ejecuta la salida accesoria.
        if isinstance(stmt,ast.Expr) and '.to_csv(' in ast.unparse(stmt):
            break
        txt=ast.unparse(stmt)
        if isinstance(stmt,ast.Expr) and ('remove_bias(' in txt or '.mkdir(' in txt):
            continue
        if isinstance(stmt,ast.Assign) and any(s in txt.split('=')[0] for s in ['Site_Volume','df_pocket_summary']):
            continue
        if fast and isinstance(stmt,ast.Assign) and txt.startswith("structure = pdb_parser.get_structure"):
            stmt=ast.parse('structure = cached_receptor(receptor_pdb)').body[0]
        if isinstance(stmt,ast.Assign) and txt.startswith('DF_Interacciones = _classify_interactions'):
            # pandas 3 puede inferir int64 cuando solo hay filas aromaticas con
            # placeholder 0. La clasificacion necesita escribir Yes/No.
            body.append(ast.parse("DF_Interacciones['Interaction'] = DF_Interacciones['Interaction'].astype(object)").body[0])
        body.append(stmt)
    body.append(ast.parse("return DF_Interacciones[DF_Interacciones.Interaction.eq('Yes')].drop(columns='LigID').reset_index(drop=True)").body[0])
    fun.body=body
    ast.fix_missing_locations(tree)
    namespace=dict(vars(pipeline))
    namespace['cached_receptor']=cached_receptor
    if fast:
        namespace['active_site_residues']=active_site_fast
        namespace['Coordenadas_interes_receptor']=receptor_points_fast
    exec(compile(tree,'<Interactions-search-core>','exec'),namespace)
    return namespace['compute_pair'],ast.unparse(tree)


compute_pair,CORE_SOURCE=build_core()
