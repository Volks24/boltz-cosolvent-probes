"""Ángulos de torsión de cadenas laterales y definiciones IUPAC de sus átomos."""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from interactions_search.geometry import dihedral_angle

__all__ = ["compute_residue_chi_angles", "compute_pocket_chi_angles", "compute_active_site_chi_angles"]

_CHI_NAMES = ["chi1", "chi2", "chi3", "chi4", "chi5"]

# Variantes de protonación de histidina (usadas en Interacciones_variables.yml)
# comparten la definición de chi de HIS.
_RESNAME_ALIASES = {"HID": "HIS", "HIE": "HIS", "HIP": "HIS"}


_CHI_ATOMS = {'ARG': {'chi1': ('N', 'CA', 'CB', 'CG'),
         'chi2': ('CA', 'CB', 'CG', 'CD'),
         'chi3': ('CB', 'CG', 'CD', 'NE'),
         'chi4': ('CG', 'CD', 'NE', 'CZ'),
         'chi5': ('CD', 'NE', 'CZ', 'NH1')},
 'ASN': {'chi1': ('N', 'CA', 'CB', 'CG'), 'chi2': ('CA', 'CB', 'CG', 'OD1')},
 'ASP': {'chi1': ('N', 'CA', 'CB', 'CG'), 'chi2': ('CA', 'CB', 'CG', 'OD1')},
 'CYS': {'chi1': ('N', 'CA', 'CB', 'SG')},
 'GLN': {'chi1': ('N', 'CA', 'CB', 'CG'),
         'chi2': ('CA', 'CB', 'CG', 'CD'),
         'chi3': ('CB', 'CG', 'CD', 'OE1')},
 'GLU': {'chi1': ('N', 'CA', 'CB', 'CG'),
         'chi2': ('CA', 'CB', 'CG', 'CD'),
         'chi3': ('CB', 'CG', 'CD', 'OE1')},
 'HIS': {'chi1': ('N', 'CA', 'CB', 'CG'), 'chi2': ('CA', 'CB', 'CG', 'ND1')},
 'ILE': {'chi1': ('N', 'CA', 'CB', 'CG1'), 'chi2': ('CA', 'CB', 'CG1', 'CD1')},
 'LEU': {'chi1': ('N', 'CA', 'CB', 'CG'), 'chi2': ('CA', 'CB', 'CG', 'CD1')},
 'LYS': {'chi1': ('N', 'CA', 'CB', 'CG'),
         'chi2': ('CA', 'CB', 'CG', 'CD'),
         'chi3': ('CB', 'CG', 'CD', 'CE'),
         'chi4': ('CG', 'CD', 'CE', 'NZ')},
 'MET': {'chi1': ('N', 'CA', 'CB', 'CG'),
         'chi2': ('CA', 'CB', 'CG', 'SD'),
         'chi3': ('CB', 'CG', 'SD', 'CE')},
 'PHE': {'chi1': ('N', 'CA', 'CB', 'CG'), 'chi2': ('CA', 'CB', 'CG', 'CD1')},
 'PRO': {'chi1': ('N', 'CA', 'CB', 'CG'), 'chi2': ('CA', 'CB', 'CG', 'CD')},
 'SER': {'chi1': ('N', 'CA', 'CB', 'OG')},
 'THR': {'chi1': ('N', 'CA', 'CB', 'OG1')},
 'TRP': {'chi1': ('N', 'CA', 'CB', 'CG'), 'chi2': ('CA', 'CB', 'CG', 'CD1')},
 'TYR': {'chi1': ('N', 'CA', 'CB', 'CG'), 'chi2': ('CA', 'CB', 'CG', 'CD1')},
 'VAL': {'chi1': ('N', 'CA', 'CB', 'CG1')}}


def compute_residue_chi_angles(DF_Active_Site, pos, resname):
    """Calcula chi1-chi5 (grados, redondeado; None si el residuo no tiene ese
    chi o falta alguno de los 4 átomos en DF_Active_Site, ej. PDB incompleto)
    para el residuo `resname` en la posición `pos`."""
    chi_defs = _CHI_ATOMS.get(_RESNAME_ALIASES.get(resname, resname), {})
    if not chi_defs:
        return {chi: None for chi in _CHI_NAMES}

    atoms = DF_Active_Site[DF_Active_Site["Pos"] == pos]
    coords = {row["Atom"]: np.array([row["X"], row["Y"], row["Z"]], dtype=float)
              for _, row in atoms.iterrows()}

    result = {}
    for chi in _CHI_NAMES:
        spec = chi_defs.get(chi)
        if spec is None or any(a not in coords for a in spec):
            result[chi] = None
            continue
        p0, p1, p2, p3 = (coords[a] for a in spec)
        result[chi] = round(dihedral_angle(p0, p1, p2, p3), 2)
    return result


_RESIDUE_TOKEN_RE = re.compile(r"^([A-Z]+)(\d+)$")


def compute_pocket_chi_angles(df_pocket_summary, DF_Active_Site):
    """Una fila por (Pocket, residuo) con chi1..chi5, para TODOS los fragmentos
    candidatos del summary (pasen o no el filtro geométrico Is_Pocket) — ese
    filtro exige 2+ residuos rodeando el fragmento desde varias direcciones
    (Coverage_R < umbral), así que un residuo único en contacto (ej. un solo
    TRP hidrofóbico) nunca califica aunque siga siendo parte real del sitio de
    unión. Se incluye la columna Is_Pocket para poder filtrar después. Parsea
    la columna 'Residues' del summary (ej. 'LEU63,VAL67,TYR129') en vez de
    recibir los residuos ya agrupados, para no acoplar pockets.py a este
    cálculo."""
    cols = ["Pocket", "Is_Pocket", "Pos", "Residue", *_CHI_NAMES]
    if df_pocket_summary.empty:
        return pd.DataFrame(columns=cols)

    rows = []
    for _, prow in df_pocket_summary.iterrows():
        for token in prow["Residues"].split(","):
            m = _RESIDUE_TOKEN_RE.match(token)
            if not m:
                continue
            resname, pos = m.group(1), int(m.group(2))
            chis = compute_residue_chi_angles(DF_Active_Site, pos, resname)
            rows.append([prow["Pocket"], prow["Is_Pocket"], pos, resname,
                        *(chis[c] for c in _CHI_NAMES)])

    return pd.DataFrame(rows, columns=cols) if rows else pd.DataFrame(columns=cols)


def compute_active_site_chi_angles(DF_Active_Site):
    """Una fila por residuo con chi1..chi5, para TODOS los residuos del sitio
    activo (cualquier residuo cuyo centro de masa cae dentro de
    centroid_distance del centro del ligando, ver active_site_residues()),
    sea o no parte de una interacción validada o de un pocket hidrofóbico.
    A diferencia de compute_pocket_chi_angles (que solo cubre residuos con
    contacto hidrofóbico), esto es simplemente 'todo lo que se analizó
    alrededor del ligando'."""
    cols = ["Pos", "Residue", *_CHI_NAMES]
    if DF_Active_Site.empty:
        return pd.DataFrame(columns=cols)

    residues = DF_Active_Site[["Pos", "Residue"]].drop_duplicates().sort_values("Pos")
    rows = []
    for _, row in residues.iterrows():
        pos, resname = int(row["Pos"]), row["Residue"]
        chis = compute_residue_chi_angles(DF_Active_Site, pos, resname)
        rows.append([pos, resname, *(chis[c] for c in _CHI_NAMES)])

    return pd.DataFrame(rows, columns=cols)
