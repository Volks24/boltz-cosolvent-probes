"""Lectura de estructuras, ligando cristalografico, superposicion y confianza de la sonda."""
import warnings
from functools import lru_cache
from pathlib import Path

import numpy as np
from Bio import BiopythonWarning
from Bio.Align import PairwiseAligner
from Bio.PDB import MMCIFParser, PDBParser
from Bio.PDB.MMCIF2Dict import MMCIF2Dict
from Bio.PDB.Polypeptide import protein_letters_3to1
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

warnings.simplefilter("ignore", BiopythonWarning)

AA3 = dict(protein_letters_3to1)
AA3.update({"MSE": "M", "HID": "H", "HIE": "H", "HIP": "H", "SEC": "U", "PYL": "O"})

_ALIGNER = PairwiseAligner(mode="global", match_score=2, mismatch_score=-1,
                           open_gap_score=-5, extend_gap_score=-0.5)


# ---------------------------------------------------------------- lectura

def load_structure(path, label_chains=False):
    """Primer modelo; numeracion auth, cadenas auth salvo label_chains=True."""
    path = Path(path)
    parser = MMCIFParser(QUIET=True, auth_chains=not label_chains) if path.suffix.lower() in (".cif", ".mmcif") else PDBParser(QUIET=True)
    return parser.get_structure(path.stem, str(path))[0]


def is_aa(res):
    return res.id[0] == " " and res.resname.strip() in AA3 or res.resname.strip() == "MSE"


def heavy_atoms(res):
    return [a for a in res if a.element not in ("H", "D")]


def heavy_xyz(res):
    return np.array([a.coord for a in heavy_atoms(res)], dtype=float).reshape(-1, 3)


def is_modified_aa(res):
    """Residuo modificado del polimero (HETATM con N, CA y C, p. ej. CSO)."""
    return res.id[0].startswith("H_") and all(n in res for n in ("N", "CA", "C"))


def seq_ca(chain):
    """Secuencia (1 letra; X = modificado) y coordenadas CA de los aminoacidos con CA, en orden."""
    seq, cas = [], []
    for r in chain:
        if (is_aa(r) or is_modified_aa(r)) and "CA" in r:
            seq.append(AA3.get(r.resname.strip(), "X"))
            cas.append(r["CA"].coord)
    return "".join(seq), np.array(cas, dtype=float).reshape(-1, 3)


def protein_chain(model):
    """Cadena con mas aminoacidos (en Boltz, la proteina)."""
    return max(model, key=lambda c: sum(is_aa(r) for r in c))


def merge_protein_chains(model, chain_ids):
    """Joint receptor in the supplied chain order; keep original residue identity.

    This only changes the in-memory model. Coordinates are never fitted between
    receptor chains. Unique residue IDs avoid collisions in contact matching.
    """
    from Bio.PDB.Chain import Chain
    if not chain_ids or len(set(chain_ids)) != len(chain_ids):
        raise ValueError('Seleccion de cadenas receptoras vacia o repetida')
    chains = [model[cid] for cid in chain_ids]
    if any(not len(seq_ca(chain)[0]) for chain in chains):
        raise ValueError('Cadena receptora sin aminoacidos CA')
    if len(chains) == 1:
        return chains[0]
    if '~' in model:
        raise ValueError('El identificador interno de receptor ya existe')
    merged = Chain('~')
    for chain in chains:
        for res in chain:
            if not (is_aa(res) or is_modified_aa(res)):
                continue
            copied = res.copy()
            copied.xtra.update(source_chain=chain.id, source_resid=res.id)
            copied.id = (res.id[0], len(merged)+1, ' ')
            merged.add(copied)
    for chain in chains:
        model.detach_child(chain.id)
    model.add(merged)
    return merged


def probe_residues(model):
    """(cadena, residuo) de cada copia de sonda: residuos no aminoacidos fuera de la proteina."""
    prot = protein_chain(model).id
    return [(c.id, r) for c in model if c.id != prot for r in c if not is_aa(r)]


# ---------------------------------------------------------------- ligando

@lru_cache(maxsize=8)
def _schemes(cif_path):
    """Filas de pdbx_branch_scheme y pdbx_nonpoly_scheme: nombres legacy (auth) -> actuales."""
    d = MMCIF2Dict(str(cif_path))
    rows = []
    if "_pdbx_branch_scheme.asym_id" in d:
        keys = ["asym_id", "mon_id", "pdb_asym_id", "pdb_seq_num", "auth_asym_id", "auth_mon_id", "auth_seq_num"]
        cols = [d[f"_pdbx_branch_scheme.{k}"] for k in keys]
        for v in zip(*cols):
            r = dict(zip(keys, v))
            rows.append(dict(group="b:" + r["asym_id"], chain=r["pdb_asym_id"], resname=r["mon_id"],
                             resseq=r["pdb_seq_num"], legacy_chain=r["auth_asym_id"],
                             legacy_resname=r["auth_mon_id"], legacy_resseq=r["auth_seq_num"]))
    if "_pdbx_nonpoly_scheme.asym_id" in d:
        keys = ["asym_id", "mon_id", "pdb_strand_id", "pdb_seq_num", "auth_seq_num", "pdb_mon_id", "auth_mon_id"]
        cols = [d[f"_pdbx_nonpoly_scheme.{k}"] for k in keys]
        for v in zip(*cols):
            r = dict(zip(keys, v))
            rows.append(dict(group="n:" + r["asym_id"], chain=r["pdb_strand_id"], resname=r["mon_id"],
                             resseq=r["pdb_seq_num"], legacy_chain=r["pdb_strand_id"],
                             legacy_resname=r["auth_mon_id"], legacy_resseq=r["auth_seq_num"]))
    return rows


def _het(chain, resname=None, resseq=None):
    return [r for r in chain if not is_aa(r) and r.id[0] != "W"
            and (resname is None or r.resname.strip() == resname)
            and (resseq is None or r.id[1] == resseq)]


def find_ligand(model, resname, resseq, holo_chain, cif_path=None):
    """Ubica el ligando del caso. Devuelve (lista de residuos, cadena, nota).

    Orden de busqueda (nota):
      exact                    resname + resseq en la cadena holo
      exact_otherchain         resname + resseq en otra cadena
      remediated[_otherchain]  el nombre del caso es el legacy del PDB (auth_mon_id/auth_seq_num
                               de pdbx_branch/nonpoly_scheme con cadena legacy = cadena holo); se
                               toma la entidad actual completa (p. ej. LAT -> BGC + GAL)
      resname_only[_otherchain] solo coincide el resname (se toma el mas cercano a la cadena holo)
      not_found
    """
    resseq = int(resseq)
    hits = _het(model[holo_chain], resname, resseq) if holo_chain in model else []
    if hits:
        return hits[:1], holo_chain, "exact"
    for c in model:
        if c.id != holo_chain:
            hits = _het(c, resname, resseq)
            if hits:
                return hits[:1], c.id, "exact_otherchain"

    if cif_path is not None:
        rows = _schemes(str(cif_path))
        legacy = [r for r in rows if r["legacy_resname"] == resname and r["legacy_chain"] == holo_chain
                  and r["legacy_resseq"] == str(resseq)]
        if legacy:
            group = legacy[0]["group"]
            members = [r for r in rows if r["group"] == group]
            cid = members[0]["chain"]
            if cid in model:
                want = {(r["resname"], int(r["resseq"])) for r in members}
                res = [r for r in model[cid] if (r.resname.strip(), r.id[1]) in want]
                if res:
                    return res, cid, "remediated" + ("" if cid == holo_chain else "_otherchain")

    ref = heavy_xyz_chain(model[holo_chain]) if holo_chain in model else None
    for same in (True, False):
        cands = [(c.id, r) for c in model if (c.id == holo_chain) == same for r in _het(c, resname)]
        if cands:
            if ref is not None and len(cands) > 1:
                tree = cKDTree(ref)
                cands.sort(key=lambda cr: tree.query(heavy_xyz(cr[1]))[0].min())
            cid, r = cands[0]
            return [r], cid, "resname_only" + ("" if same else "_otherchain")
    return None, None, "not_found"


def heavy_xyz_chain(chain):
    pts = [a.coord for r in chain if is_aa(r) for a in heavy_atoms(r)]
    return np.array(pts, dtype=float).reshape(-1, 3)


def ligand_xyz(lig):
    return np.vstack([heavy_xyz(r) for r in lig])


def site_residues(chain, lig_xyz, cutoff):
    """Aminoacidos de la cadena con algun atomo pesado a <= cutoff de un atomo del ligando."""
    tree = cKDTree(lig_xyz)
    out = []
    for r in chain:
        if not is_aa(r):
            continue
        xyz = heavy_xyz(r)
        if len(xyz) and np.isfinite(tree.query(xyz, distance_upper_bound=cutoff)[0]).any():
            out.append(r)
    return out


def min_dist(a, b):
    if len(a) == 0 or len(b) == 0:
        return np.nan
    return float(cKDTree(b).query(a)[0].min())


# ---------------------------------------------------------------- superposicion

def _kabsch(mob, ref):
    """rot, tran tales que mob @ rot + tran ~ ref."""
    cm, cr = mob.mean(0), ref.mean(0)
    h = (mob - cm).T @ (ref - cr)
    u, _, vt = np.linalg.svd(h)
    d = np.sign(np.linalg.det(u @ vt))
    rot = u @ np.diag([1, 1, d]) @ vt
    return rot, cr - cm @ rot


def superpose(ref_seq, ref_ca, mob_seq, mob_ca, min_aligned=30, cutoff=2.0, cycles=5):
    """Superpone la cadena movil sobre la referencia.

    CA emparejados por alineamiento global de secuencia; luego hasta `cycles` rondas de
    descarte de pares a > max(cutoff, 2 x RMSD) (las zonas que no superponen) y reajuste.
    Devuelve rot, tran (mob @ rot + tran), rmsd sobre el nucleo, n_aligned, n_core e
    identity (identicos / alineados), o None si hay menos de min_aligned pares.
    """
    if not ref_seq or not mob_seq:
        return None
    aln = _ALIGNER.align(ref_seq, mob_seq)[0]
    pairs = [(i, j) for (a0, a1), (b0, b1) in zip(*aln.aligned) for i, j in zip(range(a0, a1), range(b0, b1))]
    if len(pairs) < min_aligned:
        return None
    ii, jj = np.array(pairs).T
    ref, mob = ref_ca[ii], mob_ca[jj]
    identity = float(np.mean([ref_seq[i] == mob_seq[j] for i, j in pairs]))
    keep = np.ones(len(pairs), bool)
    for _ in range(cycles):
        rot, tran = _kabsch(mob[keep], ref[keep])
        d = np.linalg.norm(mob @ rot + tran - ref, axis=1)
        rmsd = float(np.sqrt(np.mean(d[keep] ** 2)))
        new = d <= max(cutoff, 2 * rmsd)
        if new.sum() < min_aligned or (new == keep).all():
            break
        keep = new
    rot, tran = _kabsch(mob[keep], ref[keep])
    d = np.linalg.norm(mob[keep] @ rot + tran - ref[keep], axis=1)
    return dict(rot=rot, tran=tran, rmsd=float(np.sqrt(np.mean(d ** 2))), n_aligned=len(pairs),
                n_core=int(keep.sum()), identity=identity)


# ---------------------------------------------------------------- confianza de la sonda

def _tokens(model):
    """Indice de token de Boltz: un token por aminoacido y uno por atomo pesado de ligando."""
    idx, k = {}, 0
    for c in model:
        for r in c:
            if is_aa(r):
                idx[(c.id, r.id)] = k
                k += 1
            else:
                for a in heavy_atoms(r):
                    idx[(c.id, r.id, a.get_id())] = k
                    k += 1
    return idx


def probe_confidence(model, res, pae=None, radius=6.0):
    """pLDDT medio de la sonda (columna B) y PAE medio sonda <-> aminoacidos a <= radius."""
    heavy = heavy_atoms(res)
    plddt = float(np.mean([a.bfactor for a in heavy]))
    if pae is None:
        return plddt, np.nan
    tok = _tokens(model)
    cid = res.get_parent().id
    p_idx = [tok[(cid, res.id, a.get_id())] for a in heavy]
    xyz = np.array([a.coord for a in heavy], dtype=float)
    near = []
    for c in model:
        for r in c:
            if is_aa(r) and min_dist(heavy_xyz(r), xyz) <= radius:
                near.append(tok[(c.id, r.id)])
    if not near or max(p_idx + near) >= len(pae):
        return plddt, np.nan
    sub = np.concatenate([pae[np.ix_(p_idx, near)].ravel(), pae[np.ix_(near, p_idx)].ravel()])
    return plddt, float(sub.mean())


# ---------------------------------------------------------------- escritura PDB

def _atom_line(rec, serial, name, resname, chain, resseq, icode, xyz, occ, b, element):
    name = name if len(name) == 4 or len(element) == 2 else " " + name
    return (f"{rec:<6}{serial:>5} {name:<4} {resname:>3} {chain}{resseq:>4}{icode:1}   "
            f"{xyz[0]:8.3f}{xyz[1]:8.3f}{xyz[2]:8.3f}{occ:6.2f}{b:6.2f}          {element:>2}")


def receptor_records(chain, chain_id="A"):
    """Lineas ATOM de los aminoacidos de la cadena (sin H)."""
    out, n = [], 0
    for r in chain:
        if not is_aa(r):
            continue
        for a in heavy_atoms(r):
            n += 1
            out.append(_atom_line("ATOM", n, a.get_id(), r.resname.strip(), chain_id, r.id[1],
                                  r.id[2].strip(), a.coord, 1.0, a.bfactor, a.element))
    return out


def ligand_records(lig, resname="LIG", chain_id="L"):
    """Todas las unidades del ligando como un unico residuo HETATM (nombres unicos)."""
    out, seen = [], set()
    atoms = [a for r in lig for a in heavy_atoms(r)]
    counts = {}
    for n, a in enumerate(atoms, 1):
        name = a.get_id()
        if name in seen:
            counts[a.element] = counts.get(a.element, 0) + 1
            name = f"{a.element}{counts[a.element]}"
            while name in seen:
                counts[a.element] += 1
                name = f"{a.element}{counts[a.element]}"
        seen.add(name)
        out.append(_atom_line("HETATM", n, name, resname, chain_id, 1, "", a.coord, 1.0, a.bfactor, a.element))
    return out


def write_pdb(path, records):
    Path(path).write_text("\n".join(records) + "\nEND\n")
