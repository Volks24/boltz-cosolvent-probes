r"""Nombres de corrida de Boltz.

  Clu0_Apo5R8T_ChA_Holo5R7Z_ChA_LigHWH_404_holo_1A9U_acetamide1
  \_______________ case_id ______________/ seq  tag  probe  n

seq = estado de la secuencia de entrada (apo / holo); n = copias de sonda segun el nombre
(conc_name). En Set_Replicas el nombre siempre dice 1 y las copias reales salen de la
carpeta del set (boltz_out_set1_x<n>, ver conc_from_root).
"""
import re

RUN_RE = re.compile(
    r"^(?P<case_id>Clu(?P<cluster>\d+)_Apo(?P<apo>[0-9A-Za-z]{4})_Ch(?P<apo_chain>[0-9A-Za-z]+)"
    r"_Holo(?P<holo>[0-9A-Za-z]{4})_Ch(?P<holo_chain>[0-9A-Za-z]+)"
    r"_Lig(?P<lig_resname>[0-9A-Za-z]+)_(?P<lig_resseq>-?\d+))"
    r"_(?P<seq_state>apo|holo)_(?P<tag>[0-9A-Za-z]+)_(?P<probe>[a-z]+)(?P<conc_name>\d+)$")

ROOT_RE = re.compile(r"_x(\d+)$")
RNP_RE = re.compile(
    r"^(?P<case_id>RNP_(?P<holo>[0-9A-Za-z]{4})__(?P<assembly>\d+)__"
    r"(?P<receptor_copy>\d+-[0-9A-Za-z]+(?:_\d+-[0-9A-Za-z]+)*)__"
    r"(?P<ligand_copies>\d+-[0-9A-Za-z]+(?:_\d+-[0-9A-Za-z]+)*))"
    r"_(?P<seq_state>apo|holo)_(?P<probe>[a-z]+)(?P<conc_name>\d+)$")


def conc_from_root(name):
    """Copias de sonda a partir del nombre de la carpeta del set (..._x3 -> 3), o None."""
    m = ROOT_RE.search(name)
    return int(m.group(1)) if m else None


def parse_run_name(name, conc=None):
    m = RUN_RE.match(name)
    if m is None:
        m = RNP_RE.match(name)
        if m is None:
            return None
        d = m.groupdict()
        receptor_copies = [item.split('-', 1) for item in d['receptor_copy'].split('_')]
        receptor_op, receptor_chain = receptor_copies[0]
        ligand_copies = [item.split('-', 1) for item in d['ligand_copies'].split('_')]
        # A common rigid-body assembly operator cancels under protein fitting.
        # Different operators require an explicit assembly and must not be guessed.
        if any(op != receptor_op for op, chain in ligand_copies + receptor_copies):
            raise ValueError('Operadores de ensamblado distintos: se requiere construir el ensamblado')
        d.update(holo=d['holo'].upper(), apo=None, apo_chain=None, holo_chain=receptor_chain,
                 tag='rnp', reference_selection='label_asym', reference_receptor_chains=','.join(chain for op, chain in receptor_copies),
                 reference_ligand_chains=','.join(chain for op, chain in ligand_copies),
                 reference_operator=receptor_op, lig_resname=None, lig_resseq=None)
        d['conc_name'] = int(d['conc_name'])
        d['conc'] = conc if conc is not None else d['conc_name']
        d['run_dir'] = name
        d['run'] = name if conc is None else f'{name}_x{conc}'
        return d
    d = m.groupdict()
    d["cluster"] = int(d["cluster"])
    d["lig_resseq"] = int(d["lig_resseq"])
    d["conc_name"] = int(d["conc_name"])
    d["conc"] = conc if conc is not None else d["conc_name"]
    # En Set_Replicas el mismo nombre se repite en x1/x3/x5: run lleva la concentracion para ser unico.
    d["run_dir"] = name
    d["run"] = name if conc is None else f"{name}_x{conc}"
    return d
