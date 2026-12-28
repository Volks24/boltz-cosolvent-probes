"""Interacciones de Interactions-search (Interaction_rec_lig_true.csv) del cristal holo.

Tipos (lado del ligando): acceptor, donor, hydrophobic, aromatic, salt_bridge, pi_cation.
X, Y, Z = coordenada del ligando (atomo o centroide del anillo).
"""
import pandas as pd

# Un anillo frente a NE/NH1/NH2 de una Arg da 3 filas: se cuentan una vez por (residuo, grupo).
GROUPED = ("pi_cation", "salt_bridge")
CATIONIC_RES = {"ARG", "LYS", "HIS", "HID", "HIE", "HIP"}


def dedupe(df):
    """Una fila por interaccion: pi_cation y salt_bridge por (caso, residuo, grupo del ligando)."""
    g = df.Type.isin(GROUPED)
    keys = [c for c in ("case_id", "Type", "Pos R", "Res", "Lig") if c in df.columns]
    return pd.concat([df[~g], df[g].drop_duplicates(keys)]).sort_index()


def probe_type(row):
    """Tipo de grupo que tendria que tener una sonda en la posicion del ligando.

    acceptor -> hba, donor -> hbd, hydrophobic -> hydrophobic, aromatic -> aromatic;
    pi_cation: anillo del ligando -> aromatic, cation del ligando -> cation;
    salt_bridge: frente a Arg/Lys/His el ligando es anion, frente a Asp/Glu es cation.
    """
    t = row["Type"]
    if t == "acceptor":
        return "hba"
    if t == "donor":
        return "hbd"
    if t in ("hydrophobic", "aromatic"):
        return t
    if t == "pi_cation":
        return "aromatic" if str(row["Lig"]).startswith("aromatic") else "cation"
    if t == "salt_bridge":
        return "anion" if str(row["Res"]).strip() in CATIONIC_RES else "cation"
    return None
