"""Grupos funcionales de cada sonda y el tipo de interaccion que representan.

PROBE_SITES[probe] = lista de (atomos, tipos, modo, etiqueta):
  atomos   nombres de atomo en el PDB de Boltz (residuo LIG)
  tipos    tipos de sonda que puede cubrir ese grupo (ver interactions.probe_type)
  modo     'centroid' = un unico sitio en el centroide de los atomos (anillos, COO-);
           'atoms' = un sitio por atomo (p. ej. los 2 CH3 del isopropanol)
  etiqueta nombre del grupo para las tablas
"""

PROBE_SITES = {
    "phenol": [(("O1",), ("hbd", "hba"), "atoms", "O (hydroxyl)"),
               (("C1", "C2", "C3", "C4", "C5", "C6"), ("aromatic",), "centroid", "Ring (centroid)")],
    "ethanol": [(("O",), ("hbd", "hba"), "atoms", "O (hydroxyl)"),
                (("C2",), ("hydrophobic",), "atoms", "CH₃")],
    "acetamide": [(("N",), ("hbd",), "atoms", "N (amide)"),
                  (("O",), ("hba",), "atoms", "O (carbonyl)"),
                  (("C2",), ("hydrophobic",), "atoms", "CH₃")],
    "isopropanol": [(("O2",), ("hbd", "hba"), "atoms", "O (hydroxyl)"),
                    (("C1", "C3"), ("hydrophobic",), "atoms", "2 × CH₃")],
    "acetonitrile": [(("C2",), ("hydrophobic",), "atoms", "CH₃")],
    "methylammonium": [(("N1",), ("cation",), "atoms", "NH₃⁺")],
    "acetate": [(("C", "O", "OXT"), ("anion",), "centroid", "COO⁻ (centroid)")],
    "benzene": [(("C1", "C2", "C3", "C4", "C5", "C6"), ("aromatic",), "centroid", "Ring (centroid)")],
}

TYPE_LABELS = {
    "hbd": "H-bond donor",
    "hba": "H-bond acceptor",
    "hydrophobic": "Hydrophobic",
    "aromatic": "Aromatic",
    "cation": "Cation",
    "anion": "Anion",
}


def type_label(types):
    return " / ".join(TYPE_LABELS[t] for t in types)
