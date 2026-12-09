"""Lightweight 3D protein-ligand contact analyzer (pure NumPy + RDKit)."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from pydantic import BaseModel
from rdkit import Chem


class BindingContact(BaseModel):
    chain_id: str
    resname: str
    resseq: str
    min_distance_a: float
    closest_receptor_atom: str
    contact_type: str


def find_binding_contacts(
    receptor_pdb_path: str | Path,
    ligand_sdf_block: str,
    cutoff_a: float = 4.0,
) -> List[BindingContact]:
    """Identify protein residues within `cutoff_a` Angstroms of heavy ligand atoms."""
    mol = Chem.MolFromMolBlock(ligand_sdf_block, removeHs=True)
    if mol is None or mol.GetNumConformers() == 0:
        return []

    conf = mol.GetConformer()
    lig_coords: List[List[float]] = []
    lig_elems: List[str] = []
    for atom in mol.GetAtoms():
        pos = conf.GetAtomPosition(atom.GetIdx())
        lig_coords.append([pos.x, pos.y, pos.z])
        lig_elems.append(atom.GetSymbol().upper())

    if not lig_coords:
        return []
    lig_arr = np.asarray(lig_coords, dtype=float)
    lig_min = lig_arr.min(axis=0) - cutoff_a
    lig_max = lig_arr.max(axis=0) + cutoff_a

    best_by_res: Dict[Tuple[str, str, str], Tuple[float, str, str]] = {}

    for line in Path(receptor_pdb_path).read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.startswith("ATOM  "):
            continue
        atom_name = line[12:16].strip()
        elem = line[76:78].strip().upper() if len(line) >= 78 else atom_name[:1].upper()
        if elem == "H":
            continue
        try:
            x = float(line[30:38])
            y = float(line[38:46])
            z = float(line[46:54])
        except ValueError:
            continue

        if (
            x < lig_min[0] or x > lig_max[0]
            or y < lig_min[1] or y > lig_max[1]
            or z < lig_min[2] or z > lig_max[2]
        ):
            continue

        pt = np.array([x, y, z], dtype=float)
        dists = np.linalg.norm(lig_arr - pt, axis=1)
        min_idx = int(np.argmin(dists))
        min_d = float(dists[min_idx])
        if min_d > cutoff_a:
            continue

        chain_id = line[21:22].strip() or "A"
        resname = line[17:20].strip().upper()
        resseq = line[22:26].strip()
        lig_el = lig_elems[min_idx]

        if elem in ("N", "O") and lig_el in ("N", "O") and min_d <= 3.5:
            ctype = "Polar / H-bond candidate"
        elif elem == "C" and lig_el == "C":
            ctype = "Hydrophobic"
        else:
            ctype = "Close contact"

        key = (chain_id, resname, resseq)
        prev = best_by_res.get(key)
        if prev is None or min_d < prev[0]:
            best_by_res[key] = (min_d, atom_name, ctype)

    contacts = [
        BindingContact(
            chain_id=chain,
            resname=rname,
            resseq=rseq,
            min_distance_a=round(dist, 2),
            closest_receptor_atom=aname,
            contact_type=ctype,
        )
        for (chain, rname, rseq), (dist, aname, ctype) in best_by_res.items()
    ]
    contacts.sort(key=lambda c: c.min_distance_a)
    return contacts
