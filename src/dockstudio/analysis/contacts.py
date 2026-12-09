"""Lightweight 3D protein-ligand contact analyzer with atom coordinates for 3Dmol.js highlighting."""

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
    receptor_atom_xyz: Tuple[float, float, float]
    closest_ligand_atom: str
    ligand_atom_xyz: Tuple[float, float, float]
    contact_type: str

    @property
    def residue_label(self) -> str:
        return f"{self.chain_id}:{self.resname}{self.resseq}"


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
    lig_labels: List[str] = []
    for atom in mol.GetAtoms():
        idx = atom.GetIdx()
        pos = conf.GetAtomPosition(idx)
        sym = atom.GetSymbol().upper()
        lig_coords.append([pos.x, pos.y, pos.z])
        lig_elems.append(sym)
        lig_labels.append(f"{sym}{idx + 1}")

    if not lig_coords:
        return []
    lig_arr = np.asarray(lig_coords, dtype=float)
    lig_min = lig_arr.min(axis=0) - cutoff_a
    lig_max = lig_arr.max(axis=0) + cutoff_a

    # (chain, resname, resseq) -> (dist, rec_atom, rec_xyz, lig_atom, lig_xyz, ctype)
    best_by_res: Dict[
        Tuple[str, str, str],
        Tuple[float, str, Tuple[float, float, float], str, Tuple[float, float, float], str],
    ] = {}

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
        # Prefer polar H-bond candidates when within 3.5 A; otherwise keep closest atom pair
        is_better = prev is None or (
            (ctype == "Polar / H-bond candidate" and prev[5] != "Polar / H-bond candidate")
            or (ctype == prev[5] and min_d < prev[0])
            or (prev[5] != "Polar / H-bond candidate" and min_d < prev[0])
        )
        if is_better:
            rec_xyz = (round(x, 3), round(y, 3), round(z, 3))
            lig_pt = lig_arr[min_idx]
            lig_xyz = (round(float(lig_pt[0]), 3), round(float(lig_pt[1]), 3), round(float(lig_pt[2]), 3))
            best_by_res[key] = (min_d, atom_name, rec_xyz, lig_labels[min_idx], lig_xyz, ctype)

    contacts = [
        BindingContact(
            chain_id=chain,
            resname=rname,
            resseq=rseq,
            min_distance_a=round(dist, 2),
            closest_receptor_atom=aname,
            receptor_atom_xyz=rec_xyz,
            closest_ligand_atom=lig_atom,
            ligand_atom_xyz=lig_xyz,
            contact_type=ctype,
        )
        for (chain, rname, rseq), (dist, aname, rec_xyz, lig_atom, lig_xyz, ctype) in best_by_res.items()
    ]
    contacts.sort(key=lambda c: c.min_distance_a)
    return contacts
