"""Granular interaction analyzer separating Protein-Protein, Warhead A/B-Protein, and Linker-Protein contacts."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
from pydantic import BaseModel, Field
from rdkit import Chem

from dockstudio.ppi.models import PPIContact
from dockstudio.ppi.scoring import evaluate_ppi_interface, load_protein_structure
from dockstudio.protac.linker import match_warheads_to_protac


class LigandPartContact(BaseModel):
    """Single heavy-atom interaction between a ligand/PROTAC part and a protein residue."""

    part_name: str          # "Warhead A", "Warhead B", "Linker", "Ligand A", or "Ligand B"
    protein_chain: str      # "A" (POI) or "B" (E3)
    resname: str
    resseq: str
    protein_atom: str
    protein_xyz: Tuple[float, float, float]
    ligand_atom: str
    ligand_xyz: Tuple[float, float, float]
    distance_a: float
    interaction_type: str   # "Polar / H-bond candidate", "Hydrophobic", "Close contact"

    @property
    def residue_label(self) -> str:
        return f"{self.protein_chain}:{self.resname}{self.resseq}"


class TernaryInteractionBreakdown(BaseModel):
    """Fine-grained 4-category interaction breakdown for PROTAC ternary complexes or Holo PPI."""

    ppi_contacts: List[PPIContact] = Field(default_factory=list)
    warhead_a_contacts: List[LigandPartContact] = Field(default_factory=list)
    warhead_b_contacts: List[LigandPartContact] = Field(default_factory=list)
    linker_contacts: List[LigandPartContact] = Field(default_factory=list)


def _find_part_contacts(
    complex_pdb_path: str | Path,
    mol_no_h: Chem.Mol,
    atom_indices: List[int],
    part_name: str,
    cutoff_a: float = 4.0,
) -> List[LigandPartContact]:
    """Find protein residues (Chain A & Chain B) interacting with a specified subset of ligand atoms."""
    if not atom_indices or mol_no_h.GetNumConformers() == 0:
        return []

    conf = mol_no_h.GetConformer()
    lig_coords: List[List[float]] = []
    lig_elems: List[str] = []
    lig_labels: List[str] = []
    for idx in atom_indices:
        atom = mol_no_h.GetAtomWithIdx(idx)
        pos = conf.GetAtomPosition(idx)
        sym = atom.GetSymbol().upper()
        lig_coords.append([pos.x, pos.y, pos.z])
        lig_elems.append(sym)
        lig_labels.append(f"{sym}{idx + 1}")

    lig_arr = np.asarray(lig_coords, dtype=float)
    lig_min = lig_arr.min(axis=0) - cutoff_a
    lig_max = lig_arr.max(axis=0) + cutoff_a

    # Keep best contact per (chain, resname, resseq)
    best_by_res: Dict[Tuple[str, str, str], LigandPartContact] = {}

    for line in Path(complex_pdb_path).read_text(encoding="utf-8", errors="replace").splitlines():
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
        min_i = int(np.argmin(dists))
        min_d = float(dists[min_i])
        if min_d > cutoff_a:
            continue

        chain = line[21:22].strip() or "A"
        resname = line[17:20].strip().upper()
        resseq = line[22:26].strip()
        lig_el = lig_elems[min_i]

        if elem in ("N", "O") and lig_el in ("N", "O") and min_d <= 3.5:
            ctype = "Polar / H-bond candidate"
            prio = 0
        elif elem == "C" and lig_el == "C":
            ctype = "Hydrophobic"
            prio = 1
        else:
            ctype = "Close contact"
            prio = 2

        key = (chain, resname, resseq)
        prev = best_by_res.get(key)
        prev_prio = (
            {"Polar / H-bond candidate": 0, "Hydrophobic": 1}.get(prev.interaction_type, 2)
            if prev is not None
            else 9
        )
        if prev is None or prio < prev_prio or (prio == prev_prio and min_d < prev.distance_a):
            lpt = lig_arr[min_i]
            best_by_res[key] = LigandPartContact(
                part_name=part_name,
                protein_chain=chain,
                resname=resname,
                resseq=resseq,
                protein_atom=atom_name,
                protein_xyz=(round(x, 3), round(y, 3), round(z, 3)),
                ligand_atom=lig_labels[min_i],
                ligand_xyz=(round(float(lpt[0]), 3), round(float(lpt[1]), 3), round(float(lpt[2]), 3)),
                distance_a=round(min_d, 2),
                interaction_type=ctype,
            )

    out = list(best_by_res.values())
    out.sort(
        key=lambda c: (
            {"Polar / H-bond candidate": 0, "Hydrophobic": 1}.get(c.interaction_type, 2),
            c.distance_a,
        )
    )
    return out


def analyze_ligand_protein_contacts(
    complex_pdb_path: str | Path,
    ligand_sdf_path: str | Path,
    part_name: str = "Ligand",
    cutoff_a: float = 4.0,
) -> List[LigandPartContact]:
    """Analyze contacts between a single ligand SDF and all chains in a complex PDB (for PPI / Molecular Glue)."""
    suppl = Chem.SDMolSupplier(str(ligand_sdf_path), removeHs=True)
    mol = next((m for m in suppl if m is not None), None)
    if mol is None:
        return []
    return _find_part_contacts(
        complex_pdb_path,
        mol,
        list(range(mol.GetNumAtoms())),
        part_name=part_name,
        cutoff_a=cutoff_a,
    )


def analyze_protac_interactions(
    complex_pdb_path: str | Path,
    protac_sdf_path: str | Path,
    warhead_a_sdf: Optional[str | Path] = None,
    warhead_b_sdf: Optional[str | Path] = None,
    ppi_contacts: Optional[List[PPIContact]] = None,
    cutoff_a: float = 4.0,
) -> TernaryInteractionBreakdown:
    """Split PROTAC ternary interactions into Protein-Protein, Warhead A-Protein, Warhead B-Protein, and Linker-Protein."""
    if ppi_contacts is None:
        pa = load_protein_structure(complex_pdb_path, chains=["A"])
        pb = load_protein_structure(complex_pdb_path, chains=["B"])
        ppi_contacts = evaluate_ppi_interface(pa, pb, cutoff_a=max(cutoff_a, 4.5)).contacts

    suppl = Chem.SDMolSupplier(str(protac_sdf_path), removeHs=True)
    protac_mol = next((m for m in suppl if m is not None), None)
    if protac_mol is None:
        return TernaryInteractionBreakdown(ppi_contacts=ppi_contacts)

    n_heavy = protac_mol.GetNumAtoms()
    wha_indices: List[int] = []
    whb_indices: List[int] = []
    linker_indices: List[int] = []

    if warhead_a_sdf and warhead_b_sdf and Path(warhead_a_sdf).exists() and Path(warhead_b_sdf).exists():
        wa = next((m for m in Chem.SDMolSupplier(str(warhead_a_sdf), removeHs=True) if m is not None), None)
        wb = next((m for m in Chem.SDMolSupplier(str(warhead_b_sdf), removeHs=True) if m is not None), None)
        if wa is not None and wb is not None:
            try:
                map_a, map_b = match_warheads_to_protac(protac_mol, wa, wb)
                set_a: Set[int] = set(map_a.values())
                set_b: Set[int] = set(map_b.values())
                wha_indices = sorted(set_a)
                whb_indices = sorted(set_b)
                linker_indices = [i for i in range(n_heavy) if i not in set_a and i not in set_b]
            except Exception:
                wha_indices = list(range(n_heavy))
    else:
        wha_indices = list(range(n_heavy))

    wha_contacts = _find_part_contacts(complex_pdb_path, protac_mol, wha_indices, "Warhead A", cutoff_a=cutoff_a)
    whb_contacts = _find_part_contacts(complex_pdb_path, protac_mol, whb_indices, "Warhead B", cutoff_a=cutoff_a)
    lnk_contacts = _find_part_contacts(complex_pdb_path, protac_mol, linker_indices, "Linker", cutoff_a=cutoff_a)

    return TernaryInteractionBreakdown(
        ppi_contacts=ppi_contacts,
        warhead_a_contacts=wha_contacts,
        warhead_b_contacts=whb_contacts,
        linker_contacts=lnk_contacts,
    )
