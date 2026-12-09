"""RDKit physicochemical descriptors, Lipinski Ro5 check, and 2D structure thumbnails."""

from __future__ import annotations

import base64
import io
from typing import Optional, Tuple

from pydantic import BaseModel
from rdkit import Chem
from rdkit.Chem import Crippen, Descriptors, Draw, rdMolDescriptors


class LigandProperties(BaseModel):
    mw: float
    clogp: float
    tpsa: float
    hbd: int
    hba: int
    rotatable_bonds: int
    heavy_atoms: int
    net_charge: int
    lipinski_violations: int
    lipinski_pass: bool


def compute_ligand_properties(smiles_or_mol: str | Chem.Mol) -> Optional[LigandProperties]:
    """Compute key medicinal chemistry descriptors (MW, cLogP, TPSA, HBD/HBA, RotB, Ro5)."""
    mol = (
        Chem.MolFromSmiles(smiles_or_mol)
        if isinstance(smiles_or_mol, str)
        else Chem.Mol(smiles_or_mol)
    )
    if mol is None:
        return None
    mol_no_h = Chem.RemoveHs(mol)

    mw = float(Descriptors.MolWt(mol_no_h))
    clogp = float(Crippen.MolLogP(mol_no_h))
    tpsa = float(rdMolDescriptors.CalcTPSA(mol_no_h))
    hbd = int(rdMolDescriptors.CalcNumHBD(mol_no_h))
    hba = int(rdMolDescriptors.CalcNumHBA(mol_no_h))
    rotb = int(rdMolDescriptors.CalcNumRotatableBonds(mol_no_h))
    heavy = int(mol_no_h.GetNumAtoms())
    net_charge = int(Chem.GetFormalCharge(mol_no_h))

    violations = sum([mw > 500.0, clogp > 5.0, hbd > 5, hba > 10])
    return LigandProperties(
        mw=round(mw, 1),
        clogp=round(clogp, 2),
        tpsa=round(tpsa, 1),
        hbd=hbd,
        hba=hba,
        rotatable_bonds=rotb,
        heavy_atoms=heavy,
        net_charge=net_charge,
        lipinski_violations=violations,
        lipinski_pass=violations <= 1,
    )


def mol_to_png_data_uri(
    smiles_or_mol: str | Chem.Mol,
    size: Tuple[int, int] = (220, 140),
) -> str:
    """Render a 2D chemical structure thumbnail as a base64 PNG data URI for Streamlit tables."""
    mol = (
        Chem.MolFromSmiles(smiles_or_mol)
        if isinstance(smiles_or_mol, str)
        else Chem.Mol(smiles_or_mol)
    )
    if mol is None:
        return ""
    mol_2d = Chem.RemoveHs(mol)
    Chem.rdDepictor.Compute2DCoords(mol_2d)
    img = Draw.MolToImage(mol_2d, size=size)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"
