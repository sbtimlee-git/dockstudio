"""Small-molecule ligand 3D conformer generation, minimization, and Meeko PDBQT export."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from meeko import MoleculePreparation, PDBQTWriterLegacy
from rdkit import Chem
from rdkit.Chem import AllChem

from dockstudio.core.models import PreparedLigand


def _sanitize_filename(name: str) -> str:
    cleaned = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in name.strip())
    return cleaned or "ligand"


def _embed_and_minimize(mol: Chem.Mol, random_seed: int = 42) -> Chem.Mol:
    mol_h = Chem.AddHs(mol, addCoords=(mol.GetNumConformers() > 0))
    if mol_h.GetNumConformers() == 0:
        params = AllChem.ETKDGv3()
        params.randomSeed = random_seed
        status = AllChem.EmbedMolecule(mol_h, params)
        if status != 0:
            params.useRandomCoords = True
            status = AllChem.EmbedMolecule(mol_h, params)
            if status != 0:
                raise ValueError("RDKit failed to generate a 3D conformer for this molecule.")

    if AllChem.MMFFHasAllMoleculeParams(mol_h):
        AllChem.MMFFOptimizeMolecule(mol_h, mmffVariant="MMFF94s", maxIters=500)
    else:
        AllChem.UFFOptimizeMolecule(mol_h, maxIters=500)
    return mol_h


def _write_ligand_outputs(
    mol_h: Chem.Mol,
    name: str,
    output_dir: Path,
) -> PreparedLigand:
    output_dir.mkdir(parents=True, exist_ok=True)
    safe_name = _sanitize_filename(name)
    mol_h.SetProp("_Name", safe_name)

    sdf_path = output_dir / f"{safe_name}_prep.sdf"
    writer = Chem.SDWriter(str(sdf_path))
    writer.write(mol_h)
    writer.close()

    prep = MoleculePreparation()
    setups = prep.prepare(mol_h)
    if not setups:
        raise RuntimeError(f"Meeko failed to prepare ligand '{name}'.")

    pdbqt_str, is_ok, err_msg = PDBQTWriterLegacy.write_string(setups[0])
    if not is_ok:
        raise RuntimeError(f"Meeko PDBQT export failed: {err_msg}")

    pdbqt_path = output_dir / f"{safe_name}_prep.pdbqt"
    pdbqt_path.write_text(pdbqt_str, encoding="utf-8")

    mol_no_h = Chem.RemoveHs(mol_h)
    canonical_smiles = Chem.MolToSmiles(mol_no_h, isomericSmiles=True)
    net_charge = int(Chem.GetFormalCharge(mol_h))

    return PreparedLigand(
        name=safe_name,
        smiles=canonical_smiles,
        sdf_path=str(sdf_path.resolve()),
        pdbqt_path=str(pdbqt_path.resolve()),
        num_heavy_atoms=mol_no_h.GetNumAtoms(),
        net_charge=net_charge,
    )


def prepare_ligand_from_smiles(
    smiles: str,
    name: str,
    output_dir: str | Path,
    random_seed: int = 42,
) -> PreparedLigand:
    """Build a 3D minimized conformer (ETKDGv3 + MMFF94s) and Meeko PDBQT from SMILES."""
    mol = Chem.MolFromSmiles(smiles.strip())
    if mol is None:
        raise ValueError(f"Invalid SMILES string: {smiles!r}")
    mol_h = _embed_and_minimize(mol, random_seed=random_seed)
    return _write_ligand_outputs(mol_h, name=name, output_dir=Path(output_dir))


def prepare_ligand_from_sdf(
    sdf_path: str | Path,
    output_dir: str | Path,
    name: Optional[str] = None,
    re_embed: bool = False,
    random_seed: int = 42,
) -> PreparedLigand:
    """Load an SDF molecule (e.g. designed ligand or redocking input) and export PDBQT."""
    src = Path(sdf_path)
    suppl = Chem.SDMolSupplier(str(src), removeHs=False)
    mol = next((m for m in suppl if m is not None), None)
    if mol is None:
        raise ValueError(f"Could not parse any valid molecule from {src}")
    if re_embed:
        mol = Chem.RemoveHs(mol)
        mol.RemoveAllConformers()
    mol_h = _embed_and_minimize(mol, random_seed=random_seed)
    lig_name = name or (mol.GetProp("_Name") if mol.HasProp("_Name") else src.stem)
    return _write_ligand_outputs(mol_h, name=lig_name, output_dir=Path(output_dir))
