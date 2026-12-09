"""Small-molecule ligand pH ionization (Dimorphite-DL), microstate listing, 3D conformer generation, and Meeko PDBQT export."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

from dimorphite_dl import protonate_smiles as _dimorphite_protonate
from meeko import MoleculePreparation, PDBQTWriterLegacy
from rdkit import Chem
from rdkit.Chem import AllChem, rdMolDescriptors

from dockstudio.core.models import PreparedLigand


def _sanitize_filename(name: str) -> str:
    cleaned = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in name.strip())
    return cleaned or "ligand"


def recommended_exhaustiveness(num_rotatable_bonds: int) -> Tuple[int, Optional[str]]:
    """Return (recommended_exhaustiveness, warning_message_or_None) for office-PC CPU runtimes."""
    if num_rotatable_bonds >= 15:
        return (
            4,
            f"회전 결합이 {num_rotatable_bonds}개로 매우 많아(≥15) 기본 exhaustiveness=8 실행 시 CPU에서 5~10분 이상 걸릴 수 있습니다. "
            "exhaustiveness=4로 낮추거나(또는 대형 분자는 6번 PROTAC/프래그먼트 모드로) 실행을 권장합니다.",
        )
    if num_rotatable_bonds >= 12:
        return (
            6,
            f"회전 결합이 {num_rotatable_bonds}개로 다소 많습니다(12~14). 빠른 탐색을 원하면 exhaustiveness=6 사용을 권장합니다.",
        )
    return 8, None


def enumerate_ph_microstates(
    smiles: str,
    ph: float = 7.4,
    max_states: int = 8,
) -> List[Dict[str, object]]:
    """Enumerate physiological ionization microstates around `ph` via Dimorphite-DL."""
    raw_mol = Chem.MolFromSmiles(smiles.strip())
    if raw_mol is None:
        raise ValueError(f"Invalid SMILES string: {smiles!r}")
    canonical = Chem.MolToSmiles(raw_mol, isomericSmiles=True)

    try:
        variants = _dimorphite_protonate(
            canonical,
            ph_min=float(ph),
            ph_max=float(ph),
            precision=0.5,
            max_variants=32,
            validate_output=True,
        )
    except Exception:
        variants = [canonical]

    seen: set[str] = set()
    parsed = []
    for var_smi in variants:
        m = Chem.MolFromSmiles(var_smi)
        if m is None:
            continue
        smi_c = Chem.MolToSmiles(m, isomericSmiles=True)
        if smi_c in seen:
            continue
        seen.add(smi_c)
        charged_atoms = int(sum(abs(a.GetFormalCharge()) for a in m.GetAtoms()))
        net_q = int(Chem.GetFormalCharge(m))
        parsed.append((charged_atoms, abs(net_q), net_q, smi_c))

    if not parsed:
        net_q = int(Chem.GetFormalCharge(raw_mol))
        charged_atoms = int(sum(abs(a.GetFormalCharge()) for a in raw_mol.GetAtoms()))
        parsed.append((charged_atoms, abs(net_q), net_q, canonical))

    # Also ensure original input SMILES is offered as an explicit choice if distinct
    if canonical not in seen:
        net_q = int(Chem.GetFormalCharge(raw_mol))
        charged_atoms = int(sum(abs(a.GetFormalCharge()) for a in raw_mol.GetAtoms()))
        parsed.append((charged_atoms + 50, abs(net_q), net_q, canonical))

    parsed.sort(key=lambda item: (item[0], item[1], item[3]))
    results: List[Dict[str, object]] = []
    for idx, (charged_atoms, _abs_q, net_q, smi_c) in enumerate(parsed[:max_states]):
        results.append(
            {
                "smiles": smi_c,
                "net_charge": net_q,
                "charged_atoms": charged_atoms if charged_atoms < 50 else charged_atoms - 50,
                "is_default": idx == 0,
            }
        )
    return results


def protonate_smiles_at_ph(smiles: str, ph: float = 7.4) -> str:
    """Return the dominant physiological ionization microstate at target pH via Dimorphite-DL."""
    states = enumerate_ph_microstates(smiles, ph=ph, max_states=1)
    return str(states[0]["smiles"])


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
    input_smiles: Optional[str] = None,
    ph: float = 7.4,
    ph_protonated: bool = False,
    microstate_candidates: Optional[List[Dict[str, object]]] = None,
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
    rot_bonds = int(rdMolDescriptors.CalcNumRotatableBonds(mol_no_h))

    return PreparedLigand(
        name=safe_name,
        smiles=canonical_smiles,
        input_smiles=input_smiles or canonical_smiles,
        sdf_path=str(sdf_path.resolve()),
        pdbqt_path=str(pdbqt_path.resolve()),
        num_heavy_atoms=mol_no_h.GetNumAtoms(),
        num_rotatable_bonds=rot_bonds,
        net_charge=net_charge,
        ph=ph,
        ph_protonated=ph_protonated,
        microstate_candidates=microstate_candidates or [],
    )


def prepare_ligand_from_smiles(
    smiles: str,
    name: str,
    output_dir: str | Path,
    ph: float = 7.4,
    apply_ph_protonation: bool = True,
    selected_microstate_smiles: Optional[str] = None,
    random_seed: int = 42,
) -> PreparedLigand:
    """Ionize at target pH (optional), build 3D conformer (ETKDGv3 + MMFF94s), and export PDBQT."""
    raw_smi = smiles.strip()
    mol_check = Chem.MolFromSmiles(raw_smi)
    if mol_check is None:
        raise ValueError(f"Invalid SMILES string: {smiles!r}")
    orig_canonical = Chem.MolToSmiles(mol_check, isomericSmiles=True)

    candidates = enumerate_ph_microstates(orig_canonical, ph=ph) if apply_ph_protonation else []
    if selected_microstate_smiles:
        target_smi = selected_microstate_smiles.strip()
    elif apply_ph_protonation and candidates:
        target_smi = str(candidates[0]["smiles"])
    else:
        target_smi = orig_canonical

    mol = Chem.MolFromSmiles(target_smi)
    if mol is None:
        mol = mol_check
        target_smi = orig_canonical

    mol_h = _embed_and_minimize(mol, random_seed=random_seed)
    return _write_ligand_outputs(
        mol_h,
        name=name,
        output_dir=Path(output_dir),
        input_smiles=orig_canonical,
        ph=ph,
        ph_protonated=apply_ph_protonation,
        microstate_candidates=candidates,
    )


def prepare_ligand_from_sdf(
    sdf_path: str | Path,
    output_dir: str | Path,
    name: Optional[str] = None,
    re_embed: bool = False,
    ph: float = 7.4,
    apply_ph_protonation: bool = False,
    random_seed: int = 42,
) -> PreparedLigand:
    """Load an SDF molecule and export PDBQT (with optional pH ionization + re-embedding)."""
    src = Path(sdf_path)
    suppl = Chem.SDMolSupplier(str(src), removeHs=False)
    mol = next((m for m in suppl if m is not None), None)
    if mol is None:
        raise ValueError(f"Could not parse any valid molecule from {src}")

    lig_name = name or (mol.GetProp("_Name") if mol.HasProp("_Name") else src.stem)
    orig_smi = Chem.MolToSmiles(Chem.RemoveHs(mol), isomericSmiles=True)

    if apply_ph_protonation:
        return prepare_ligand_from_smiles(
            smiles=orig_smi,
            name=lig_name,
            output_dir=output_dir,
            ph=ph,
            apply_ph_protonation=True,
            random_seed=random_seed,
        )

    if re_embed:
        mol = Chem.RemoveHs(mol)
        mol.RemoveAllConformers()
    mol_h = _embed_and_minimize(mol, random_seed=random_seed)
    return _write_ligand_outputs(
        mol_h,
        name=lig_name,
        output_dir=Path(output_dir),
        input_smiles=orig_smi,
        ph=ph,
        ph_protonated=False,
    )
