"""Fast smoke tests for DockStudio core modules (no slow docking required)."""

from pathlib import Path
import zipfile

from dockstudio.docking import parse_smiles_text
from dockstudio.ligand import (
    compute_ligand_properties,
    mol_to_png_data_uri,
    prepare_ligand_from_smiles,
)
from dockstudio.md import build_md_export_bundle


def test_ligand_prep_ionization_and_md_bundle(tmp_path: Path) -> None:
    lig = prepare_ligand_from_smiles(
        smiles="CC(=O)Oc1ccccc1C(=O)O",  # Aspirin -> carboxylate (-1) at pH 7.4
        name="aspirin",
        output_dir=tmp_path,
        ph=7.4,
        apply_ph_protonation=True,
    )
    assert lig.num_heavy_atoms == 13
    assert lig.net_charge == -1
    assert Path(lig.sdf_path).exists()
    assert Path(lig.pdbqt_path).exists()

    props = compute_ligand_properties(lig.smiles)
    assert props is not None
    assert props.net_charge == -1
    assert props.lipinski_pass is True
    assert mol_to_png_data_uri(lig.smiles).startswith("data:image/png;base64,")

    cands = parse_smiles_text("Aspirin,CC(=O)Oc1ccccc1C(=O)O\nCaffeine,Cn1cnc2c1c(=O)n(C)c(=O)n2C\n")
    assert [c.name for c in cands] == ["Aspirin", "Caffeine"]

    dummy_receptor = tmp_path / "receptor.pdb"
    dummy_receptor.write_text("ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00  0.00           C\nEND\n")

    bundle = build_md_export_bundle(dummy_receptor, lig.sdf_path, pose_rank=1)
    zip_path = tmp_path / "bundle.zip"
    zip_path.write_bytes(bundle)
    with zipfile.ZipFile(zip_path) as zf:
        names = set(zf.namelist())
        assert {"receptor_prepared.pdb", "ligand_pose.sdf", "run_openmm_md.py"} <= names
