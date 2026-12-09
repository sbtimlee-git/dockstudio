"""Fast smoke tests for DockStudio core modules (no slow docking required)."""

from pathlib import Path
import zipfile

from dockstudio.ligand import prepare_ligand_from_smiles
from dockstudio.md import build_md_export_bundle


def test_ligand_prep_and_md_bundle(tmp_path: Path) -> None:
    lig = prepare_ligand_from_smiles(
        smiles="CC(=O)Oc1ccccc1C(=O)O",  # Aspirin
        name="aspirin",
        output_dir=tmp_path,
    )
    assert lig.num_heavy_atoms == 13
    assert Path(lig.sdf_path).exists()
    assert Path(lig.pdbqt_path).exists()

    dummy_receptor = tmp_path / "receptor.pdb"
    dummy_receptor.write_text("ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00  0.00           C\nEND\n")

    bundle = build_md_export_bundle(dummy_receptor, lig.sdf_path, pose_rank=1)
    zip_path = tmp_path / "bundle.zip"
    zip_path.write_bytes(bundle)
    with zipfile.ZipFile(zip_path) as zf:
        names = set(zf.namelist())
        assert {"receptor_prepared.pdb", "ligand_pose.sdf", "run_openmm_md.py"} <= names
