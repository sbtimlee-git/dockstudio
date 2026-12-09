"""Unit tests for Phase 4 upgrades: chain/metal/NMR prep, flexible side-chain PDBQT, microstates, complexity guard."""

from pathlib import Path

from dockstudio.ligand import enumerate_ph_microstates, recommended_exhaustiveness
from dockstudio.pdb import (
    inspect_structure_metadata,
    prepare_receptor,
    split_receptor_pdbqt_flexible,
    strip_flex_residues_from_docked_pdbqt,
)


def _write_two_model_metal_pdb(path: Path) -> Path:
    pdb = """MODEL        1
ATOM      1  N   PHE A  42      -1.450   0.000   0.000  1.00 20.00           N
ATOM      2  CA  PHE A  42       0.000   0.000   0.000  1.00 20.00           C
ATOM      3  C   PHE A  42       0.550   1.400   0.000  1.00 20.00           C
ATOM      4  O   PHE A  42       1.750   1.500   0.000  1.00 20.00           O
ATOM      5  CB  PHE A  42       0.500  -0.750   1.250  1.00 20.00           C
ATOM      6  CG  PHE A  42       2.000  -0.750   1.250  1.00 20.00           C
ATOM      7  CD1 PHE A  42       2.700   0.450   1.250  1.00 20.00           C
ATOM      8  CD2 PHE A  42       2.700  -1.950   1.250  1.00 20.00           C
ATOM      9  CE1 PHE A  42       4.100   0.450   1.250  1.00 20.00           C
ATOM     10  CE2 PHE A  42       4.100  -1.950   1.250  1.00 20.00           C
ATOM     11  CZ  PHE A  42       4.800  -0.750   1.250  1.00 20.00           C
ATOM     12  N   ALA B  10      12.000   0.000   0.000  1.00 20.00           N
ATOM     13  CA  ALA B  10      13.450   0.000   0.000  1.00 20.00           C
ATOM     14  C   ALA B  10      14.000   1.400   0.000  1.00 20.00           C
ATOM     15  O   ALA B  10      15.200   1.500   0.000  1.00 20.00           O
HETATM   16 ZN    ZN A 201       2.000   2.000   2.000  1.00 20.00          ZN
ENDMDL
MODEL        2
ATOM      1  N   PHE A  42      -1.450   0.000   1.000  1.00 20.00           N
ATOM      2  CA  PHE A  42       0.000   0.000   1.000  1.00 20.00           C
ATOM      3  C   PHE A  42       0.550   1.400   1.000  1.00 20.00           C
ATOM      4  O   PHE A  42       1.750   1.500   1.000  1.00 20.00           O
ATOM      5  CB  PHE A  42       0.500  -0.750   2.250  1.00 20.00           C
ATOM      6  CG  PHE A  42       2.000  -0.750   2.250  1.00 20.00           C
ATOM      7  CD1 PHE A  42       2.700   0.450   2.250  1.00 20.00           C
ATOM      8  CD2 PHE A  42       2.700  -1.950   2.250  1.00 20.00           C
ATOM      9  CE1 PHE A  42       4.100   0.450   2.250  1.00 20.00           C
ATOM     10  CE2 PHE A  42       4.100  -1.950   2.250  1.00 20.00           C
ATOM     11  CZ  PHE A  42       4.800  -0.750   2.250  1.00 20.00           C
HETATM   16 ZN    ZN A 201       2.000   2.000   3.000  1.00 20.00          ZN
ENDMDL
END
"""
    path.write_text(pdb, encoding="utf-8")
    return path


def test_chain_metal_nmr_and_flex_pdbqt(tmp_path: Path) -> None:
    pdb_file = _write_two_model_metal_pdb(tmp_path / "mini_nmr.pdb")

    meta = inspect_structure_metadata(pdb_file)
    assert meta["num_models"] == 2
    assert meta["chains"] == ["A", "B"]
    assert "ZN" in meta["metals_cofactors"]

    rec = prepare_receptor(
        pdb_id_or_path=pdb_file,
        work_dir=tmp_path / "prep_a_m2",
        chains=["A"],
        model_index=2,
        keep_metals=True,
    )
    assert rec.selected_chains == ["A"]
    assert rec.selected_model == 2
    assert rec.num_models == 2
    assert "ZN" in rec.kept_metals_cofactors
    pdbqt_txt = Path(rec.receptor_pdbqt_path).read_text(encoding="utf-8")
    assert "Zn" in pdbqt_txt
    assert " B " not in pdbqt_txt

    rigid_p, flex_p, applied = split_receptor_pdbqt_flexible(
        rec.receptor_pdbqt_path, ["A:PHE42"], tmp_path / "flex"
    )
    assert applied == ["A:PHE42"]
    flex_txt = flex_p.read_text(encoding="utf-8")
    assert "BEGIN_RES PHE A  42" in flex_txt
    assert "BRANCH   1   2" in flex_txt
    assert "ENDBRANCH   1   2" in flex_txt
    assert "END_RES PHE A  42" in flex_txt

    # Ensure ligand stripper removes BEGIN_RES..END_RES cleanly
    fake_dock = "MODEL 1\nROOT\nATOM 1 C UNL 1 0 0 0 1 0 0 C\nENDROOT\n" + flex_txt + "ENDMDL\n"
    stripped = strip_flex_residues_from_docked_pdbqt(fake_dock)
    assert "BEGIN_RES" not in stripped and "UNL" in stripped


def test_microstates_and_complexity_guard() -> None:
    states = enumerate_ph_microstates("CC(C)Cc1ccc(C(C)C(=O)O)cc1", ph=7.4)  # Ibuprofen
    assert len(states) >= 1
    assert states[0]["net_charge"] == -1

    exh_low, warn_low = recommended_exhaustiveness(6)
    assert exh_low == 8 and warn_low is None
    exh_high, warn_high = recommended_exhaustiveness(16)
    assert exh_high == 4 and warn_high is not None
