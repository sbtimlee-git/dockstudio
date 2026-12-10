"""Unit tests for Phase 4 upgrades: chain/metal/NMR prep, flexible side-chain PDBQT, microstates, complexity guard."""

import io
import json
import zipfile
from pathlib import Path

from rdkit import Chem
from rdkit.Chem import AllChem

from dockstudio.docking import (
    augment_vina_maps_for_metals,
    detect_metal_coordination_sites,
)
from dockstudio.ligand import enumerate_ph_microstates, recommended_exhaustiveness
from dockstudio.md import (
    build_colab_md_notebook_json,
    build_md_export_bundle,
    load_ensemble_from_structures,
)
from dockstudio.pdb import (
    count_sidechain_torsions,
    evaluate_torsion_budget,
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


def test_metal_coordination_tz_detection_and_map_augmentation(tmp_path: Path) -> None:
    # Synthetic tetrahedral Zn at origin coordinated by 3 His NE2 atoms in -z hemisphere
    pdbqt_lines = [
        f"ATOM      1  NE2 HIS A  94    {1.5:8.3f}{0.0:8.3f}{-1.4:8.3f}  1.00 10.00    -0.300 NA",
        f"ATOM      2  NE2 HIS A  96    {-0.75:8.3f}{1.30:8.3f}{-1.4:8.3f}  1.00 10.00    -0.300 NA",
        f"ATOM      3  NE2 HIS A 119    {-0.75:8.3f}{-1.30:8.3f}{-1.4:8.3f}  1.00 10.00    -0.300 NA",
        f"HETATM    4 ZN    ZN A 262    {0.0:8.3f}{0.0:8.3f}{0.0:8.3f}  1.00 10.00     2.000 Zn",
    ]
    rec_pdbqt = tmp_path / "zn_site.pdbqt"
    rec_pdbqt.write_text("\n".join(pdbqt_lines) + "\n", encoding="utf-8")

    sites = detect_metal_coordination_sites(rec_pdbqt, box_center=(0.0, 0.0, 0.0), box_size=(16.0, 16.0, 16.0))
    assert len(sites) == 1
    tz = sites[0]["tz_xyz"]
    assert sites[0]["metal"] == "ZN"
    assert sites[0]["label"] == "A:ZN262"
    assert sites[0]["protein_donors"] == 3
    # Open tetrahedral apex must point along +z at ~2.02 A
    assert abs(tz[0]) < 0.05 and abs(tz[1]) < 0.05 and abs(tz[2] - 2.02) < 0.05

    # Build tiny synthetic 11x11x11 Vina internal maps (.N_DA.map and .N_D.map)
    header = (
        "GRID_PARAMETER_FILE NONE\n"
        "GRID_DATA_FILE NONE\n"
        "MACROMOLECULE NONE\n"
        "SPACING 1.0\n"
        "NELEMENTS 10 10 10\n"
        "CENTER 0.0 0.0 0.0\n"
    )
    zeros = "\n".join(["0.000"] * (11 * 11 * 11)) + "\n"
    prefix = tmp_path / "vina_maps"
    Path(f"{prefix}.N_DA.map").write_text(header + zeros, encoding="utf-8")
    Path(f"{prefix}.N_D.map").write_text(header + zeros, encoding="utf-8")

    modified = augment_vina_maps_for_metals(prefix, sites)
    assert "N_DA" in modified
    assert "N_D" not in modified

    nda_vals = [float(x) for x in Path(f"{prefix}.N_DA.map").read_text().splitlines()[6:]]
    nd_vals = [float(x) for x in Path(f"{prefix}.N_D.map").read_text().splitlines()[6:]]
    assert min(nda_vals) < -3.5  # Deep attractive chelation well near TZ=(0,0,2)
    assert min(nd_vals) == 0.0   # Amide N_D intentionally untouched


def test_torsion_budget_guard() -> None:
    assert count_sidechain_torsions("PHE") == 2
    assert count_sidechain_torsions("MET") == 3
    assert count_sidechain_torsions("ARG") == 4
    assert count_sidechain_torsions("LYS") == 5
    assert count_sidechain_torsions("ALA") == 0

    b_ok = evaluate_torsion_budget(4, ["A:PHE42", "A:TYR45"])
    assert b_ok["total_torsions"] == 4 + 2 + 3
    assert b_ok["level"] == "ok"

    b_caution = evaluate_torsion_budget(10, ["A:PHE42", "A:MET39"])
    assert b_caution["total_torsions"] == 15
    assert b_caution["level"] == "caution"

    b_high = evaluate_torsion_budget(12, ["A:ARG38", "A:MET39", "A:PHE42", "A:TYR45"])
    assert b_high["total_torsions"] == 12 + 4 + 3 + 2 + 3
    assert b_high["level"] == "high"
    assert "ARG38" in str(b_high["message"])


def test_colab_notebook_and_multiframe_ensemble_loader(tmp_path: Path) -> None:
    nb_json = build_colab_md_notebook_json()
    nb = json.loads(nb_json)
    assert nb["nbformat"] == 4
    assert len(nb["cells"]) >= 5
    full_src = "\n".join("".join(c["source"]) for c in nb["cells"])
    assert "md_ensemble_snapshots.pdb" in full_src

    pdb_file = _write_two_model_metal_pdb(tmp_path / "traj_2frames.pdb")
    mol = Chem.AddHs(Chem.MolFromSmiles("CCO"))
    AllChem.EmbedMolecule(mol, randomSeed=42)
    sdf_file = tmp_path / "lig.sdf"
    w = Chem.SDWriter(str(sdf_file))
    w.write(mol)
    w.close()

    bundle_bytes = build_md_export_bundle(pdb_file, sdf_file, pose_rank=1)
    with zipfile.ZipFile(io.BytesIO(bundle_bytes), "r") as zf:
        names = set(zf.namelist())
        assert {
            "receptor_prepared.pdb",
            "ligand_pose.sdf",
            "run_openmm_md.py",
            "DockStudio_OpenMM_MD_Colab.ipynb",
        }.issubset(names)

    ens = load_ensemble_from_structures([pdb_file], work_dir=tmp_path / "ens_load", max_frames_per_file=4)
    assert len(ens) == 2
    assert ens[0][1].selected_model == 1
    assert ens[1][1].selected_model == 2


def test_i18n_kr_en_helpers() -> None:
    import re
    from dockstudio.i18n import (
        LANG_EN,
        LANG_KR,
        format_complexity_warn,
        format_torsion_budget_msg,
        get_changelog_rows,
        get_nav_items,
        get_tab7_markdown,
        tr,
    )

    hangul = re.compile(r"[\uAC00-\uD7A3]")
    assert tr("안녕", "Hello", LANG_KR) == "안녕"
    assert tr("안녕", "Hello", LANG_EN) == "Hello"

    en_nav = get_nav_items(LANG_EN)
    assert len(en_nav) == 7
    assert all(not hangul.search(lbl) for _, lbl in en_nav)

    en_log = get_changelog_rows(LANG_EN)
    assert en_log[0]["Phase"] == "Phase 6"
    assert all(not hangul.search(str(v)) for row in en_log for v in row.values())

    assert not hangul.search(get_tab7_markdown(LANG_EN))
    warn_en = format_complexity_warn(16, LANG_EN)
    assert warn_en is not None and not hangul.search(warn_en)

    b_high = evaluate_torsion_budget(12, ["A:ARG38", "A:MET39", "A:PHE42", "A:TYR45"])
    msg_en = format_torsion_budget_msg(b_high, LANG_EN)
    assert "ARG38" in msg_en and not hangul.search(msg_en)
