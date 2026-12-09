#!/usr/bin/env python3
"""Step B End-to-End Holo-Holo PROTAC Ternary Complex Benchmark on 5T35 (BRD4+JQ1 + VHL+VH032 -> MZ1)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit.Geometry import Point3D
from scipy.spatial.transform import Rotation

from dockstudio.md import build_md_export_bundle
from dockstudio.pdb import download_structure
from dockstudio.ppi import extract_chain_pdb, load_protein_structure
from dockstudio.protac import PROTACDockingPipeline

MZ1_SMILES = (
    "Cc1c(sc-2c1C(=N[C@H](c3n2c(nn3)C)CC(=O)NCCOCCOCCOCC(=O)"
    "N[C@H](C(=O)N4C[C@@H](C[C@H]4C(=O)NCc5ccc(cc5)c6c(ncs6)C)O)C(C)(C)C)"
    "c7ccc(cc7)Cl)C"
)
JQ1_WARHEAD_SMILES = "Cc1c(sc-2c1C(=N[C@H](c3n2c(nn3)C)CC(=O)N)c4ccc(cc4)Cl)C"
VH032_WARHEAD_SMILES = "CC(C)(C)[C@@H](N)C(=O)N1C[C@@H](O)C[C@H]1C(=O)NCc2ccc(cc2)c3c(ncs3)C"


def _extract_submol_sdf(parent_mol: Chem.Mol, query_smiles: str, out_sdf: Path, name: str) -> Chem.Mol:
    q = Chem.MolFromSmiles(query_smiles)
    match = parent_mol.GetSubstructMatch(q)
    assert match, f"Substructure match failed for {name}"
    # Build clean 3D molecule with exact crystal coordinates of the matched warhead
    sub = Chem.Mol(q)
    conf_p = parent_mol.GetConformer()
    conf_s = Chem.Conformer(sub.GetNumAtoms())
    for q_i, p_i in enumerate(match):
        conf_s.SetAtomPosition(q_i, conf_p.GetAtomPosition(p_i))
    sub.AddConformer(conf_s, assignId=True)
    sub_h = Chem.AddHs(sub, addCoords=True)
    sub_h.SetProp("_Name", name)
    w = Chem.SDWriter(str(out_sdf))
    w.write(sub_h)
    w.close()
    return sub_h


def _transform_mol_to_sdf(mol: Chem.Mol, R: np.ndarray, t: np.ndarray, out_sdf: Path) -> None:
    m = Chem.Mol(mol)
    conf = m.GetConformer()
    for i in range(m.GetNumAtoms()):
        p = conf.GetAtomPosition(i)
        pt = R @ np.array([p.x, p.y, p.z], dtype=float) + t
        conf.SetAtomPosition(i, Point3D(float(pt[0]), float(pt[1]), float(pt[2])))
    w = Chem.SDWriter(str(out_sdf))
    w.write(m)
    w.close()


def main() -> int:
    work_dir = Path("runs/benchmark_5t35_protac")
    work_dir.mkdir(parents=True, exist_ok=True)
    raw_pdb = download_structure("5T35", work_dir / "raw")

    print("[1/4] Preparing Holo Unit A (BRD4 + JQ1) and Holo Unit B (VHL + VH032) from 5T35...", flush=True)
    brd4_pdb = extract_chain_pdb(raw_pdb, ["A"], work_dir / "poi_brd4.pdb", reassign_chain="A")
    vhl_ref_pdb = extract_chain_pdb(raw_pdb, ["D"], work_dir / "e3_vhl_ref.pdb", reassign_chain="B")

    # Extract crystal MZ1 (759 D 301) with exact bond orders
    mz1_lines = [
        l for l in raw_pdb.read_text(encoding="utf-8", errors="replace").splitlines(keepends=True)
        if l.startswith("HETATM") and l[17:20].strip() == "759" and l[21:22] == "D"
    ]
    mz1_lines.append("END\n")
    raw_mz1 = Chem.MolFromPDBBlock("".join(mz1_lines), removeHs=True, sanitize=False)
    ref_mz1 = AllChem.AssignBondOrdersFromTemplate(Chem.MolFromSmiles(MZ1_SMILES), raw_mz1)
    Chem.SanitizeMol(ref_mz1)
    ref_mz1_sdf = work_dir / "ref_mz1_crystal.sdf"
    w = Chem.SDWriter(str(ref_mz1_sdf))
    w.write(ref_mz1)
    w.close()

    wh_a_sdf = work_dir / "warhead_a_jq1.sdf"
    wh_b_ref_sdf = work_dir / "warhead_b_vh032_ref.sdf"
    _extract_submol_sdf(ref_mz1, JQ1_WARHEAD_SMILES, wh_a_sdf, "JQ1_warhead")
    wh_b_ref_mol = _extract_submol_sdf(ref_mz1, VH032_WARHEAD_SMILES, wh_b_ref_sdf, "VH032_warhead")

    # Scramble the entire Holo Unit B (VHL protein + bound VH032 together)
    rng = np.random.default_rng(77)
    R_scr = Rotation.random(random_state=rng).as_matrix()
    t_scr = np.array([-35.0, 42.0, 20.0])

    prot_b_ref = load_protein_structure(vhl_ref_pdb)
    scr_lines = []
    for line in prot_b_ref.pdb_lines:
        pt = np.array([float(line[30:38]), float(line[38:46]), float(line[46:54])], dtype=float)
        pt_s = R_scr @ pt + t_scr
        scr_lines.append(f"{line[:30]}{pt_s[0]:8.3f}{pt_s[1]:8.3f}{pt_s[2]:8.3f}{line[54:]}")
    scr_lines.append("END\n")
    vhl_scr_pdb = work_dir / "e3_vhl_scrambled.pdb"
    vhl_scr_pdb.write_text("".join(scr_lines), encoding="utf-8")

    wh_b_scr_sdf = work_dir / "warhead_b_vh032_scrambled.sdf"
    _transform_mol_to_sdf(wh_b_ref_mol, R_scr, t_scr, wh_b_scr_sdf)

    print("[2/4] Running Holo-Holo PROTACDockingPipeline (PPI + MZ1 PEG3 Linker Fitting)...", flush=True)
    pipeline = PROTACDockingPipeline()
    result = pipeline.run(
        poi_pdb=brd4_pdb,
        warhead_a_sdf=wh_a_sdf,
        e3_pdb=vhl_scr_pdb,
        warhead_b_sdf=wh_b_scr_sdf,
        output_dir=work_dir / "ternary_out",
        protac_smiles=MZ1_SMILES,
        min_linker_dist_a=5.0,
        max_linker_dist_a=13.0,
        n_ppi_samples=10000,
        n_ppi_clusters=18,
        n_output_poses=10,
        n_linker_confs=8,
        seed=42,
        reference_e3_pdb=vhl_ref_pdb,
        reference_protac_sdf=ref_mz1_sdf,
    )

    print(
        f"\n[3/4] Completed in {result.elapsed_seconds:.2f}s | "
        f"Holo-PPI sampled: {result.n_ppi_sampled:,} | Clusters fitted: {result.n_ppi_clusters}"
    )
    print(
        "  Rank | Ternary | PPI Sc | Strain | LkClash | WH-A/B RMSD | Exit d | E3 L-RMSD | MZ1 RMSD"
    )
    for p in result.poses:
        m = p.ppi_metrics
        lrmsd = f"{p.l_rmsd_a:6.2f}" if p.l_rmsd_a is not None else "   N/A"
        prmsd = f"{p.protac_rmsd_a:6.2f}" if p.protac_rmsd_a is not None else "   N/A"
        print(
            f"  {p.rank:4d} | {p.ternary_score:7.2f} | {m.ppi_score:6.2f} | "
            f"{(p.linker_strain_kcal_mol or 0):6.1f} | {p.linker_clashes:7d} | "
            f"{(p.warhead_a_rmsd_a or 0):4.2f} / {(p.warhead_b_rmsd_a or 0):4.2f} | "
            f"{(m.exit_distance_a or 0):6.2f} | {lrmsd} A  | {prmsd} A"
        )

    assert result.poses, "Expected at least one fitted ternary complex pose."
    top = result.poses[0]
    print("\n[4/4] Verifying OpenMM Ternary MD Bundle export (Chain A POI + Chain B E3 + MZ1.sdf)...", flush=True)
    md_zip = build_md_export_bundle(top.complex_pdb_path, top.protac_sdf_path, pose_rank=1)
    bundle_path = work_dir / "5t35_ternary_rank1_openmm_md.zip"
    bundle_path.write_bytes(md_zip)
    print(f"  Saved Ternary MD bundle ({len(md_zip):,} bytes): {bundle_path}")

    best_lrmsd = min((p.l_rmsd_a for p in result.poses if p.l_rmsd_a is not None), default=None)
    best_mz1 = min((p.protac_rmsd_a for p in result.poses if p.protac_rmsd_a is not None), default=None)
    print(f"\nSummary: Best E3 L-RMSD = {best_lrmsd} A | Best MZ1 PROTAC RMSD = {best_mz1} A")
    return 0


if __name__ == "__main__":
    sys.exit(main())
