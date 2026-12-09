"""One-click 5T35 (BRD4 BD2 + VHL / MZ1) PROTAC Holo-Holo benchmark dataset builder."""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit.Geometry import Point3D
from scipy.spatial.transform import Rotation

from dockstudio.pdb import download_structure
from dockstudio.ppi import extract_chain_pdb, load_protein_structure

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
    if not match:
        raise RuntimeError(f"Failed to match {name} onto 5T35 MZ1 crystal ligand.")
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


def prepare_5t35_example(work_dir: str | Path) -> Dict[str, str]:
    """Download 5T35 and prepare Holo Unit A (BRD4+JQ1) and scrambled Holo Unit B (VHL+VH032)."""
    out_dir = Path(work_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_pdb = download_structure("5T35", out_dir / "raw")

    poi_pdb = out_dir / "5t35_poi_brd4.pdb"
    e3_ref_pdb = out_dir / "5t35_e3_vhl_ref.pdb"
    e3_scr_pdb = out_dir / "5t35_e3_vhl_unbound.pdb"
    wh_a_sdf = out_dir / "5t35_warhead_jq1.sdf"
    wh_b_scr_sdf = out_dir / "5t35_warhead_vh032_unbound.sdf"
    ref_mz1_sdf = out_dir / "5t35_ref_mz1.sdf"

    if not all(p.exists() and p.stat().st_size > 0 for p in (poi_pdb, e3_ref_pdb, e3_scr_pdb, wh_a_sdf, wh_b_scr_sdf, ref_mz1_sdf)):
        extract_chain_pdb(raw_pdb, ["A"], poi_pdb, reassign_chain="A")
        extract_chain_pdb(raw_pdb, ["D"], e3_ref_pdb, reassign_chain="B")

        mz1_lines = [
            l for l in raw_pdb.read_text(encoding="utf-8", errors="replace").splitlines(keepends=True)
            if l.startswith("HETATM") and l[17:20].strip() == "759" and l[21:22] == "D"
        ]
        mz1_lines.append("END\n")
        raw_mz1 = Chem.MolFromPDBBlock("".join(mz1_lines), removeHs=True, sanitize=False)
        ref_mz1 = AllChem.AssignBondOrdersFromTemplate(Chem.MolFromSmiles(MZ1_SMILES), raw_mz1)
        Chem.SanitizeMol(ref_mz1)
        w = Chem.SDWriter(str(ref_mz1_sdf))
        w.write(ref_mz1)
        w.close()

        _extract_submol_sdf(ref_mz1, JQ1_WARHEAD_SMILES, wh_a_sdf, "JQ1_warhead")
        wh_b_ref_mol = _extract_submol_sdf(ref_mz1, VH032_WARHEAD_SMILES, out_dir / "5t35_warhead_vh032_ref.sdf", "VH032_warhead")

        # Scramble Holo Unit B (VHL + VH032 together) to simulate independent E3 docking input
        rng = np.random.default_rng(77)
        R_scr = Rotation.random(random_state=rng).as_matrix()
        t_scr = np.array([-35.0, 42.0, 20.0])

        prot_b_ref = load_protein_structure(e3_ref_pdb)
        scr_lines = []
        for line in prot_b_ref.pdb_lines:
            pt = np.array([float(line[30:38]), float(line[38:46]), float(line[46:54])], dtype=float)
            pt_s = R_scr @ pt + t_scr
            scr_lines.append(f"{line[:30]}{pt_s[0]:8.3f}{pt_s[1]:8.3f}{pt_s[2]:8.3f}{line[54:]}")
        scr_lines.append("END\n")
        e3_scr_pdb.write_text("".join(scr_lines), encoding="utf-8")

        m_scr = Chem.Mol(wh_b_ref_mol)
        conf = m_scr.GetConformer()
        for i in range(m_scr.GetNumAtoms()):
            p = conf.GetAtomPosition(i)
            pt = R_scr @ np.array([p.x, p.y, p.z], dtype=float) + t_scr
            conf.SetAtomPosition(i, Point3D(float(pt[0]), float(pt[1]), float(pt[2])))
        w2 = Chem.SDWriter(str(wh_b_scr_sdf))
        w2.write(m_scr)
        w2.close()

    return {
        "poi_label": "5T35 BRD4 (Chain A)",
        "poi_pdb": str(poi_pdb.resolve()),
        "warhead_a_label": "JQ1 (warhead A)",
        "warhead_a_sdf": str(wh_a_sdf.resolve()),
        "e3_label": "5T35 VHL (Chain D, unbound)",
        "e3_pdb": str(e3_scr_pdb.resolve()),
        "warhead_b_label": "VH032 (warhead B)",
        "warhead_b_sdf": str(wh_b_scr_sdf.resolve()),
        "protac_smiles": MZ1_SMILES,
        "reference_e3_pdb": str(e3_ref_pdb.resolve()),
        "reference_protac_sdf": str(ref_mz1_sdf.resolve()),
    }
