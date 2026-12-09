"""Fast unit tests for Step B PROTAC linker joining, substructure/MCS mapping, and 3D fitting."""

from pathlib import Path
import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit.Geometry import Point3D
from scipy.spatial import cKDTree

from dockstudio.protac import (
    BUILTIN_LINKERS,
    fit_protac_to_holo_pose,
    join_warheads_with_linker,
    match_warheads_to_protac,
)


def _embed_shifted(smiles: str, shift: tuple[float, float, float]) -> Chem.Mol:
    m = Chem.AddHs(Chem.MolFromSmiles(smiles))
    AllChem.EmbedMolecule(m, AllChem.ETKDGv3())
    AllChem.MMFFOptimizeMolecule(m)
    conf = m.GetConformer()
    sx, sy, sz = shift
    for i in range(m.GetNumAtoms()):
        p = conf.GetAtomPosition(i)
        conf.SetAtomPosition(i, Point3D(p.x + sx, p.y + sy, p.z + sz))
    return m


def test_linker_joining_and_constrained_3d_fit() -> None:
    wh_a = _embed_shifted("c1ccccc1C(=O)N", (0.0, 0.0, 0.0))     # Benzamide warhead A
    wh_b = _embed_shifted("Nc1ccc(Cl)cc1", (11.0, 0.0, 0.0))     # Chloroaniline warhead B

    wa_nh = Chem.RemoveHs(wh_a)
    wb_nh = Chem.RemoveHs(wh_b)
    exit_a = next(a.GetIdx() for a in wa_nh.GetAtoms() if a.GetSymbol() == "N")
    exit_b = next(a.GetIdx() for a in wb_nh.GetAtoms() if a.GetSymbol() == "N")

    peg2 = next(l for l in BUILTIN_LINKERS if l.name == "PEG2_amide")
    full_protac, map_a, map_b = join_warheads_with_linker(wa_nh, exit_a, wb_nh, exit_b, peg2.smiles)
    assert full_protac.GetNumAtoms() > wa_nh.GetNumAtoms() + wb_nh.GetNumAtoms()
    assert set(map_a.values()).isdisjoint(map_b.values())

    # Verify substructure matching also recovers disjoint maps cleanly
    m_a2, m_b2 = match_warheads_to_protac(full_protac, wa_nh, wb_nh)
    assert len(m_a2) == wa_nh.GetNumAtoms()
    assert len(m_b2) == wb_nh.GetNumAtoms()
    assert set(m_a2.values()).isdisjoint(m_b2.values())

    # Dummy faraway protein trees so there are zero protein clashes
    far_tree_a = cKDTree(np.array([[-30.0, 0.0, 0.0]]))
    far_tree_b = cKDTree(np.array([[40.0, 0.0, 0.0]]))

    fitted = fit_protac_to_holo_pose(
        protac_mol=full_protac,
        warhead_a_mol=wh_a,
        warhead_b_mol_transformed=wh_b,
        prot_a_tree=far_tree_a,
        prot_b_t_tree=far_tree_b,
        map_a=map_a,
        map_b=map_b,
        n_conformers=4,
        seed=42,
    )
    assert fitted is not None
    assert fitted.warhead_a_rmsd < 0.5
    assert fitted.warhead_b_rmsd < 0.5
    assert fitted.linker_clashes == 0

    # Verify granular interaction breakdown separates Warhead A, Warhead B, and Linker
    from dockstudio.protac import analyze_ligand_protein_contacts, analyze_protac_interactions

    conf = fitted.mol_h.GetConformer()
    # Place 3 synthetic protein residues near Warhead A, Warhead B, and Linker respectively
    idx_a = next(iter(map_a.values()))
    idx_b = next(iter(map_b.values()))
    linker_indices = [
        i for i in range(full_protac.GetNumAtoms())
        if i not in set(map_a.values()) and i not in set(map_b.values())
    ]
    idx_l = linker_indices[len(linker_indices) // 2]
    pa = conf.GetAtomPosition(idx_a)
    pb = conf.GetAtomPosition(idx_b)
    pl = conf.GetAtomPosition(idx_l)

    import tempfile
    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        complex_pdb = td_path / "complex.pdb"
        complex_pdb.write_text(
            f"ATOM      1  OD1 ASP A  10    {pa.x + 2.8:8.3f}{pa.y:8.3f}{pa.z:8.3f}  1.00  0.00           O\n"
            f"ATOM      2  NZ  LYS B  20    {pb.x + 2.8:8.3f}{pb.y:8.3f}{pb.z:8.3f}  1.00  0.00           N\n"
            f"ATOM      3  CD1 LEU A  30    {pl.x:8.3f}{pl.y + 3.2:8.3f}{pl.z:8.3f}  1.00  0.00           C\n"
            "END\n",
            encoding="utf-8",
        )
        protac_sdf = td_path / "protac.sdf"
        wa_sdf = td_path / "wa.sdf"
        wb_sdf = td_path / "wb.sdf"
        for p, m in [(protac_sdf, fitted.mol_h), (wa_sdf, wh_a), (wb_sdf, wh_b)]:
            w = Chem.SDWriter(str(p))
            w.write(m)
            w.close()

        bd = analyze_protac_interactions(complex_pdb, protac_sdf, wa_sdf, wb_sdf, ppi_contacts=[], cutoff_a=4.0)
        assert any(c.residue_label == "A:ASP10" for c in bd.warhead_a_contacts)
        assert any(c.residue_label == "B:LYS20" for c in bd.warhead_b_contacts)
        assert any(c.residue_label == "A:LEU30" for c in bd.linker_contacts)

        single_a = analyze_ligand_protein_contacts(complex_pdb, wa_sdf, part_name="Ligand A", cutoff_a=4.0)
        assert any(c.residue_label == "A:ASP10" for c in single_a)

