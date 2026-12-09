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
