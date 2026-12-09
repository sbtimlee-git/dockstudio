"""PROTAC linker library, covalent warhead joining, and constrained 3D conformer fitting."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem, rdFMCS
from rdkit.Geometry import Point3D
from scipy.spatial import cKDTree

from dockstudio.ppi.scoring import ProteinStructure
from dockstudio.protac.models import LinkerPreset

BUILTIN_LINKERS: List[LinkerPreset] = [
    LinkerPreset(
        name="PEG1_amide",
        description="Short PEG1 linker (-CH2CH2OCH2C(=O)-)",
        smiles="[*:1]CCOCC(=O)[*:2]",
        min_span_a=4.0,
        max_span_a=9.5,
    ),
    LinkerPreset(
        name="PEG2_amide",
        description="Medium PEG2 linker",
        smiles="[*:1]CCOCCOCC(=O)[*:2]",
        min_span_a=4.5,
        max_span_a=12.5,
    ),
    LinkerPreset(
        name="PEG3_amide (MZ1-like)",
        description="Classic MZ1-style PEG3 linker",
        smiles="[*:1]CCOCCOCCOCC(=O)[*:2]",
        min_span_a=5.0,
        max_span_a=15.5,
    ),
    LinkerPreset(
        name="PEG4_amide",
        description="Long PEG4 linker",
        smiles="[*:1]CCOCCOCCOCCOCC(=O)[*:2]",
        min_span_a=5.5,
        max_span_a=18.5,
    ),
    LinkerPreset(
        name="Alkyl_C4",
        description="Flexible C4 alkyl chain",
        smiles="[*:1]CCCC[*:2]",
        min_span_a=3.8,
        max_span_a=7.5,
    ),
    LinkerPreset(
        name="Alkyl_C6",
        description="Flexible C6 alkyl chain",
        smiles="[*:1]CCCCCC[*:2]",
        min_span_a=4.5,
        max_span_a=10.5,
    ),
    LinkerPreset(
        name="Alkyl_C8",
        description="Flexible C8 alkyl chain",
        smiles="[*:1]CCCCCCCC[*:2]",
        min_span_a=5.0,
        max_span_a=13.5,
    ),
    LinkerPreset(
        name="Piperazine_C4",
        description="Semi-rigid piperazine-alkyl linker",
        smiles="[*:1]CCN1CCN(CC[*:2])CC1",
        min_span_a=5.5,
        max_span_a=12.5,
    ),
]


@dataclass
class FittedProtacPose:
    mol_h: Chem.Mol
    warhead_a_rmsd: float
    warhead_b_rmsd: float
    linker_clashes: int
    bound_energy: float
    strain_kcal_mol: float
    linker_atom_indices: List[int]


def auto_detect_exit_atom(
    warhead_mol: Chem.Mol,
    protein: ProteinStructure,
) -> Tuple[int, np.ndarray, np.ndarray]:
    """Heuristically pick the most solvent-exposed non-ring/terminal heavy atom as exit vector."""
    mol_no_h = Chem.RemoveHs(Chem.Mol(warhead_mol))
    conf = mol_no_h.GetConformer()
    best_idx = 0
    best_score = -1e9
    coords = np.array([list(conf.GetAtomPosition(i)) for i in range(mol_no_h.GetNumAtoms())], dtype=float)
    dists_to_prot, _ = protein.tree.query(coords, k=1)

    for i, atom in enumerate(mol_no_h.GetAtoms()):
        # Prefer solvent-exposed atoms (farther from protein center & surface) with low degree
        dist_prot = float(dists_to_prot[i])
        dist_center = float(np.linalg.norm(coords[i] - protein.center))
        deg = atom.GetDegree()
        elem_bonus = 1.2 if atom.GetSymbol() in ("N", "O") and deg <= 2 else (0.5 if deg == 1 else 0.0)
        ring_pen = -1.5 if atom.IsInRing() else 0.0
        score = dist_prot * 1.5 + dist_center * 0.12 + elem_bonus + ring_pen
        if score > best_score:
            best_score = score
            best_idx = i

    anchor = coords[best_idx]
    lig_center = coords.mean(axis=0)
    out_vec = anchor - lig_center
    norm = float(np.linalg.norm(out_vec))
    out_unit = out_vec / norm if norm > 1e-6 else np.array([1.0, 0.0, 0.0])
    return best_idx, anchor, out_unit


def join_warheads_with_linker(
    warhead_a_mol: Chem.Mol,
    exit_idx_a: int,
    warhead_b_mol: Chem.Mol,
    exit_idx_b: int,
    linker_smiles: str,
) -> Tuple[Chem.Mol, Dict[int, int], Dict[int, int]]:
    """Covalently connect Warhead A (at exit_idx_a) and Warhead B (at exit_idx_b) via [*:1]..[*:2] linker."""
    wa = Chem.RemoveHs(Chem.Mol(warhead_a_mol))
    wb = Chem.RemoveHs(Chem.Mol(warhead_b_mol))
    lnk = Chem.MolFromSmiles(linker_smiles.strip())
    if lnk is None:
        raise ValueError(f"Invalid linker SMILES: {linker_smiles!r}")

    # Locate dummy attachment atoms [*:1] and [*:2]
    d1_idx = d2_idx = None
    for a in lnk.GetAtoms():
        if a.GetAtomicNum() == 0:
            mp = a.GetAtomMapNum()
            if mp == 1:
                d1_idx = a.GetIdx()
            elif mp == 2:
                d2_idx = a.GetIdx()
    if d1_idx is None or d2_idx is None:
        dummies = [a.GetIdx() for a in lnk.GetAtoms() if a.GetAtomicNum() == 0]
        if len(dummies) < 2:
            raise ValueError("Linker SMILES must contain two attachment points: [*:1] and [*:2].")
        d1_idx, d2_idx = dummies[0], dummies[1]

    n_a = wa.GetNumAtoms()
    n_b = wb.GetNumAtoms()
    combo = Chem.CombineMols(Chem.CombineMols(wa, wb), lnk)
    rw = Chem.RWMol(combo)

    off_b = n_a
    off_l = n_a + n_b
    d1_global = off_l + d1_idx
    d2_global = off_l + d2_idx

    nbr1 = rw.GetAtomWithIdx(d1_global).GetNeighbors()[0].GetIdx()
    nbr2 = rw.GetAtomWithIdx(d2_global).GetNeighbors()[0].GetIdx()

    rw.AddBond(exit_idx_a, nbr1, Chem.BondType.SINGLE)
    rw.AddBond(off_b + exit_idx_b, nbr2, Chem.BondType.SINGLE)

    # Remove dummy atoms in descending index order so indices below off_l stay exact!
    for rem in sorted([d1_global, d2_global], reverse=True):
        rw.RemoveAtom(rem)

    full_mol = rw.GetMol()
    Chem.SanitizeMol(full_mol)
    map_a = {i: i for i in range(n_a)}
    map_b = {i: off_b + i for i in range(n_b)}
    return full_mol, map_a, map_b


def match_warheads_to_protac(
    protac_mol: Chem.Mol,
    warhead_a_mol: Chem.Mol,
    warhead_b_mol: Chem.Mol,
) -> Tuple[Dict[int, int], Dict[int, int]]:
    """Map heavy-atom indices of Warhead A and Warhead B onto the full PROTAC molecule (substructure + MCS fallback)."""
    p = Chem.RemoveHs(Chem.Mol(protac_mol))
    wa = Chem.RemoveHs(Chem.Mol(warhead_a_mol))
    wb = Chem.RemoveHs(Chem.Mol(warhead_b_mol))

    def _find_matches(wh: Chem.Mol) -> List[Dict[int, int]]:
        exact = p.GetSubstructMatches(wh)
        if exact:
            return [{wh_i: p_i for wh_i, p_i in enumerate(m)} for m in exact]
        # MCS fallback handles capped warheads (e.g. -NHAc where Ac was replaced by linker)
        mcs = rdFMCS.FindMCS(
            [p, wh],
            ringMatchesRingOnly=True,
            completeRingsOnly=True,
            atomCompare=rdFMCS.AtomCompare.CompareElements,
            bondCompare=rdFMCS.BondCompare.CompareOrderExact,
            timeout=5,
        )
        if mcs.numAtoms < max(5, int(0.65 * wh.GetNumAtoms())):
            return []
        qmol = Chem.MolFromSmarts(mcs.smartsString)
        if qmol is None:
            return []
        p_matches = p.GetSubstructMatches(qmol)
        w_matches = wh.GetSubstructMatches(qmol)
        if not p_matches or not w_matches:
            return []
        w_match = w_matches[0]
        return [{w_match[k]: pm[k] for k in range(len(w_match))} for pm in p_matches]

    matches_a = _find_matches(wa)
    matches_b = _find_matches(wb)
    if not matches_a:
        raise ValueError("Could not match Warhead A substructure onto the PROTAC molecule.")
    if not matches_b:
        raise ValueError("Could not match Warhead B substructure onto the PROTAC molecule.")

    # Pick the first disjoint pair (map_a, map_b)
    for ma in matches_a:
        set_a = set(ma.values())
        for mb in matches_b:
            if set_a.isdisjoint(mb.values()):
                return ma, mb

    raise ValueError("Warhead A and Warhead B matches overlap on the PROTAC molecule.")


def compute_free_protac_min_energy(
    protac_smiles: str,
    n_conformers: int = 12,
    seed: int = 42,
) -> float:
    """Compute baseline unconstrained MMFF94s global-minimum energy for strain calculation."""
    mol = Chem.AddHs(Chem.MolFromSmiles(protac_smiles))
    params = AllChem.ETKDGv3()
    params.randomSeed = seed
    params.useRandomCoords = True
    cids = list(AllChem.EmbedMultipleConfs(mol, numConfs=n_conformers, params=params))
    if not cids:
        return 0.0
    use_mmff = AllChem.MMFFHasAllMoleculeParams(mol)
    props = AllChem.MMFFGetMoleculeProperties(mol, mmffVariant="MMFF94s") if use_mmff else None
    best_e = float("inf")
    for cid in cids:
        if use_mmff and props is not None:
            ff = AllChem.MMFFGetMoleculeForceField(mol, props, confId=cid)
            if ff is not None:
                ff.Minimize(maxIts=400)
                e = float(ff.CalcEnergy())
                best_e = min(best_e, e)
        else:
            ff = AllChem.UFFGetMoleculeForceField(mol, confId=cid)
            if ff is not None:
                ff.Minimize(maxIts=400)
                best_e = min(best_e, float(ff.CalcEnergy()))
    return best_e if np.isfinite(best_e) else 0.0


def _mol_heavy_coords(mol: Chem.Mol) -> np.ndarray:
    m = Chem.RemoveHs(Chem.Mol(mol))
    conf = m.GetConformer()
    return np.array([list(conf.GetAtomPosition(i)) for i in range(m.GetNumAtoms())], dtype=float)


def fit_protac_to_holo_pose(
    protac_mol: Chem.Mol,
    warhead_a_mol: Chem.Mol,
    warhead_b_mol_transformed: Chem.Mol,
    prot_a_tree: cKDTree,
    prot_b_t_tree: cKDTree,
    map_a: Optional[Dict[int, int]] = None,
    map_b: Optional[Dict[int, int]] = None,
    free_min_energy: Optional[float] = None,
    n_conformers: int = 10,
    seed: int = 42,
) -> Optional[FittedProtacPose]:
    """Generate a 3D PROTAC conformer with both warheads pinned and linker relaxed via MMFF94s."""
    protac_no_h = Chem.RemoveHs(Chem.Mol(protac_mol))
    if map_a is None or map_b is None:
        map_a, map_b = match_warheads_to_protac(protac_no_h, warhead_a_mol, warhead_b_mol_transformed)

    coords_a = _mol_heavy_coords(warhead_a_mol)
    coords_b = _mol_heavy_coords(warhead_b_mol_transformed)

    # Target 3D coordinates for every pinned warhead heavy atom in protac_no_h
    target_coords: Dict[int, np.ndarray] = {}
    for wh_i, p_i in map_a.items():
        target_coords[p_i] = coords_a[wh_i]
    for wh_i, p_i in map_b.items():
        target_coords[p_i] = coords_b[wh_i]

    set_a = set(map_a.values())
    set_b = set(map_b.values())
    n_heavy = protac_no_h.GetNumAtoms()
    linker_indices = [i for i in range(n_heavy) if i not in set_a and i not in set_b]

    # Shortest topological distances from each linker atom to Warhead A and Warhead B
    dmat = Chem.GetDistanceMatrix(protac_no_h)
    # Find closest boundary atoms (exit points) on A and B
    best_a_exit = min(set_a, key=lambda ia: min(dmat[ia, ib] for ib in set_b))
    best_b_exit = min(set_b, key=lambda ib: min(dmat[ia, ib] for ia in set_a))
    pt_a_exit = target_coords[best_a_exit]
    pt_b_exit = target_coords[best_b_exit]

    # Orthogonal basis around A->B vector for multi-arc linker seeding
    ab_vec = pt_b_exit - pt_a_exit
    ab_norm = float(np.linalg.norm(ab_vec))
    ab_unit = ab_vec / ab_norm if ab_norm > 1e-6 else np.array([1.0, 0.0, 0.0])
    ref_v = np.array([1.0, 0.0, 0.0]) if abs(ab_unit[0]) < 0.85 else np.array([0.0, 1.0, 0.0])
    ortho1 = np.cross(ab_unit, ref_v)
    ortho1 /= max(1e-8, float(np.linalg.norm(ortho1)))
    ortho2 = np.cross(ab_unit, ortho1)

    mol_h = Chem.AddHs(protac_no_h)
    n_all_atoms = mol_h.GetNumAtoms()
    cids = [mol_h.AddConformer(Chem.Conformer(n_all_atoms), assignId=True) for _ in range(max(1, n_conformers))]

    use_mmff = AllChem.MMFFHasAllMoleculeParams(mol_h)
    mmff_props = AllChem.MMFFGetMoleculeProperties(mol_h, mmffVariant="MMFF94s") if use_mmff else None
    rng = np.random.default_rng(seed)

    # Pre-map each explicit H to its parent heavy atom for clean initial coordinate shifting
    h_parents: List[Tuple[int, int]] = []
    for atom in mol_h.GetAtoms():
        if atom.GetAtomicNum() == 1 and atom.GetNeighbors():
            h_parents.append((atom.GetIdx(), atom.GetNeighbors()[0].GetIdx()))

    best_obj = float("inf")
    best_pose: Optional[FittedProtacPose] = None

    for idx_c, cid in enumerate(cids):
        conf = mol_h.GetConformer(cid)
        # 1) Place pinned warhead atoms at exact docked coordinates
        for p_i, xyz in target_coords.items():
            conf.SetAtomPosition(p_i, Point3D(float(xyz[0]), float(xyz[1]), float(xyz[2])))

        # 2) Seed linker heavy atoms smoothly along a slightly bowed arc around A->B
        arc_angle = (2.0 * np.pi * idx_c) / max(1, len(cids))
        arc_dir = np.cos(arc_angle) * ortho1 + np.sin(arc_angle) * ortho2
        arc_height = float(rng.uniform(0.5, 3.2))
        for lk_i in linker_indices:
            da = float(min(dmat[lk_i, ia] for ia in set_a))
            db = float(min(dmat[lk_i, ib] for ib in set_b))
            alpha = da / max(1e-6, da + db)
            bow = np.sin(np.pi * alpha) * arc_height
            jitter = rng.normal(0.0, 0.35, size=3)
            pos = (1.0 - alpha) * pt_a_exit + alpha * pt_b_exit + bow * arc_dir + jitter
            conf.SetAtomPosition(lk_i, Point3D(float(pos[0]), float(pos[1]), float(pos[2])))

        # 3) Move hydrogens near their parent heavy atoms before force-field relaxation
        for h_i, parent_i in h_parents:
            ppos = conf.GetAtomPosition(parent_i)
            off = rng.normal(0.0, 0.65, size=3)
            off_n = float(np.linalg.norm(off))
            if off_n > 1e-6:
                off = off / off_n * 1.05
            conf.SetAtomPosition(h_i, Point3D(ppos.x + off[0], ppos.y + off[1], ppos.z + off[2]))

        # 4) Two-stage restrained MMFF94s minimization keeping Warheads A & B pinned
        if use_mmff and mmff_props is not None:
            ff1 = AllChem.MMFFGetMoleculeForceField(mol_h, mmff_props, confId=cid)
            if ff1 is None:
                continue
            for p_i in target_coords:
                ff1.MMFFAddPositionConstraint(p_i, 0.08, 800.0)
            ff1.Minimize(maxIts=350)

            ff2 = AllChem.MMFFGetMoleculeForceField(mol_h, mmff_props, confId=cid)
            if ff2 is not None:
                for p_i in target_coords:
                    ff2.MMFFAddPositionConstraint(p_i, 0.25, 220.0)
                ff2.Minimize(maxIts=250)

            ff_eval = AllChem.MMFFGetMoleculeForceField(mol_h, mmff_props, confId=cid)
            bound_e = float(ff_eval.CalcEnergy()) if ff_eval is not None else 0.0
        else:
            ff_u = AllChem.UFFGetMoleculeForceField(mol_h, confId=cid)
            if ff_u is None:
                continue
            for p_i in target_coords:
                ff_u.UFFAddPositionConstraint(p_i, 0.20, 400.0)
            ff_u.Minimize(maxIts=400)
            bound_e = float(ff_u.CalcEnergy())

        # 5) Measure Warhead A/B pinning RMSD & linker-protein steric clashes
        wha_sq = [
            float(np.sum((np.array(list(conf.GetAtomPosition(p_i))) - target_coords[p_i]) ** 2))
            for p_i in set_a
        ]
        whb_sq = [
            float(np.sum((np.array(list(conf.GetAtomPosition(p_i))) - target_coords[p_i]) ** 2))
            for p_i in set_b
        ]
        wha_rmsd = float(np.sqrt(np.mean(wha_sq)))
        whb_rmsd = float(np.sqrt(np.mean(whb_sq)))

        if linker_indices:
            lk_pts = np.array([list(conf.GetAtomPosition(i)) for i in linker_indices], dtype=float)
            da_lk, _ = prot_a_tree.query(lk_pts, k=1)
            db_lk, _ = prot_b_t_tree.query(lk_pts, k=1)
            clashes = int(np.sum(da_lk < 2.15) + np.sum(db_lk < 2.15))
        else:
            clashes = 0

        strain = (
            max(0.0, bound_e - free_min_energy)
            if free_min_energy is not None
            else 0.0
        )
        obj = clashes * 35.0 + (wha_rmsd + whb_rmsd) * 18.0 + min(strain, 250.0) * 0.6

        if obj < best_obj:
            best_obj = obj
            single_mol = Chem.Mol(mol_h)
            single_mol.RemoveAllConformers()
            single_mol.AddConformer(Chem.Conformer(conf), assignId=True)
            best_pose = FittedProtacPose(
                mol_h=single_mol,
                warhead_a_rmsd=round(wha_rmsd, 3),
                warhead_b_rmsd=round(whb_rmsd, 3),
                linker_clashes=clashes,
                bound_energy=round(bound_e, 2),
                strain_kcal_mol=round(strain, 2),
                linker_atom_indices=linker_indices,
            )

    return best_pose
