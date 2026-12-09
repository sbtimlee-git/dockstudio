"""Fast NumPy/SciPy protein-protein clash detector and de novo PPI surface interaction scorer."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import gemmi
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from dockstudio.ppi.models import (
    ExitVectorConstraint,
    PPIContact,
    PPIInterfaceMetrics,
)

_POS_ATOMS = {
    ("ARG", "NH1"), ("ARG", "NH2"), ("ARG", "NE"),
    ("LYS", "NZ"),
}
_NEG_ATOMS = {
    ("ASP", "OD1"), ("ASP", "OD2"),
    ("GLU", "OE1"), ("GLU", "OE2"),
}
_HYDROPHOBIC_RES = frozenset({
    "ALA", "VAL", "LEU", "ILE", "MET", "PHE", "TRP", "PRO", "TYR",
})


@dataclass
class ProteinStructure:
    """Compact NumPy representation of a protein's heavy atoms and PDB lines for fast PPI math."""

    name: str
    coords: np.ndarray            # (N, 3) heavy-atom coordinates
    ca_coords: np.ndarray         # (M, 3) C-alpha coordinates for fast coarse clash/RMSD checks
    chains: List[str]
    resnames: List[str]
    resseqs: List[str]
    atom_names: List[str]
    elements: List[str]
    is_polar: np.ndarray          # (N,) bool: N or O
    is_pos: np.ndarray            # (N,) bool: cationic ARG/LYS sidechain N
    is_neg: np.ndarray            # (N,) bool: anionic ASP/GLU sidechain O
    is_hydrophobic: np.ndarray    # (N,) bool: carbon in hydrophobic residue (or non-carbonyl C)
    pdb_lines: List[str]          # All ATOM lines (including H if present) for clean export
    tree: cKDTree
    ca_tree: cKDTree
    warhead_coords: Optional[np.ndarray] = None  # (W, 3) heavy atoms of bound ligand (Holo unit)
    warhead_tree: Optional[cKDTree] = None
    warhead_is_polar: Optional[np.ndarray] = None
    warhead_is_hydrophobic: Optional[np.ndarray] = None

    @property
    def unit_coords(self) -> np.ndarray:
        """Combined heavy-atom coordinates treating protein + bound ligand as one rigid lump."""
        if self.warhead_coords is not None and len(self.warhead_coords) > 0:
            return np.vstack([self.coords, self.warhead_coords])
        return self.coords

    @property
    def center(self) -> np.ndarray:
        return self.unit_coords.mean(axis=0)

    @property
    def radius_of_gyration(self) -> float:
        pts = self.unit_coords
        diff = pts - pts.mean(axis=0)
        return float(np.sqrt(np.mean(np.sum(diff * diff, axis=1))))


def _read_pdb_lines(path: Path) -> List[str]:
    if path.suffix.lower() in (".cif", ".mmcif"):
        st = gemmi.read_structure(str(path))
        return st.make_minimal_pdb().splitlines(keepends=True)
    return path.read_text(encoding="utf-8", errors="replace").splitlines(keepends=True)


def extract_chain_pdb(
    structure_path: str | Path,
    chains: Sequence[str],
    output_pdb: str | Path,
    reassign_chain: Optional[str] = None,
) -> Path:
    """Extract specified protein chain(s) from a PDB/mmCIF into a clean single-purpose PDB."""
    wanted = {c.strip().upper() for c in chains}
    lines = _read_pdb_lines(Path(structure_path))
    out_lines: List[str] = []
    seen: set[Tuple[str, str, str, str]] = set()

    for line in lines:
        if not line.startswith("ATOM  "):
            continue
        alt_loc = line[16:17]
        if alt_loc not in (" ", "A", "1"):
            continue
        ch = line[21:22].strip().upper()
        if ch not in wanted:
            continue
        atom_name = line[12:16].strip()
        resname = line[17:20].strip().upper()
        resseq = line[22:27]
        key = (ch, resseq, resname, atom_name)
        if key in seen:
            continue
        seen.add(key)

        new_ch = reassign_chain[0] if reassign_chain else line[21:22]
        clean = line[:16] + " " + line[17:21] + new_ch + line[22:]
        out_lines.append(clean if clean.endswith("\n") else clean + "\n")

    out_lines.append("END\n")
    out_path = Path(output_pdb)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("".join(out_lines), encoding="utf-8")
    return out_path


def _load_sdf_heavy_atoms(
    sdf_path: str | Path,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray]]:
    from rdkit import Chem

    suppl = Chem.SDMolSupplier(str(sdf_path), removeHs=True)
    mol = next((m for m in suppl if m is not None), None)
    if mol is None or mol.GetNumConformers() == 0:
        return None, None, None
    conf = mol.GetConformer()
    pts: List[List[float]] = []
    pol: List[bool] = []
    hyd: List[bool] = []
    for i in range(mol.GetNumAtoms()):
        atom = mol.GetAtomWithIdx(i)
        sym = atom.GetSymbol().upper()
        if sym == "H":
            continue
        p = conf.GetAtomPosition(i)
        pts.append([p.x, p.y, p.z])
        pol.append(sym in ("N", "O"))
        hyd.append(sym in ("C", "S", "F", "CL", "BR", "I"))
    if not pts:
        return None, None, None
    return (
        np.asarray(pts, dtype=float),
        np.asarray(pol, dtype=bool),
        np.asarray(hyd, dtype=bool),
    )


def load_protein_structure(
    pdb_path: str | Path,
    chains: Optional[Sequence[str]] = None,
    name: Optional[str] = None,
    warhead_sdf: Optional[str | Path] = None,
) -> ProteinStructure:
    """Load heavy-atom geometry and chemical interaction flags from a PDB/mmCIF (and optional bound ligand SDF)."""
    path = Path(pdb_path)
    wanted = {c.strip().upper() for c in chains} if chains else None
    raw_lines = _read_pdb_lines(path)

    coords: List[List[float]] = []
    ca_coords: List[List[float]] = []
    chain_list: List[str] = []
    resnames: List[str] = []
    resseqs: List[str] = []
    atom_names: List[str] = []
    elements: List[str] = []
    is_polar: List[bool] = []
    is_pos: List[bool] = []
    is_neg: List[bool] = []
    is_hydro: List[bool] = []
    kept_pdb_lines: List[str] = []
    seen_atoms: set[Tuple[str, str, str, str]] = set()

    for line in raw_lines:
        if not line.startswith("ATOM  "):
            continue
        alt_loc = line[16:17]
        if alt_loc not in (" ", "A", "1"):
            continue
        ch = line[21:22].strip().upper() or "A"
        if wanted is not None and ch not in wanted:
            continue
        atom_name = line[12:16].strip()
        resname = line[17:20].strip().upper()
        resseq = line[22:26].strip()
        key = (ch, resseq, resname, atom_name)
        if key in seen_atoms:
            continue
        seen_atoms.add(key)

        try:
            x = float(line[30:38])
            y = float(line[38:46])
            z = float(line[46:54])
        except ValueError:
            continue

        clean_line = line[:16] + " " + line[17:]
        kept_pdb_lines.append(clean_line if clean_line.endswith("\n") else clean_line + "\n")

        elem = line[76:78].strip().upper() if len(line) >= 78 else ""
        if not elem:
            elem = re.sub(r"[^A-Za-z]", "", atom_name)[:1].upper()
        if elem == "H":
            continue

        coords.append([x, y, z])
        if atom_name == "CA":
            ca_coords.append([x, y, z])
        chain_list.append(ch)
        resnames.append(resname)
        resseqs.append(resseq)
        atom_names.append(atom_name)
        elements.append(elem)
        is_polar.append(elem in ("N", "O"))
        is_pos.append((resname, atom_name) in _POS_ATOMS)
        is_neg.append((resname, atom_name) in _NEG_ATOMS)
        is_hydro.append(elem == "C" and atom_name != "C" and (resname in _HYDROPHOBIC_RES or atom_name not in ("CA",)))

    if not coords:
        raise ValueError(f"No protein heavy atoms found in {path} (chains={chains}).")

    coords_arr = np.asarray(coords, dtype=float)
    ca_arr = np.asarray(ca_coords, dtype=float) if ca_coords else coords_arr[::8]
    wh_coords, wh_pol, wh_hyd = _load_sdf_heavy_atoms(warhead_sdf) if warhead_sdf else (None, None, None)
    wh_tree = cKDTree(wh_coords) if wh_coords is not None and len(wh_coords) > 0 else None

    return ProteinStructure(
        name=name or path.stem,
        coords=coords_arr,
        ca_coords=ca_arr,
        chains=chain_list,
        resnames=resnames,
        resseqs=resseqs,
        atom_names=atom_names,
        elements=elements,
        is_polar=np.asarray(is_polar, dtype=bool),
        is_pos=np.asarray(is_pos, dtype=bool),
        is_neg=np.asarray(is_neg, dtype=bool),
        is_hydrophobic=np.asarray(is_hydro, dtype=bool),
        pdb_lines=kept_pdb_lines,
        tree=cKDTree(coords_arr),
        ca_tree=cKDTree(ca_arr),
        warhead_coords=wh_coords,
        warhead_tree=wh_tree,
        warhead_is_polar=wh_pol,
        warhead_is_hydrophobic=wh_hyd,
    )


def apply_rigid_transform(
    points: np.ndarray,
    rot_matrix: np.ndarray,
    translation: np.ndarray,
) -> np.ndarray:
    """Apply rigid-body transformation `x' = R @ x + t` to an (N, 3) array."""
    return points @ rot_matrix.T + translation


def _score_cross_ligand_contacts(
    lig_coords: np.ndarray,
    lig_pol: np.ndarray,
    lig_hyd: np.ndarray,
    target_tree: cKDTree,
    target_coords: np.ndarray,
    target_pol: np.ndarray,
    target_hyd: np.ndarray,
) -> Tuple[float, int]:
    """Score favorable polar/hydrophobic/vdW contacts and soft clashes between a bound ligand and partner atoms."""
    if len(lig_coords) == 0:
        return 0.0, 0
    d_near, _ = target_tree.query(lig_coords, k=1, distance_upper_bound=4.5)
    active_lig = np.nonzero(np.isfinite(d_near))[0]
    if len(active_lig) == 0:
        return 0.0, 0

    nbr_lists = target_tree.query_ball_point(lig_coords[active_lig], r=4.5)
    score = 0.0
    for local_i, l_idx in enumerate(active_lig):
        nbrs = nbr_lists[local_i]
        if not nbrs:
            continue
        nbr_arr = np.asarray(nbrs, dtype=int)
        diff = target_coords[nbr_arr] - lig_coords[l_idx]
        dists = np.sqrt(np.sum(diff * diff, axis=1))

        # Soft steric clashes (2.2 <= d < 2.9 A for non-polar pairs)
        soft_mask = (dists >= 2.2) & (dists < 2.9)
        if np.any(soft_mask):
            is_hb_pair = lig_pol[l_idx] & target_pol[nbr_arr[soft_mask]]
            non_hb_soft = dists[soft_mask][~is_hb_pair]
            if len(non_hb_soft):
                ov = 2.9 - non_hb_soft
                score += float(np.sum(3.0 * ov * ov))

        good_mask = dists >= 2.4
        if not np.any(good_mask):
            continue
        good_nbrs = nbr_arr[good_mask]
        good_d = dists[good_mask]

        if lig_pol[l_idx]:
            hb = target_pol[good_nbrs] & (good_d <= 3.5)
            if np.any(hb):
                score -= 1.35 * int(np.sum(hb))
        if lig_hyd[l_idx]:
            hc = target_hyd[good_nbrs] & (good_d >= 3.2)
            if np.any(hc):
                score -= 0.32 * int(np.sum(hc))
        sc = good_d >= 3.0
        if np.any(sc):
            score -= 0.08 * int(np.sum(sc))

    return score, len(active_lig)


def fast_score_ppi_pose(
    prot_a: ProteinStructure,
    prot_b: ProteinStructure,
    rot_matrix: np.ndarray,
    translation: np.ndarray,
    constraint: Optional[ExitVectorConstraint] = None,
    max_severe_clashes: int = 8,
) -> Optional[Tuple[float, int, float]]:
    """Ultra-fast coarse-to-fine unified-unit (Apo/Holo) PPI scorer for sampling loops.

    Treats each (protein +/- bound ligand) symmetrically as one rigid lump, evaluating
    protein-protein, ligand-protein, and ligand-ligand steric clashes and favorable contacts.
    """
    # Stage 1: Coarse C-alpha backbone filter (< 0.05 ms)
    ca_b = apply_rigid_transform(prot_b.ca_coords, rot_matrix, translation)
    ca_dists, _ = prot_a.ca_tree.query(ca_b, k=1)
    if float(np.min(ca_dists)) > 12.5:
        return None  # Units do not touch
    if int(np.sum(ca_dists < 3.6)) > 2:
        return None  # Backbone interpenetration

    # Stage 1b: Bound-ligand steric clash filter (prevents either unit crushing bound ligands!)
    wh_b_t: Optional[np.ndarray] = None
    if prot_b.warhead_coords is not None and len(prot_b.warhead_coords) > 0:
        wh_b_t = apply_rigid_transform(prot_b.warhead_coords, rot_matrix, translation)
        d_whb_pa, _ = prot_a.tree.query(wh_b_t, k=1)
        if int(np.sum(d_whb_pa < 2.2)) > 1:
            return None
        if prot_a.warhead_tree is not None:
            d_wh_wh, _ = prot_a.warhead_tree.query(wh_b_t, k=1)
            if int(np.sum(d_wh_wh < 2.0)) > 0:
                return None

    # Stage 2: Heavy-atom pair scoring via cKDTree within 4.5 A
    coords_b = apply_rigid_transform(prot_b.coords, rot_matrix, translation)
    if prot_a.warhead_tree is not None:
        d_wha_pb, _ = prot_a.warhead_tree.query(coords_b, k=1)
        if int(np.sum(d_wha_pb < 2.2)) > 1:
            return None

    # Pre-filter B atoms whose nearest A atom is <= 4.5 A
    d_near, _ = prot_a.tree.query(coords_b, k=1, distance_upper_bound=4.5)
    active_b = np.nonzero(np.isfinite(d_near))[0]

    # Cross-unit ligand interactions (Ligand A <-> Protein B, Ligand B <-> Protein A, Ligand A <-> Ligand B)
    cross_lig_e = 0.0
    cross_lig_atoms = 0
    if (
        prot_a.warhead_coords is not None
        and prot_a.warhead_is_polar is not None
        and prot_a.warhead_is_hydrophobic is not None
    ):
        b_tree = cKDTree(coords_b)
        e_la_pb, n_la_pb = _score_cross_ligand_contacts(
            prot_a.warhead_coords,
            prot_a.warhead_is_polar,
            prot_a.warhead_is_hydrophobic,
            b_tree,
            coords_b,
            prot_b.is_polar,
            prot_b.is_hydrophobic,
        )
        cross_lig_e += e_la_pb
        cross_lig_atoms += n_la_pb

    if (
        wh_b_t is not None
        and prot_b.warhead_is_polar is not None
        and prot_b.warhead_is_hydrophobic is not None
    ):
        e_lb_pa, n_lb_pa = _score_cross_ligand_contacts(
            wh_b_t,
            prot_b.warhead_is_polar,
            prot_b.warhead_is_hydrophobic,
            prot_a.tree,
            prot_a.coords,
            prot_a.is_polar,
            prot_a.is_hydrophobic,
        )
        cross_lig_e += e_lb_pa
        cross_lig_atoms += n_lb_pa

        if (
            prot_a.warhead_tree is not None
            and prot_a.warhead_coords is not None
            and prot_a.warhead_is_polar is not None
            and prot_a.warhead_is_hydrophobic is not None
        ):
            e_la_lb, n_la_lb = _score_cross_ligand_contacts(
                wh_b_t,
                prot_b.warhead_is_polar,
                prot_b.warhead_is_hydrophobic,
                prot_a.warhead_tree,
                prot_a.warhead_coords,
                prot_a.warhead_is_polar,
                prot_a.warhead_is_hydrophobic,
            )
            cross_lig_e += e_la_lb
            cross_lig_atoms += n_la_lb

    if len(active_b) + cross_lig_atoms < 6:
        return None  # Too few surface contacts to form a meaningful PPI

    neighbor_lists = prot_a.tree.query_ball_point(coords_b[active_b], r=4.5) if len(active_b) else []

    severe_clashes = 0
    soft_clash_pen = 0.0
    hbond_e = 0.0
    salt_e = 0.0
    hydro_e = 0.0
    vdw_e = 0.0
    interface_a_atoms: set[int] = set()

    coords_a = prot_a.coords
    pol_a, pos_a, neg_a, hyd_a = prot_a.is_polar, prot_a.is_pos, prot_a.is_neg, prot_a.is_hydrophobic
    pol_b, pos_b, neg_b, hyd_b = prot_b.is_polar, prot_b.is_pos, prot_b.is_neg, prot_b.is_hydrophobic

    for local_i, b_idx in enumerate(active_b):
        nbrs = neighbor_lists[local_i]
        if not nbrs:
            continue
        nbr_arr = np.asarray(nbrs, dtype=int)
        diff = coords_a[nbr_arr] - coords_b[b_idx]
        dists = np.sqrt(np.sum(diff * diff, axis=1))

        # Severe clashes (< 2.3 A)
        sev_mask = dists < 2.3
        if np.any(sev_mask):
            n_sev = int(np.sum(sev_mask))
            severe_clashes += n_sev
            if severe_clashes > max_severe_clashes:
                return None
            overlap = 2.3 - dists[sev_mask]
            soft_clash_pen += float(np.sum(6.0 + 18.0 * overlap * overlap))

        # Soft steric clashes (2.3 <= d < 2.9 A for non-H-bond pairs)
        soft_mask = (dists >= 2.3) & (dists < 2.9)
        if np.any(soft_mask):
            is_hb_pair = pol_b[b_idx] & pol_a[nbr_arr[soft_mask]]
            non_hb_soft = dists[soft_mask][~is_hb_pair]
            if len(non_hb_soft):
                ov = 2.9 - non_hb_soft
                soft_clash_pen += float(np.sum(3.5 * ov * ov))

        # Favorable contacts (2.4 <= d <= 4.5 A)
        good_mask = dists >= 2.4
        if not np.any(good_mask):
            continue
        good_nbrs = nbr_arr[good_mask]
        good_d = dists[good_mask]
        interface_a_atoms.update(good_nbrs.tolist())

        # Salt bridges (2.5 - 4.2 A)
        if pos_b[b_idx]:
            sb = neg_a[good_nbrs] & (good_d <= 4.2)
            if np.any(sb):
                salt_e -= 2.4 * int(np.sum(sb))
        elif neg_b[b_idx]:
            sb = pos_a[good_nbrs] & (good_d <= 4.2)
            if np.any(sb):
                salt_e -= 2.4 * int(np.sum(sb))

        # Polar H-bond candidates (2.5 - 3.5 A)
        if pol_b[b_idx]:
            hb = pol_a[good_nbrs] & (good_d <= 3.5)
            if np.any(hb):
                hbond_e -= 1.35 * int(np.sum(hb))

        # Hydrophobic desolvation (3.2 - 4.5 A)
        if hyd_b[b_idx]:
            hc = hyd_a[good_nbrs] & (good_d >= 3.2)
            if np.any(hc):
                hydro_e -= 0.32 * int(np.sum(hc))

        # Shape complementarity (3.0 - 4.5 A)
        sc = good_d >= 3.0
        if np.any(sc):
            vdw_e -= 0.08 * int(np.sum(sc))

    # Mild exit-distance restraint bonus if preferred_linker_dist_a is set
    linker_term = 0.0
    if constraint is not None:
        anc_b_t = rot_matrix @ np.asarray(constraint.anchor_b, dtype=float) + translation
        anc_a = np.asarray(constraint.anchor_a, dtype=float)
        exit_d = float(np.linalg.norm(anc_b_t - anc_a))
        if exit_d < constraint.min_linker_dist_a:
            linker_term += 25.0 * (constraint.min_linker_dist_a - exit_d) ** 2
        elif exit_d > constraint.max_linker_dist_a:
            linker_term += 25.0 * (exit_d - constraint.max_linker_dist_a) ** 2
        elif constraint.preferred_linker_dist_a is not None:
            linker_term += 0.15 * (exit_d - constraint.preferred_linker_dist_a) ** 2

    # Calibrated BSA proxy (~11 A^2 per unique buried heavy interface atom across both sides)
    approx_bsa = round(11.0 * (len(active_b) + len(interface_a_atoms) + cross_lig_atoms), 1)
    total_score = round(salt_e + hbond_e + hydro_e + vdw_e + cross_lig_e + soft_clash_pen + linker_term, 3)
    return total_score, severe_clashes, approx_bsa


def evaluate_ppi_interface(
    prot_a: ProteinStructure,
    prot_b: ProteinStructure,
    rot_matrix: Optional[np.ndarray] = None,
    translation: Optional[np.ndarray] = None,
    constraint: Optional[ExitVectorConstraint] = None,
    cutoff_a: float = 4.5,
) -> PPIInterfaceMetrics:
    """Compute detailed PPI interface metrics, residue lists, and top residue-pair contacts."""
    R = np.eye(3) if rot_matrix is None else rot_matrix
    t = np.zeros(3) if translation is None else translation
    coords_b = apply_rigid_transform(prot_b.coords, R, t)

    d_near, _ = prot_a.tree.query(coords_b, k=1, distance_upper_bound=cutoff_a)
    active_b = np.nonzero(np.isfinite(d_near))[0]
    neighbor_lists = prot_a.tree.query_ball_point(coords_b[active_b], r=cutoff_a) if len(active_b) else []

    severe_clashes = 0
    soft_clashes = 0
    hbond_pairs: set[Tuple[str, str]] = set()
    salt_pairs: set[Tuple[str, str]] = set()
    hydro_pairs: set[Tuple[str, str]] = set()
    res_a_set: set[str] = set()
    res_b_set: set[str] = set()
    interface_a_atoms: set[int] = set()

    # Track best contact per residue pair for clean 3D visualization
    best_pair_contact: Dict[Tuple[str, str], PPIContact] = {}

    for local_i, b_idx in enumerate(active_b):
        nbrs = neighbor_lists[local_i]
        if not nbrs:
            continue
        rb_label = f"{prot_b.chains[b_idx]}:{prot_b.resnames[b_idx]}{prot_b.resseqs[b_idx]}"
        res_b_set.add(rb_label)

        for a_idx in nbrs:
            dist = float(np.linalg.norm(prot_a.coords[a_idx] - coords_b[b_idx]))
            ra_label = f"{prot_a.chains[a_idx]}:{prot_a.resnames[a_idx]}{prot_a.resseqs[a_idx]}"
            res_a_set.add(ra_label)
            interface_a_atoms.add(a_idx)

            if dist < 2.3:
                severe_clashes += 1
            elif dist < 2.9 and not (prot_a.is_polar[a_idx] and prot_b.is_polar[b_idx]):
                soft_clashes += 1

            is_sb = (
                ((prot_a.is_pos[a_idx] and prot_b.is_neg[b_idx]) or (prot_a.is_neg[a_idx] and prot_b.is_pos[b_idx]))
                and 2.4 <= dist <= 4.2
            )
            is_hb = prot_a.is_polar[a_idx] and prot_b.is_polar[b_idx] and 2.4 <= dist <= 3.5
            is_hc = prot_a.is_hydrophobic[a_idx] and prot_b.is_hydrophobic[b_idx] and 3.2 <= dist <= 4.5

            pair_key = (ra_label, rb_label)
            if is_sb:
                salt_pairs.add(pair_key)
                ctype = "Salt bridge"
                prio = 0
            elif is_hb:
                hbond_pairs.add(pair_key)
                ctype = "H-bond candidate"
                prio = 1
            elif is_hc:
                hydro_pairs.add(pair_key)
                ctype = "Hydrophobic"
                prio = 2
            else:
                ctype = "Close contact"
                prio = 3

            prev = best_pair_contact.get(pair_key)
            prev_prio = (
                {"Salt bridge": 0, "H-bond candidate": 1, "Hydrophobic": 2}.get(prev.interaction_type, 3)
                if prev is not None
                else 9
            )
            if prev is None or prio < prev_prio or (prio == prev_prio and dist < prev.distance_a):
                pa = prot_a.coords[a_idx]
                pb = coords_b[b_idx]
                best_pair_contact[pair_key] = PPIContact(
                    chain_a=prot_a.chains[a_idx],
                    resname_a=prot_a.resnames[a_idx],
                    resseq_a=prot_a.resseqs[a_idx],
                    atom_a=prot_a.atom_names[a_idx],
                    xyz_a=(round(float(pa[0]), 3), round(float(pa[1]), 3), round(float(pa[2]), 3)),
                    chain_b=prot_b.chains[b_idx],
                    resname_b=prot_b.resnames[b_idx],
                    resseq_b=prot_b.resseqs[b_idx],
                    atom_b=prot_b.atom_names[b_idx],
                    xyz_b=(round(float(pb[0]), 3), round(float(pb[1]), 3), round(float(pb[2]), 3)),
                    distance_a=round(dist, 2),
                    interaction_type=ctype,
                )

    fast_res = fast_score_ppi_pose(
        prot_a, prot_b, R, t, constraint=constraint, max_severe_clashes=10_000
    )
    score = fast_res[0] if fast_res is not None else 0.0
    approx_bsa = round(11.0 * (len(active_b) + len(interface_a_atoms)), 1)

    exit_dist: Optional[float] = None
    if constraint is not None:
        anc_b_t = R @ np.asarray(constraint.anchor_b, dtype=float) + t
        exit_dist = round(float(np.linalg.norm(anc_b_t - np.asarray(constraint.anchor_a, dtype=float))), 2)

    contacts = sorted(
        best_pair_contact.values(),
        key=lambda c: (
            {"Salt bridge": 0, "H-bond candidate": 1, "Hydrophobic": 2}.get(c.interaction_type, 3),
            c.distance_a,
        ),
    )

    return PPIInterfaceMetrics(
        ppi_score=score,
        clash_count=severe_clashes,
        soft_clash_count=soft_clashes,
        hbond_count=len(hbond_pairs),
        salt_bridge_count=len(salt_pairs),
        hydrophobic_contact_count=len(hydro_pairs),
        approx_bsa_a2=approx_bsa,
        exit_distance_a=exit_dist,
        interface_residues_a=sorted(res_a_set),
        interface_residues_b=sorted(res_b_set),
        contacts=contacts[:40],
    )


def compute_mobile_ca_rmsd(
    prot_b: ProteinStructure,
    rot_matrix: np.ndarray,
    translation: np.ndarray,
    ref_b_ca_coords: np.ndarray,
) -> Optional[float]:
    """Compute CAPRI-style Ligand/Mobile RMSD (L-RMSD) of Protein B C-alpha atoms vs reference."""
    if len(prot_b.ca_coords) != len(ref_b_ca_coords):
        return None
    transformed = apply_rigid_transform(prot_b.ca_coords, rot_matrix, translation)
    diff = transformed - ref_b_ca_coords
    return round(float(np.sqrt(np.mean(np.sum(diff * diff, axis=1)))), 3)


def write_complex_pdb(
    prot_a: ProteinStructure,
    prot_b: ProteinStructure,
    rot_matrix: np.ndarray,
    translation: np.ndarray,
    output_pdb: str | Path,
    chain_a_id: str = "A",
    chain_b_id: str = "B",
) -> Path:
    """Write fixed Protein A + transformed Protein B into a single complex PDB."""
    out_lines: List[str] = []
    serial = 0

    for line in prot_a.pdb_lines:
        serial += 1
        out_lines.append(f"ATOM  {serial:5d}{line[11:21]}{chain_a_id[0]}{line[22:]}")
    out_lines.append("TER\n")

    for line in prot_b.pdb_lines:
        try:
            pt = np.array([float(line[30:38]), float(line[38:46]), float(line[46:54])], dtype=float)
        except ValueError:
            continue
        pt_t = rot_matrix @ pt + translation
        serial += 1
        out_lines.append(
            f"ATOM  {serial:5d}{line[11:21]}{chain_b_id[0]}{line[22:30]}"
            f"{pt_t[0]:8.3f}{pt_t[1]:8.3f}{pt_t[2]:8.3f}{line[54:]}"
        )
    out_lines.append("TER\nEND\n")

    out_path = Path(output_pdb)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("".join(out_lines), encoding="utf-8")
    return out_path
