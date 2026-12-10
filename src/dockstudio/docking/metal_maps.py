"""AutoDock4Zn-inspired directional metal coordination (TZ pseudo-atom) map augmentation for Vina 1.2+."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from rdkit import Chem

# Ideal metal-to-ligand donor coordination distances (Angstrom)
_METAL_IDEAL_DIST: Dict[str, float] = {
    "ZN": 2.02,
    "FE": 2.05,
    "CU": 2.00,
    "CO": 2.02,
    "NI": 2.02,
    "MG": 2.15,
    "MN": 2.15,
    "CA": 2.35,
}

# True ZBG coordinating donor preferences (kcal/mol) mapped onto Vina's internal map names.
# Note: Amide N_D has a resonance-delocalized lone pair and is intentionally excluded from metal chelation.
_ZBG_MAP_DEPTHS: Dict[str, float] = {
    "N_DA": -4.4,  # Primary amine / sulfonamide / protonatable N
    "N_A": -3.2,   # Imidazole / pyridine / heteroaromatic sp2 N
    "O_DA": -3.2,  # Hydroxamate / hydroxyl O
    "O_A": -2.0,   # Carboxylate / carbonyl / phosphate O
    "S_P": -2.4,   # Thiol / thiolate S
}


def detect_metal_coordination_sites(
    receptor_pdbqt: str | Path,
    box_center: Optional[Sequence[float]] = None,
    box_size: Optional[Sequence[float]] = None,
) -> List[Dict[str, object]]:
    """Detect catalytic metal ions inside the docking box and compute open tetrahedral/octahedral TZ sites."""
    metals: List[Tuple[str, str, str, np.ndarray]] = []
    donors: List[np.ndarray] = []

    for ln in Path(receptor_pdbqt).read_text(encoding="utf-8", errors="replace").splitlines():
        if not ln.startswith(("ATOM  ", "HETATM")) or len(ln) < 54:
            continue
        try:
            xyz = np.array([float(ln[30:38]), float(ln[38:46]), float(ln[46:54])], dtype=float)
        except ValueError:
            continue
        ad4 = ln[77:79].strip().upper() if len(ln) >= 79 else ""
        resname = ln[17:20].strip().upper()
        ch = ln[21:22].strip() or "A"
        resseq = ln[22:26].strip()

        if ad4 in _METAL_IDEAL_DIST or resname in _METAL_IDEAL_DIST:
            metal_sym = ad4 if ad4 in _METAL_IDEAL_DIST else resname
            metals.append((metal_sym, ch, resseq, xyz))
        elif ad4 in ("N", "NA", "OA", "SA"):
            donors.append(xyz)

    if not metals:
        return []

    donor_arr = np.asarray(donors, dtype=float) if donors else np.empty((0, 3), dtype=float)
    b_center = np.asarray(box_center, dtype=float) if box_center is not None else None
    b_half = (np.asarray(box_size, dtype=float) / 2.0 + 1.5) if box_size is not None else None

    sites: List[Dict[str, object]] = []
    for metal_sym, ch, resseq, m_xyz in metals:
        if b_center is not None and b_half is not None:
            if np.any(np.abs(m_xyz - b_center) > b_half):
                continue

        ideal_d = _METAL_IDEAL_DIST[metal_sym]
        coord_donors = (
            donor_arr[np.linalg.norm(donor_arr - m_xyz, axis=1) < 2.9]
            if len(donor_arr)
            else np.empty((0, 3), dtype=float)
        )
        # Only activate directional TZ site if metal has 2..5 protein coordinating donors (open site available)
        if len(coord_donors) == 0:
            continue
        vec = m_xyz - coord_donors.mean(axis=0)
        norm = float(np.linalg.norm(vec))
        if norm < 1e-3:
            continue
        vec /= norm
        tz_xyz = m_xyz + ideal_d * vec

        sites.append(
            {
                "metal": metal_sym,
                "label": f"{ch}:{metal_sym}{resseq}",
                "metal_xyz": [round(float(x), 3) for x in m_xyz],
                "tz_xyz": [round(float(x), 3) for x in tz_xyz],
                "ideal_dist_a": ideal_d,
                "protein_donors": int(len(coord_donors)),
            }
        )
    return sites


def augment_vina_maps_for_metals(
    map_prefix: str | Path,
    metal_sites: Sequence[Dict[str, object]],
    sigma_a: float = 0.42,
) -> List[str]:
    """Inject AutoDock4Zn-style directional TZ coordination wells into Vina's generated ASCII grid maps.

    Returns the list of modified Vina map atom types (e.g. ['N_DA', 'N_A', 'O_A', 'S_P']).
    """
    if not metal_sites:
        return []

    prefix_str = str(map_prefix)
    modified: List[str] = []

    for atype, depth in _ZBG_MAP_DEPTHS.items():
        mp = Path(f"{prefix_str}.{atype}.map")
        if not mp.exists():
            continue
        lines = mp.read_text(encoding="utf-8", errors="replace").splitlines()
        if len(lines) < 7:
            continue
        hdr = lines[:6]
        spacing = float(hdr[3].split()[1])
        npts = [int(x) for x in hdr[4].split()[1:4]]
        gcenter = np.array([float(x) for x in hdr[5].split()[1:4]], dtype=float)
        nx, ny, nz = npts[0] + 1, npts[1] + 1, npts[2] + 1
        vals = np.array([float(x) for x in lines[6:]], dtype=float).reshape((nz, ny, nx))

        xs = gcenter[0] + (np.arange(nx) - npts[0] / 2.0) * spacing
        ys = gcenter[1] + (np.arange(ny) - npts[1] / 2.0) * spacing
        zs = gcenter[2] + (np.arange(nz) - npts[2] / 2.0) * spacing
        Z, Y, X = np.meshgrid(zs, ys, xs, indexing="ij")

        for site in metal_sites:
            m_xyz = np.asarray(site["metal_xyz"], dtype=float)
            tz_xyz = np.asarray(site["tz_xyz"], dtype=float)
            d_tz = np.sqrt((X - tz_xyz[0]) ** 2 + (Y - tz_xyz[1]) ** 2 + (Z - tz_xyz[2]) ** 2)
            d_m = np.sqrt((X - m_xyz[0]) ** 2 + (Y - m_xyz[1]) ** 2 + (Z - m_xyz[2]) ** 2)

            # Soften Vina's steric repulsion in the open coordination shell while preserving hard-core overlap check
            in_shell = (d_m >= 1.72) & (d_tz <= 1.05)
            vals = np.where(in_shell & (vals > 0.0), np.minimum(vals, 0.0), vals)
            vals = vals + depth * np.exp(-0.5 * (d_tz / sigma_a) ** 2)

        mp.write_text("\n".join(hdr + [f"{x:.3f}" for x in vals.ravel()]) + "\n", encoding="utf-8")
        modified.append(atype)

    return modified


def measure_metal_ligand_coordination(
    metal_sites: Sequence[Dict[str, object]],
    docked_sdf_path: str | Path,
    pose_rank: int = 1,
) -> List[Dict[str, object]]:
    """Measure the nearest coordinating ligand heteroatom (N/O/S) distance to each active-site metal ion."""
    if not metal_sites or not Path(docked_sdf_path).exists():
        return []

    suppl = Chem.SDMolSupplier(str(docked_sdf_path), removeHs=True)
    mols = [m for m in suppl if m is not None]
    if not mols:
        return []
    mol = mols[max(0, min(len(mols) - 1, pose_rank - 1))]
    conf = mol.GetConformer()

    het_atoms = []
    for i in range(mol.GetNumAtoms()):
        sym = mol.GetAtomWithIdx(i).GetSymbol().upper()
        if sym in ("N", "O", "S"):
            p = conf.GetAtomPosition(i)
            het_atoms.append((f"{sym}{i + 1}", np.array([p.x, p.y, p.z], dtype=float)))

    if not het_atoms:
        return []

    enriched: List[Dict[str, object]] = []
    for site in metal_sites:
        m_xyz = np.asarray(site["metal_xyz"], dtype=float)
        best_atom, best_d = min(
            ((lbl, float(np.linalg.norm(pt - m_xyz))) for lbl, pt in het_atoms),
            key=lambda x: x[1],
        )
        enriched.append(
            {
                **site,
                "closest_ligand_atom": best_atom,
                "coord_dist_a": round(best_d, 2),
                "coordinated": best_d <= 2.65,
            }
        )
    return enriched
