"""Druggability-aware geometric binding-pocket detector (LIGSITE 7-axis PSP + chemistry scoring) for Apo proteins."""

from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import numpy as np
from pydantic import BaseModel, Field
from scipy.ndimage import label as nd_label
from scipy.spatial import cKDTree

from dockstudio.core.models import DockingBox

# 7 principal axes for LIGSITE Protein-Solvent-Protein (PSP) buriedness scoring
_PSP_AXES: Tuple[Tuple[int, int, int], ...] = (
    (1, 0, 0),
    (0, 1, 0),
    (0, 0, 1),
    (1, 1, 1),
    (1, 1, -1),
    (1, -1, 1),
    (1, -1, -1),
)

_HYDROPHOBIC_RES = frozenset({"ALA", "VAL", "LEU", "ILE", "MET", "PHE", "TRP", "TYR", "PRO"})
_AROMATIC_RES = frozenset({"PHE", "TRP", "TYR", "HIS", "HID", "HIE", "HIP"})
_METALS = frozenset({"ZN", "MG", "MN", "FE", "CA", "CU", "CO", "NI"})


class DetectedPocket(BaseModel):
    rank: int
    center: Tuple[float, float, float]
    suggested_size: Tuple[float, float, float]
    volume_a3: float
    buriedness: float
    druggability_score: float = 0.0
    score: float
    lining_residues: List[str] = Field(default_factory=list)

    def to_docking_box(self) -> DockingBox:
        side = round(max(self.suggested_size), 1)
        return DockingBox(center=self.center, size=(side, side, side))


def _load_heavy_protein_atoms(
    receptor_pdb_path: Path,
) -> Tuple[np.ndarray, List[str], np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load heavy atoms (protein + catalytic metals) with hydrophobicity/aromatic/polar/metal flags."""
    coords: List[List[float]] = []
    res_labels: List[str] = []
    is_hydro: List[bool] = []
    is_arom: List[bool] = []
    is_polar: List[bool] = []
    is_metal: List[bool] = []

    for line in receptor_pdb_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not (line.startswith("ATOM  ") or line.startswith("HETATM")):
            continue
        resname = line[17:20].strip().upper()
        if line.startswith("HETATM") and resname not in _METALS:
            continue
        atom_name = line[12:16].strip()
        elem = line[76:78].strip().upper() if len(line) >= 78 else atom_name[:1].upper()
        if elem == "H":
            continue
        try:
            x = float(line[30:38])
            y = float(line[38:46])
            z = float(line[46:54])
        except ValueError:
            continue
        chain = line[21:22].strip() or "A"
        resseq = line[22:26].strip()
        coords.append([x, y, z])
        res_labels.append(f"{chain}:{resname}{resseq}")
        is_metal_atom = resname in _METALS or elem in _METALS
        is_metal.append(is_metal_atom)
        is_polar.append(elem in ("N", "O", "S"))
        is_arom.append((resname in _AROMATIC_RES) and elem == "C" and atom_name not in ("C", "CA"))
        is_hydro.append((elem == "C") and atom_name != "C" and (resname in _HYDROPHOBIC_RES))

    if not coords:
        empty_b = np.empty(0, dtype=bool)
        return np.empty((0, 3), dtype=float), [], empty_b, empty_b, empty_b, empty_b

    return (
        np.asarray(coords, dtype=float),
        res_labels,
        np.asarray(is_hydro, dtype=bool),
        np.asarray(is_arom, dtype=bool),
        np.asarray(is_polar, dtype=bool),
        np.asarray(is_metal, dtype=bool),
    )


def _score_druggability(
    vol_a3: float,
    mean_buried: float,
    lining_atom_indices: np.ndarray,
    is_hydro: np.ndarray,
    is_arom: np.ndarray,
    is_polar: np.ndarray,
    is_metal: np.ndarray,
) -> Tuple[float, float]:
    """Compute a 0..1 druggability score and combined ranking score balancing geometry + chemistry."""
    n_lining = max(1, len(lining_atom_indices))
    hydro_frac = float(np.sum(is_hydro[lining_atom_indices])) / n_lining
    arom_frac = float(np.sum(is_arom[lining_atom_indices])) / n_lining
    polar_frac = float(np.sum(is_polar[lining_atom_indices])) / n_lining
    has_metal = bool(np.any(is_metal[lining_atom_indices]))

    # Volume sweet spot: 120 - 1600 A^3 ideal for drug-like small molecules; penalize giant oligomeric voids > 2800 A^3
    log_v = float(np.log10(max(vol_a3, 10.0)))
    if vol_a3 < 120.0:
        vol_factor = max(0.35, vol_a3 / 120.0)
    elif vol_a3 <= 1800.0:
        vol_factor = 1.0
    else:
        # Smooth penalty for huge multi-chain cavities / central holes
        vol_factor = max(0.20, float(np.exp(-0.45 * ((vol_a3 - 1800.0) / 1500.0))))

    buried_norm = min(1.0, max(0.0, (mean_buried - 2.5) / 3.5))
    # Druggable pockets combine hydrophobic/aromatic enclosure with moderate polar H-bond anchors
    hydro_score = min(1.0, hydro_frac / 0.55)
    arom_score = min(1.0, arom_frac / 0.22)
    polar_balance = 1.0 - min(1.0, abs(polar_frac - 0.28) / 0.35)
    metal_bonus = 0.25 if has_metal else 0.0

    druggability = float(
        np.clip(
            0.34 * hydro_score
            + 0.24 * arom_score
            + 0.20 * buried_norm
            + 0.12 * polar_balance
            + 0.10 * vol_factor
            + metal_bonus,
            0.0,
            1.0,
        )
    )
    # Combined ranking score keeps substantial pockets ahead of tiny noise while favoring druggable sites
    size_term = min(1.6, max(0.45, (log_v - 1.5) * 0.85)) * vol_factor
    combined = round(100.0 * druggability * size_term * (0.75 + 0.25 * buried_norm), 1)
    return round(druggability, 3), combined


def detect_binding_pockets(
    receptor_pdb_path: str | Path,
    top_n: int = 5,
    grid_step: float = 1.0,
    min_volume_a3: float = 50.0,
    probe_radius_a: float = 3.1,
) -> List[DetectedPocket]:
    """Detect druggable binding pockets on an Apo receptor using 7-axis LIGSITE PSP + chemical druggability scoring."""
    path = Path(receptor_pdb_path)
    coords, res_labels, is_hydro, is_arom, is_polar, is_metal = _load_heavy_protein_atoms(path)
    if len(coords) < 20:
        return []

    # Adapt grid step slightly for very large proteins so runtime stays ~1-2s on office CPUs
    span = coords.max(axis=0) - coords.min(axis=0)
    est_voxels = float(np.prod((span + 4.0) / grid_step))
    if est_voxels > 1_200_000:
        grid_step = max(grid_step, float(np.cbrt(est_voxels / 900_000) * grid_step))
        grid_step = round(grid_step, 2)

    origin = coords.min(axis=0) - 2.0
    upper = coords.max(axis=0) + 2.0
    xs = np.arange(origin[0], upper[0] + grid_step * 0.5, grid_step)
    ys = np.arange(origin[1], upper[1] + grid_step * 0.5, grid_step)
    zs = np.arange(origin[2], upper[2] + grid_step * 0.5, grid_step)
    nx, ny, nz = len(xs), len(ys), len(zs)

    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
    grid_pts = np.column_stack((gx.ravel(), gy.ravel(), gz.ravel()))

    tree = cKDTree(coords)
    dists, _ = tree.query(grid_pts, k=1, workers=-1)
    dists_3d = dists.reshape((nx, ny, nz))

    is_protein = dists_3d < probe_radius_a
    is_cleft_zone = (~is_protein) & (dists_3d <= 5.8)

    cand_indices = np.argwhere(is_cleft_zone)
    if len(cand_indices) == 0:
        return []

    ix = cand_indices[:, 0]
    iy = cand_indices[:, 1]
    iz = cand_indices[:, 2]

    max_ray_steps = max(6, int(round(14.0 / grid_step)))
    psp_counts = np.zeros(len(cand_indices), dtype=np.int16)

    for dx, dy, dz in _PSP_AXES:
        hit_pos = np.zeros(len(cand_indices), dtype=bool)
        hit_neg = np.zeros(len(cand_indices), dtype=bool)
        for step in range(1, max_ray_steps + 1):
            px = ix + dx * step
            py = iy + dy * step
            pz = iz + dz * step
            in_pos = (px >= 0) & (px < nx) & (py >= 0) & (py < ny) & (pz >= 0) & (pz < nz)
            if np.any(in_pos):
                idx_p = np.nonzero(in_pos & (~hit_pos))[0]
                if len(idx_p):
                    hit_pos[idx_p] = is_protein[px[idx_p], py[idx_p], pz[idx_p]]

            mx = ix - dx * step
            my = iy - dy * step
            mz = iz - dz * step
            in_neg = (mx >= 0) & (mx < nx) & (my >= 0) & (my < ny) & (mz >= 0) & (mz < nz)
            if np.any(in_neg):
                idx_n = np.nonzero(in_neg & (~hit_neg))[0]
                if len(idx_n):
                    hit_neg[idx_n] = is_protein[mx[idx_n], my[idx_n], mz[idx_n]]

        psp_counts += (hit_pos & hit_neg).astype(np.int16)

    voxel_vol = grid_step ** 3
    min_voxels = max(8, int(round(min_volume_a3 / voxel_vol)))
    structure_26 = np.ones((3, 3, 3), dtype=int)

    pocket_grid = np.zeros((nx, ny, nz), dtype=np.int16)
    pocket_grid[ix, iy, iz] = psp_counts

    # Collect BOTH deep (PSP >= 4) and shallower (PSP >= 3) candidate pockets, then deduplicate spatially
    raw_candidates = []
    for threshold in (4, 3):
        mask = pocket_grid >= threshold
        labeled, n_comp = nd_label(mask, structure=structure_26)
        if n_comp == 0:
            continue

        for comp_id in range(1, n_comp + 1):
            vox = np.argwhere(labeled == comp_id)
            if len(vox) < min_voxels:
                continue
            weights = pocket_grid[vox[:, 0], vox[:, 1], vox[:, 2]].astype(float)
            pts = np.column_stack((xs[vox[:, 0]], ys[vox[:, 1]], zs[vox[:, 2]]))
            vol = float(len(vox) * voxel_vol)
            mean_buried = float(weights.mean())
            center = np.average(pts, axis=0, weights=weights)
            extent = pts.max(axis=0) - pts.min(axis=0)
            box_sizes = np.clip(extent + 8.0, 18.0, 28.0)

            sample_pts = pts[:: max(1, len(pts) // 250)]
            near_lists = tree.query_ball_point(sample_pts, r=4.8)
            lining_atoms: set[int] = set()
            res_freq: dict[str, int] = {}
            for nl in near_lists:
                for atom_i in nl:
                    lining_atoms.add(atom_i)
                    rl = res_labels[atom_i]
                    res_freq[rl] = res_freq.get(rl, 0) + 1
            if not lining_atoms:
                continue

            lining_idx = np.fromiter(lining_atoms, dtype=int)
            druggability, combined_score = _score_druggability(
                vol_a3=vol,
                mean_buried=mean_buried,
                lining_atom_indices=lining_idx,
                is_hydro=is_hydro,
                is_arom=is_arom,
                is_polar=is_polar,
                is_metal=is_metal,
            )
            lining = [
                r for r, _ in sorted(res_freq.items(), key=lambda kv: kv[1], reverse=True)[:12]
            ]
            raw_candidates.append(
                (combined_score, druggability, threshold, center, box_sizes, vol, mean_buried, lining)
            )

    if not raw_candidates:
        return []

    # Sort by combined druggability score, then spatially deduplicate overlapping >=4 and >=3 pockets
    raw_candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
    selected = []
    for cand in raw_candidates:
        c_center = cand[3]
        if any(float(np.linalg.norm(c_center - prev[3])) < 6.0 for prev in selected):
            continue
        selected.append(cand)
        if len(selected) >= top_n:
            break

    pockets: List[DetectedPocket] = []
    for rank_idx, (combined_score, druggability, _thr, center, box_sizes, vol, mean_buried, lining) in enumerate(
        selected, start=1
    ):
        pockets.append(
            DetectedPocket(
                rank=rank_idx,
                center=(
                    round(float(center[0]), 3),
                    round(float(center[1]), 3),
                    round(float(center[2]), 3),
                ),
                suggested_size=(
                    round(float(box_sizes[0]), 1),
                    round(float(box_sizes[1]), 1),
                    round(float(box_sizes[2]), 1),
                ),
                volume_a3=round(vol, 1),
                buriedness=round(mean_buried, 2),
                druggability_score=druggability,
                score=combined_score,
                lining_residues=lining,
            )
        )

    return pockets
