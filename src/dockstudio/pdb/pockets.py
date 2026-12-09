"""Pure NumPy/SciPy geometric binding-pocket detector (LIGSITE PSP ray-casting) for Apo proteins."""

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


class DetectedPocket(BaseModel):
    rank: int
    center: Tuple[float, float, float]
    suggested_size: Tuple[float, float, float]
    volume_a3: float
    buriedness: float
    score: float
    lining_residues: List[str] = Field(default_factory=list)

    def to_docking_box(self) -> DockingBox:
        side = round(max(self.suggested_size), 1)
        return DockingBox(center=self.center, size=(side, side, side))


def _load_heavy_protein_atoms(
    receptor_pdb_path: Path,
) -> Tuple[np.ndarray, List[str]]:
    coords: List[List[float]] = []
    res_labels: List[str] = []
    for line in receptor_pdb_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.startswith("ATOM  "):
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
        resname = line[17:20].strip().upper()
        resseq = line[22:26].strip()
        coords.append([x, y, z])
        res_labels.append(f"{chain}:{resname}{resseq}")
    if not coords:
        return np.empty((0, 3), dtype=float), []
    return np.asarray(coords, dtype=float), res_labels


def detect_binding_pockets(
    receptor_pdb_path: str | Path,
    top_n: int = 5,
    grid_step: float = 1.0,
    min_volume_a3: float = 60.0,
) -> List[DetectedPocket]:
    """Detect druggable binding pockets on a receptor PDB using 7-axis LIGSITE PSP scoring."""
    path = Path(receptor_pdb_path)
    coords, res_labels = _load_heavy_protein_atoms(path)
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
    dists, nearest_idx = tree.query(grid_pts, k=1, workers=-1)
    dists_3d = dists.reshape((nx, ny, nz))

    is_protein = dists_3d < 2.5
    is_cleft_zone = (~is_protein) & (dists_3d <= 5.5)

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

    # Prefer well-buried pockets (PSP >= 4); relax to >= 3 if none found
    voxel_vol = grid_step ** 3
    min_voxels = max(8, int(round(min_volume_a3 / voxel_vol)))
    structure_26 = np.ones((3, 3, 3), dtype=int)

    pocket_grid = np.zeros((nx, ny, nz), dtype=np.int16)
    pocket_grid[ix, iy, iz] = psp_counts

    pockets: List[DetectedPocket] = []
    for threshold in (4, 3):
        mask = pocket_grid >= threshold
        labeled, n_comp = nd_label(mask, structure=structure_26)
        if n_comp == 0:
            continue

        candidates = []
        for comp_id in range(1, n_comp + 1):
            vox = np.argwhere(labeled == comp_id)
            if len(vox) < min_voxels:
                continue
            weights = pocket_grid[vox[:, 0], vox[:, 1], vox[:, 2]].astype(float)
            pts = np.column_stack((xs[vox[:, 0]], ys[vox[:, 1]], zs[vox[:, 2]]))
            vol = float(len(vox) * voxel_vol)
            mean_buried = float(weights.mean())
            score = float(weights.sum() * voxel_vol)
            center = np.average(pts, axis=0, weights=weights)
            extent = pts.max(axis=0) - pts.min(axis=0)
            box_sizes = np.clip(extent + 8.0, 18.0, 28.0)

            # Identify pocket-lining residues within 4.5 A of pocket voxels
            sample_pts = pts[:: max(1, len(pts) // 250)]
            near_lists = tree.query_ball_point(sample_pts, r=4.5)
            res_freq: dict[str, int] = {}
            for nl in near_lists:
                for atom_i in nl:
                    rl = res_labels[atom_i]
                    res_freq[rl] = res_freq.get(rl, 0) + 1
            lining = [
                r for r, _ in sorted(res_freq.items(), key=lambda kv: kv[1], reverse=True)[:12]
            ]

            candidates.append(
                (
                    score,
                    center,
                    box_sizes,
                    vol,
                    mean_buried,
                    lining,
                )
            )

        if candidates:
            candidates.sort(key=lambda item: item[0], reverse=True)
            for rank_idx, (score, center, box_sizes, vol, mean_buried, lining) in enumerate(
                candidates[:top_n], start=1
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
                        score=round(score, 1),
                        lining_residues=lining,
                    )
                )
            break

    return pockets
