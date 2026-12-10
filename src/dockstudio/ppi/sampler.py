"""Constrained & unconstrained rigid-body PPI sampler with local refinement and RMSD clustering."""

from __future__ import annotations

import time
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
from scipy.spatial.transform import Rotation

from dockstudio.docking.base import ProgressCallback
from dockstudio.ppi.models import (
    ExitVectorConstraint,
    PPIDockingPose,
    PPIDockingResult,
)
from dockstudio.ppi.scoring import (
    ProteinStructure,
    apply_rigid_transform,
    compute_mobile_ca_rmsd,
    evaluate_ppi_interface,
    fast_score_ppi_pose,
    load_protein_structure,
    write_complex_pdb,
)


def _unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if n < 1e-8:
        return np.array([1.0, 0.0, 0.0], dtype=float)
    return v / n


def _rotation_between_vectors(v_from: np.ndarray, v_to: np.ndarray) -> np.ndarray:
    """Return a 3x3 rotation matrix aligning unit vector v_from onto unit vector v_to."""
    a = _unit(v_from)
    b = _unit(v_to)
    dot = float(np.clip(np.dot(a, b), -1.0, 1.0))
    if dot > 0.999999:
        return np.eye(3)
    if dot < -0.999999:
        # Pick any orthogonal axis
        ortho = np.array([1.0, 0.0, 0.0]) if abs(a[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        axis = _unit(np.cross(a, ortho))
        return Rotation.from_rotvec(np.pi * axis).as_matrix()
    axis = _unit(np.cross(a, b))
    angle = float(np.arccos(dot))
    return Rotation.from_rotvec(angle * axis).as_matrix()


def _sample_cone_direction(rng: np.random.Generator, axis: np.ndarray, min_cos: float) -> np.ndarray:
    """Sample a uniform unit vector within the spherical cap dot(u, axis) >= min_cos."""
    cos_theta = rng.uniform(min_cos, 1.0)
    sin_theta = float(np.sqrt(max(0.0, 1.0 - cos_theta * cos_theta)))
    phi = rng.uniform(0.0, 2.0 * np.pi)
    local = np.array([sin_theta * np.cos(phi), sin_theta * np.sin(phi), cos_theta], dtype=float)
    R_align = _rotation_between_vectors(np.array([0.0, 0.0, 1.0]), axis)
    return _unit(R_align @ local)


class PPIDockingEngine:
    """Rigid-body Protein-Protein Interaction sampler supporting PROTAC Exit-Vector constraints."""

    name = "dockstudio_ppi_rigid"

    def dock(
        self,
        protein_a_pdb: str | Path,
        protein_b_pdb: str | Path,
        output_dir: str | Path,
        chains_a: Optional[List[str]] = None,
        chains_b: Optional[List[str]] = None,
        warhead_a_sdf: Optional[str | Path] = None,
        warhead_b_sdf: Optional[str | Path] = None,
        constraint: Optional[ExitVectorConstraint] = None,
        n_samples: int = 3000,
        n_refine: int = 40,
        n_poses: int = 10,
        cluster_rmsd_a: float = 4.5,
        seed: int = 42,
        reference_b_pdb: Optional[str | Path] = None,
        reference_b_chains: Optional[List[str]] = None,
        refine_top_k: int = 0,
        refine_max_iterations: int = 60,
        progress_callback: Optional[ProgressCallback] = None,
    ) -> PPIDockingResult:
        """Sample, refine, and cluster Protein A (+Warhead A) and Protein B (+Warhead B) complexes."""
        t0 = time.perf_counter()
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        rng = np.random.default_rng(seed)

        if progress_callback:
            progress_callback(0.03, "단백질 A / B (Holo 덩어리) 구조 로딩 중...")

        prot_a = load_protein_structure(protein_a_pdb, chains=chains_a, warhead_sdf=warhead_a_sdf)
        prot_b = load_protein_structure(protein_b_pdb, chains=chains_b, warhead_sdf=warhead_b_sdf)

        ref_b_ca: Optional[np.ndarray] = None
        if reference_b_pdb and Path(reference_b_pdb).exists():
            ref_b = load_protein_structure(reference_b_pdb, chains=reference_b_chains or chains_b)
            if len(ref_b.ca_coords) == len(prot_b.ca_coords):
                ref_b_ca = ref_b.ca_coords

        # Stage 1: Global / Constrained Sampling
        if progress_callback:
            mode_txt = "PROTAC 출구 제약 PPI" if constraint else "전역 PPI"
            progress_callback(0.08, f"{mode_txt} 샘플링 시작 ({n_samples:,}개 배치)...")

        raw_hits: List[Tuple[float, np.ndarray, np.ndarray]] = []
        if constraint is not None:
            anc_a = np.asarray(constraint.anchor_a, dtype=float)
            anc_b = np.asarray(constraint.anchor_b, dtype=float)
            dir_a = (
                _unit(np.asarray(constraint.vector_a, dtype=float))
                if constraint.vector_a is not None
                else _unit(anc_a - prot_a.center)
            )
            dir_b = (
                _unit(np.asarray(constraint.vector_b, dtype=float))
                if constraint.vector_b is not None
                else _unit(anc_b - prot_b.center)
            )
            r_min = float(constraint.min_linker_dist_a)
            r_max = max(r_min + 0.5, float(constraint.max_linker_dist_a))

            for k in range(n_samples):
                if progress_callback and k % 250 == 0:
                    frac = 0.08 + 0.58 * (k / max(1, n_samples))
                    progress_callback(frac, f"PPI 배치 탐색 중... ({k}/{n_samples}, 통과 {len(raw_hits)}개)")

                # Sample target position p_b in outward hemisphere around anchor_a
                u_dir = _sample_cone_direction(rng, dir_a, min_cos=-0.25)
                if constraint.preferred_linker_dist_a is not None and rng.random() < 0.6:
                    r = float(
                        np.clip(
                            rng.normal(constraint.preferred_linker_dist_a, 0.25 * (r_max - r_min)),
                            r_min,
                            r_max,
                        )
                    )
                else:
                    r = float(rng.uniform(r_min, r_max))
                p_b = anc_a + r * u_dir

                # 80% pocket-facing biased SO(3), 20% uniform SO(3)
                if rng.random() < 0.80:
                    target_dir_b = _sample_cone_direction(rng, -u_dir, min_cos=0.15)
                    R_align = _rotation_between_vectors(dir_b, target_dir_b)
                    roll = Rotation.from_rotvec(rng.uniform(0.0, 2.0 * np.pi) * target_dir_b).as_matrix()
                    R = roll @ R_align
                else:
                    R = Rotation.random(random_state=rng).as_matrix()

                t = p_b - R @ anc_b
                scored = fast_score_ppi_pose(prot_a, prot_b, R, t, constraint=constraint, max_severe_clashes=6)
                if scored is not None:
                    raw_hits.append((scored[0], R, t))
        else:
            # Unconstrained surface-contact PPI sampling treating each (protein +/- ligand) as one unified rigid unit
            c_a = prot_a.center
            c_b = prot_b.center
            rel_a = prot_a.unit_coords - c_a
            rel_b = prot_b.unit_coords - c_b

            for k in range(n_samples):
                if progress_callback and k % 250 == 0:
                    frac = 0.08 + 0.58 * (k / max(1, n_samples))
                    progress_callback(frac, f"전역 PPI 탐색 중... ({k}/{n_samples}, 통과 {len(raw_hits)}개)")

                u_dir = _unit(rng.normal(size=3))
                R = Rotation.random(random_state=rng).as_matrix()

                # Compute exact surface extent along u_dir so Protein B lands right in surface contact
                proj_a = float(np.max(rel_a @ u_dir))
                rot_rel_b = rel_b @ R.T
                proj_b = float(np.max(rot_rel_b @ (-u_dir)))
                sep = proj_a + proj_b + float(rng.uniform(-4.5, 2.0))
                t = (c_a + sep * u_dir) - R @ c_b
                scored = fast_score_ppi_pose(prot_a, prot_b, R, t, constraint=None, max_severe_clashes=6)
                if scored is not None:
                    raw_hits.append((scored[0], R, t))

        n_clash_free = len(raw_hits)
        if not raw_hits:
            return PPIDockingResult(
                engine=self.name,
                protein_a_pdb=str(Path(protein_a_pdb).resolve()),
                protein_b_pdb=str(Path(protein_b_pdb).resolve()),
                constrained=constraint is not None,
                n_sampled=n_samples,
                n_clash_free=0,
                elapsed_seconds=round(time.perf_counter() - t0, 2),
                poses=[],
            )

        # Pre-select diverse top candidates before local refinement
        raw_hits.sort(key=lambda x: x[0])
        seed_candidates: List[Tuple[float, np.ndarray, np.ndarray]] = []
        seed_cas: List[np.ndarray] = []
        for score, R, t in raw_hits:
            ca_t = apply_rigid_transform(prot_b.ca_coords, R, t)
            if all(float(np.sqrt(np.mean(np.sum((ca_t - prev) ** 2, axis=1)))) > 2.5 for prev in seed_cas):
                seed_candidates.append((score, R, t))
                seed_cas.append(ca_t)
                if len(seed_candidates) >= n_refine:
                    break

        # Stage 2: Multi-scale 6-DOF local rigid-body refinement
        if progress_callback:
            progress_callback(0.70, f"상위 {len(seed_candidates)}개 후보 국소 정밀 최적화 중...")

        pivot_b = (
            np.asarray(constraint.anchor_b, dtype=float)
            if constraint is not None
            else prot_b.center
        )

        refined: List[Tuple[float, np.ndarray, np.ndarray]] = []
        for idx_r, (best_score, best_R, best_t) in enumerate(seed_candidates):
            if progress_callback and idx_r % 5 == 0:
                progress_callback(
                    0.70 + 0.20 * (idx_r / max(1, len(seed_candidates))),
                    f"국소 인터페이스 최적화 중... ({idx_r + 1}/{len(seed_candidates)})",
                )
            cur_s, cur_R, cur_t = best_score, best_R.copy(), best_t.copy()
            for rot_deg, trans_a, n_steps in ((8.0, 1.2, 28), (3.0, 0.45, 28)):
                rot_rad = np.deg2rad(rot_deg)
                for _ in range(n_steps):
                    d_axis = _unit(rng.normal(size=3))
                    d_ang = rng.uniform(-rot_rad, rot_rad)
                    dR = Rotation.from_rotvec(d_ang * d_axis).as_matrix()
                    dt = rng.normal(0.0, trans_a, size=3)

                    # Rotate around current transformed pivot_b so exit anchor stays smooth
                    cur_pivot = cur_R @ pivot_b + cur_t
                    cand_R = dR @ cur_R
                    cand_t = (cur_pivot + dt) - cand_R @ pivot_b

                    if constraint is not None:
                        anc_b_t = cand_R @ np.asarray(constraint.anchor_b, dtype=float) + cand_t
                        exit_d = float(np.linalg.norm(anc_b_t - np.asarray(constraint.anchor_a, dtype=float)))
                        if exit_d < constraint.min_linker_dist_a or exit_d > constraint.max_linker_dist_a:
                            continue

                    sc = fast_score_ppi_pose(prot_a, prot_b, cand_R, cand_t, constraint=constraint, max_severe_clashes=4)
                    if sc is not None and sc[0] < cur_s:
                        cur_s, cur_R, cur_t = sc[0], cand_R, cand_t
            refined.append((cur_s, cur_R, cur_t))

        # Stage 3: Greedy C-alpha RMSD clustering
        if progress_callback:
            progress_callback(0.92, "포즈 클러스터링 및 복합체 PDB 생성 중...")

        refined.sort(key=lambda x: x[0])
        clusters: List[Tuple[float, np.ndarray, np.ndarray, np.ndarray, int]] = []
        for score, R, t in refined:
            ca_t = apply_rigid_transform(prot_b.ca_coords, R, t)
            merged = False
            for c_i, (cs, cR, ct, c_ca, c_sz) in enumerate(clusters):
                rmsd = float(np.sqrt(np.mean(np.sum((ca_t - c_ca) ** 2, axis=1))))
                if rmsd < cluster_rmsd_a:
                    clusters[c_i] = (cs, cR, ct, c_ca, c_sz + 1)
                    merged = True
                    break
            if not merged:
                clusters.append((score, R, t, ca_t, 1))

        lig_b_mol = None
        if warhead_b_sdf and Path(warhead_b_sdf).exists():
            from rdkit import Chem
            suppl_b = Chem.SDMolSupplier(str(warhead_b_sdf), removeHs=False)
            lig_b_mol = next((m for m in suppl_b if m is not None), None)

        poses: List[PPIDockingPose] = []
        for rank_i, (score, R, t, _, c_sz) in enumerate(clusters[:n_poses], start=1):
            metrics = evaluate_ppi_interface(prot_a, prot_b, R, t, constraint=constraint)
            complex_path = write_complex_pdb(
                prot_a,
                prot_b,
                R,
                t,
                out_dir / f"ppi_complex_rank{rank_i}.pdb",
                chain_a_id="A",
                chain_b_id="B",
            )
            lig_b_out_str: Optional[str] = None
            if lig_b_mol is not None:
                from rdkit import Chem
                from rdkit.Geometry import Point3D
                mb = Chem.Mol(lig_b_mol)
                conf_b = mb.GetConformer()
                for ai in range(mb.GetNumAtoms()):
                    pos = conf_b.GetAtomPosition(ai)
                    pt = R @ np.array([pos.x, pos.y, pos.z], dtype=float) + t
                    conf_b.SetAtomPosition(ai, Point3D(float(pt[0]), float(pt[1]), float(pt[2])))
                lig_b_path = out_dir / f"ppi_complex_rank{rank_i}_ligB.sdf"
                wb_writer = Chem.SDWriter(str(lig_b_path))
                wb_writer.write(mb)
                wb_writer.close()
                lig_b_out_str = str(lig_b_path.resolve())

            quat = Rotation.from_matrix(R).as_quat()  # (x, y, z, w)
            l_rmsd = compute_mobile_ca_rmsd(prot_b, R, t, ref_b_ca) if ref_b_ca is not None else None
            poses.append(
                PPIDockingPose(
                    rank=rank_i,
                    rotation_quat=(
                        round(float(quat[0]), 6),
                        round(float(quat[1]), 6),
                        round(float(quat[2]), 6),
                        round(float(quat[3]), 6),
                    ),
                    translation=(
                        round(float(t[0]), 4),
                        round(float(t[1]), 4),
                        round(float(t[2]), 4),
                    ),
                    metrics=metrics,
                    complex_pdb_path=str(complex_path.resolve()),
                    transformed_ligand_b_sdf_path=lig_b_out_str,
                    l_rmsd_a=l_rmsd,
                    cluster_size=c_sz,
                )
            )

        # Optional Stage 4: OpenMM OBC2 local interface side-chain refinement on Top-K clusters
        if refine_top_k and refine_top_k > 0 and poses:
            from dockstudio.ppi.refine import refine_complex_interface_openmm

            k_ref = min(int(refine_top_k), len(poses))
            for i_ref in range(k_ref):
                pose = poses[i_ref]
                if not pose.complex_pdb_path:
                    continue
                if progress_callback:
                    progress_callback(
                        0.93 + 0.06 * (i_ref / max(1, k_ref)),
                        f"OpenMM OBC2 interface refinement ({i_ref + 1}/{k_ref})...",
                    )
                ref_out = out_dir / f"ppi_complex_rank{pose.rank}_refined.pdb"
                res = refine_complex_interface_openmm(
                    complex_pdb_path=pose.complex_pdb_path,
                    output_pdb_path=ref_out,
                    chain_a_id="A",
                    chain_b_id="B",
                    warhead_a_sdf=warhead_a_sdf,
                    warhead_b_sdf=pose.transformed_ligand_b_sdf_path,
                    exit_distance_a=pose.metrics.exit_distance_a,
                    max_iterations=refine_max_iterations,
                )
                if res.refined:
                    e_delta = (
                        round(res.energy_after_kcal_mol - res.energy_before_kcal_mol, 1)
                        if (res.energy_before_kcal_mol is not None and res.energy_after_kcal_mol is not None)
                        else None
                    )
                    poses[i_ref] = pose.model_copy(
                        update={
                            "complex_pdb_path": res.output_pdb_path,
                            "metrics": res.updated_metrics or pose.metrics,
                            "interface_refined": True,
                            "clashes_before_refine": res.clashes_before,
                            "energy_delta_kcal_mol": e_delta,
                        }
                    )

        elapsed = round(time.perf_counter() - t0, 2)
        if progress_callback:
            progress_callback(1.0, f"PPI docking done ({len(poses)} clusters, {elapsed:.1f}s)")

        return PPIDockingResult(
            engine=self.name,
            protein_a_pdb=str(Path(protein_a_pdb).resolve()),
            protein_b_pdb=str(Path(protein_b_pdb).resolve()),
            constrained=constraint is not None,
            n_sampled=n_samples,
            n_clash_free=n_clash_free,
            elapsed_seconds=elapsed,
            poses=poses,
        )
