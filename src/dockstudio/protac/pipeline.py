"""End-to-end Holo-Holo PROTAC Ternary Complex Docking Pipeline (PPI + Linker Fitting + MD-ready Export)."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdMolAlign
from rdkit.Geometry import Point3D
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from dockstudio.docking.base import ProgressCallback
from dockstudio.ppi import (
    ExitVectorConstraint,
    PPIDockingEngine,
    load_protein_structure,
    write_complex_pdb,
)
from dockstudio.ppi.scoring import apply_rigid_transform
from dockstudio.protac.linker import (
    auto_detect_exit_atom,
    compute_free_protac_min_energy,
    fit_protac_to_holo_pose,
    join_warheads_with_linker,
    match_warheads_to_protac,
)
from dockstudio.protac.models import TernaryComplexPose, TernaryDockingResult


def _load_first_sdf_mol(sdf_path: str | Path) -> Chem.Mol:
    suppl = Chem.SDMolSupplier(str(sdf_path), removeHs=False)
    mol = next((m for m in suppl if m is not None), None)
    if mol is None or mol.GetNumConformers() == 0:
        raise ValueError(f"Could not read a valid 3D molecule from {sdf_path}")
    return mol


def _transform_rdkit_mol(mol: Chem.Mol, rot_matrix: np.ndarray, translation: np.ndarray) -> Chem.Mol:
    out = Chem.Mol(mol)
    conf = out.GetConformer()
    for i in range(out.GetNumAtoms()):
        pos = conf.GetAtomPosition(i)
        pt = rot_matrix @ np.array([pos.x, pos.y, pos.z], dtype=float) + translation
        conf.SetAtomPosition(i, Point3D(float(pt[0]), float(pt[1]), float(pt[2])))
    return out


def _estimate_linker_span(
    protac_mol: Chem.Mol,
    map_a: Dict[int, int],
    map_b: Dict[int, int],
) -> tuple[float, float]:
    """Estimate physical min/max exit-to-exit span (A) from topological linker bond count."""
    p = Chem.RemoveHs(Chem.Mol(protac_mol))
    dmat = Chem.GetDistanceMatrix(p)
    set_a = set(map_a.values())
    set_b = set(map_b.values())
    min_bonds = int(min(dmat[ia, ib] for ia in set_a for ib in set_b))
    # Average projected bond length in extended sp3/amide chains is ~1.22 A/bond
    max_span = max(6.0, round(min_bonds * 1.25 + 1.5, 1))
    min_span = max(3.5, round(min(max_span * 0.45, max(3.5, min_bonds * 0.42)), 1))
    return min_span, max_span


class PROTACDockingPipeline:
    """Holo-Holo POI(+Warhead A) + E3(+Warhead B) PPI Docking -> Linker Bridging -> Ternary Complex."""

    def run(
        self,
        poi_pdb: str | Path,
        warhead_a_sdf: str | Path,
        e3_pdb: str | Path,
        warhead_b_sdf: str | Path,
        output_dir: str | Path,
        protac_smiles: Optional[str] = None,
        linker_smiles: Optional[str] = None,
        exit_idx_a: Optional[int] = None,
        exit_idx_b: Optional[int] = None,
        min_linker_dist_a: Optional[float] = None,
        max_linker_dist_a: Optional[float] = None,
        n_ppi_samples: int = 8000,
        n_ppi_clusters: int = 20,
        n_output_poses: int = 10,
        n_linker_confs: int = 10,
        seed: int = 42,
        reference_e3_pdb: Optional[str | Path] = None,
        reference_protac_sdf: Optional[str | Path] = None,
        progress_callback: Optional[ProgressCallback] = None,
    ) -> TernaryDockingResult:
        t0 = time.perf_counter()
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        if not protac_smiles and not linker_smiles:
            raise ValueError("Provide either full `protac_smiles` or a `linker_smiles` with [*:1]/[*:2].")

        if progress_callback:
            progress_callback(0.03, "Holo-POI / Holo-E3 구조 및 Warhead 로딩 중...")

        prot_a = load_protein_structure(poi_pdb, warhead_sdf=warhead_a_sdf)
        prot_b = load_protein_structure(e3_pdb, warhead_sdf=warhead_b_sdf)
        wh_a_mol = _load_first_sdf_mol(warhead_a_sdf)
        wh_b_mol = _load_first_sdf_mol(warhead_b_sdf)
        wh_a_no_h = Chem.RemoveHs(Chem.Mol(wh_a_mol))
        wh_b_no_h = Chem.RemoveHs(Chem.Mol(wh_b_mol))

        # Build or parse full PROTAC molecule & exact warhead atom maps
        if protac_smiles:
            full_protac = Chem.MolFromSmiles(protac_smiles.strip())
            if full_protac is None:
                raise ValueError(f"Invalid PROTAC SMILES: {protac_smiles!r}")
            map_a, map_b = match_warheads_to_protac(full_protac, wh_a_no_h, wh_b_no_h)
            canonical_protac_smi = Chem.MolToSmiles(full_protac, isomericSmiles=True)
        else:
            assert linker_smiles is not None
            if exit_idx_a is None:
                exit_idx_a, _, _ = auto_detect_exit_atom(wh_a_no_h, prot_a)
            if exit_idx_b is None:
                exit_idx_b, _, _ = auto_detect_exit_atom(wh_b_no_h, prot_b)
            full_protac, map_a, map_b = join_warheads_with_linker(
                wh_a_no_h, exit_idx_a, wh_b_no_h, exit_idx_b, linker_smiles
            )
            canonical_protac_smi = Chem.MolToSmiles(full_protac, isomericSmiles=True)

        # Determine exact exit atoms on Warhead A and Warhead B from the PROTAC graph
        dmat = Chem.GetDistanceMatrix(full_protac)
        set_a = set(map_a.values())
        set_b = set(map_b.values())
        inv_map_a = {p_i: w_i for w_i, p_i in map_a.items()}
        inv_map_b = {p_i: w_i for w_i, p_i in map_b.items()}

        if exit_idx_a is None:
            p_exit_a = min(set_a, key=lambda ia: min(dmat[ia, ib] for ib in set_b))
            exit_idx_a = inv_map_a[p_exit_a]
        if exit_idx_b is None:
            p_exit_b = min(set_b, key=lambda ib: min(dmat[ia, ib] for ia in set_a))
            exit_idx_b = inv_map_b[p_exit_b]

        conf_a = wh_a_no_h.GetConformer()
        conf_b = wh_b_no_h.GetConformer()
        anchor_a = np.array(list(conf_a.GetAtomPosition(exit_idx_a)), dtype=float)
        anchor_b = np.array(list(conf_b.GetAtomPosition(exit_idx_b)), dtype=float)

        auto_min, auto_max = _estimate_linker_span(full_protac, map_a, map_b)
        r_min = min_linker_dist_a if min_linker_dist_a is not None else auto_min
        r_max = max_linker_dist_a if max_linker_dist_a is not None else auto_max

        constraint = ExitVectorConstraint(
            anchor_a=tuple(anchor_a.tolist()),
            anchor_b=tuple(anchor_b.tolist()),
            min_linker_dist_a=r_min,
            max_linker_dist_a=r_max,
            preferred_linker_dist_a=round(0.5 * (r_min + r_max), 2),
        )

        # Stage 1: Holo-Holo Constrained PPI Docking
        def _ppi_cb(frac: float, msg: str) -> None:
            if progress_callback:
                progress_callback(0.05 + 0.58 * frac, f"[1/2 Holo-PPI] {msg}")

        ppi_engine = PPIDockingEngine()
        ppi_result = ppi_engine.dock(
            protein_a_pdb=poi_pdb,
            protein_b_pdb=e3_pdb,
            warhead_a_sdf=warhead_a_sdf,
            warhead_b_sdf=warhead_b_sdf,
            output_dir=out_dir / "ppi_stage",
            constraint=constraint,
            n_samples=n_ppi_samples,
            n_refine=max(50, n_ppi_clusters * 2),
            n_poses=n_ppi_clusters,
            cluster_rmsd_a=4.0,
            seed=seed,
            reference_b_pdb=reference_e3_pdb,
            progress_callback=_ppi_cb,
        )

        # Stage 2: Free-ligand baseline energy + Constrained PROTAC 3D Linker Fitting
        if progress_callback:
            progress_callback(0.65, "[2/2 Linker] PROTAC 자유 컨포머 기준 에너지 계산 중...")

        free_min_e = compute_free_protac_min_energy(canonical_protac_smi, n_conformers=10, seed=seed)

        ref_protac_mol: Optional[Chem.Mol] = None
        if reference_protac_sdf and Path(reference_protac_sdf).exists():
            ref_suppl = Chem.SDMolSupplier(str(reference_protac_sdf), removeHs=True)
            ref_protac_mol = next((m for m in ref_suppl if m is not None), None)

        scored_candidates: List[TernaryComplexPose] = []
        total_ppi = len(ppi_result.poses)
        for idx, ppi_pose in enumerate(ppi_result.poses):
            if progress_callback:
                progress_callback(
                    0.68 + 0.28 * (idx / max(1, total_ppi)),
                    f"[2/2 Linker] PPI 클러스터 #{ppi_pose.rank}/{total_ppi} 링커 3D 피팅 중...",
                )

            R = Rotation.from_quat(ppi_pose.rotation_quat).as_matrix()
            t = np.asarray(ppi_pose.translation, dtype=float)
            wh_b_trans = _transform_rdkit_mol(wh_b_mol, R, t)
            coords_b_t = apply_rigid_transform(prot_b.coords, R, t)
            prot_b_t_tree = cKDTree(coords_b_t)

            fitted = fit_protac_to_holo_pose(
                protac_mol=full_protac,
                warhead_a_mol=wh_a_mol,
                warhead_b_mol_transformed=wh_b_trans,
                prot_a_tree=prot_a.tree,
                prot_b_t_tree=prot_b_t_tree,
                map_a=map_a,
                map_b=map_b,
                free_min_energy=free_min_e,
                n_conformers=n_linker_confs,
                seed=seed + idx,
            )
            if fitted is None:
                continue

            # Combined Ternary Score: favors strong de novo PPI, low linker strain, zero linker clashes, tight warhead pinning
            strain_capped = min(fitted.strain_kcal_mol, 120.0)
            ternary_score = round(
                ppi_pose.metrics.ppi_score
                + 0.45 * strain_capped
                + 8.5 * fitted.linker_clashes
                + 6.0 * (fitted.warhead_a_rmsd + fitted.warhead_b_rmsd),
                3,
            )

            protac_rmsd: Optional[float] = None
            if ref_protac_mol is not None:
                try:
                    prb_nh = Chem.RemoveHs(Chem.Mol(fitted.mol_h))
                    if prb_nh.GetNumAtoms() == ref_protac_mol.GetNumAtoms():
                        protac_rmsd = round(float(rdMolAlign.CalcRMS(prb_nh, ref_protac_mol)), 3)
                except Exception:
                    protac_rmsd = None

            tmp_tag = f"cand_{ppi_pose.rank:02d}"
            protac_sdf = out_dir / f"{tmp_tag}_protac.sdf"
            fitted.mol_h.SetProp("_Name", f"PROTAC_{tmp_tag}")
            fitted.mol_h.SetProp("ternary_score", f"{ternary_score:.3f}")
            fitted.mol_h.SetProp("ppi_score", f"{ppi_pose.metrics.ppi_score:.3f}")
            fitted.mol_h.SetProp("linker_strain_kcal_mol", f"{fitted.strain_kcal_mol:.2f}")
            w = Chem.SDWriter(str(protac_sdf))
            w.write(fitted.mol_h)
            w.close()

            whb_sdf = out_dir / f"{tmp_tag}_warhead_b.sdf"
            wb_w = Chem.SDWriter(str(whb_sdf))
            wb_w.write(wh_b_trans)
            wb_w.close()

            scored_candidates.append(
                TernaryComplexPose(
                    rank=0,
                    ppi_rank=ppi_pose.rank,
                    ternary_score=ternary_score,
                    ppi_metrics=ppi_pose.metrics,
                    rotation_quat=ppi_pose.rotation_quat,
                    translation=ppi_pose.translation,
                    linker_fitted=True,
                    warhead_a_rmsd_a=fitted.warhead_a_rmsd,
                    warhead_b_rmsd_a=fitted.warhead_b_rmsd,
                    linker_clashes=fitted.linker_clashes,
                    linker_strain_kcal_mol=fitted.strain_kcal_mol,
                    complex_pdb_path=ppi_pose.complex_pdb_path,
                    protac_sdf_path=str(protac_sdf.resolve()),
                    warhead_b_transformed_sdf_path=str(whb_sdf.resolve()),
                    l_rmsd_a=ppi_pose.l_rmsd_a,
                    protac_rmsd_a=protac_rmsd,
                )
            )

        # Re-rank by combined Ternary Score & copy top-N to clean final filenames
        scored_candidates.sort(key=lambda p: p.ternary_score)
        final_poses: List[TernaryComplexPose] = []
        for rank_i, cand in enumerate(scored_candidates[:n_output_poses], start=1):
            R = Rotation.from_quat(cand.rotation_quat).as_matrix()
            t = np.asarray(cand.translation, dtype=float)
            final_pdb = write_complex_pdb(
                prot_a,
                prot_b,
                R,
                t,
                out_dir / f"ternary_rank{rank_i}_complex.pdb",
                chain_a_id="A",
                chain_b_id="B",
            )
            final_sdf = out_dir / f"ternary_rank{rank_i}_protac.sdf"
            if cand.protac_sdf_path and Path(cand.protac_sdf_path).exists():
                final_sdf.write_bytes(Path(cand.protac_sdf_path).read_bytes())

            final_poses.append(
                cand.model_copy(
                    update={
                        "rank": rank_i,
                        "complex_pdb_path": str(final_pdb.resolve()),
                        "protac_sdf_path": str(final_sdf.resolve()),
                    }
                )
            )

        elapsed = round(time.perf_counter() - t0, 2)
        if progress_callback:
            progress_callback(1.0, f"PROTAC 삼중복합체 도킹 완료! ({len(final_poses)}개, {elapsed:.1f}s)")

        return TernaryDockingResult(
            poi_pdb=str(Path(poi_pdb).resolve()),
            e3_pdb=str(Path(e3_pdb).resolve()),
            warhead_a_sdf=str(Path(warhead_a_sdf).resolve()),
            warhead_b_sdf=str(Path(warhead_b_sdf).resolve()),
            protac_smiles=canonical_protac_smi,
            n_ppi_sampled=ppi_result.n_sampled,
            n_ppi_clusters=len(ppi_result.poses),
            elapsed_seconds=elapsed,
            poses=final_poses,
        )
