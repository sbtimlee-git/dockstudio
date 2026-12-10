"""Multi-pocket Apo blind docking, NMR/MD/Boltz-2 Ensemble docking, and multi-microstate pH docking orchestrators."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from dockstudio.core.models import (
    DockingBox,
    DockingResult,
    PreparedLigand,
    PreparedReceptor,
)
from dockstudio.docking.base import ProgressCallback
from dockstudio.docking.vina_engine import VinaDockingEngine
from dockstudio.ligand.prepare import enumerate_ph_microstates, prepare_ligand_from_smiles
from dockstudio.pdb.pockets import DetectedPocket, detect_binding_pockets
from dockstudio.pdb.prepare import inspect_structure_metadata, prepare_receptor


def dock_multi_pocket(
    receptor: PreparedReceptor,
    ligand: PreparedLigand,
    pockets: Sequence[DetectedPocket],
    output_dir: str | Path,
    top_k: int = 3,
    exhaustiveness: int = 8,
    n_poses: int = 9,
    seed: int = 42,
    flex_residues: Optional[Sequence[str]] = None,
    enable_metal_coordination: Optional[bool] = None,
    scoring_function: str = "vina",
    reference_sdf: Optional[str | Path] = None,
    progress_callback: Optional[ProgressCallback] = None,
) -> DockingResult:
    """Dock a ligand across the Top-K detected Apo pockets and return the best-scoring pocket + full summary."""
    chosen = list(pockets)[: max(1, top_k)]
    if not chosen:
        raise ValueError("No detected pockets provided for multi-pocket docking.")

    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    engine = VinaDockingEngine()

    t0 = time.perf_counter()
    summary_rows: List[Dict[str, object]] = []
    best_result: Optional[DockingResult] = None
    best_aff = float("inf")

    for idx, pocket in enumerate(chosen, start=1):
        if progress_callback:
            progress_callback(
                (idx - 1) / len(chosen),
                f"Docking Pocket #{pocket.rank} ({idx}/{len(chosen)}, Druggability {pocket.druggability_score:.2f})...",
            )
        box = DockingBox(
            center=pocket.center,
            size=(
                max(22.0, pocket.suggested_size[0]),
                max(22.0, pocket.suggested_size[1]),
                max(22.0, pocket.suggested_size[2]),
            ),
        )
        res = engine.dock(
            receptor=receptor,
            ligand=ligand,
            box=box,
            output_dir=out_root / f"pocket_{pocket.rank}",
            exhaustiveness=exhaustiveness,
            n_poses=n_poses,
            seed=seed,
            reference_sdf=reference_sdf,
            flex_residues=flex_residues,
            enable_metal_coordination=enable_metal_coordination,
            scoring_function=scoring_function,
        )
        top1_aff = res.poses[0].affinity_kcal_mol if res.poses else 0.0
        summary_rows.append(
            {
                "pocket_rank": pocket.rank,
                "druggability": pocket.druggability_score,
                "volume_a3": pocket.volume_a3,
                "top1_affinity_kcal_mol": top1_aff,
                "top1_rmsd": res.poses[0].rmsd_to_reference if res.poses else None,
                "center": pocket.center,
                "lining_residues": ", ".join(pocket.lining_residues[:5]),
            }
        )
        if res.poses and top1_aff < best_aff:
            best_aff = top1_aff
            best_result = res

    assert best_result is not None
    summary_rows.sort(key=lambda r: float(r["top1_affinity_kcal_mol"]))
    best_result.multi_pocket_summary = summary_rows
    best_result.elapsed_seconds = round(time.perf_counter() - t0, 2)
    if progress_callback:
        progress_callback(1.0, f"Multi-pocket complete! Best ΔG = {best_aff:.2f} kcal/mol ({best_result.elapsed_seconds:.1f}s)")
    return best_result


def select_representative_model_indices(num_models: int, max_models: int = 6) -> List[int]:
    """Select evenly-spaced 1-indexed model IDs across an NMR ensemble."""
    if num_models <= max_models:
        return list(range(1, num_models + 1))
    idxs = np.linspace(1, num_models, num=max_models)
    return sorted({int(round(x)) for x in idxs})


def prepare_nmr_ensemble(
    pdb_id_or_path: str | Path,
    work_dir: str | Path,
    model_indices: Optional[Sequence[int]] = None,
    max_models: int = 6,
    chains: Optional[Sequence[str]] = None,
    ph: float = 7.4,
    keep_metals: bool = True,
    keep_waters: bool = False,
    progress_callback: Optional[ProgressCallback] = None,
) -> List[Tuple[str, PreparedReceptor]]:
    """Prepare multiple conformations from an NMR multi-model PDB/mmCIF for ensemble docking."""
    out_root = Path(work_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    first_rec = prepare_receptor(
        pdb_id_or_path=pdb_id_or_path,
        work_dir=out_root / "model_1",
        ph=ph,
        chains=chains,
        model_index=1,
        keep_metals=keep_metals,
        keep_waters=keep_waters,
    )
    raw_path = Path(first_rec.raw_path)
    num_models = first_rec.num_models

    if model_indices:
        chosen = [int(m) for m in model_indices if 1 <= int(m) <= num_models]
    else:
        chosen = select_representative_model_indices(num_models, max_models=max_models)
    if not chosen:
        chosen = [1]

    receptors: List[Tuple[str, PreparedReceptor]] = []
    for idx, m_id in enumerate(chosen, start=1):
        if progress_callback:
            progress_callback(
                0.05 + 0.35 * ((idx - 1) / len(chosen)),
                f"Preparing NMR Model {m_id}/{num_models} ({idx}/{len(chosen)})...",
            )
        if m_id == 1:
            receptors.append((f"Model #{m_id}", first_rec))
        else:
            rec_m = prepare_receptor(
                pdb_id_or_path=raw_path,
                work_dir=out_root / f"model_{m_id}",
                ph=ph,
                chains=chains,
                model_index=m_id,
                keep_metals=keep_metals,
                keep_waters=keep_waters,
            )
            receptors.append((f"Model #{m_id}", rec_m))
    return receptors


def dock_ensemble(
    receptors: Sequence[Tuple[str, PreparedReceptor]],
    ligand: PreparedLigand,
    output_dir: str | Path,
    box_resolver: Optional[Callable[[PreparedReceptor], DockingBox]] = None,
    fixed_box: Optional[DockingBox] = None,
    exhaustiveness: int = 6,
    n_poses: int = 9,
    seed: int = 42,
    flex_residues: Optional[Sequence[str]] = None,
    enable_metal_coordination: Optional[bool] = None,
    scoring_function: str = "vina",
    reference_sdf_resolver: Optional[Callable[[PreparedReceptor], Optional[str]]] = None,
    progress_callback: Optional[ProgressCallback] = None,
) -> DockingResult:
    """Dock a single ligand across an ensemble of receptor conformations (NMR models / MD / Boltz-2 snapshots)."""
    if not receptors:
        raise ValueError("At least one receptor conformation is required for ensemble docking.")

    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    engine = VinaDockingEngine()

    t0 = time.perf_counter()
    summary_rows: List[Dict[str, object]] = []
    best_result: Optional[DockingResult] = None
    best_aff = float("inf")

    for idx, (label, rec) in enumerate(receptors, start=1):
        if progress_callback:
            progress_callback(
                0.40 + 0.58 * ((idx - 1) / len(receptors)),
                f"Ensemble docking: {label} ({idx}/{len(receptors)})...",
            )
        if box_resolver is not None:
            box = box_resolver(rec)
        elif fixed_box is not None:
            box = fixed_box
        else:
            pks = detect_binding_pockets(rec.receptor_pdb_path, top_n=1)
            box = pks[0].to_docking_box() if pks else rec.suggested_box

        ref_sdf = reference_sdf_resolver(rec) if reference_sdf_resolver else rec.reference_ligand_sdf_path
        safe_tag = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in label)
        res = engine.dock(
            receptor=rec,
            ligand=ligand,
            box=box,
            output_dir=out_root / f"{idx:02d}_{safe_tag}",
            exhaustiveness=exhaustiveness,
            n_poses=n_poses,
            seed=seed,
            reference_sdf=ref_sdf,
            flex_residues=flex_residues,
            enable_metal_coordination=enable_metal_coordination,
            scoring_function=scoring_function,
        )
        top1_aff = res.poses[0].affinity_kcal_mol if res.poses else 0.0
        summary_rows.append(
            {
                "conformation": label,
                "model_index": rec.selected_model,
                "top1_affinity_kcal_mol": top1_aff,
                "top1_rmsd": res.poses[0].rmsd_to_reference if res.poses else None,
                "receptor_pdb_path": res.receptor_pdb_path,
                "docked_sdf_path": res.docked_sdf_path,
                "elapsed_s": res.elapsed_seconds,
            }
        )
        if res.poses and top1_aff < best_aff:
            best_aff = top1_aff
            best_result = res

    assert best_result is not None
    summary_rows.sort(key=lambda r: float(r["top1_affinity_kcal_mol"]))
    best_result.ensemble_summary = summary_rows
    best_result.elapsed_seconds = round(time.perf_counter() - t0, 2)
    if progress_callback:
        progress_callback(1.0, f"Ensemble complete! Best {summary_rows[0]['conformation']} (ΔG={best_aff:.2f} kcal/mol)")
    return best_result


def dock_multi_microstate(
    receptor: PreparedReceptor,
    input_smiles: str,
    ligand_name: str,
    box: DockingBox,
    output_dir: str | Path,
    ph: float = 7.4,
    max_states: int = 4,
    exhaustiveness: int = 8,
    n_poses: int = 9,
    seed: int = 42,
    flex_residues: Optional[Sequence[str]] = None,
    enable_metal_coordination: Optional[bool] = None,
    scoring_function: str = "vina",
    include_metal_zbg: bool = False,
    reference_sdf: Optional[str | Path] = None,
    progress_callback: Optional[ProgressCallback] = None,
) -> Tuple[DockingResult, PreparedLigand, List[Dict[str, object]]]:
    """Dock top Dimorphite-DL pH microstates (and optional metal ZBG states) and return the best ionization state."""
    states = enumerate_ph_microstates(
        input_smiles, ph=ph, max_states=max_states, include_metal_zbg=include_metal_zbg
    )
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    engine = VinaDockingEngine()

    best_res: Optional[DockingResult] = None
    best_lig: Optional[PreparedLigand] = None
    best_aff = float("inf")
    rows: List[Dict[str, object]] = []

    for idx, st in enumerate(states, start=1):
        if progress_callback:
            progress_callback(
                (idx - 1) / len(states),
                f"Docking pH {ph:.1f} microstate #{idx}/{len(states)} (q={int(st['net_charge']):+d})...",
            )
        lig = prepare_ligand_from_smiles(
            smiles=input_smiles,
            name=f"{ligand_name}_ms{idx}",
            output_dir=out_root / f"state_{idx}" / "lig",
            ph=ph,
            apply_ph_protonation=True,
            selected_microstate_smiles=str(st["smiles"]),
            random_seed=seed,
        )
        res = engine.dock(
            receptor=receptor,
            ligand=lig,
            box=box,
            output_dir=out_root / f"state_{idx}" / "dock",
            exhaustiveness=exhaustiveness,
            n_poses=n_poses,
            seed=seed,
            reference_sdf=reference_sdf,
            flex_residues=flex_residues,
            enable_metal_coordination=enable_metal_coordination,
            scoring_function=scoring_function,
        )
        top1_aff = res.poses[0].affinity_kcal_mol if res.poses else 0.0
        rows.append(
            {
                "state_idx": idx,
                "net_charge": lig.net_charge,
                "note": st.get("zbg_note", ""),
                "smiles": lig.smiles,
                "top1_affinity_kcal_mol": top1_aff,
                "top1_rmsd": res.poses[0].rmsd_to_reference if res.poses else None,
            }
        )
        if res.poses and top1_aff < best_aff:
            best_aff = top1_aff
            best_res = res
            best_lig = lig

    assert best_res is not None and best_lig is not None
    rows.sort(key=lambda r: float(r["top1_affinity_kcal_mol"]))
    if progress_callback:
        progress_callback(1.0, f"Multi-microstate complete! Best q={best_lig.net_charge:+d} (ΔG={best_aff:.2f})")
    return best_res, best_lig, rows
