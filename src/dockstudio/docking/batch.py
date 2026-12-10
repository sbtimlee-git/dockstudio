"""Multi-ligand batch virtual screening engine with pH ionization, RDKit descriptors, and SDF export."""

from __future__ import annotations

import io
import time
from pathlib import Path
from typing import List, Optional, Tuple

import pandas as pd
from pydantic import BaseModel
from rdkit import Chem

from dockstudio.core.models import (
    DockingBox,
    DockingResult,
    PreparedLigand,
    PreparedReceptor,
)
from dockstudio.docking.base import ProgressCallback
from dockstudio.docking.vina_engine import VinaDockingEngine
from dockstudio.ligand.prepare import prepare_ligand_from_smiles
from dockstudio.ligand.properties import LigandProperties, compute_ligand_properties


class BatchCandidateInput(BaseModel):
    name: str
    smiles: str


class BatchDockingItem(BaseModel):
    name: str
    input_smiles: str
    ionized_smiles: Optional[str] = None
    status: str = "ok"
    error_message: Optional[str] = None
    top1_affinity_kcal_mol: Optional[float] = None
    inter_kcal_mol: Optional[float] = None
    intra_kcal_mol: Optional[float] = None
    ligand_efficiency: Optional[float] = None
    properties: Optional[LigandProperties] = None
    prepared_ligand: Optional[PreparedLigand] = None
    docking_result: Optional[DockingResult] = None


class BatchDockingSummary(BaseModel):
    items: List[BatchDockingItem]
    combined_sdf_path: Optional[str] = None
    total_elapsed_seconds: float = 0.0


def parse_smiles_text(text: str) -> List[BatchCandidateInput]:
    """Parse multiline SMILES text supporting 'Name,SMILES', 'SMILES,Name', 'SMILES Name', or bare SMILES."""
    candidates: List[BatchCandidateInput] = []
    auto_idx = 1
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        # Skip obvious CSV header rows
        low = line.lower()
        if low.startswith(("name,smiles", "id,smiles", "compound,smiles", "smiles,name", "smiles,id")):
            continue

        parts: List[str]
        if "," in line:
            parts = [p.strip() for p in line.split(",", 1)]
        elif "\t" in line:
            parts = [p.strip() for p in line.split("\t", 1)]
        elif " " in line:
            parts = [p.strip() for p in line.split(None, 1)]
        else:
            parts = [line]

        if len(parts) == 1:
            name, smi = f"mol_{auto_idx}", parts[0]
        else:
            p0, p1 = parts[0], parts[1]
            # Auto-detect which side is valid SMILES without spamming RDKit stderr
            from rdkit import RDLogger
            RDLogger.DisableLog("rdApp.error")
            try:
                m0 = Chem.MolFromSmiles(p0)
                m1 = Chem.MolFromSmiles(p1)
            finally:
                RDLogger.EnableLog("rdApp.error")
            if m1 is not None and m0 is None:
                name, smi = p0, p1
            elif m0 is not None and m1 is None:
                smi, name = p0, p1
            else:
                name, smi = p0, p1
        candidates.append(BatchCandidateInput(name=name or f"mol_{auto_idx}", smiles=smi))
        auto_idx += 1
    return candidates


def parse_csv_candidates(
    csv_bytes: bytes,
    smiles_col: Optional[str] = None,
    name_col: Optional[str] = None,
) -> Tuple[List[BatchCandidateInput], List[str]]:
    """Parse candidate SMILES from an uploaded CSV file."""
    df = pd.read_csv(io.BytesIO(csv_bytes))
    cols = list(df.columns)
    if not cols:
        return [], []

    if smiles_col is None:
        for c in cols:
            if "smiles" in c.lower() or c.lower() == "smi":
                smiles_col = c
                break
        if smiles_col is None:
            smiles_col = cols[-1]

    if name_col is None:
        for c in cols:
            if c != smiles_col and any(k in c.lower() for k in ("name", "id", "compound", "title", "lig")):
                name_col = c
                break

    candidates: List[BatchCandidateInput] = []
    for idx, row in df.iterrows():
        smi = str(row[smiles_col]).strip()
        if not smi or smi.lower() == "nan":
            continue
        cname = (
            str(row[name_col]).strip()
            if (name_col and name_col in df.columns and str(row[name_col]).strip().lower() != "nan")
            else f"mol_{idx + 1}"
        )
        candidates.append(BatchCandidateInput(name=cname, smiles=smi))
    return candidates, cols


def parse_sdf_candidates(sdf_bytes: bytes) -> List[BatchCandidateInput]:
    """Extract SMILES and molecule names from a multi-molecule SDF upload."""
    suppl = Chem.SDMolSupplier()
    suppl.SetData(sdf_bytes)
    candidates: List[BatchCandidateInput] = []
    for idx, mol in enumerate(suppl):
        if mol is None:
            continue
        name = mol.GetProp("_Name").strip() if mol.HasProp("_Name") else ""
        if not name:
            name = f"sdf_mol_{idx + 1}"
        smi = Chem.MolToSmiles(Chem.RemoveHs(mol), isomericSmiles=True)
        candidates.append(BatchCandidateInput(name=name, smiles=smi))
    return candidates


def run_batch_docking(
    receptor: PreparedReceptor,
    candidates: List[BatchCandidateInput],
    box: DockingBox,
    output_dir: str | Path,
    ph: float = 7.4,
    apply_ph_protonation: bool = True,
    exhaustiveness: int = 4,
    n_poses: int = 3,
    seed: int = 42,
    scoring_function: str = "vina",
    enable_metal_coordination: Optional[bool] = None,
    progress_callback: Optional[ProgressCallback] = None,
) -> BatchDockingSummary:
    """Dock a list of candidate molecules using precomputed single-pass affinity maps, rank by affinity, and export SDF."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    engine = VinaDockingEngine()
    total = len(candidates)
    items: List[BatchDockingItem] = []

    # Precompute all 20 universal receptor affinity maps ONCE (2-5x faster for multi-ligand screening!)
    shared_maps_prefix: Optional[str] = None
    if total >= 2:
        if progress_callback is not None:
            progress_callback(0.02, f"Precomputing shared {scoring_function} receptor grid maps once...")
        try:
            shared_maps_prefix, _ = engine.precompute_receptor_maps(
                receptor=receptor,
                box=box,
                map_prefix=out_dir / "_shared_maps" / "rec",
                scoring_function=scoring_function,
                enable_metal_coordination=enable_metal_coordination,
                seed=seed,
            )
        except Exception:
            shared_maps_prefix = None

    for idx, cand in enumerate(candidates):
        prefix = f"[{idx + 1}/{total}] {cand.name}"
        base_frac = 0.05 + 0.93 * (idx / max(1, total))
        span_frac = 0.93 / max(1, total)

        def _sub_cb(sub_frac: float, msg: str) -> None:
            if progress_callback is not None:
                overall = min(0.99, base_frac + span_frac * float(sub_frac))
                progress_callback(overall, f"{prefix} — {msg}")

        try:
            _sub_cb(0.02, "Preparing 3D conformer & pH state...")
            cand_dir = out_dir / f"{idx + 1:03d}_{''.join(c if c.isalnum() or c in '-_' else '_' for c in cand.name)[:40]}"
            lig = prepare_ligand_from_smiles(
                smiles=cand.smiles,
                name=cand.name,
                output_dir=cand_dir,
                ph=ph,
                apply_ph_protonation=apply_ph_protonation,
                random_seed=seed,
            )
            props = compute_ligand_properties(lig.smiles)

            res = engine.dock(
                receptor=receptor,
                ligand=lig,
                box=box,
                output_dir=cand_dir,
                exhaustiveness=exhaustiveness,
                n_poses=n_poses,
                seed=seed,
                reference_sdf=None,
                enable_metal_coordination=enable_metal_coordination,
                scoring_function=scoring_function,
                precomputed_maps_prefix=shared_maps_prefix,
                progress_callback=(
                    (lambda f, m: _sub_cb(0.08 + 0.90 * f, m))
                    if progress_callback is not None
                    else None
                ),
            )
            top1 = res.poses[0] if res.poses else None
            top_aff = top1.affinity_kcal_mol if top1 else None
            le = (
                round(-top_aff / lig.num_heavy_atoms, 3)
                if (top_aff is not None and lig.num_heavy_atoms > 0)
                else None
            )
            items.append(
                BatchDockingItem(
                    name=cand.name,
                    input_smiles=cand.smiles,
                    ionized_smiles=lig.smiles,
                    status="ok",
                    top1_affinity_kcal_mol=top_aff,
                    inter_kcal_mol=top1.inter_kcal_mol if top1 else None,
                    intra_kcal_mol=top1.intra_kcal_mol if top1 else None,
                    ligand_efficiency=le,
                    properties=props,
                    prepared_ligand=lig,
                    docking_result=res,
                )
            )
        except Exception as exc:
            items.append(
                BatchDockingItem(
                    name=cand.name,
                    input_smiles=cand.smiles,
                    status="error",
                    error_message=str(exc),
                )
            )

    # Sort: successful hits by lowest (strongest) ΔG first, errors at the end
    items.sort(
        key=lambda it: (
            0 if (it.status == "ok" and it.top1_affinity_kcal_mol is not None) else 1,
            it.top1_affinity_kcal_mol if it.top1_affinity_kcal_mol is not None else 999.0,
        )
    )

    # Write combined Top-1 poses SDF for easy downstream analysis / export
    combined_sdf_path = out_dir / "batch_top_poses.sdf"
    writer = Chem.SDWriter(str(combined_sdf_path))
    written = 0
    for rank_i, item in enumerate(items, start=1):
        if item.status != "ok" or not item.docking_result:
            continue
        suppl = Chem.SDMolSupplier(item.docking_result.docked_sdf_path, removeHs=False)
        top_mol = next((m for m in suppl if m is not None), None)
        if top_mol is None:
            continue
        top_mol.SetProp("_Name", item.name)
        top_mol.SetProp("batch_rank", str(rank_i))
        if item.top1_affinity_kcal_mol is not None:
            top_mol.SetProp("vina_affinity_kcal_mol", f"{item.top1_affinity_kcal_mol:.3f}")
        if item.ligand_efficiency is not None:
            top_mol.SetProp("ligand_efficiency", f"{item.ligand_efficiency:.3f}")
        if item.properties is not None:
            top_mol.SetProp("MW", f"{item.properties.mw:.1f}")
            top_mol.SetProp("cLogP", f"{item.properties.clogp:.2f}")
            top_mol.SetProp("TPSA", f"{item.properties.tpsa:.1f}")
            top_mol.SetProp("net_charge", str(item.properties.net_charge))
        writer.write(top_mol)
        written += 1
    writer.close()

    total_elapsed = round(time.perf_counter() - t0, 2)
    if progress_callback is not None:
        progress_callback(1.0, f"배치 도킹 완료! ({written}/{total}개 성공, {total_elapsed:.1f}s)")

    return BatchDockingSummary(
        items=items,
        combined_sdf_path=str(combined_sdf_path.resolve()) if written > 0 else None,
        total_elapsed_seconds=total_elapsed,
    )
