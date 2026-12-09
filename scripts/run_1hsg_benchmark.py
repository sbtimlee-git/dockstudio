#!/usr/bin/env python3
"""End-to-end 1HSG (HIV-1 Protease + Indinavir / MK1) redocking benchmark."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from dockstudio.docking import VinaDockingEngine
from dockstudio.ligand import prepare_ligand_from_smiles
from dockstudio.md import build_md_export_bundle
from dockstudio.pdb import prepare_receptor


def main() -> int:
    parser = argparse.ArgumentParser(description="1HSG (HIV-1 Protease + Indinavir) redocking benchmark.")
    parser.add_argument("--exhaustiveness", type=int, default=8, help="AutoDock Vina exhaustiveness (default: 8).")
    args = parser.parse_args()

    work_dir = Path("runs/benchmark_1hsg")
    print("[1/4] Preparing receptor 1HSG (HIV-1 Protease) at pH 7.4...", flush=True)
    receptor = prepare_receptor(
        pdb_id_or_path="1HSG",
        work_dir=work_dir,
        ph=7.4,
        ligand_resname="MK1",
        box_padding_size=22.0,
    )
    print(f"  Backend: {receptor.backend}")
    print(f"  Hydrogens: {receptor.total_hydrogens} (polar HD: {receptor.polar_hd_donors})")
    print(f"  Suggested box center: {receptor.suggested_box.center}")

    assert receptor.selected_ligand is not None, "Expected co-crystal ligand MK1 in 1HSG."
    assert receptor.selected_ligand.smiles, "Expected CCD SMILES for MK1."
    assert receptor.reference_ligand_sdf_path, "Expected reference MK1 SDF for RMSD."

    print(f"[2/4] Generating fresh 3D conformer from MK1 SMILES ({receptor.selected_ligand.name})...", flush=True)
    ligand = prepare_ligand_from_smiles(
        smiles=receptor.selected_ligand.smiles,
        name="MK1_indinavir",
        output_dir=work_dir,
    )
    print(f"  Heavy atoms: {ligand.num_heavy_atoms}, net charge: {ligand.net_charge}")

    print(f"[3/4] Running AutoDock Vina redocking (exhaustiveness={args.exhaustiveness})...", flush=True)
    engine = VinaDockingEngine()
    result = engine.dock(
        receptor=receptor,
        ligand=ligand,
        box=receptor.suggested_box,
        output_dir=work_dir,
        exhaustiveness=args.exhaustiveness,
        n_poses=9,
        seed=42,
        reference_sdf=receptor.reference_ligand_sdf_path,
    )
    print(f"  Completed in {result.elapsed_seconds:.2f}s using {engine.cpu} CPU thread(s).")
    print("  Rank | Affinity (kcal/mol) | Heavy-Atom RMSD to Crystal (A)")
    for pose in result.poses:
        rmsd_str = f"{pose.rmsd_to_reference:.3f}" if pose.rmsd_to_reference is not None else "N/A"
        print(f"  {pose.rank:4d} | {pose.affinity_kcal_mol:19.3f} | {rmsd_str}")

    print("[4/4] Verifying MD export bundle...")
    bundle_bytes = build_md_export_bundle(
        receptor.receptor_pdb_path, result.docked_sdf_path, pose_rank=1
    )
    bundle_path = work_dir / "1hsg_mk1_md_bundle.zip"
    bundle_path.write_bytes(bundle_bytes)
    print(f"  Saved MD bundle ({len(bundle_bytes):,} bytes): {bundle_path}")

    best_rmsd = min(
        (p.rmsd_to_reference for p in result.poses if p.rmsd_to_reference is not None),
        default=None,
    )
    top1_rmsd = result.poses[0].rmsd_to_reference if result.poses else None
    print(f"\nBenchmark summary: Top-1 RMSD = {top1_rmsd} A | Best-of-9 RMSD = {best_rmsd} A")
    if top1_rmsd is not None and top1_rmsd < 2.0:
        print("PASS: Top-1 redocking pose achieved RMSD < 2.0 A!")
        return 0
    print("NOTE: Top-1 RMSD >= 2.0 A (check exhaustiveness / box / protonation).")
    return 1


if __name__ == "__main__":
    sys.exit(main())
