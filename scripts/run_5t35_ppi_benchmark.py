#!/usr/bin/env python3
"""Step A Benchmark: PROTAC Ternary Complex PPI Benchmark on PDB 5T35 (BRD4 BD2 + MZ1 + VHL).

1. Extracts Chain A (BRD4 BD2 = POI) and Chain D (VHL = E3 Ligase) from 5T35.
2. Evaluates the native crystal BRD4–VHL de novo PPI interface (baseline metrics & contacts).
3. Randomly scrambles VHL's 3D position/orientation, applies only the MZ1 PEG3 exit-atom
   distance constraint, and runs PPIDockingEngine to rediscover favorable BRD4–VHL ternary poses.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from dockstudio.pdb import download_structure
from dockstudio.ppi import (
    ExitVectorConstraint,
    PPIDockingEngine,
    evaluate_ppi_interface,
    extract_chain_pdb,
    load_protein_structure,
)


def _find_mz1_exit_atoms(pdb_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Locate the two PEG3 amide attachment atoms of MZ1 (759 D 301): NBH (JQ1/BRD4) & NBN (VH032/VHL)."""
    lig_atoms = {}
    for line in pdb_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith("HETATM") and line[17:20].strip() == "759" and line[21:22] == "D":
            aname = line[12:16].strip()
            lig_atoms[aname] = np.array(
                [float(line[30:38]), float(line[38:46]), float(line[46:54])], dtype=float
            )
    if "NBH" in lig_atoms and "NBN" in lig_atoms:
        return lig_atoms["NBH"], lig_atoms["NBN"]
    pts = list(lig_atoms.values())
    return pts[0], pts[-1]


def main() -> int:
    work_dir = Path("runs/benchmark_5t35")
    raw_pdb = download_structure("5T35", work_dir / "raw")

    print("[1/4] Extracting BRD4 BD2 (Chain A) and VHL (Chain D) from 5T35...", flush=True)
    brd4_pdb = extract_chain_pdb(raw_pdb, ["A"], work_dir / "5t35_brd4_A.pdb", reassign_chain="A")
    vhl_ref_pdb = extract_chain_pdb(raw_pdb, ["D"], work_dir / "5t35_vhl_D_ref.pdb", reassign_chain="B")

    prot_a = load_protein_structure(brd4_pdb)
    prot_b_ref = load_protein_structure(vhl_ref_pdb)
    anchor_a, anchor_b_ref = _find_mz1_exit_atoms(raw_pdb)
    native_exit_dist = float(np.linalg.norm(anchor_b_ref - anchor_a))

    print(f"  BRD4 heavy atoms: {len(prot_a.coords)} | VHL heavy atoms: {len(prot_b_ref.coords)}")
    print(f"  MZ1 PEG3 amide exit-to-exit distance (NBH–NBN) in crystal: {native_exit_dist:.2f} A")

    print("\n[2/4] Scoring native crystal BRD4–VHL de novo PPI interface (ground truth)...", flush=True)
    native_metrics = evaluate_ppi_interface(
        prot_a,
        prot_b_ref,
        constraint=ExitVectorConstraint(
            anchor_a=tuple(anchor_a.tolist()),
            anchor_b=tuple(anchor_b_ref.tolist()),
            min_linker_dist_a=max(4.5, native_exit_dist - 3.5),
            max_linker_dist_a=native_exit_dist + 4.5,
        ),
    )
    print(
        f"  Native PPI Score: {native_metrics.ppi_score:.2f} | Clashes: {native_metrics.clash_count} | "
        f"Salt Bridges: {native_metrics.salt_bridge_count} | H-bonds: {native_metrics.hbond_count} | "
        f"Hydrophobic: {native_metrics.hydrophobic_contact_count} | Approx BSA: {native_metrics.approx_bsa_a2:.0f} A^2"
    )
    print("  Top native contacts:")
    for c in native_metrics.contacts[:6]:
        print(f"    {c.pair_label} ({c.atom_a}–{c.atom_b}): {c.distance_a:.2f} A [{c.interaction_type}]")

    print("\n[3/4] Scrambling VHL 3D pose & running PROTAC-constrained PPIDockingEngine...", flush=True)
    rng = np.random.default_rng(123)
    R_scramble = Rotation.random(random_state=rng).as_matrix()
    t_scramble = np.array([45.0, -30.0, 25.0])

    scrambled_vhl_lines = []
    for line in prot_b_ref.pdb_lines:
        pt = np.array([float(line[30:38]), float(line[38:46]), float(line[46:54])], dtype=float)
        pt_s = R_scramble @ pt + t_scramble
        scrambled_vhl_lines.append(
            f"{line[:30]}{pt_s[0]:8.3f}{pt_s[1]:8.3f}{pt_s[2]:8.3f}{line[54:]}"
        )
    scrambled_vhl_lines.append("END\n")
    vhl_scrambled_pdb = work_dir / "5t35_vhl_scrambled.pdb"
    vhl_scrambled_pdb.write_text("".join(scrambled_vhl_lines), encoding="utf-8")

    anchor_b_scrambled = R_scramble @ anchor_b_ref + t_scramble
    constraint = ExitVectorConstraint(
        anchor_a=tuple(anchor_a.tolist()),
        anchor_b=tuple(anchor_b_scrambled.tolist()),
        min_linker_dist_a=max(4.5, native_exit_dist - 3.5),
        max_linker_dist_a=native_exit_dist + 4.5,
        preferred_linker_dist_a=native_exit_dist,
    )

    engine = PPIDockingEngine()
    result = engine.dock(
        protein_a_pdb=brd4_pdb,
        protein_b_pdb=vhl_scrambled_pdb,
        output_dir=work_dir / "ppi_docking",
        constraint=constraint,
        n_samples=12000,
        n_refine=60,
        n_poses=10,
        cluster_rmsd_a=4.5,
        seed=42,
        reference_b_pdb=vhl_ref_pdb,
    )

    print(
        f"\n[4/4] Completed in {result.elapsed_seconds:.2f}s | "
        f"Sampled: {result.n_sampled:,} | Clash-free hits: {result.n_clash_free:,} | "
        f"Clusters returned: {len(result.poses)}"
    )
    print("  Rank | PPI Score | Clashes | SB | HB | Hydro | BSA (A^2) | Exit d (A) | L-RMSD vs Crystal (A)")
    for p in result.poses:
        m = p.metrics
        lrmsd_str = f"{p.l_rmsd_a:.2f}" if p.l_rmsd_a is not None else "N/A"
        print(
            f"  {p.rank:4d} | {m.ppi_score:9.2f} | {m.clash_count:7d} | {m.salt_bridge_count:2d} | "
            f"{m.hbond_count:2d} | {m.hydrophobic_contact_count:5d} | {m.approx_bsa_a2:9.1f} | "
            f"{(m.exit_distance_a or 0.0):10.2f} | {lrmsd_str}"
        )

    best_lrmsd = min((p.l_rmsd_a for p in result.poses if p.l_rmsd_a is not None), default=None)
    print(f"\nBest L-RMSD among Top-10 ternary clusters: {best_lrmsd} A")
    return 0


if __name__ == "__main__":
    sys.exit(main())
