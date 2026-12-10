"""Phase 6 unit & integration tests covering Track 1 (pH/ZBG, Vinardo, Batch map reuse) & Track 2 (Refine, PROTAC screening, MD trajectory analyzer)."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest

from dockstudio.ligand import enumerate_metal_zbg_states, enumerate_ph_microstates
from dockstudio.md import analyze_md_trajectory, read_dcd_frames
from dockstudio.ppi import refine_complex_interface_openmm


# ---------------------------------------------------------------------------
# 1. pH 7.4 Dominant Microstate Fix & Metal-ZBG Deprotonation
# ---------------------------------------------------------------------------
def test_ph74_dominant_microstate_fix():
    # Indinavir (1HSG MK1) has a basic piperazine -> physiological dominant charge at pH 7.4 is +1 (NOT 0 or +2)
    mk1_smi = "CC(C)(C)NC(=O)[C@@H]1CN(Cc2cccnc2)CCN1C[C@@H](O)C[C@@H](Cc1ccccc1)C(=O)N[C@H]1c2ccccc2C[C@H]1O"
    mk1_states = enumerate_ph_microstates(mk1_smi, ph=7.4, max_states=6)
    assert len(mk1_states) >= 1
    assert mk1_states[0]["is_default"] is True
    assert mk1_states[0]["net_charge"] == 1, f"Expected MK1 default q=+1, got {mk1_states}"

    # Imatinib (2HYY STI) N-methylpiperazine -> physiological dominant charge at pH 7.4 is +1
    sti_smi = "Cc1ccc(NC(=O)c2ccc(CN3CCN(C)CC3)cc2)cc1Nc1nccc(-c2cccnc2)n1"
    sti_states = enumerate_ph_microstates(sti_smi, ph=7.4, max_states=6)
    assert sti_states[0]["net_charge"] == 1, f"Expected STI default q=+1, got {sti_states}"

    # Ibuprofen carboxylic acid -> physiological dominant charge at pH 7.4 is -1
    ibu_smi = "CC(C)Cc1ccc(C(C)C(=O)O)cc1"
    ibu_states = enumerate_ph_microstates(ibu_smi, ph=7.4, max_states=4)
    assert ibu_states[0]["net_charge"] == -1, f"Expected Ibuprofen default q=-1, got {ibu_states}"


def test_metal_zbg_deprotonation_states():
    # Acetazolamide (1AZM): primary sulfonamide -SO2NH2 -> -SO2[NH-]
    azm_smi = "CC(=O)Nc1nnc(S(N)(=O)=O)s1"
    zbg_azm = enumerate_metal_zbg_states(azm_smi)
    assert any(st["net_charge"] == -1 and "Sulfonamide" in st["zbg_note"] for st in zbg_azm)

    ms_with_zbg = enumerate_ph_microstates(azm_smi, ph=7.4, max_states=6, include_metal_zbg=True)
    assert any(st.get("zbg_note") and st["net_charge"] == -1 for st in ms_with_zbg)

    # Vorinostat (SAHA): hydroxamic acid -> hydroxamate -CONH[O-]
    saha_smi = "O=C(CCCCCCC(=O)Nc1ccccc1)NO"
    zbg_saha = enumerate_metal_zbg_states(saha_smi)
    assert any(st["net_charge"] == -1 and "Hydroxamate" in st["zbg_note"] for st in zbg_saha)

    # Captopril: aliphatic thiol -> thiolate -[S-]
    cap_smi = "C[C@H](CS)C(=O)N1CCC[C@H]1C(=O)O"
    zbg_cap = enumerate_metal_zbg_states(cap_smi)
    assert any("Thiolate" in st["zbg_note"] for st in zbg_cap)


# ---------------------------------------------------------------------------
# 2. Pure-Python MD Trajectory Analyzer (Multi-MODEL PDB + Real OpenMM DCD)
# ---------------------------------------------------------------------------
def _make_synthetic_multimodel_pdb(path: Path) -> Path:
    """Create a 5-frame multi-MODEL PDB with Protein Chain A, Ligand LIG (H-bond to ASP25), and solvent HOH/NA/CL."""
    # 4-residue backbone + ASP25 sidechain OD1
    base_atoms = [
        ("ATOM  ", 1, "N", "ALA", "A", 24, 0.0, 0.0, 0.0, "N"),
        ("ATOM  ", 2, "CA", "ALA", "A", 24, 1.45, 0.0, 0.0, "C"),
        ("ATOM  ", 3, "C", "ALA", "A", 24, 2.0, 1.4, 0.0, "C"),
        ("ATOM  ", 4, "N", "ASP", "A", 25, 3.3, 1.5, 0.0, "N"),
        ("ATOM  ", 5, "CA", "ASP", "A", 25, 4.0, 2.8, 0.0, "C"),
        ("ATOM  ", 6, "CB", "ASP", "A", 25, 4.0, 3.5, 1.3, "C"),
        ("ATOM  ", 7, "CG", "ASP", "A", 25, 4.0, 4.9, 1.5, "C"),
        ("ATOM  ", 8, "OD1", "ASP", "A", 25, 4.0, 5.5, 2.6, "O"),
        ("ATOM  ", 9, "N", "THR", "A", 26, 5.4, 2.7, -0.3, "N"),
        ("ATOM  ", 10, "CA", "THR", "A", 26, 6.2, 3.9, -0.5, "C"),
        ("ATOM  ", 11, "CA", "GLY", "A", 27, 8.5, 2.5, -1.2, "C"),
        # Ligand LIG with polar N1 H-bonding to ASP25 OD1 (distance ~2.8 A) and carbon C1
        ("HETATM", 12, "N1", "LIG", "L", 1, 4.0, 5.5, 5.4, "N"),
        ("HETATM", 13, "C1", "LIG", "L", 1, 4.0, 6.8, 6.0, "C"),
        ("HETATM", 14, "O1", "LIG", "L", 1, 5.1, 7.3, 6.2, "O"),
        # Solvent & buffer ions that MUST be auto-stripped
        ("HETATM", 15, "O", "HOH", "W", 101, 12.0, 12.0, 12.0, "O"),
        ("HETATM", 16, "NA", "NA", "W", 102, 15.0, 15.0, 15.0, "NA"),
        ("HETATM", 17, "CL", "CL", "W", 103, 18.0, 18.0, 18.0, "CL"),
    ]
    lines = []
    for f_idx in range(5):
        lines.append(f"MODEL     {f_idx + 1:4d}\n")
        for rec, serial, aname, resn, ch, resi, x, y, z, elem in base_atoms:
            # Apply rigid translation + slight thermal fluctuation + slight ligand drift (still within 3.5 A H-bond)
            dx = 2.0 * f_idx + (0.15 * f_idx if resn == "LIG" else 0.0)
            dy = -1.0 * f_idx + (0.05 * f_idx if resi == 27 else 0.0)
            dz = 0.5 * f_idx
            lines.append(
                f"{rec}{serial:5d} {aname:<4s} {resn:>3s} {ch:1s}{resi:4d}    "
                f"{x + dx:8.3f}{y + dy:8.3f}{z + dz:8.3f}  1.00  0.00          {elem:>2s}\n"
            )
        lines.append("ENDMDL\n")
    lines.append("END\n")
    path.write_text("".join(lines), encoding="utf-8")
    return path


def test_md_trajectory_analyzer_multimodel_pdb(tmp_path: Path):
    pdb_file = _make_synthetic_multimodel_pdb(tmp_path / "traj_multi.pdb")
    ana = analyze_md_trajectory(pdb_file, min_occupancy_pct=20.0)

    assert ana.source_format == "multimodel_pdb"
    assert ana.analysis_mode == "protein_ligand"
    assert ana.ligand_resname == "LIG"
    assert ana.n_frames_total == 5
    assert ana.n_frames_analyzed == 5
    assert ana.n_protein_ca == 4
    assert ana.n_ligand_heavy == 3  # HOH, NA, CL auto-stripped!
    assert ana.backbone_rmsd_a[0] == 0.0
    assert ana.ligand_rmsd_a[0] == 0.0
    assert ana.ligand_rmsd_a[-1] > 0.3  # Ligand drifted in protein-aligned frame
    assert len(ana.rmsf_rows) == 4
    # Persistent H-bond to A:ASP25 must be 100% occupied
    asp_hb = [r for r in ana.contact_occupancy_rows if r["residue"] == "A:ASP25" and "H-Bond" in str(r["interaction_type"])]
    assert len(asp_hb) == 1
    assert asp_hb[0]["occupancy_pct"] == 100.0


def test_md_trajectory_analyzer_real_openmm_dcd(tmp_path: Path):
    """Generate a real binary .dcd via OpenMM DCDReporter and verify zero-dependency parser + analyzer."""
    from openmm import LangevinMiddleIntegrator, Platform, unit
    from openmm.app import CutoffNonPeriodic, DCDReporter, ForceField, HBonds, PDBFile, Simulation
    from pdbfixer import PDBFixer

    # Minimal 2-residue ALA-GLY dipeptide PDB
    mini_pdb = tmp_path / "mini.pdb"
    mini_pdb.write_text(
        "\n".join(
            [
                "ATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00  0.00           N",
                "ATOM      2  CA  ALA A   1       1.458   0.000   0.000  1.00  0.00           C",
                "ATOM      3  C   ALA A   1       2.009   1.420   0.000  1.00  0.00           C",
                "ATOM      4  O   ALA A   1       1.251   2.390   0.000  1.00  0.00           O",
                "ATOM      5  CB  ALA A   1       1.986  -0.760  -1.217  1.00  0.00           C",
                "ATOM      6  N   GLY A   2       3.326   1.545   0.000  1.00  0.00           N",
                "ATOM      7  CA  GLY A   2       3.972   2.845   0.000  1.00  0.00           C",
                "ATOM      8  C   GLY A   2       5.480   2.750   0.000  1.00  0.00           C",
                "ATOM      9  O   GLY A   2       6.060   1.670   0.000  1.00  0.00           O",
                "TER",
                "END",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    fixer = PDBFixer(filename=str(mini_pdb))
    fixer.missingResidues = {}
    fixer.findMissingAtoms()
    fixer.addMissingAtoms()
    fixer.addMissingHydrogens(7.4)

    top_pdb = tmp_path / "topology.pdb"
    with open(top_pdb, "w", encoding="utf-8") as fh:
        PDBFile.writeFile(fixer.topology, fixer.positions, fh, keepIds=True)

    ff = ForceField("amber14-all.xml", "implicit/obc2.xml")
    system = ff.createSystem(
        fixer.topology,
        nonbondedMethod=CutoffNonPeriodic,
        nonbondedCutoff=0.9 * unit.nanometer,
        constraints=HBonds,
    )
    integrator = LangevinMiddleIntegrator(300 * unit.kelvin, 1.0 / unit.picosecond, 0.002 * unit.picosecond)
    sim = Simulation(fixer.topology, system, integrator, Platform.getPlatformByName("CPU"))
    sim.context.setPositions(fixer.positions)
    sim.minimizeEnergy(maxIterations=20)

    dcd_file = tmp_path / "trajectory.dcd"
    sim.reporters.append(DCDReporter(str(dcd_file), 2))
    sim.step(10)  # 5 binary DCD frames

    coords, n_total, natoms, stride = read_dcd_frames(dcd_file)
    assert n_total == 5
    assert stride == 1
    assert coords.shape == (5, natoms, 3)

    ana = analyze_md_trajectory(top_pdb, dcd_file)
    assert ana.source_format == "pdb+dcd"
    assert ana.n_frames_total == 5
    assert ana.n_frames_analyzed == 5
    assert ana.backbone_rmsd_a[0] == 0.0
    assert all(np.isfinite(v) for v in ana.backbone_rmsd_a)
    assert len(ana.rmsf_rows) == 2


# ---------------------------------------------------------------------------
# 3. OpenMM OBC2 Local Interface Side-Chain Refinement
# ---------------------------------------------------------------------------
def test_openmm_interface_refinement_mini_complex(tmp_path: Path):
    """Build a 2-chain mini complex with a close side-chain clash and verify OpenMM OBC2 resolves it."""
    complex_pdb = tmp_path / "mini_ppi.pdb"
    complex_pdb.write_text(
        "\n".join(
            [
                "ATOM      1  N   LEU A   1       0.000   0.000   0.000  1.00  0.00           N",
                "ATOM      2  CA  LEU A   1       1.458   0.000   0.000  1.00  0.00           C",
                "ATOM      3  C   LEU A   1       2.009   1.420   0.000  1.00  0.00           C",
                "ATOM      4  O   LEU A   1       1.251   2.390   0.000  1.00  0.00           O",
                "ATOM      5  CB  LEU A   1       1.986  -0.760   1.217  1.00  0.00           C",
                "ATOM      6  N   ALA A   2       3.326   1.545   0.000  1.00  0.00           N",
                "ATOM      7  CA  ALA A   2       3.972   2.845   0.000  1.00  0.00           C",
                "ATOM      8  C   ALA A   2       5.480   2.750   0.000  1.00  0.00           C",
                "ATOM      9  O   ALA A   2       6.060   1.670   0.000  1.00  0.00           O",
                "TER",
                "ATOM     10  N   VAL B   1       1.500   0.000   5.000  1.00  0.00           N",
                "ATOM     11  CA  VAL B   1       2.958   0.000   5.000  1.00  0.00           C",
                "ATOM     12  C   VAL B   1       3.509   1.420   5.000  1.00  0.00           C",
                "ATOM     13  O   VAL B   1       2.751   2.390   5.000  1.00  0.00           O",
                "ATOM     14  CB  VAL B   1       2.200  -0.600   2.900  1.00  0.00           C",
                "ATOM     15  N   GLY B   2       4.826   1.545   5.000  1.00  0.00           N",
                "ATOM     16  CA  GLY B   2       5.472   2.845   5.000  1.00  0.00           C",
                "ATOM     17  C   GLY B   2       6.980   2.750   5.000  1.00  0.00           C",
                "ATOM     18  O   GLY B   2       7.560   1.670   5.000  1.00  0.00           O",
                "TER",
                "END",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    out_pdb = tmp_path / "mini_ppi_refined.pdb"
    res = refine_complex_interface_openmm(
        complex_pdb_path=complex_pdb,
        output_pdb_path=out_pdb,
        max_iterations=40,
    )
    assert res.refined is True
    assert out_pdb.exists()
    assert res.energy_before_kcal_mol is not None and res.energy_after_kcal_mol is not None
    assert res.energy_after_kcal_mol <= res.energy_before_kcal_mol
    assert res.updated_metrics is not None
    assert res.clashes_after is not None and res.clashes_after <= (res.clashes_before or 0)


# ---------------------------------------------------------------------------
# 4. Vinardo + Batch Single-Pass Map Reuse + PROTAC Multi-Linker Screening
# ---------------------------------------------------------------------------
def test_vinardo_and_batch_single_pass_map_reuse(tmp_path: Path):
    """Verify Vinardo scoring and single-pass shared grid-map reuse in run_batch_docking on 1HSG."""
    from dockstudio.docking import BatchCandidateInput, VinaDockingEngine, run_batch_docking
    from dockstudio.ligand import prepare_ligand_from_smiles
    from dockstudio.pdb import prepare_receptor

    rec = prepare_receptor("1HSG", work_dir=tmp_path / "1hsg", ph=7.4)
    # 1. Single Vinardo docking test (fast exhaustiveness=2)
    lig = prepare_ligand_from_smiles(
        smiles="c1ccccc1C(=O)Nc1ccccc1",
        name="benzanilide",
        output_dir=tmp_path / "1hsg",
        ph=7.4,
    )
    eng = VinaDockingEngine()
    res_vin = eng.dock(
        receptor=rec,
        ligand=lig,
        box=rec.suggested_box,
        output_dir=tmp_path / "vinardo_out",
        exhaustiveness=2,
        n_poses=3,
        seed=42,
        scoring_function="vinardo",
    )
    assert "vinardo" in res_vin.engine
    assert len(res_vin.poses) >= 1
    assert np.isfinite(res_vin.poses[0].affinity_kcal_mol)

    # 2. Batch docking with 2 ligands verifies shared map precomputation & reuse
    cands = [
        BatchCandidateInput(name="mol1", smiles="c1ccccc1C(=O)Nc1ccccc1"),
        BatchCandidateInput(name="mol2", smiles="CC(=O)Oc1ccccc1C(=O)O"),
    ]
    batch_out = tmp_path / "batch_out"
    summary = run_batch_docking(
        receptor=rec,
        candidates=cands,
        box=rec.suggested_box,
        output_dir=batch_out,
        exhaustiveness=2,
        n_poses=2,
        seed=42,
        scoring_function="vina",
    )
    assert len(summary.items) == 2
    assert all(it.status == "ok" for it in summary.items)
    # Verify shared map cache was created once under _shared_maps
    shared_dir = batch_out / "_shared_maps"
    assert shared_dir.exists()
    assert len(list(shared_dir.glob("*.map"))) >= 15


def test_protac_multi_linker_screening_5t35(tmp_path: Path):
    """Verify PROTAC multi-linker batch screening shares one Holo-PPI pool and ranks linkers."""
    from dockstudio.protac import BUILTIN_LINKERS, prepare_5t35_example, screen_protac_linkers

    ex = prepare_5t35_example(tmp_path / "ex_5t35")
    res = screen_protac_linkers(
        poi_pdb=ex["poi_pdb"],
        warhead_a_sdf=ex["warhead_a_sdf"],
        e3_pdb=ex["e3_pdb"],
        warhead_b_sdf=ex["warhead_b_sdf"],
        linkers=[BUILTIN_LINKERS[1], BUILTIN_LINKERS[2]],  # PEG2 & PEG3
        output_dir=tmp_path / "screen_out",
        n_ppi_samples=1500,
        n_ppi_clusters=8,
        n_output_poses_per_linker=3,
        n_linker_confs=3,
        seed=42,
    )
    assert len(res.items) == 2
    assert res.n_ppi_sampled == 1500
    assert any(it.status == "ok" and it.n_fitted_poses >= 1 for it in res.items)
    top = res.items[0]
    assert top.rank == 1
    if top.status == "ok":
        assert top.result is not None and len(top.result.poses) >= 1
        assert Path(top.result.poses[0].complex_pdb_path).exists()
        assert Path(top.result.poses[0].protac_sdf_path).exists()
