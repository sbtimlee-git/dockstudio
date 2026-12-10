"""MD Simulation Extension Bridge: package docking outputs into an OpenMM + OpenFF bundle + Google Colab notebook."""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path
from rdkit import Chem

OPENMM_MD_TEMPLATE = '''#!/usr/bin/env python3
"""Auto-generated OpenMM + OpenFF MD script from DockStudio.

Recommended execution environment:
  - GPU machine (Google Colab GPU / Linux GPU workstation)
  - conda/mamba/pixi with: openmm, openmmforcefields, openff-toolkit, pdbfixer
"""

from openff.toolkit import Molecule
from openmm import LangevinMiddleIntegrator, MonteCarloBarostat, app, unit
from openmmforcefields.generators import SystemGenerator

RECEPTOR_PDB = "receptor_prepared.pdb"
LIGAND_SDF = "ligand_pose.sdf"
TEMPERATURE_K = 300.0
PRESSURE_ATM = 1.0
EQUIL_STEPS = 50_000      # 100 ps (2 fs timestep)
PROD_STEPS = 500_000      # 1 ns starter run (increase for production)
SNAPSHOT_INTERVAL = 50_000  # Save 10 protein snapshots for DockStudio Ensemble Docking


def main() -> None:
    ligand = Molecule.from_file(LIGAND_SDF)
    ligand_top = ligand.to_topology().to_openmm()
    ligand_pos = ligand.conformers[0].to_openmm()

    pdb = app.PDBFile(RECEPTOR_PDB)
    modeller = app.Modeller(pdb.topology, pdb.positions)
    modeller.add(ligand_top, ligand_pos)

    system_generator = SystemGenerator(
        forcefields=["amber/ff14SB.xml", "amber/tip3p_standard.xml"],
        small_molecule_forcefield="openff-2.2.0",
        molecules=[ligand],
        forcefield_kwargs={
            "constraints": app.HBonds,
            "rigidWater": True,
            "hydrogenMass": 1.5 * unit.amu,
        },
        periodic_forcefield_kwargs={"nonbondedMethod": app.PME},
    )

    modeller.addSolvent(
        system_generator.forcefield,
        model="tip3p",
        padding=1.0 * unit.nanometer,
        ionicStrength=0.15 * unit.molar,
    )

    system = system_generator.create_system(modeller.topology, molecules=[ligand])
    system.addForce(MonteCarloBarostat(PRESSURE_ATM * unit.atmosphere, TEMPERATURE_K * unit.kelvin, 25))
    integrator = LangevinMiddleIntegrator(
        TEMPERATURE_K * unit.kelvin, 1.0 / unit.picosecond, 2.0 * unit.femtosecond
    )

    sim = app.Simulation(modeller.topology, system, integrator)
    sim.context.setPositions(modeller.positions)

    print("1/3 Energy minimization...")
    sim.minimizeEnergy()

    print("2/3 NPT equilibration (100 ps)...")
    sim.context.setVelocitiesToTemperature(TEMPERATURE_K * unit.kelvin)
    sim.step(EQUIL_STEPS)

    print("3/3 Production MD + Ensemble Snapshot export...")
    sim.reporters.append(app.DCDReporter("trajectory.dcd", 5000))
    sim.reporters.append(
        app.StateDataReporter("md_log.csv", 5000, step=True, potentialEnergy=True, temperature=True, speed=True)
    )
    # Export multi-model PDB snapshots (protein+ligand, water stripped via PDBReporter on subset or full complex)
    sim.reporters.append(app.PDBReporter("md_ensemble_snapshots.pdb", SNAPSHOT_INTERVAL))
    sim.step(PROD_STEPS)
    print("Done! Saved trajectory.dcd, md_log.csv, and md_ensemble_snapshots.pdb (re-importable into DockStudio Tab 3 Ensemble!).")


if __name__ == "__main__":
    main()
'''


def build_colab_md_notebook_json(
    receptor_filename: str = "receptor_prepared.pdb",
    ligand_filename: str = "ligand_pose.sdf",
) -> str:
    """Generate a ready-to-run Google Colab GPU Jupyter Notebook (.ipynb) for OpenMM + OpenFF MD."""

    def _md_cell(lines: list[str]) -> dict:
        return {"cell_type": "markdown", "metadata": {}, "source": [ln + "\n" for ln in lines]}

    def _code_cell(lines: list[str]) -> dict:
        return {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [ln + "\n" for ln in lines],
        }

    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "accelerator": "GPU",
            "colab": {"name": "DockStudio_OpenMM_MD_Colab.ipynb", "provenance": []},
        },
        "cells": [
            _md_cell([
                "# 🧬 DockStudio — One-Click OpenMM + OpenFF GPU MD (Google Colab)",
                "",
                "1. 메뉴에서 **런타임 → 런타임 유형 변경 → T4 GPU**를 선택하세요.",
                f"2. 아래 셀을 순서대로 실행하고 DockStudio에서 내려받은 `{receptor_filename}`과 `{ligand_filename}`을 업로드하세요.",
                "3. 완료 후 생성되는 `md_ensemble_snapshots.pdb`를 DockStudio **3번 탭 → Ensemble 도킹**에 다시 업로드하면 대규모 백본 변형(DFG-flip / 루프 개폐)을 반영한 재도킹을 바로 수행할 수 있습니다.",
            ]),
            _code_cell([
                "# Step 1: Install OpenMM + OpenFF via condacolab (Colab GPU)",
                "!pip install -q condacolab",
                "import condacolab",
                "condacolab.install()",
            ]),
            _code_cell([
                "# Step 2: Install OpenMM, OpenFF Toolkit, OpenMMForceFields, MDTraj",
                "!mamba install -y -q -c conda-forge openmm openmmforcefields openff-toolkit mdtraj matplotlib",
            ]),
            _code_cell([
                "# Step 3: Upload receptor_prepared.pdb & ligand_pose.sdf from your DockStudio .zip bundle",
                "from google.colab import files",
                f"print('Please upload {receptor_filename} and {ligand_filename}:')",
                "uploaded = files.upload()",
            ]),
            _code_cell([
                "# Step 4: Run OpenMM + OpenFF Sage NPT Equilibration & Production MD",
                "import openmm",
                "from openff.toolkit import Molecule",
                "from openmm import LangevinMiddleIntegrator, MonteCarloBarostat, app, unit",
                "from openmmforcefields.generators import SystemGenerator",
                "",
                f"RECEPTOR_PDB = '{receptor_filename}'",
                f"LIGAND_SDF = '{ligand_filename}'",
                "EQUIL_STEPS = 50_000   # 100 ps",
                "PROD_STEPS = 500_000   # 1 ns (increase to 5_000_000 for 10 ns)",
                "",
                "ligand = Molecule.from_file(LIGAND_SDF)",
                "pdb = app.PDBFile(RECEPTOR_PDB)",
                "modeller = app.Modeller(pdb.topology, pdb.positions)",
                "modeller.add(ligand.to_topology().to_openmm(), ligand.conformers[0].to_openmm())",
                "",
                "sg = SystemGenerator(",
                "    forcefields=['amber/ff14SB.xml', 'amber/tip3p_standard.xml'],",
                "    small_molecule_forcefield='openff-2.2.0',",
                "    molecules=[ligand],",
                "    forcefield_kwargs={'constraints': app.HBonds, 'rigidWater': True, 'hydrogenMass': 1.5*unit.amu},",
                "    periodic_forcefield_kwargs={'nonbondedMethod': app.PME},",
                ")",
                "modeller.addSolvent(sg.forcefield, model='tip3p', padding=1.0*unit.nanometer, ionicStrength=0.15*unit.molar)",
                "system = sg.create_system(modeller.topology, molecules=[ligand])",
                "system.addForce(MonteCarloBarostat(1.0*unit.atmosphere, 300.0*unit.kelvin, 25))",
                "integrator = LangevinMiddleIntegrator(300.0*unit.kelvin, 1.0/unit.picosecond, 2.0*unit.femtosecond)",
                "sim = app.Simulation(modeller.topology, system, integrator)",
                "sim.context.setPositions(modeller.positions)",
                "print('Minimizing energy...')",
                "sim.minimizeEnergy()",
                "sim.context.setVelocitiesToTemperature(300.0*unit.kelvin)",
                "print('Equilibrating 100 ps...')",
                "sim.step(EQUIL_STEPS)",
                "sim.reporters.append(app.DCDReporter('trajectory.dcd', 5000))",
                "sim.reporters.append(app.StateDataReporter('md_log.csv', 5000, step=True, potentialEnergy=True, temperature=True, speed=True))",
                "print('Running production MD...')",
                "sim.step(PROD_STEPS)",
                "with open('solvated_topology.pdb', 'w') as fh:",
                "    app.PDBFile.writeFile(modeller.topology, sim.context.getState(getPositions=True).getPositions(), fh)",
                "print('MD simulation complete!')",
            ]),
            _code_cell([
                "# Step 5: Plot Backbone RMSD & Export Water-Stripped Multi-Frame Snapshots for DockStudio Ensemble Docking",
                "import mdtraj as md",
                "import numpy as np",
                "import matplotlib.pyplot as plt",
                "from google.colab import files",
                "",
                "traj = md.load('trajectory.dcd', top='solvated_topology.pdb')",
                "prot_idx = traj.topology.select('protein')",
                "prot_traj = traj.atom_slice(prot_idx)",
                "ca_idx = prot_traj.topology.select('name CA')",
                "rmsd_a = md.rmsd(prot_traj, prot_traj, 0, atom_indices=ca_idx) * 10.0",
                "plt.figure(figsize=(7, 3.5))",
                "plt.plot(rmsd_a)",
                "plt.xlabel('Frame'); plt.ylabel('Backbone C-alpha RMSD (Å)'); plt.title('DockStudio OpenMM MD Trajectory')",
                "plt.grid(alpha=0.3); plt.show()",
                "",
                "# Export 8 evenly spaced protein snapshots for DockStudio Tab 3 Ensemble Docking",
                "snap_idx = np.linspace(0, len(prot_traj) - 1, min(8, len(prot_traj)), dtype=int)",
                "prot_traj[snap_idx].save_pdb('md_ensemble_snapshots.pdb')",
                "print('Saved md_ensemble_snapshots.pdb — upload directly into DockStudio Tab 3 Ensemble Docking!')",
                "files.download('md_ensemble_snapshots.pdb')",
            ]),
        ],
    }
    return json.dumps(nb, indent=2, ensure_ascii=False)


def extract_single_pose_sdf(multi_pose_sdf: str | Path, pose_rank: int = 1) -> str:
    """Extract a 1-indexed pose from a multi-pose docked SDF as an SDF block string."""
    suppl = Chem.SDMolSupplier(str(multi_pose_sdf), removeHs=False)
    mols = [m for m in suppl if m is not None]
    if not mols:
        raise ValueError(f"No valid molecules found in {multi_pose_sdf}")
    idx = max(0, min(pose_rank - 1, len(mols) - 1))
    buf = io.StringIO()
    writer = Chem.SDWriter(buf)
    writer.write(mols[idx])
    writer.close()
    return buf.getvalue()


def build_md_export_bundle(
    receptor_pdb_path: str | Path,
    docked_sdf_path: str | Path,
    pose_rank: int = 1,
) -> bytes:
    """Build an in-memory ZIP with receptor_prepared.pdb, ligand_pose.sdf, run_openmm_md.py, and Colab .ipynb."""
    receptor_bytes = Path(receptor_pdb_path).read_bytes()
    ligand_sdf_text = extract_single_pose_sdf(docked_sdf_path, pose_rank=pose_rank)
    colab_nb = build_colab_md_notebook_json()

    zip_buf = io.BytesIO()
    with zipfile.ZipFile(zip_buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("receptor_prepared.pdb", receptor_bytes)
        zf.writestr("ligand_pose.sdf", ligand_sdf_text)
        zf.writestr("run_openmm_md.py", OPENMM_MD_TEMPLATE)
        zf.writestr("DockStudio_OpenMM_MD_Colab.ipynb", colab_nb)
    return zip_buf.getvalue()
