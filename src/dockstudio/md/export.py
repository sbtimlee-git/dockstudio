"""MD Simulation Extension Bridge: package docking outputs into an OpenMM + OpenFF bundle."""

from __future__ import annotations

import io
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
from openmm import LangevinMiddleIntegrator, MonteCarloBarostat, Platform, app, unit
from openmmforcefields.generators import SystemGenerator

RECEPTOR_PDB = "receptor_prepared.pdb"
LIGAND_SDF = "ligand_pose.sdf"
TEMPERATURE_K = 300.0
PRESSURE_ATM = 1.0
EQUIL_STEPS = 50_000      # 100 ps (2 fs timestep)
PROD_STEPS = 500_000      # 1 ns starter run (increase for production)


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

    print("2/3 NPT equilibration...")
    sim.context.setVelocitiesToTemperature(TEMPERATURE_K * unit.kelvin)
    sim.step(EQUIL_STEPS)

    print("3/3 Production MD...")
    sim.reporters.append(app.DCDReporter("trajectory.dcd", 5000))
    sim.reporters.append(
        app.StateDataReporter("md_log.csv", 5000, step=True, potentialEnergy=True, temperature=True, speed=True)
    )
    sim.step(PROD_STEPS)
    print("Done! Saved trajectory.dcd and md_log.csv.")


if __name__ == "__main__":
    main()
'''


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
    """Build an in-memory ZIP containing receptor_prepared.pdb, ligand_pose.sdf, and run_openmm_md.py."""
    receptor_bytes = Path(receptor_pdb_path).read_bytes()
    ligand_sdf_text = extract_single_pose_sdf(docked_sdf_path, pose_rank=pose_rank)

    zip_buf = io.BytesIO()
    with zipfile.ZipFile(zip_buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("receptor_prepared.pdb", receptor_bytes)
        zf.writestr("ligand_pose.sdf", ligand_sdf_text)
        zf.writestr("run_openmm_md.py", OPENMM_MD_TEMPLATE)
    return zip_buf.getvalue()
