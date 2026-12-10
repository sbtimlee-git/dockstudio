"""Fast OpenMM OBC2 implicit-solvent local side-chain refinement for PPI & PROTAC ternary complexes."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from dockstudio.ppi.models import PPIInterfaceMetrics
from dockstudio.ppi.scoring import evaluate_ppi_interface, load_protein_structure

logger = logging.getLogger(__name__)

_KJ_PER_KCAL = 4.184


@dataclass
class InterfaceRefinementResult:
    refined: bool
    output_pdb_path: str
    elapsed_seconds: float
    energy_before_kcal_mol: Optional[float] = None
    energy_after_kcal_mol: Optional[float] = None
    clashes_before: Optional[int] = None
    clashes_after: Optional[int] = None
    updated_metrics: Optional[PPIInterfaceMetrics] = None
    platform_name: str = ""
    note: str = ""


def _select_fastest_openmm_platform():
    from openmm import Platform

    for pname in ("CUDA", "OpenCL", "CPU", "Reference"):
        try:
            return Platform.getPlatformByName(pname)
        except Exception:
            continue
    return Platform.getPlatform(0)


def refine_complex_interface_openmm(
    complex_pdb_path: str | Path,
    output_pdb_path: str | Path,
    chain_a_id: str = "A",
    chain_b_id: str = "B",
    warhead_a_sdf: Optional[str | Path] = None,
    warhead_b_sdf: Optional[str | Path] = None,
    exit_distance_a: Optional[float] = None,
    ca_restraint_kj_mol_nm2: float = 150.0,
    interface_ca_restraint_kj_mol_nm2: float = 35.0,
    interface_cutoff_a: float = 8.0,
    max_iterations: int = 60,
    ph: float = 7.4,
) -> InterfaceRefinementResult:
    """Resolve rigid-body PPI side-chain clashes via C-alpha-restrained OpenMM OBC2 minimization.

    Backbone C-alpha atoms are harmonically tethered (looser at the interface, stiffer in the
    core) so the docked rigid-body pose is preserved while clashing side chains relax smoothly.
    """
    t0 = time.perf_counter()
    in_path = Path(complex_pdb_path)
    out_path = Path(output_pdb_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Baseline clash metrics before refinement
    clashes_before: Optional[int] = None
    try:
        pa_pre = load_protein_structure(in_path, chains=[chain_a_id], warhead_sdf=warhead_a_sdf)
        pb_pre = load_protein_structure(in_path, chains=[chain_b_id], warhead_sdf=warhead_b_sdf)
        pre_metrics = evaluate_ppi_interface(pa_pre, pb_pre, np.eye(3), np.zeros(3))
        clashes_before = pre_metrics.clash_count
    except Exception:
        pa_pre = pb_pre = None

    try:
        from openmm import CustomExternalForce, LangevinMiddleIntegrator, unit
        from openmm.app import CutoffNonPeriodic, ForceField, HBonds, PDBFile, Simulation
        from pdbfixer import PDBFixer
    except Exception as exc:
        return InterfaceRefinementResult(
            refined=False,
            output_pdb_path=str(in_path.resolve()),
            elapsed_seconds=round(time.perf_counter() - t0, 2),
            clashes_before=clashes_before,
            note=f"OpenMM/PDBFixer unavailable: {exc}",
        )

    try:
        # 1. Clean & protonate protein-only complex (PDBFixer handles missing side-chain atoms & H)
        fixer = PDBFixer(filename=str(in_path))
        fixer.removeHeterogens(keepWater=False)
        fixer.missingResidues = {}
        fixer.findNonstandardResidues()
        fixer.replaceNonstandardResidues()
        fixer.findMissingAtoms()
        fixer.addMissingAtoms()
        fixer.addMissingHydrogens(ph)

        # 2. Build OBC2 implicit-solvent system with fast 0.9 nm cutoff
        ff = ForceField("amber14-all.xml", "implicit/obc2.xml")
        system = ff.createSystem(
            fixer.topology,
            nonbondedMethod=CutoffNonPeriodic,
            nonbondedCutoff=0.9 * unit.nanometer,
            constraints=HBonds,
        )

        # 3. Identify interface residues (any atom within interface_cutoff_a of the partner chain)
        pos_nm = np.array(
            [[p.x, p.y, p.z] for p in fixer.positions.value_in_unit(unit.nanometer)],
            dtype=float,
        )
        pos_a = pos_nm * 10.0

        chain_a_indices: List[int] = []
        chain_b_indices: List[int] = []
        atom_meta: List[Tuple[str, int, str]] = []  # (chain_id, residue_idx, atom_name)
        for atom in fixer.topology.atoms():
            cid = (atom.residue.chain.id or "").strip().upper()
            atom_meta.append((cid, atom.residue.index, atom.name))
            if cid == chain_a_id.upper():
                chain_a_indices.append(atom.index)
            elif cid == chain_b_id.upper():
                chain_b_indices.append(atom.index)

        interface_res_indices: set[int] = set()
        if chain_a_indices and chain_b_indices:
            from scipy.spatial import cKDTree

            tree_a = cKDTree(pos_a[chain_a_indices])
            tree_b = cKDTree(pos_a[chain_b_indices])
            pairs = tree_a.query_ball_tree(tree_b, r=float(interface_cutoff_a))
            for i_local, nbrs in enumerate(pairs):
                if nbrs:
                    interface_res_indices.add(atom_meta[chain_a_indices[i_local]][1])
                    for j_local in nbrs:
                        interface_res_indices.add(atom_meta[chain_b_indices[j_local]][1])

        # 4. Apply harmonic backbone restraints (CA, C, N) so global dock pose stays intact
        restraint = CustomExternalForce("0.5*k*((x-x0)^2 + (y-y0)^2 + (z-z0)^2)")
        restraint.addPerParticleParameter("k")
        restraint.addPerParticleParameter("x0")
        restraint.addPerParticleParameter("y0")
        restraint.addPerParticleParameter("z0")

        for atom in fixer.topology.atoms():
            if atom.name in ("CA", "N", "C"):
                in_iface = atom.residue.index in interface_res_indices
                k_val = (
                    interface_ca_restraint_kj_mol_nm2
                    if (in_iface and atom.name == "CA")
                    else ca_restraint_kj_mol_nm2
                )
                p = pos_nm[atom.index]
                restraint.addParticle(atom.index, [k_val, float(p[0]), float(p[1]), float(p[2])])
        system.addForce(restraint)

        platform = _select_fastest_openmm_platform()
        integrator = LangevinMiddleIntegrator(
            300.0 * unit.kelvin,
            1.0 / unit.picosecond,
            0.002 * unit.picosecond,
        )
        sim = Simulation(fixer.topology, system, integrator, platform)
        sim.context.setPositions(fixer.positions)

        e_before = (
            sim.context.getState(getEnergy=True)
            .getPotentialEnergy()
            .value_in_unit(unit.kilojoule_per_mole)
            / _KJ_PER_KCAL
        )
        sim.minimizeEnergy(maxIterations=max(10, int(max_iterations)))
        state_after = sim.context.getState(getPositions=True, getEnergy=True)
        e_after = (
            state_after.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
            / _KJ_PER_KCAL
        )

        # Guard against rare NaN energy/positions
        final_pos = state_after.getPositions()
        pos_arr = np.array([[p.x, p.y, p.z] for p in final_pos.value_in_unit(unit.nanometer)])
        if not np.all(np.isfinite(pos_arr)) or not np.isfinite(e_after):
            raise RuntimeError("OpenMM minimization produced non-finite coordinates/energy")

        with open(out_path, "w", encoding="utf-8") as fh:
            PDBFile.writeFile(fixer.topology, final_pos, fh, keepIds=True)

        # 5. Re-evaluate PPI interface metrics on the relaxed structure
        updated_metrics: Optional[PPIInterfaceMetrics] = None
        clashes_after: Optional[int] = None
        try:
            pa_post = load_protein_structure(out_path, chains=[chain_a_id], warhead_sdf=warhead_a_sdf)
            pb_post = load_protein_structure(out_path, chains=[chain_b_id], warhead_sdf=warhead_b_sdf)
            updated_metrics = evaluate_ppi_interface(pa_post, pb_post, np.eye(3), np.zeros(3))
            if exit_distance_a is not None:
                updated_metrics = updated_metrics.model_copy(
                    update={"exit_distance_a": round(float(exit_distance_a), 2)}
                )
            clashes_after = updated_metrics.clash_count
        except Exception as metric_exc:
            logger.warning("Post-refinement PPI metric evaluation failed: %s", metric_exc)

        elapsed = round(time.perf_counter() - t0, 2)
        return InterfaceRefinementResult(
            refined=True,
            output_pdb_path=str(out_path.resolve()),
            elapsed_seconds=elapsed,
            energy_before_kcal_mol=round(float(e_before), 1),
            energy_after_kcal_mol=round(float(e_after), 1),
            clashes_before=clashes_before,
            clashes_after=clashes_after,
            updated_metrics=updated_metrics,
            platform_name=platform.getName(),
            note=(
                f"OpenMM OBC2 ({platform.getName()}, {max_iterations} iters, {elapsed:.1f}s): "
                f"clashes {clashes_before} -> {clashes_after}"
            ),
        )
    except Exception as exc:
        logger.warning("OpenMM interface refinement failed (%s); keeping rigid complex.", exc)
        return InterfaceRefinementResult(
            refined=False,
            output_pdb_path=str(in_path.resolve()),
            elapsed_seconds=round(time.perf_counter() - t0, 2),
            clashes_before=clashes_before,
            clashes_after=clashes_before,
            note=f"OpenMM refinement skipped: {exc}",
        )
