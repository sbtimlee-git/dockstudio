"""Local OpenMM implicit-solvent (GBn2) short MD conformer sampler and MD/Co-folding (Boltz-2/Chai-1/AF3) snapshot loader."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np
from openmm import CustomExternalForce, LangevinMiddleIntegrator, Platform, app as omm_app, unit

from dockstudio.core.models import PreparedReceptor
from dockstudio.pdb.prepare import (
    CATALYTIC_METALS,
    inspect_structure_metadata,
    prepare_receptor,
)

ProgressCb = Callable[[float, str], None]


def _select_fastest_platform() -> Platform:
    avail = {Platform.getPlatform(i).getName() for i in range(Platform.getNumPlatforms())}
    for pref in ("CUDA", "OpenCL", "CPU", "Reference"):
        if pref in avail:
            return Platform.getPlatformByName(pref)
    return Platform.getPlatform(0)


def _extract_protein_and_metals(pdb_path: Path) -> Tuple[str, List[str]]:
    prot_lines: List[str] = []
    metal_lines: List[str] = []
    for ln in pdb_path.read_text(encoding="utf-8", errors="replace").splitlines(keepends=True):
        if ln.startswith("ENDMDL"):
            break
        if ln.startswith(("ATOM  ", "TER")):
            prot_lines.append(ln)
        elif ln.startswith("HETATM"):
            rname = ln[17:20].strip().upper()
            if rname in CATALYTIC_METALS:
                metal_lines.append(ln)
    prot_lines.append("END\n")
    return "".join(prot_lines), metal_lines


def generate_openmm_md_snapshots(
    receptor_pdb: str | Path,
    output_dir: str | Path,
    n_snapshots: int = 3,
    steps_per_snapshot: int = 125,
    temperature_k: float = 330.0,
    ca_restraint_kj: float = 25.0,
    ph: float = 7.4,
    keep_metals: bool = True,
    progress_callback: Optional[ProgressCb] = None,
) -> List[Tuple[str, PreparedReceptor]]:
    """Run fast local OpenMM AMBER14 + OBC2 implicit-solvent Langevin MD (4 fs HMR, 0.9 nm cutoff) to generate relaxed snapshots.

    Uses gentle C-alpha harmonic restraints (`ca_restraint_kj`) so side chains and flexible pocket loops relax
    and breathe on office CPU (~15-35s for 3 snapshots) without unfolding the global protein fold.
    """
    src_path = Path(receptor_pdb)
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    if progress_callback:
        progress_callback(0.04, "OpenMM OBC2 암묵 용매 시스템 초기화 중...")

    prot_pdb_str, metal_lines = _extract_protein_and_metals(src_path)
    pdb = omm_app.PDBFile(io.StringIO(prot_pdb_str))
    ff = omm_app.ForceField("amber14-all.xml", "implicit/obc2.xml")
    system = ff.createSystem(
        pdb.topology,
        nonbondedMethod=omm_app.CutoffNonPeriodic,
        nonbondedCutoff=0.9 * unit.nanometer,
        constraints=omm_app.HBonds,
        hydrogenMass=2.0 * unit.amu,
    )

    # Gentle positional restraint on CA atoms to let loops/side chains relax while preserving global fold
    if ca_restraint_kj > 0:
        restraint = CustomExternalForce("0.5*k*((x-x0)^2+(y-y0)^2+(z-z0)^2)")
        restraint.addGlobalParameter("k", ca_restraint_kj * unit.kilojoules_per_mole / unit.nanometer**2)
        restraint.addPerParticleParameter("x0")
        restraint.addPerParticleParameter("y0")
        restraint.addPerParticleParameter("z0")
        for atom in pdb.topology.atoms():
            if atom.name == "CA":
                pos = pdb.positions[atom.index].value_in_unit(unit.nanometer)
                restraint.addParticle(atom.index, [pos.x, pos.y, pos.z])
        system.addForce(restraint)

    dt_ps = 0.002  # Numerically stable 2 fs timestep (safe even on PDBFixer-repaired missing loops)
    integrator = LangevinMiddleIntegrator(
        temperature_k * unit.kelvin,
        5.0 / unit.picosecond,
        0.001 * unit.picosecond,  # Start with 1 fs warmup
    )
    platform = _select_fastest_platform()
    sim = omm_app.Simulation(pdb.topology, system, integrator, platform)
    sim.context.setPositions(pdb.positions)

    if progress_callback:
        progress_callback(0.10, f"OpenMM 에너지 최소화 및 안정화 중 ({platform.getName()})...")
    sim.minimizeEnergy(maxIterations=80)
    min_positions = sim.context.getState(getPositions=True).getPositions()
    sim.context.setVelocitiesToTemperature(min(250.0, temperature_k) * unit.kelvin)
    try:
        sim.step(25)  # 25 fs gentle 1 fs thermal warmup
        integrator.setStepSize(dt_ps * unit.picosecond)
    except Exception:
        # Deep-minimization recovery fallback for severe crystal/repaired steric clashes
        sim.context.setPositions(min_positions)
        sim.minimizeEnergy(maxIterations=250)
        min_positions = sim.context.getState(getPositions=True).getPositions()
        dt_ps = 0.001
        integrator.setStepSize(dt_ps * unit.picosecond)
        sim.context.setVelocitiesToTemperature(min(250.0, temperature_k) * unit.kelvin)
        sim.step(25)

    results: List[Tuple[str, PreparedReceptor]] = []
    total_frames = max(1, int(n_snapshots))
    for frame_idx in range(1, total_frames + 1):
        sim_ps = frame_idx * int(steps_per_snapshot) * dt_ps
        if progress_callback:
            progress_callback(
                0.15 + 0.55 * ((frame_idx - 1) / total_frames),
                f"OpenMM 단기 MD 스냅샷 {frame_idx}/{total_frames} 생성 중 ({sim_ps:.2f} ps)...",
            )
        try:
            sim.step(int(steps_per_snapshot))
        except Exception:
            sim.context.setPositions(min_positions)
            sim.minimizeEnergy(maxIterations=250)
            dt_ps = 0.001
            integrator.setStepSize(dt_ps * unit.picosecond)
            sim.context.setVelocitiesToTemperature(min(280.0, temperature_k) * unit.kelvin)
            sim.step(int(steps_per_snapshot))
            sim_ps = frame_idx * int(steps_per_snapshot) * dt_ps

        state = sim.context.getState(getPositions=True)
        buf = io.StringIO()
        omm_app.PDBFile.writeFile(sim.topology, state.getPositions(), buf, keepIds=True)
        frame_txt = buf.getvalue()
        if keep_metals and metal_lines:
            body = [ln for ln in frame_txt.splitlines(keepends=True) if not ln.startswith("END")]
            frame_txt = "".join(body + metal_lines + ["END\n"])

        frame_pdb = out_root / f"openmm_snap_{frame_idx:02d}.pdb"
        frame_pdb.write_text(frame_txt, encoding="utf-8")

        rec_f = prepare_receptor(
            pdb_id_or_path=frame_pdb,
            work_dir=out_root / f"prep_snap_{frame_idx:02d}",
            ph=ph,
            keep_metals=keep_metals,
        )
        results.append((f"OpenMM Snap #{frame_idx} ({sim_ps:.2f} ps)", rec_f))

    return results


def load_ensemble_from_structures(
    structure_paths: Sequence[str | Path],
    work_dir: str | Path,
    max_frames_per_file: int = 6,
    ph: float = 7.4,
    keep_metals: bool = True,
    progress_callback: Optional[ProgressCb] = None,
) -> List[Tuple[str, PreparedReceptor]]:
    """Load multiple external conformations from Boltz-2/Chai-1/AlphaFold3 files OR a multi-frame MD .pdb trajectory."""
    out_root = Path(work_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    receptors: List[Tuple[str, PreparedReceptor]] = []

    jobs: List[Tuple[str, Path, int]] = []
    for sp in structure_paths:
        p = Path(sp)
        meta = inspect_structure_metadata(p, fetch_ccd=False)
        n_models = int(meta["num_models"])
        if n_models > 1:
            if n_models <= max_frames_per_file:
                chosen = list(range(1, n_models + 1))
            else:
                chosen = sorted({int(round(x)) for x in np.linspace(1, n_models, num=max_frames_per_file)})
            for m_idx in chosen:
                jobs.append((f"{p.stem} [Frame #{m_idx}]", p, m_idx))
        else:
            jobs.append((p.stem, p, 1))

    for idx, (label, path_obj, m_idx) in enumerate(jobs, start=1):
        if progress_callback:
            progress_callback(
                0.05 + 0.35 * ((idx - 1) / max(1, len(jobs))),
                f"스냅샷 전처리 중: {label} ({idx}/{len(jobs)})...",
            )
        rec = prepare_receptor(
            pdb_id_or_path=path_obj,
            work_dir=out_root / f"snap_{idx:02d}_m{m_idx}",
            ph=ph,
            model_index=m_idx,
            keep_metals=keep_metals,
        )
        receptors.append((label, rec))

    return receptors
