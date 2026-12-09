"""AutoDock Vina protein-ligand docking engine with Meeko SDF reconstruction & RMSD check."""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import List, Optional

from meeko import PDBQTMolecule, RDKitMolCreate
from rdkit import Chem
from rdkit.Chem import rdMolAlign
from vina import Vina

from dockstudio.core.models import (
    DockingBox,
    DockingPose,
    DockingResult,
    PreparedLigand,
    PreparedReceptor,
)
from dockstudio.docking.base import DockingEngine


def compute_in_place_heavy_rmsd(pose_mol: Chem.Mol, ref_mol: Chem.Mol) -> Optional[float]:
    """Symmetry-aware in-place heavy-atom RMSD (NO superposition) for redocking validation."""
    try:
        prb = Chem.RemoveHs(Chem.Mol(pose_mol))
        ref = Chem.RemoveHs(Chem.Mol(ref_mol))
        if prb.GetNumAtoms() != ref.GetNumAtoms():
            return None
        # CalcRMS evaluates symmetry-mapped RMSD in-place without translating/rotating.
        rmsd = rdMolAlign.CalcRMS(prb, ref)
        return round(float(rmsd), 3)
    except Exception:
        return None


class VinaDockingEngine(DockingEngine):
    """AutoDock Vina backend returning bond-order-preserving SDF poses (MD-ready)."""

    name = "autodock_vina"

    def __init__(self, cpu: int = 0) -> None:
        self.cpu = cpu if cpu > 0 else (os.cpu_count() or 1)

    def dock(
        self,
        receptor: PreparedReceptor,
        ligand: PreparedLigand,
        box: DockingBox,
        output_dir: str | Path,
        exhaustiveness: int = 8,
        n_poses: int = 9,
        seed: int = 42,
        reference_sdf: Optional[str | Path] = None,
    ) -> DockingResult:
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        t0 = time.perf_counter()
        v = Vina(sf_name="vina", cpu=self.cpu, seed=seed, verbosity=0)
        v.set_receptor(receptor.receptor_pdbqt_path)
        v.set_ligand_from_file(ligand.pdbqt_path)
        v.compute_vina_maps(
            center=list(box.center),
            box_size=list(box.size),
        )
        v.dock(exhaustiveness=exhaustiveness, n_poses=n_poses)

        energies = v.energies(n_poses=n_poses)
        docked_pdbqt_path = out_dir / f"{receptor.pdb_id.lower()}_{ligand.name}_docked.pdbqt"
        v.write_poses(str(docked_pdbqt_path), n_poses=n_poses, overwrite=True)

        # Parse true rmsd_lb / rmsd_ub (relative to Pose 1) from REMARK VINA RESULT lines
        pdbqt_text = docked_pdbqt_path.read_text(encoding="utf-8")
        vina_rmsds: List[tuple[float, float]] = []
        for line in pdbqt_text.splitlines():
            if line.startswith("REMARK VINA RESULT:"):
                parts = line.split()
                if len(parts) >= 6:
                    vina_rmsds.append((round(float(parts[4]), 3), round(float(parts[5]), 3)))

        # Reconstruct bond-order-preserving multi-conformer RDKit molecule via Meeko
        pmol = PDBQTMolecule(pdbqt_text, skip_typing=True)
        rdmols = RDKitMolCreate.from_pdbqt_mol(pmol)
        if not rdmols or rdmols[0] is None:
            raise RuntimeError("Meeko failed to reconstruct RDKit poses from Vina PDBQT output.")

        combined_mol = rdmols[0]
        ref_mol: Optional[Chem.Mol] = None
        if reference_sdf and Path(reference_sdf).exists():
            suppl = Chem.SDMolSupplier(str(reference_sdf), removeHs=True)
            ref_mol = next((m for m in suppl if m is not None), None)

        docked_sdf_path = out_dir / f"{receptor.pdb_id.lower()}_{ligand.name}_docked.sdf"
        writer = Chem.SDWriter(str(docked_sdf_path))

        poses: List[DockingPose] = []
        n_confs = combined_mol.GetNumConformers()
        for idx in range(min(len(energies), n_confs)):
            rank = idx + 1
            # Vina.energies() columns: [total, inter, intra, torsions, intra_best_pose]
            aff = round(float(energies[idx][0]), 3)
            inter_e = round(float(energies[idx][1]), 3) if len(energies[idx]) > 1 else None
            intra_e = round(float(energies[idx][2]), 3) if len(energies[idx]) > 2 else None
            rmsd_lb, rmsd_ub = vina_rmsds[idx] if idx < len(vina_rmsds) else (0.0, 0.0)

            pose_mol = Chem.Mol(combined_mol)
            pose_mol.RemoveAllConformers()
            pose_mol.AddConformer(
                Chem.Conformer(combined_mol.GetConformer(idx)), assignId=True
            )
            pose_mol.SetProp("_Name", f"{ligand.name}_pose_{rank}")
            pose_mol.SetProp("vina_rank", str(rank))
            pose_mol.SetProp("vina_affinity_kcal_mol", f"{aff:.3f}")

            ref_rmsd = (
                compute_in_place_heavy_rmsd(pose_mol, ref_mol)
                if ref_mol is not None
                else None
            )
            if ref_rmsd is not None:
                pose_mol.SetProp("rmsd_to_reference_A", f"{ref_rmsd:.3f}")

            writer.write(pose_mol)
            poses.append(
                DockingPose(
                    rank=rank,
                    affinity_kcal_mol=aff,
                    inter_kcal_mol=inter_e,
                    intra_kcal_mol=intra_e,
                    rmsd_lb=rmsd_lb,
                    rmsd_ub=rmsd_ub,
                    rmsd_to_reference=ref_rmsd,
                )
            )
        writer.close()

        elapsed = round(time.perf_counter() - t0, 2)
        return DockingResult(
            engine=self.name,
            receptor_pdb_path=receptor.receptor_pdb_path,
            docked_sdf_path=str(docked_sdf_path.resolve()),
            docked_pdbqt_path=str(docked_pdbqt_path.resolve()),
            box=box,
            poses=poses,
            elapsed_seconds=elapsed,
        )
