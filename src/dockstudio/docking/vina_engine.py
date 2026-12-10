"""AutoDock Vina protein-ligand docking engine supporting rigid, flexible side-chain, and metal-TZ coordination."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
from meeko import PDBQTMolecule, RDKitMolCreate
from rdkit import Chem
from rdkit.Chem import rdFMCS, rdMolAlign
from vina import Vina

from dockstudio.core.models import (
    DockingBox,
    DockingPose,
    DockingResult,
    PreparedLigand,
    PreparedReceptor,
)
from dockstudio.docking.base import DockingEngine, ProgressCallback
from dockstudio.docking.metal_maps import (
    augment_vina_maps_for_metals,
    detect_metal_coordination_sites,
    measure_metal_ligand_coordination,
)
from dockstudio.pdb.flexible import (
    merge_flex_pose_into_receptor_pdb,
    split_receptor_pdbqt_flexible,
    strip_flex_residues_from_docked_pdbqt,
)

_VINA_PROGRESS_TOTAL_STARS = 51


def compute_in_place_heavy_rmsd(pose_mol: Chem.Mol, ref_mol: Chem.Mol) -> Optional[float]:
    """Symmetry-aware in-place heavy-atom RMSD (NO superposition) with MCS fallback for crystal/tautomer diffs."""
    try:
        prb = Chem.RemoveHs(Chem.Mol(pose_mol))
        ref = Chem.RemoveHs(Chem.Mol(ref_mol))
        if prb.GetNumAtoms() == ref.GetNumAtoms():
            try:
                rmsd = rdMolAlign.CalcRMS(prb, ref)
                return round(float(rmsd), 3)
            except Exception:
                pass
        mcs = rdFMCS.FindMCS([prb, ref], ringMatchesRingOnly=False, timeout=4)
        if mcs.numAtoms >= max(4, int(0.65 * ref.GetNumAtoms())):
            q = Chem.MolFromSmarts(mcs.smartsString)
            m1 = prb.GetSubstructMatch(q)
            m2 = ref.GetSubstructMatch(q)
            if m1 and m2 and len(m1) == len(m2):
                c1, c2 = prb.GetConformer(), ref.GetConformer()
                d2 = []
                for a1, a2 in zip(m1, m2):
                    p1, p2 = c1.GetAtomPosition(a1), c2.GetAtomPosition(a2)
                    d2.append((p1.x - p2.x) ** 2 + (p1.y - p2.y) ** 2 + (p1.z - p2.z) ** 2)
                return round(float(np.sqrt(np.mean(d2))), 3)
    except Exception:
        return None
    return None


class VinaDockingEngine(DockingEngine):
    """AutoDock Vina backend supporting rigid, flexible side-chain, and AutoDock4Zn-style metal coordination."""

    name = "autodock_vina"

    def __init__(self, cpu: int = 0) -> None:
        self.cpu = cpu if cpu > 0 else (os.cpu_count() or 1)

    def _run_vina_with_progress(
        self,
        receptor_pdbqt: str,
        ligand_pdbqt: str,
        box: DockingBox,
        docked_pdbqt_path: Path,
        exhaustiveness: int,
        n_poses: int,
        seed: int,
        progress_callback: ProgressCallback,
        flex_pdbqt: Optional[str] = None,
        use_metal_coord: bool = False,
    ) -> List[List[float]]:
        meta_path = docked_pdbqt_path.with_suffix(".meta.json")
        cmd = [
            sys.executable,
            "-u",
            "-m",
            "dockstudio.docking.vina_worker",
            "--receptor", receptor_pdbqt,
            "--ligand", ligand_pdbqt,
            "--center", str(box.center[0]), str(box.center[1]), str(box.center[2]),
            "--box-size", str(box.size[0]), str(box.size[1]), str(box.size[2]),
            "--exhaustiveness", str(exhaustiveness),
            "--n-poses", str(n_poses),
            "--cpu", str(self.cpu),
            "--seed", str(seed),
            "--out-pdbqt", str(docked_pdbqt_path),
            "--out-meta", str(meta_path),
        ]
        if flex_pdbqt:
            cmd.extend(["--flex", flex_pdbqt])
        if use_metal_coord:
            cmd.append("--metal-coord")

        progress_callback(0.03, "그리드 맵(Affinity Maps) 계산 준비 중...")
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            bufsize=0,
        )

        stars = 0
        in_search = False
        line_buf = ""
        error_tail: List[str] = []
        t0 = time.perf_counter()

        assert proc.stdout is not None
        while True:
            chunk = proc.stdout.read(1)
            if not chunk:
                break
            ch = chunk.decode("utf-8", errors="replace")
            if ch == "*" and in_search:
                stars += 1
                frac_search = min(1.0, stars / _VINA_PROGRESS_TOTAL_STARS)
                overall = 0.12 + 0.80 * frac_search
                elapsed = time.perf_counter() - t0
                tags = []
                if use_metal_coord:
                    tags.append("금속배위 TZ")
                if flex_pdbqt:
                    tags.append("유연측쇄")
                mode_tag = f"AutoDock Vina ({'+'.join(tags)})" if tags else "AutoDock Vina"
                progress_callback(
                    overall,
                    f"{mode_tag} 포즈 탐색 중... {int(frac_search * 100)}% ({elapsed:.1f}s)",
                )
            elif ch == "\n":
                stripped = line_buf.strip()
                if stripped:
                    error_tail.append(stripped)
                    if len(error_tail) > 25:
                        error_tail.pop(0)
                if stripped == "DOCKSTUDIO_STAGE:MAPS":
                    msg = "금속 배위 TZ 그리드 맵 보정 중..." if use_metal_coord else "Vina 그리드 맵 계산 중..."
                    progress_callback(0.06, msg)
                elif stripped == "DOCKSTUDIO_STAGE:SEARCH":
                    in_search = True
                    progress_callback(0.12, f"AutoDock Vina 포즈 탐색 시작 (CPU {self.cpu} 스레드)...")
                elif stripped == "DOCKSTUDIO_STAGE:WRITE":
                    in_search = False
                    progress_callback(0.93, "도킹 포즈 저장 및 SDF 복원 중...")
                line_buf = ""
            else:
                line_buf += ch

        ret = proc.wait()
        if ret != 0 or not meta_path.exists():
            tail_msg = "\n".join(error_tail[-8:])
            raise RuntimeError(f"AutoDock Vina worker failed (exit {ret}):\n{tail_msg}")

        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        try:
            meta_path.unlink(missing_ok=True)
        except OSError:
            pass
        return meta["energies"]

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
        flex_residues: Optional[Sequence[str]] = None,
        enable_metal_coordination: Optional[bool] = None,
        progress_callback: Optional[ProgressCallback] = None,
    ) -> DockingResult:
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        docked_pdbqt_path = out_dir / f"{receptor.pdb_id.lower()}_{ligand.name}_docked.pdbqt"

        rigid_pdbqt = receptor.receptor_pdbqt_path
        flex_pdbqt: Optional[str] = None
        applied_flex: List[str] = []
        if flex_residues:
            r_path, f_path, applied_flex = split_receptor_pdbqt_flexible(
                receptor.receptor_pdbqt_path,
                flex_residues=flex_residues,
                output_dir=out_dir / "flex_prep",
            )
            rigid_pdbqt = str(r_path)
            flex_pdbqt = str(f_path)

        # Auto-detect catalytic metal sites inside the docking box unless explicitly disabled
        metal_sites: List[Dict[str, object]] = []
        if enable_metal_coordination is not False:
            metal_sites = detect_metal_coordination_sites(
                rigid_pdbqt, box_center=box.center, box_size=box.size
            )
        use_metal_coord = bool(metal_sites)

        t0 = time.perf_counter()
        energies: Sequence[Sequence[float]]
        if progress_callback is not None:
            energies = self._run_vina_with_progress(
                receptor_pdbqt=rigid_pdbqt,
                ligand_pdbqt=ligand.pdbqt_path,
                box=box,
                docked_pdbqt_path=docked_pdbqt_path,
                exhaustiveness=exhaustiveness,
                n_poses=n_poses,
                seed=seed,
                progress_callback=progress_callback,
                flex_pdbqt=flex_pdbqt,
                use_metal_coord=use_metal_coord,
            )
        else:
            if use_metal_coord:
                with tempfile.TemporaryDirectory() as td:
                    prefix = str(Path(td) / "metal_rec")
                    v_init = Vina(sf_name="vina", cpu=self.cpu, seed=seed, verbosity=0)
                    if flex_pdbqt:
                        v_init.set_receptor(rigid_pdbqt, flex_pdbqt)
                    else:
                        v_init.set_receptor(rigid_pdbqt)
                    v_init.set_ligand_from_file(ligand.pdbqt_path)
                    v_init.compute_vina_maps(
                        center=list(box.center), box_size=list(box.size), force_even_voxels=True
                    )
                    v_init.write_maps(map_prefix_filename=prefix, overwrite=True)
                    augment_vina_maps_for_metals(prefix, metal_sites)

                    v = Vina(sf_name="vina", cpu=self.cpu, seed=seed, verbosity=0)
                    if flex_pdbqt:
                        v.set_receptor(flex_pdbqt_filename=flex_pdbqt)
                    v.load_maps(map_prefix_filename=prefix)
                    v.set_ligand_from_file(ligand.pdbqt_path)
                    v.dock(exhaustiveness=exhaustiveness, n_poses=n_poses)
                    energies = v.energies(n_poses=n_poses)
                    v.write_poses(str(docked_pdbqt_path), n_poses=n_poses, overwrite=True)
            else:
                v = Vina(sf_name="vina", cpu=self.cpu, seed=seed, verbosity=0)
                if flex_pdbqt:
                    v.set_receptor(rigid_pdbqt, flex_pdbqt)
                else:
                    v.set_receptor(rigid_pdbqt)
                v.set_ligand_from_file(ligand.pdbqt_path)
                v.compute_vina_maps(center=list(box.center), box_size=list(box.size))
                v.dock(exhaustiveness=exhaustiveness, n_poses=n_poses)
                energies = v.energies(n_poses=n_poses)
                v.write_poses(str(docked_pdbqt_path), n_poses=n_poses, overwrite=True)

        if progress_callback is not None:
            progress_callback(0.96, "Meeko SDF 복원 및 RMSD 계산 중...")

        pdbqt_text = docked_pdbqt_path.read_text(encoding="utf-8")
        vina_rmsds: List[tuple[float, float]] = []
        for line in pdbqt_text.splitlines():
            if line.startswith("REMARK VINA RESULT:"):
                parts = line.split()
                if len(parts) >= 6:
                    vina_rmsds.append((round(float(parts[4]), 3), round(float(parts[5]), 3)))

        lig_only_pdbqt = strip_flex_residues_from_docked_pdbqt(pdbqt_text) if applied_flex else pdbqt_text
        pmol = PDBQTMolecule(lig_only_pdbqt, skip_typing=True)
        rdmols = RDKitMolCreate.from_pdbqt_mol(pmol)
        if not rdmols or rdmols[0] is None:
            raise RuntimeError("Meeko failed to reconstruct RDKit poses from Vina PDBQT output.")

        combined_mol = rdmols[0]
        ref_mol: Optional[Chem.Mol] = None
        if reference_sdf and Path(reference_sdf).exists():
            suppl = Chem.SDMolSupplier(str(reference_sdf), removeHs=True)
            ref_mol = next((m for m in suppl if m is not None), None)
            if ref_mol is None:
                suppl2 = Chem.SDMolSupplier(str(reference_sdf), removeHs=True, sanitize=False)
                ref_mol = next((m for m in suppl2 if m is not None), None)

        docked_sdf_path = out_dir / f"{receptor.pdb_id.lower()}_{ligand.name}_docked.sdf"
        writer = Chem.SDWriter(str(docked_sdf_path))

        poses: List[DockingPose] = []
        n_confs = combined_mol.GetNumConformers()
        for idx in range(min(len(energies), n_confs)):
            rank = idx + 1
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

        flex_rec_pdb: Optional[str] = None
        if applied_flex:
            flex_pdb_path = merge_flex_pose_into_receptor_pdb(
                receptor.receptor_pdb_path,
                docked_pdbqt_path,
                out_dir / f"{receptor.pdb_id.lower()}_{ligand.name}_flex_pose1.pdb",
                pose_rank=1,
            )
            flex_rec_pdb = str(flex_pdb_path.resolve())

        metal_info = (
            measure_metal_ligand_coordination(metal_sites, docked_sdf_path, pose_rank=1)
            if use_metal_coord
            else []
        )

        elapsed = round(time.perf_counter() - t0, 2)
        if progress_callback is not None:
            progress_callback(1.0, f"도킹 완료! ({elapsed:.2f}s)")

        engine_tags = [self.name]
        if use_metal_coord:
            engine_tags.append("metal_tz")
        if applied_flex:
            engine_tags.append("flex")

        return DockingResult(
            engine="_".join(engine_tags),
            receptor_pdb_path=flex_rec_pdb or receptor.receptor_pdb_path,
            docked_sdf_path=str(docked_sdf_path.resolve()),
            docked_pdbqt_path=str(docked_pdbqt_path.resolve()),
            box=box,
            poses=poses,
            elapsed_seconds=elapsed,
            flexible_residues=applied_flex,
            flex_receptor_pdb_path=flex_rec_pdb,
            metal_coordination_active=use_metal_coord,
            metal_coordination_info=metal_info,
        )
