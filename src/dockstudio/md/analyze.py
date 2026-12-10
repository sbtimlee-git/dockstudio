"""Zero-dependency pure-Python/NumPy/SciPy MD trajectory analyzer for OpenMM/CHARMM .dcd + .pdb and multi-MODEL .pdb."""

from __future__ import annotations

import re
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.spatial import cKDTree

_WATER_RESNAMES = frozenset({"HOH", "WAT", "TIP", "TIP3", "TP3", "SOL", "SPC", "DOD"})
_BUFFER_ION_RESNAMES = frozenset({"NA", "NA+", "SOD", "CL", "CL-", "CLA", "K", "K+", "POT", "BR", "IOD", "CS", "LI"})
_STANDARD_PROTEIN_RES = frozenset({
    "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
    "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL",
    "HID", "HIE", "HIP", "CYX", "CYM", "ASH", "GLH", "LYN", "MSE", "SEP", "TPO", "PTR",
})
_POS_ATOMS = {("ARG", "NH1"), ("ARG", "NH2"), ("ARG", "NE"), ("LYS", "NZ")}
_NEG_ATOMS = {("ASP", "OD1"), ("ASP", "OD2"), ("GLU", "OE1"), ("GLU", "OE2")}


@dataclass
class AtomRecord:
    index: int
    record_type: str  # ATOM or HETATM
    atom_name: str
    resname: str
    chain: str
    resseq: str
    element: str
    xyz: Tuple[float, float, float]


@dataclass
class MDTrajectoryAnalysis:
    source_format: str  # "pdb+dcd" | "multimodel_pdb"
    n_frames_total: int
    n_frames_analyzed: int
    stride: int
    n_atoms_total: int
    n_protein_ca: int
    n_ligand_heavy: int
    ligand_resname: Optional[str]
    analysis_mode: str  # "protein_ligand" | "ppi_chains" | "apo_protein"
    frame_indices: List[int]
    backbone_rmsd_a: List[float]
    ligand_rmsd_a: List[float]
    mean_backbone_rmsd_a: float
    max_backbone_rmsd_a: float
    mean_ligand_rmsd_a: Optional[float]
    max_ligand_rmsd_a: Optional[float]
    rmsf_rows: List[Dict[str, object]] = field(default_factory=list)
    contact_occupancy_rows: List[Dict[str, object]] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)


def _guess_element(line: str, atom_name: str) -> str:
    elem = line[76:78].strip().upper() if len(line) >= 78 else ""
    if elem:
        return elem
    cleaned = re.sub(r"[^A-Za-z]", "", atom_name)
    if not cleaned:
        return "C"
    if len(cleaned) >= 2 and cleaned[:2].upper() in ("CL", "BR", "ZN", "MG", "FE", "CA", "MN", "CU", "NA", "SI"):
        return cleaned[:2].upper()
    return cleaned[0].upper()


def parse_pdb_topology(pdb_path: str | Path) -> Tuple[List[AtomRecord], List[np.ndarray]]:
    """Parse first-model atom records and all MODEL coordinate frames from a PDB file."""
    lines = Path(pdb_path).read_text(encoding="utf-8", errors="replace").splitlines()
    atoms: List[AtomRecord] = []
    frames: List[List[Tuple[float, float, float]]] = []
    cur_coords: List[Tuple[float, float, float]] = []
    in_first_model = True
    saw_model_tag = False

    for line in lines:
        if line.startswith("MODEL"):
            saw_model_tag = True
            cur_coords = []
            continue
        if line.startswith("ENDMDL"):
            if cur_coords:
                frames.append(cur_coords)
                in_first_model = False
                cur_coords = []
            continue
        if not (line.startswith("ATOM  ") or line.startswith("HETATM")):
            continue
        if len(line) < 54:
            continue
        try:
            x = float(line[30:38])
            y = float(line[38:46])
            z = float(line[46:54])
        except ValueError:
            continue
        cur_coords.append((x, y, z))
        if in_first_model:
            rec_type = line[:6].strip()
            atom_name = line[12:16].strip()
            resname = line[17:20].strip().upper()
            chain = line[21:22].strip() or "A"
            resseq = line[22:26].strip()
            elem = _guess_element(line, atom_name)
            atoms.append(
                AtomRecord(
                    index=len(atoms),
                    record_type=rec_type,
                    atom_name=atom_name,
                    resname=resname,
                    chain=chain,
                    resseq=resseq,
                    element=elem,
                    xyz=(x, y, z),
                )
            )

    if cur_coords and (not saw_model_tag or not frames):
        frames.append(cur_coords)

    n_atoms = len(atoms)
    valid_frames = [
        np.asarray(fr, dtype=np.float64)
        for fr in frames
        if len(fr) == n_atoms and n_atoms > 0
    ]
    return atoms, valid_frames


def _read_fortran_record(fh, endian: str) -> Optional[bytes]:
    head = fh.read(4)
    if not head:
        return None
    if len(head) < 4:
        raise ValueError("Truncated DCD record header.")
    (nbytes,) = struct.unpack(endian + "I", head)
    data = fh.read(nbytes)
    if len(data) < nbytes:
        raise ValueError("Truncated DCD record payload.")
    tail = fh.read(4)
    if len(tail) < 4:
        raise ValueError("Truncated DCD record trailer.")
    (nbytes_end,) = struct.unpack(endian + "I", tail)
    if nbytes_end != nbytes:
        raise ValueError(f"DCD Fortran record length mismatch ({nbytes} != {nbytes_end}).")
    return data


def read_dcd_frames(
    dcd_path: str | Path,
    max_frames: int = 500,
) -> Tuple[np.ndarray, int, int, int]:
    """Read binary CHARMM/NAMD/OpenMM .dcd coordinates (in Angstroms).

    Returns:
        (coords [F_kept, N, 3], n_frames_total, natoms, stride)
    """
    path = Path(dcd_path)
    with open(path, "rb") as fh:
        first4 = fh.read(4)
        if len(first4) < 4:
            raise ValueError("DCD file is empty or truncated.")
        fh.seek(0)
        if struct.unpack("<I", first4)[0] == 84:
            endian = "<"
        elif struct.unpack(">I", first4)[0] == 84:
            endian = ">"
        else:
            raise ValueError("Not a valid CHARMM/OpenMM DCD file (first record != 84 bytes).")

        header = _read_fortran_record(fh, endian)
        if header is None or len(header) != 84:
            raise ValueError("Invalid DCD header block.")
        magic = header[:4]
        if magic != b"CORD":
            raise ValueError(f"Unsupported DCD magic {magic!r} (expected b'CORD').")

        icntrl = struct.unpack(endian + "20i", header[4:84])
        nfixed = icntrl[8]
        has_unitcell = icntrl[10] != 0
        has_4d = icntrl[11] != 0
        if nfixed != 0:
            raise ValueError("DCD files with fixed-atom masks (nfixed != 0) are not supported.")

        # Title record + atom count record
        _ = _read_fortran_record(fh, endian)
        natoms_rec = _read_fortran_record(fh, endian)
        if natoms_rec is None or len(natoms_rec) < 4:
            raise ValueError("Missing atom count record in DCD.")
        (natoms,) = struct.unpack(endian + "i", natoms_rec[:4])
        if natoms <= 0:
            raise ValueError(f"Invalid atom count in DCD: {natoms}")

        # Scan frame offsets first if file is large, or stream directly into float32 list
        raw_frames: List[np.ndarray] = []
        float_dtype = np.dtype(endian + "f4")
        expected_xyz_bytes = natoms * 4

        while True:
            if has_unitcell:
                uc = _read_fortran_record(fh, endian)
                if uc is None:
                    break
            x_rec = _read_fortran_record(fh, endian)
            if x_rec is None:
                break
            y_rec = _read_fortran_record(fh, endian)
            z_rec = _read_fortran_record(fh, endian)
            if y_rec is None or z_rec is None:
                break
            if has_4d:
                _ = _read_fortran_record(fh, endian)
            if len(x_rec) != expected_xyz_bytes or len(y_rec) != expected_xyz_bytes or len(z_rec) != expected_xyz_bytes:
                raise ValueError(
                    f"DCD frame coordinate length mismatch (expected {expected_xyz_bytes} bytes for {natoms} atoms)."
                )
            xyz = np.empty((natoms, 3), dtype=np.float32)
            xyz[:, 0] = np.frombuffer(x_rec, dtype=float_dtype)
            xyz[:, 1] = np.frombuffer(y_rec, dtype=float_dtype)
            xyz[:, 2] = np.frombuffer(z_rec, dtype=float_dtype)
            raw_frames.append(xyz)

    n_total = len(raw_frames)
    if n_total == 0:
        raise ValueError("No coordinate frames found in DCD file.")

    stride = max(1, (n_total + max_frames - 1) // max_frames) if max_frames and n_total > max_frames else 1
    kept = raw_frames[::stride]
    if kept[-1] is not raw_frames[-1] and len(kept) < max_frames:
        kept.append(raw_frames[-1])
    return np.stack(kept, axis=0).astype(np.float64), n_total, natoms, stride


def kabsch_align(mobile: np.ndarray, reference: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute optimal Kabsch rotation R and centroids (c_mob, c_ref) aligning mobile onto reference.

    Returns (R, c_mob, c_ref) such that aligned = (pts - c_mob) @ R + c_ref.
    """
    c_mob = mobile.mean(axis=0)
    c_ref = reference.mean(axis=0)
    P = mobile - c_mob
    Q = reference - c_ref
    H = P.T @ Q
    U, _, Vt = np.linalg.svd(H)
    d = float(np.sign(np.linalg.det(Vt.T @ U.T)))
    D = np.diag([1.0, 1.0, -1.0 if d < 0 else 1.0])
    R = U @ D @ Vt
    return R, c_mob, c_ref


def analyze_md_trajectory(
    topology_pdb: str | Path,
    dcd_path: Optional[str | Path] = None,
    max_frames: int = 400,
    hbond_cutoff_a: float = 3.5,
    salt_bridge_cutoff_a: float = 4.0,
    hydrophobic_cutoff_a: float = 4.0,
    min_occupancy_pct: float = 10.0,
) -> MDTrajectoryAnalysis:
    """Analyze an OpenMM/CHARMM .pdb + .dcd trajectory OR a multi-MODEL .pdb trajectory.

    Computes:
      - Protein C-alpha Backbone RMSD (A) vs frame (after Kabsch C-alpha alignment to Frame 0)
      - Ligand heavy-atom RMSD (A) in the protein-aligned frame (or Chain B C-alpha RMSD in PPI mode)
      - Per-residue C-alpha RMSF (A)
      - Persistent H-bond / Salt-Bridge / Hydrophobic contact occupancy (%) across frames
    """
    warnings_list: List[str] = []
    atoms, pdb_frames = parse_pdb_topology(topology_pdb)
    if not atoms:
        raise ValueError(f"No atoms parsed from topology PDB: {topology_pdb}")

    if dcd_path is not None:
        coords, n_total, natoms_dcd, stride = read_dcd_frames(dcd_path, max_frames=max_frames)
        source_format = "pdb+dcd"
        if natoms_dcd != len(atoms):
            raise ValueError(
                f"Atom count mismatch between PDB ({len(atoms)} atoms) and DCD ({natoms_dcd} atoms). "
                "Ensure the PDB topology matches the exact solvated/dry system saved with the DCD."
            )
    else:
        if len(pdb_frames) < 2:
            raise ValueError(
                "Multi-model PDB contains fewer than 2 frames. Upload a .dcd trajectory alongside the topology .pdb, "
                "or upload a multi-MODEL PDB containing >= 2 frames."
            )
        source_format = "multimodel_pdb"
        n_total = len(pdb_frames)
        stride = max(1, (n_total + max_frames - 1) // max_frames) if max_frames and n_total > max_frames else 1
        kept_frames = pdb_frames[::stride]
        coords = np.stack(kept_frames, axis=0)

    n_kept = coords.shape[0]
    frame_indices = [i * stride for i in range(n_kept)]

    # Classify atoms (auto-strip water and buffer ions!)
    prot_ca_idx: List[int] = []
    prot_heavy_idx: List[int] = []
    lig_heavy_idx: List[int] = []
    lig_resnames: Dict[str, int] = {}
    prot_chains: List[str] = []

    for a in atoms:
        if a.resname in _WATER_RESNAMES or a.resname in _BUFFER_ION_RESNAMES:
            continue
        is_prot = (a.record_type == "ATOM") or (a.resname in _STANDARD_PROTEIN_RES)
        if is_prot:
            if a.chain not in prot_chains:
                prot_chains.append(a.chain)
            if a.atom_name == "CA":
                prot_ca_idx.append(a.index)
            if a.element != "H":
                prot_heavy_idx.append(a.index)
        else:
            if a.element != "H":
                lig_heavy_idx.append(a.index)
                lig_resnames[a.resname] = lig_resnames.get(a.resname, 0) + 1

    if not prot_ca_idx:
        # Fallback: use all protein heavy atoms if CA missing
        prot_ca_idx = prot_heavy_idx[:]
        warnings_list.append("No CA atoms found; falling back to all protein heavy atoms for alignment.")
    if not prot_ca_idx:
        raise ValueError("No protein atoms found in topology PDB.")

    # Determine primary ligand resname (largest non-water HETATM group)
    ligand_resname: Optional[str] = None
    if lig_resnames:
        ligand_resname = max(lig_resnames.items(), key=lambda kv: kv[1])[0]
        # Focus ligand RMSD & contacts on the primary ligand if multiple heterogens (e.g. cofactor + ligand)
        primary_lig_idx = [i for i in lig_heavy_idx if atoms[i].resname == ligand_resname]
        if len(primary_lig_idx) >= 3:
            lig_heavy_idx = primary_lig_idx

    if lig_heavy_idx:
        analysis_mode = "protein_ligand"
    elif len(prot_chains) >= 2:
        analysis_mode = "ppi_chains"
    else:
        analysis_mode = "apo_protein"

    # Reference coordinates (Frame 0)
    ca_idx_arr = np.asarray(prot_ca_idx, dtype=int)
    if analysis_mode == "ppi_chains":
        chain_a_id, chain_b_id = prot_chains[0], prot_chains[1]
        align_idx_arr = np.asarray([i for i in prot_ca_idx if atoms[i].chain == chain_a_id], dtype=int)
        mobile_b_ca_arr = np.asarray([i for i in prot_ca_idx if atoms[i].chain == chain_b_id], dtype=int)
        if len(align_idx_arr) < 3:
            align_idx_arr = ca_idx_arr
    else:
        align_idx_arr = ca_idx_arr
        mobile_b_ca_arr = np.asarray([], dtype=int)

    ref_align = coords[0, align_idx_arr]
    ref_ca = coords[0, ca_idx_arr]
    lig_idx_arr = np.asarray(lig_heavy_idx, dtype=int)
    ref_lig = coords[0, lig_idx_arr] if len(lig_idx_arr) > 0 else None
    ref_b_ca = coords[0, mobile_b_ca_arr] if len(mobile_b_ca_arr) > 0 else None

    aligned_ca_all = np.empty((n_kept, len(ca_idx_arr), 3), dtype=np.float64)
    backbone_rmsd: List[float] = []
    ligand_rmsd: List[float] = []

    for f_i in range(n_kept):
        mob_align = coords[f_i, align_idx_arr]
        if len(align_idx_arr) >= 3:
            R, c_mob, c_ref = kabsch_align(mob_align, ref_align)
            ca_aligned = (coords[f_i, ca_idx_arr] - c_mob) @ R + c_ref
        else:
            R = np.eye(3)
            c_mob = mob_align.mean(axis=0)
            c_ref = ref_align.mean(axis=0)
            ca_aligned = coords[f_i, ca_idx_arr] - c_mob + c_ref

        aligned_ca_all[f_i] = ca_aligned
        bb_rmsd = float(np.sqrt(np.mean(np.sum((ca_aligned - ref_ca) ** 2, axis=1))))
        backbone_rmsd.append(round(bb_rmsd, 3))

        if analysis_mode == "protein_ligand" and ref_lig is not None:
            lig_aligned = (coords[f_i, lig_idx_arr] - c_mob) @ R + c_ref
            l_rmsd = float(np.sqrt(np.mean(np.sum((lig_aligned - ref_lig) ** 2, axis=1))))
            ligand_rmsd.append(round(l_rmsd, 3))
        elif analysis_mode == "ppi_chains" and ref_b_ca is not None and len(ref_b_ca) > 0:
            b_aligned = (coords[f_i, mobile_b_ca_arr] - c_mob) @ R + c_ref
            b_rmsd = float(np.sqrt(np.mean(np.sum((b_aligned - ref_b_ca) ** 2, axis=1))))
            ligand_rmsd.append(round(b_rmsd, 3))

    # Per-residue C-alpha RMSF (A)
    mean_ca = aligned_ca_all.mean(axis=0)
    sq_fluct = np.mean(np.sum((aligned_ca_all - mean_ca[None, :, :]) ** 2, axis=2), axis=0)
    rmsf_vals = np.sqrt(sq_fluct)
    rmsf_rows: List[Dict[str, object]] = []
    for k_i, a_idx in enumerate(prot_ca_idx):
        a = atoms[a_idx]
        rmsf_rows.append(
            {
                "residue_idx": k_i + 1,
                "chain": a.chain,
                "resseq": a.resseq,
                "resname": a.resname,
                "residue": f"{a.chain}:{a.resname}{a.resseq}",
                "rmsf_a": round(float(rmsf_vals[k_i]), 3),
            }
        )

    # Persistent Contact Occupancy Analysis across frames
    contact_occupancy_rows: List[Dict[str, object]] = []
    max_cut = max(hbond_cutoff_a, salt_bridge_cutoff_a, hydrophobic_cutoff_a)

    if analysis_mode == "protein_ligand" and len(lig_idx_arr) > 0:
        prot_arr = np.asarray(prot_heavy_idx, dtype=int)
        prot_polar = np.array([atoms[i].element in ("N", "O", "S") for i in prot_arr], dtype=bool)
        prot_hydro = np.array([atoms[i].element == "C" for i in prot_arr], dtype=bool)
        prot_res_labels = [f"{atoms[i].chain}:{atoms[i].resname}{atoms[i].resseq}" for i in prot_arr]

        lig_polar = np.array([atoms[i].element in ("N", "O", "S", "F") for i in lig_idx_arr], dtype=bool)
        lig_hydro = np.array([atoms[i].element in ("C", "S", "CL", "BR", "F") for i in lig_idx_arr], dtype=bool)

        # Accumulate per-(residue, interaction_type) frame hits & distances
        hit_dists: Dict[Tuple[str, str], List[float]] = {}
        for f_i in range(n_kept):
            p_xyz = coords[f_i, prot_arr]
            l_xyz = coords[f_i, lig_idx_arr]
            tree_p = cKDTree(p_xyz)
            tree_l = cKDTree(l_xyz)
            pairs = tree_l.query_ball_tree(tree_p, r=max_cut)
            frame_best: Dict[Tuple[str, str], float] = {}
            for li, p_nbrs in enumerate(pairs):
                for pi in p_nbrs:
                    d = float(np.linalg.norm(l_xyz[li] - p_xyz[pi]))
                    res_lbl = prot_res_labels[pi]
                    if lig_polar[li] and prot_polar[pi] and d <= hbond_cutoff_a:
                        key = (res_lbl, "H-Bond / Polar")
                        if key not in frame_best or d < frame_best[key]:
                            frame_best[key] = d
                    elif lig_hydro[li] and prot_hydro[pi] and d <= hydrophobic_cutoff_a:
                        key = (res_lbl, "Hydrophobic")
                        if key not in frame_best or d < frame_best[key]:
                            frame_best[key] = d
            for k, d_min in frame_best.items():
                hit_dists.setdefault(k, []).append(d_min)

        for (res_lbl, itype), dlist in hit_dists.items():
            occ = round(100.0 * len(dlist) / max(1, n_kept), 1)
            if occ >= min_occupancy_pct:
                contact_occupancy_rows.append(
                    {
                        "residue": res_lbl,
                        "interaction_type": itype,
                        "occupancy_pct": occ,
                        "frames_present": len(dlist),
                        "mean_dist_a": round(float(np.mean(dlist)), 2),
                        "min_dist_a": round(float(np.min(dlist)), 2),
                    }
                )
    elif analysis_mode == "ppi_chains":
        chain_a_id, chain_b_id = prot_chains[0], prot_chains[1]
        a_arr = np.asarray([i for i in prot_heavy_idx if atoms[i].chain == chain_a_id], dtype=int)
        b_arr = np.asarray([i for i in prot_heavy_idx if atoms[i].chain == chain_b_id], dtype=int)
        a_polar = np.array([atoms[i].element in ("N", "O") for i in a_arr], dtype=bool)
        b_polar = np.array([atoms[i].element in ("N", "O") for i in b_arr], dtype=bool)
        a_pos = np.array([(atoms[i].resname, atoms[i].atom_name) in _POS_ATOMS for i in a_arr], dtype=bool)
        a_neg = np.array([(atoms[i].resname, atoms[i].atom_name) in _NEG_ATOMS for i in a_arr], dtype=bool)
        b_pos = np.array([(atoms[i].resname, atoms[i].atom_name) in _POS_ATOMS for i in b_arr], dtype=bool)
        b_neg = np.array([(atoms[i].resname, atoms[i].atom_name) in _NEG_ATOMS for i in b_arr], dtype=bool)
        a_lbls = [f"{atoms[i].chain}:{atoms[i].resname}{atoms[i].resseq}" for i in a_arr]
        b_lbls = [f"{atoms[i].chain}:{atoms[i].resname}{atoms[i].resseq}" for i in b_arr]

        hit_dists = {}
        for f_i in range(n_kept):
            ax = coords[f_i, a_arr]
            bx = coords[f_i, b_arr]
            ta, tb = cKDTree(ax), cKDTree(bx)
            pairs = ta.query_ball_tree(tb, r=max_cut)
            frame_best = {}
            for ai, b_nbrs in enumerate(pairs):
                for bi in b_nbrs:
                    d = float(np.linalg.norm(ax[ai] - bx[bi]))
                    pair_lbl = f"{a_lbls[ai]} — {b_lbls[bi]}"
                    if ((a_pos[ai] and b_neg[bi]) or (a_neg[ai] and b_pos[bi])) and d <= salt_bridge_cutoff_a:
                        key = (pair_lbl, "Salt Bridge")
                    elif a_polar[ai] and b_polar[bi] and d <= hbond_cutoff_a:
                        key = (pair_lbl, "H-Bond / Polar")
                    else:
                        continue
                    if key not in frame_best or d < frame_best[key]:
                        frame_best[key] = d
            for k, d_min in frame_best.items():
                hit_dists.setdefault(k, []).append(d_min)

        for (pair_lbl, itype), dlist in hit_dists.items():
            occ = round(100.0 * len(dlist) / max(1, n_kept), 1)
            if occ >= min_occupancy_pct:
                contact_occupancy_rows.append(
                    {
                        "residue": pair_lbl,
                        "interaction_type": itype,
                        "occupancy_pct": occ,
                        "frames_present": len(dlist),
                        "mean_dist_a": round(float(np.mean(dlist)), 2),
                        "min_dist_a": round(float(np.min(dlist)), 2),
                    }
                )

    contact_occupancy_rows.sort(key=lambda r: (-float(r["occupancy_pct"]), float(r["mean_dist_a"])))

    return MDTrajectoryAnalysis(
        source_format=source_format,
        n_frames_total=n_total,
        n_frames_analyzed=n_kept,
        stride=stride,
        n_atoms_total=len(atoms),
        n_protein_ca=len(prot_ca_idx),
        n_ligand_heavy=len(lig_heavy_idx),
        ligand_resname=ligand_resname,
        analysis_mode=analysis_mode,
        frame_indices=frame_indices,
        backbone_rmsd_a=backbone_rmsd,
        ligand_rmsd_a=ligand_rmsd,
        mean_backbone_rmsd_a=round(float(np.mean(backbone_rmsd)), 3),
        max_backbone_rmsd_a=round(float(np.max(backbone_rmsd)), 3),
        mean_ligand_rmsd_a=round(float(np.mean(ligand_rmsd)), 3) if ligand_rmsd else None,
        max_ligand_rmsd_a=round(float(np.max(ligand_rmsd)), 3) if ligand_rmsd else None,
        rmsf_rows=rmsf_rows,
        contact_occupancy_rows=contact_occupancy_rows,
        warnings=warnings_list,
    )
