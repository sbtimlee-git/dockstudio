"""Deterministic AutoDock Vina flexible side-chain PDBQT splitter and moved-sidechain PDB merger."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

# Recursive torsion-tree spec per rotatable amino acid:
# (branch_start_atom, rigid_atoms_in_this_segment, [child_branch_specs])
# Root is always ["CA"], and the top-level branch rotates around the CA -> CB bond (chi1).
BranchSpec = Tuple[str, Tuple[str, ...], Tuple["BranchSpec", ...]]

_SIDECHAIN_TREES: Dict[str, BranchSpec] = {
    "SER": ("CB", (), (("OG", ("HG",), ()),)),
    "CYS": ("CB", (), (("SG", ("HG",), ()),)),
    "THR": ("CB", ("CG2",), (("OG1", ("HG1",), ()),)),
    "VAL": ("CB", ("CG1", "CG2"), ()),
    "ILE": ("CB", ("CG2",), (("CG1", ("CD1",), ()),)),
    "LEU": ("CB", (), (("CG", ("CD1", "CD2"), ()),)),
    "ASP": ("CB", (), (("CG", ("OD1", "OD2", "HD2"), ()),)),
    "ASH": ("CB", (), (("CG", ("OD1", "OD2", "HD2"), ()),)),
    "ASN": ("CB", (), (("CG", ("OD1", "ND2", "HD21", "HD22", "1HD2", "2HD2"), ()),)),
    "PHE": ("CB", (), (("CG", ("CD1", "CD2", "CE1", "CE2", "CZ"), ()),)),
    "TYR": (
        "CB",
        (),
        (("CG", ("CD1", "CD2", "CE1", "CE2", "CZ"), (("OH", ("HH",), ()),)),),
    ),
    "TRP": ("CB", (), (("CG", ("CD1", "CD2", "NE1", "HE1", "CE2", "CE3", "CZ2", "CZ3", "CH2"), ()),)),
    "HIS": ("CB", (), (("CG", ("ND1", "CD2", "CE1", "NE2", "HD1", "HE2"), ()),)),
    "HID": ("CB", (), (("CG", ("ND1", "CD2", "CE1", "NE2", "HD1", "HE2"), ()),)),
    "HIE": ("CB", (), (("CG", ("ND1", "CD2", "CE1", "NE2", "HD1", "HE2"), ()),)),
    "HIP": ("CB", (), (("CG", ("ND1", "CD2", "CE1", "NE2", "HD1", "HE2"), ()),)),
    "MET": ("CB", (), (("CG", (), (("SD", ("CE",), ()),)),)),
    "GLU": ("CB", (), (("CG", (), (("CD", ("OE1", "OE2", "HE2"), ()),)),)),
    "GLH": ("CB", (), (("CG", (), (("CD", ("OE1", "OE2", "HE2"), ()),)),)),
    "GLN": ("CB", (), (("CG", (), (("CD", ("OE1", "NE2", "HE21", "HE22", "1HE2", "2HE2"), ()),)),)),
    "LYS": (
        "CB",
        (),
        (("CG", (), (("CD", (), (("CE", (), (("NZ", ("HZ1", "HZ2", "HZ3", "1HZ", "2HZ", "3HZ"), ()),)),)),)),),
    ),
    "LYN": (
        "CB",
        (),
        (("CG", (), (("CD", (), (("CE", (), (("NZ", ("HZ1", "HZ2", "1HZ", "2HZ"), ()),)),)),)),),
    ),
    "ARG": (
        "CB",
        (),
        (
            (
                "CG",
                (),
                (
                    (
                        "CD",
                        (),
                        (
                            (
                                "NE",
                                ("HE", "CZ", "NH1", "NH2", "HH11", "HH12", "HH21", "HH22", "1HH1", "2HH1", "1HH2", "2HH2"),
                                (),
                            ),
                        ),
                    ),
                ),
            ),
        ),
    ),
}

FLEXIBLE_AA_NAMES = frozenset(_SIDECHAIN_TREES.keys())

# Bulky/mobile residues that most frequently gate cryptic or induced-fit pockets
_BULKY_PRIORITY = {
    "PHE": 3.0, "TYR": 3.0, "TRP": 3.0, "ARG": 2.8, "LYS": 2.6,
    "MET": 2.6, "GLN": 2.4, "GLU": 2.4, "HIS": 2.4, "HID": 2.4, "HIE": 2.4,
    "LEU": 2.2, "ILE": 2.0, "ASN": 1.8, "ASP": 1.8, "VAL": 1.4, "THR": 1.2, "SER": 1.1, "CYS": 1.1,
}


def parse_residue_spec(spec: str) -> Tuple[str, str]:
    """Parse strings like 'A:PHE42', 'A:42', 'PHE42' into (chain, resseq_str)."""
    s = spec.strip()
    if ":" in s:
        ch, rest = s.split(":", 1)
        chain = ch.strip().upper() or "A"
    else:
        chain, rest = "A", s
    m = re.search(r"-?\d+", rest)
    if not m:
        raise ValueError(f"Could not parse residue number from {spec!r}")
    return chain, m.group(0)


def list_pocket_flexible_candidates(
    receptor_pdb: str | Path,
    center: Tuple[float, float, float],
    radius_a: float = 6.5,
    max_residues: int = 12,
) -> List[Dict[str, object]]:
    """Identify rotatable pocket-lining residues near `center`, ranked by proximity and steric bulk."""
    c_arr = np.asarray(center, dtype=float)
    res_min_dist: Dict[Tuple[str, str, str], float] = {}

    for line in Path(receptor_pdb).read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.startswith("ATOM  "):
            continue
        resname = line[17:20].strip().upper()
        if resname not in FLEXIBLE_AA_NAMES:
            continue
        atom_name = line[12:16].strip()
        if atom_name in ("N", "CA", "C", "O", "H", "HN", "OXT"):
            continue
        elem = line[76:78].strip().upper() if len(line) >= 78 else atom_name[:1].upper()
        if elem == "H":
            continue
        try:
            xyz = np.array([float(line[30:38]), float(line[38:46]), float(line[46:54])], dtype=float)
        except ValueError:
            continue
        d = float(np.linalg.norm(xyz - c_arr))
        if d > radius_a:
            continue
        ch = line[21:22].strip().upper() or "A"
        resseq = line[22:26].strip()
        key = (ch, resname, resseq)
        if key not in res_min_dist or d < res_min_dist[key]:
            res_min_dist[key] = d

    ranked = []
    for (ch, resname, resseq), d in res_min_dist.items():
        bulk = _BULKY_PRIORITY.get(resname, 1.0)
        priority = bulk / max(1.5, d)
        ranked.append(
            {
                "label": f"{ch}:{resname}{resseq}",
                "chain": ch,
                "resname": resname,
                "resseq": resseq,
                "min_dist_a": round(d, 2),
                "priority": round(priority, 3),
            }
        )
    ranked.sort(key=lambda item: item["priority"], reverse=True)
    return ranked[:max_residues]


def _collect_tree_atom_names(branch: BranchSpec) -> Set[str]:
    start_atom, leaves, children = branch
    names = {start_atom} | set(leaves)
    for child in children:
        names |= _collect_tree_atom_names(child)
    return names


def _emit_branch_lines(
    parent_serial: int,
    branch: BranchSpec,
    atom_map: Dict[str, str],
    serial_counter: List[int],
    out_lines: List[str],
) -> None:
    start_atom, leaves, children = branch
    if start_atom not in atom_map:
        return

    # Emit this branch's start atom
    serial_counter[0] += 1
    my_serial = serial_counter[0]
    out_lines.append(f"BRANCH {parent_serial:3d} {my_serial:3d}\n")
    ln = atom_map[start_atom]
    out_lines.append(f"{ln[:6]}{my_serial:5d}{ln[11:]}")

    # Emit rigid leaf atoms attached to this segment
    last_heavy_serial = my_serial
    for leaf in leaves:
        if leaf in atom_map:
            serial_counter[0] += 1
            leaf_serial = serial_counter[0]
            lln = atom_map[leaf]
            out_lines.append(f"{lln[:6]}{leaf_serial:5d}{lln[11:]}")
            # For TYR OH branch, anchor child on CZ when present
            if leaf == "CZ":
                last_heavy_serial = leaf_serial

    # Recurse into child torsion branches
    child_parent = last_heavy_serial if (start_atom == "CG" and "CZ" in leaves) else my_serial
    for child in children:
        _emit_branch_lines(child_parent, child, atom_map, serial_counter, out_lines)

    out_lines.append(f"ENDBRANCH {parent_serial:3d} {my_serial:3d}\n")


def split_receptor_pdbqt_flexible(
    receptor_pdbqt: str | Path,
    flex_residues: Sequence[str],
    output_dir: str | Path,
) -> Tuple[Path, Path, List[str]]:
    """Split a receptor PDBQT into (rigid_pdbqt, flex_pdbqt) for AutoDock Vina flexible side-chain docking.

    Returns (rigid_path, flex_path, applied_residue_labels).
    """
    src = Path(receptor_pdbqt)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    wanted: Set[Tuple[str, str]] = set()
    for spec in flex_residues:
        try:
            wanted.add(parse_residue_spec(spec))
        except ValueError:
            continue

    # First pass: group lines of wanted residues
    raw_lines = src.read_text(encoding="utf-8", errors="replace").splitlines(keepends=True)
    res_atoms: Dict[Tuple[str, str], Dict[str, str]] = {}
    res_names: Dict[Tuple[str, str], str] = {}

    for ln in raw_lines:
        if not ln.startswith("ATOM  "):
            continue
        ch = ln[21:22].strip().upper() or "A"
        resseq = ln[22:26].strip()
        key = (ch, resseq)
        if key not in wanted:
            continue
        resname = ln[17:20].strip().upper()
        if resname not in _SIDECHAIN_TREES:
            continue
        aname = ln[12:16].strip()
        res_atoms.setdefault(key, {})[aname] = ln if ln.endswith("\n") else ln + "\n"
        res_names[key] = resname

    # Validate each requested residue has CA + CB + at least 1 mobile atom
    valid_flex_atoms: Dict[Tuple[str, str], Set[str]] = {}
    applied_labels: List[str] = []
    flex_lines: List[str] = []

    for key in sorted(res_atoms.keys(), key=lambda k: (k[0], int(re.search(r"-?\d+", k[1]).group(0)))):
        atom_map = res_atoms[key]
        resname = res_names[key]
        tree = _SIDECHAIN_TREES[resname]
        if "CA" not in atom_map or tree[0] not in atom_map:
            continue
        side_names = _collect_tree_atom_names(tree)
        present_side = side_names & set(atom_map.keys())
        if len(present_side) < 2:
            continue

        ch, resseq = key
        applied_labels.append(f"{ch}:{resname}{resseq}")
        valid_flex_atoms[key] = {"CA"} | present_side

        res_hdr = f"{resname:>3s} {ch:1s}{resseq:>4s}"
        flex_lines.append(f"BEGIN_RES {res_hdr}\n")
        flex_lines.append("ROOT\n")
        serial_counter = [1]
        ca_ln = atom_map["CA"]
        flex_lines.append(f"{ca_ln[:6]}{1:5d}{ca_ln[11:]}")
        flex_lines.append("ENDROOT\n")
        _emit_branch_lines(1, tree, atom_map, serial_counter, flex_lines)
        flex_lines.append(f"END_RES {res_hdr}\n")

    if not applied_labels:
        raise ValueError("None of the requested flexible residues were valid rotatable side chains in the receptor PDBQT.")

    # Second pass: build rigid PDBQT excluding moved sidechain atoms (including CA moved to flex ROOT)
    rigid_lines: List[str] = []
    r_serial = 0
    for ln in raw_lines:
        if ln.startswith(("ATOM  ", "HETATM")):
            ch = ln[21:22].strip().upper() or "A"
            resseq = ln[22:26].strip()
            aname = ln[12:16].strip()
            key = (ch, resseq)
            if ln.startswith("ATOM  ") and key in valid_flex_atoms and aname in valid_flex_atoms[key]:
                continue
            r_serial += 1
            rigid_lines.append(f"{ln[:6]}{r_serial:5d}{ln[11:]}")

    rigid_path = out_dir / f"{src.stem}_rigid.pdbqt"
    flex_path = out_dir / f"{src.stem}_flex.pdbqt"
    rigid_path.write_text("".join(rigid_lines), encoding="utf-8")
    flex_path.write_text("".join(flex_lines), encoding="utf-8")
    return rigid_path, flex_path, applied_labels


def strip_flex_residues_from_docked_pdbqt(docked_pdbqt_text: str) -> str:
    """Return a clean ligand-only PDBQT string by removing BEGIN_RES..END_RES blocks for Meeko SDF reconstruction."""
    out: List[str] = []
    in_res = False
    for ln in docked_pdbqt_text.splitlines(keepends=True):
        if ln.startswith("BEGIN_RES"):
            in_res = True
            continue
        if ln.startswith("END_RES"):
            in_res = False
            continue
        if not in_res:
            out.append(ln)
    return "".join(out)


def merge_flex_pose_into_receptor_pdb(
    receptor_pdb: str | Path,
    docked_pdbqt: str | Path,
    output_pdb: str | Path,
    pose_rank: int = 1,
) -> Path:
    """Merge the moved flexible side-chain coordinates from `pose_rank` into a copy of `receptor_pdb`."""
    # Extract moved atom coords from MODEL <pose_rank>'s BEGIN_RES..END_RES blocks
    moved_xyz: Dict[Tuple[str, str, str], str] = {}
    cur_model = 0
    in_res = False
    for ln in Path(docked_pdbqt).read_text(encoding="utf-8", errors="replace").splitlines():
        if ln.startswith("MODEL "):
            cur_model += 1
            continue
        if ln.startswith("ENDMDL") and cur_model == pose_rank:
            break
        if cur_model != pose_rank:
            continue
        if ln.startswith("BEGIN_RES"):
            in_res = True
            continue
        if ln.startswith("END_RES"):
            in_res = False
            continue
        if in_res and ln.startswith("ATOM  ") and len(ln) >= 54:
            ch = ln[21:22].strip().upper() or "A"
            resseq = ln[22:26].strip()
            aname = ln[12:16].strip()
            moved_xyz[(ch, resseq, aname)] = ln[30:54]

    out_lines: List[str] = []
    for ln in Path(receptor_pdb).read_text(encoding="utf-8", errors="replace").splitlines(keepends=True):
        if ln.startswith("ATOM  ") and len(ln) >= 54:
            ch = ln[21:22].strip().upper() or "A"
            resseq = ln[22:26].strip()
            aname = ln[12:16].strip()
            new_coords = moved_xyz.get((ch, resseq, aname))
            if new_coords is not None:
                ln = ln[:30] + new_coords + ln[54:]
        out_lines.append(ln)

    out_path = Path(output_pdb)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("".join(out_lines), encoding="utf-8")
    return out_path


def _count_tree_branches(branch: BranchSpec) -> int:
    _start, _leaves, children = branch
    return 1 + sum(_count_tree_branches(c) for c in children)


def count_sidechain_torsions(resname: str) -> int:
    """Return the exact number of rotatable Vina side-chain torsions for a standard amino acid."""
    spec = _SIDECHAIN_TREES.get(resname.strip().upper())
    return _count_tree_branches(spec) if spec is not None else 0


def evaluate_torsion_budget(
    ligand_rot_bonds: int,
    flex_residues: Sequence[str],
    receptor_pdb: Optional[str | Path] = None,
) -> Dict[str, object]:
    """Compute total Vina rotatable DOF (ligand + flexible side chains) and advise on convergence/runtime."""
    resname_lookup: Dict[Tuple[str, str], str] = {}
    if receptor_pdb and Path(receptor_pdb).exists():
        for ln in Path(receptor_pdb).read_text(encoding="utf-8", errors="replace").splitlines():
            if ln.startswith("ATOM  "):
                ch = ln[21:22].strip().upper() or "A"
                rseq = ln[22:26].strip()
                if (ch, rseq) not in resname_lookup:
                    resname_lookup[(ch, rseq)] = ln[17:20].strip().upper()

    per_res: List[Dict[str, object]] = []
    flex_torsions = 0
    for spec in flex_residues:
        try:
            ch, rseq = parse_residue_spec(spec)
        except ValueError:
            continue
        m_name = re.search(r"([A-Za-z]{3})", spec.split(":")[-1])
        rname = (m_name.group(1).upper() if m_name else resname_lookup.get((ch, rseq), "")).upper()
        n_tor = count_sidechain_torsions(rname) if rname else 2
        flex_torsions += n_tor
        per_res.append({"label": f"{ch}:{rname}{rseq}" if rname else spec, "resname": rname, "torsions": n_tor})

    total = int(ligand_rot_bonds) + int(flex_torsions)
    heavy_res = [r["label"] for r in per_res if int(r["torsions"]) >= 4]

    if total > 16:
        level = "high"
        rec_exh = 4
        trim_hint = f" 특히 자유도가 큰 `{', '.join(heavy_res)}` 제외를 고려하세요." if heavy_res else ""
        msg = (
            f"총 회전 자유도가 {total}개(리간드 {ligand_rot_bonds} + 측쇄 {flex_torsions})로 권장 상한(16개)을 초과합니다. "
            f"Vina 몬테카를로 수렴 저하 및 CPU 장시간 소요 위험이 높습니다.{trim_hint} "
            "(유연 측쇄를 2~3개로 줄이거나 Ensemble 도킹을 권장합니다.)"
        )
    elif total > 12:
        level = "caution"
        rec_exh = 6
        msg = (
            f"총 회전 자유도 {total}개(리간드 {ligand_rot_bonds} + 측쇄 {flex_torsions}) — "
            "중간 이상 복잡도입니다. 사무용 PC에서는 exhaustiveness 4~6이 적절합니다."
        )
    else:
        level = "ok"
        rec_exh = 8
        msg = f"총 회전 자유도 {total}개(리간드 {ligand_rot_bonds} + 측쇄 {flex_torsions}) — 안정적인 탐색 범위입니다."

    return {
        "ligand_torsions": int(ligand_rot_bonds),
        "flex_torsions": int(flex_torsions),
        "total_torsions": total,
        "per_residue": per_res,
        "level": level,
        "recommended_exhaustiveness": rec_exh,
        "message": msg,
    }

