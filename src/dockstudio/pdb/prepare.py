"""Protein receptor cleanup, co-crystal ligand extraction, pH protonation, and PDBQT export."""

from __future__ import annotations

import io
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import gemmi
import numpy as np
from openmm import app as omm_app
import pdbfixer
from rdkit import Chem
from rdkit.Chem import AllChem

from dockstudio.core.models import CoCrystalLigand, DockingBox, PreparedReceptor
from dockstudio.pdb.search import download_structure, fetch_ccd_ligand_info

DEFAULT_SOLVENT_RES = frozenset({
    "HOH", "WAT", "DOD", "DMS", "DMSO", "SO4", "PO4", "GOL", "EDO",
    "ACT", "ACE", "CL", "NA", "K", "MG", "CA", "ZN", "MN", "FE",
    "IOD", "PEG", "MPD", "TRS", "MES", "EPE", "CIT", "FMT", "BME",
    "UNX", "UNL",
})

AROMATIC_RES_ATOMS = {
    "PHE": {"CG", "CD1", "CD2", "CE1", "CE2", "CZ"},
    "TYR": {"CG", "CD1", "CD2", "CE1", "CE2", "CZ"},
    "TRP": {"CG", "CD1", "CD2", "CE2", "CE3", "CZ2", "CZ3", "CH2"},
    "HIS": {"CG", "CD2", "CE1"},
    "HID": {"CG", "CD2", "CE1"},
    "HIE": {"CG", "CD2", "CE1"},
    "HIP": {"CG", "CD2", "CE1"},
}


def _read_as_pdb_lines(structure_path: Path) -> List[str]:
    if structure_path.suffix.lower() in (".cif", ".mmcif"):
        st = gemmi.read_structure(str(structure_path))
        return st.make_minimal_pdb().splitlines(keepends=True)
    return structure_path.read_text(encoding="utf-8", errors="replace").splitlines(
        keepends=True
    )


def inspect_pdb_ligands(
    structure_path: str | Path,
    fetch_ccd: bool = True,
    min_heavy_atoms: int = 6,
) -> List[CoCrystalLigand]:
    """Detect non-solvent co-crystal small-molecule ligands in a PDB/mmCIF file."""
    path = Path(structure_path)
    lines = _read_as_pdb_lines(path)

    groups: Dict[Tuple[str, str, str], List[List[float]]] = defaultdict(list)
    seen: Set[Tuple[str, str, str, str]] = set()

    for line in lines:
        if not line.startswith("HETATM"):
            continue
        alt_loc = line[16:17]
        if alt_loc not in (" ", "A", "1"):
            continue
        resname = line[17:20].strip().upper()
        if resname in DEFAULT_SOLVENT_RES:
            continue
        atom_name = line[12:16].strip()
        elem = line[76:78].strip().upper() if len(line) >= 78 else ""
        if elem == "H":
            continue
        chain_id = line[21:22].strip() or "A"
        resseq = line[22:26].strip()
        key = (resname, chain_id, resseq)
        atom_key = (resname, chain_id, resseq, atom_name)
        if atom_key in seen:
            continue
        seen.add(atom_key)
        try:
            x = float(line[30:38])
            y = float(line[38:46])
            z = float(line[46:54])
        except ValueError:
            continue
        groups[key].append([x, y, z])

    ccd_cache: Dict[str, Tuple[Optional[str], Optional[str]]] = {}
    ligands: List[CoCrystalLigand] = []
    for (resname, chain_id, resseq), coords in groups.items():
        if len(coords) < min_heavy_atoms:
            continue
        center_arr = np.mean(coords, axis=0)
        smiles, name = (None, None)
        if fetch_ccd:
            if resname not in ccd_cache:
                ccd_cache[resname] = fetch_ccd_ligand_info(resname)
            smiles, name = ccd_cache[resname]
        ligands.append(
            CoCrystalLigand(
                resname=resname,
                chain_id=chain_id,
                resseq=resseq,
                num_atoms=len(coords),
                center=(
                    round(float(center_arr[0]), 3),
                    round(float(center_arr[1]), 3),
                    round(float(center_arr[2]), 3),
                ),
                smiles=smiles,
                name=name,
            )
        )

    ligands.sort(key=lambda item: item.num_atoms, reverse=True)
    return ligands


def _extract_reference_ligand(
    lines: List[str],
    ligand: CoCrystalLigand,
    output_dir: Path,
) -> Tuple[Path, Optional[Path]]:
    """Extract a specific co-crystal ligand instance to PDB and bond-order-assigned SDF."""
    lig_lines: List[str] = []
    seen_atoms: Set[str] = set()
    for line in lines:
        if not line.startswith("HETATM"):
            continue
        alt_loc = line[16:17]
        if alt_loc not in (" ", "A", "1"):
            continue
        resname = line[17:20].strip().upper()
        chain_id = line[21:22].strip() or "A"
        resseq = line[22:26].strip()
        if (
            resname == ligand.resname
            and chain_id == ligand.chain_id
            and resseq == ligand.resseq
        ):
            atom_name = line[12:16].strip()
            if atom_name in seen_atoms:
                continue
            seen_atoms.add(atom_name)
            clean_line = line[:16] + " " + line[17:]
            lig_lines.append(clean_line if clean_line.endswith("\n") else clean_line + "\n")
    lig_lines.append("END\n")

    pdb_path = output_dir / f"ref_ligand_{ligand.resname}_{ligand.chain_id}{ligand.resseq}.pdb"
    pdb_path.write_text("".join(lig_lines), encoding="utf-8")

    sdf_path: Optional[Path] = None
    try:
        raw_mol = Chem.MolFromPDBBlock("".join(lig_lines), removeHs=True, sanitize=False)
        if raw_mol is not None:
            if ligand.smiles:
                template = Chem.MolFromSmiles(ligand.smiles)
                if template is not None:
                    raw_mol = AllChem.AssignBondOrdersFromTemplate(template, raw_mol)
            Chem.SanitizeMol(raw_mol)
            raw_mol.SetProp("_Name", f"{ligand.resname}_{ligand.chain_id}{ligand.resseq}")
            sdf_path = output_dir / f"ref_ligand_{ligand.resname}_{ligand.chain_id}{ligand.resseq}.sdf"
            writer = Chem.SDWriter(str(sdf_path))
            writer.write(raw_mol)
            writer.close()
    except Exception:
        sdf_path = None

    return pdb_path, sdf_path


def _filter_protein_lines(
    lines: List[str],
    keep_waters: bool = False,
    keep_resnames: Optional[Set[str]] = None,
) -> Tuple[List[str], np.ndarray]:
    keep_set = {r.upper() for r in (keep_resnames or set())}
    protein_lines: List[str] = []
    coords: List[List[float]] = []
    seen_keys: Set[Tuple[str, str, str, str]] = set()

    for line in lines:
        if line.startswith("TER"):
            protein_lines.append(line if line.endswith("\n") else line + "\n")
            continue
        if not (line.startswith("ATOM  ") or line.startswith("HETATM")):
            continue
        alt_loc = line[16:17]
        if alt_loc not in (" ", "A", "1"):
            continue
        atom_name = line[12:16].strip()
        resname = line[17:20].strip().upper()
        chain_id = line[21:22]
        resseq = line[22:27]
        is_water = resname in ("HOH", "WAT", "DOD")

        if line.startswith("HETATM"):
            if not ((is_water and keep_waters) or (resname in keep_set)):
                continue
        else:
            if is_water and not keep_waters:
                continue

        atom_key = (chain_id, resseq, resname, atom_name)
        if atom_key in seen_keys:
            continue
        seen_keys.add(atom_key)

        try:
            x = float(line[30:38])
            y = float(line[38:46])
            z = float(line[46:54])
        except ValueError:
            continue

        clean_line = line[:16] + " " + line[17:]
        if not clean_line.endswith("\n"):
            clean_line += "\n"
        protein_lines.append(clean_line)
        coords.append([x, y, z])

    center = np.mean(coords, axis=0) if coords else np.zeros(3)
    return protein_lines, center


def _openmm_protonate(
    protein_lines: List[str], ph: float = 7.4
) -> Tuple[List[str], Dict[str, int]]:
    fixer = pdbfixer.PDBFixer(pdbfile=io.StringIO("".join(protein_lines)))
    fixer.findMissingResidues()
    fixer.missingResidues = {}  # Do not fabricate unmodeled loops
    fixer.findNonstandardResidues()
    fixer.replaceNonstandardResidues()
    fixer.findMissingAtoms()
    fixer.addMissingAtoms()

    modeller = omm_app.Modeller(fixer.topology, fixer.positions)
    ff = omm_app.ForceField("amber14-all.xml", "amber14/tip3pfb.xml")
    variants = modeller.addHydrogens(ff, pH=ph)

    titratable = {
        "HIS", "HID", "HIE", "HIP", "ASP", "ASH",
        "GLU", "GLH", "LYS", "LYN", "CYS", "CYM",
    }
    state_counts: Dict[str, int] = {}
    for res, var in zip(modeller.topology.residues(), variants):
        if res.name in titratable:
            label = var if var else res.name
            state_counts[label] = state_counts.get(label, 0) + 1

    buf = io.StringIO()
    omm_app.PDBFile.writeFile(modeller.topology, modeller.positions, buf, keepIds=True)
    return buf.getvalue().splitlines(keepends=True), state_counts


def pdb_to_receptor_pdbqt(receptor_pdb: Path, output_pdbqt: Path) -> Tuple[Path, int]:
    """Convert a protonated receptor PDB into AutoDock Vina rigid PDBQT with polar HD atoms."""
    heavy_coords: List[Tuple[np.ndarray, str]] = []
    records: List[Tuple[str, str, str, float, float, float, str]] = []

    for line in receptor_pdb.read_text(encoding="utf-8", errors="replace").splitlines():
        if not (line.startswith("ATOM  ") or line.startswith("HETATM")):
            continue
        atom_name = line[12:16].strip()
        resname = line[17:20].strip().upper()
        try:
            x = float(line[30:38])
            y = float(line[38:46])
            z = float(line[46:54])
        except ValueError:
            continue
        elem = line[76:78].strip().upper() if len(line) >= 78 else ""
        if not elem:
            elem = re.sub(r"[^A-Za-z]", "", atom_name)[:1].upper()
        records.append((line, atom_name, resname, x, y, z, elem))
        if elem != "H":
            heavy_coords.append((np.array([x, y, z], dtype=float), elem))

    out_lines: List[str] = []
    serial = 0
    polar_hd = 0

    for line, atom_name, resname, x, y, z, elem in records:
        if elem == "H":
            h_pt = np.array([x, y, z], dtype=float)
            min_d = 1.35
            nearest = ""
            for hc, helem in heavy_coords:
                if abs(hc[0] - x) > min_d or abs(hc[1] - y) > min_d or abs(hc[2] - z) > min_d:
                    continue
                d = float(np.linalg.norm(hc - h_pt))
                if d < min_d:
                    min_d = d
                    nearest = helem
            if nearest in ("N", "O", "S"):
                ad4 = "HD"
                polar_hd += 1
            else:
                continue  # Non-polar hydrogens are merged in AutoDock Vina
        elif elem == "C":
            ad4 = "A" if atom_name in AROMATIC_RES_ATOMS.get(resname, set()) else "C"
        elif elem == "O":
            ad4 = "OA"
        elif elem == "N":
            ad4 = "NA" if (resname in ("HIS", "HID", "HIE") and atom_name in ("ND1", "NE2")) else "N"
        elif elem == "S":
            ad4 = "SA"
        elif elem == "P":
            ad4 = "P"
        elif elem in ("F", "CL", "BR", "I", "MG", "ZN", "FE", "CA", "MN"):
            ad4 = elem.capitalize()
        else:
            ad4 = "C"

        serial += 1
        prefix = f"{line[:6]}{serial:5d}{line[11:54]}"
        out_lines.append(f"{prefix}  1.00  0.00     0.000 {ad4:<2s}\n")

    output_pdbqt.parent.mkdir(parents=True, exist_ok=True)
    output_pdbqt.write_text("".join(out_lines), encoding="utf-8")
    return output_pdbqt, polar_hd


def prepare_receptor(
    pdb_id_or_path: str | Path,
    work_dir: str | Path,
    ph: float = 7.4,
    ligand_resname: Optional[str] = None,
    keep_waters: bool = False,
    keep_resnames: Optional[Set[str]] = None,
    box_padding_size: float = 22.0,
) -> PreparedReceptor:
    """Download (if PDB ID), clean, protonate at target pH, and generate Vina PDBQT."""
    out_dir = Path(work_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_input = str(pdb_id_or_path)
    if len(raw_input) == 4 and raw_input.isalnum() and not Path(raw_input).exists():
        pdb_id = raw_input.upper()
        raw_path = download_structure(pdb_id, out_dir / "raw")
    else:
        raw_path = Path(raw_input)
        safe_stem = re.sub(r"[^A-Za-z0-9_-]+", "_", raw_path.stem).strip("_")
        pdb_id = (safe_stem or "UPLOADED").upper()

    raw_lines = _read_as_pdb_lines(raw_path)
    detected_ligands = inspect_pdb_ligands(raw_path, fetch_ccd=True)

    selected_lig: Optional[CoCrystalLigand] = None
    if ligand_resname:
        target = ligand_resname.strip().upper()
        for lig in detected_ligands:
            if lig.resname == target:
                selected_lig = lig
                break
    elif detected_ligands:
        selected_lig = detected_ligands[0]

    ref_pdb_path: Optional[Path] = None
    ref_sdf_path: Optional[Path] = None
    if selected_lig is not None:
        ref_pdb_path, ref_sdf_path = _extract_reference_ligand(
            raw_lines, selected_lig, out_dir
        )

    protein_lines, protein_center = _filter_protein_lines(
        raw_lines, keep_waters=keep_waters, keep_resnames=keep_resnames
    )
    if not protein_lines:
        raise ValueError(f"No protein ATOM records found in {raw_path}")

    try:
        protonated_lines, titratable_states = _openmm_protonate(protein_lines, ph=ph)
        backend = "openmm_pdbfixer_amber14"
    except Exception as exc:
        protonated_lines = protein_lines
        titratable_states = {}
        backend = f"clean_only_fallback ({type(exc).__name__})"

    receptor_pdb = out_dir / f"{pdb_id.lower()}_receptor_pH{ph:.1f}.pdb"
    receptor_pdb.write_text("".join(protonated_lines), encoding="utf-8")

    total_h = sum(
        1
        for line in protonated_lines
        if line.startswith(("ATOM  ", "HETATM"))
        and (
            (len(line) >= 78 and line[76:78].strip().upper() == "H")
            or re.sub(r"[^A-Za-z]", "", line[12:16].strip())[:1].upper() == "H"
        )
    )

    receptor_pdbqt = out_dir / f"{pdb_id.lower()}_receptor_pH{ph:.1f}.pdbqt"
    _, polar_hd = pdb_to_receptor_pdbqt(receptor_pdb, receptor_pdbqt)

    if selected_lig is not None:
        box_center = selected_lig.center
    else:
        box_center = (
            round(float(protein_center[0]), 3),
            round(float(protein_center[1]), 3),
            round(float(protein_center[2]), 3),
        )

    return PreparedReceptor(
        pdb_id=pdb_id,
        raw_path=str(raw_path.resolve()),
        receptor_pdb_path=str(receptor_pdb.resolve()),
        receptor_pdbqt_path=str(receptor_pdbqt.resolve()),
        ph=ph,
        backend=backend,
        total_hydrogens=total_h,
        polar_hd_donors=polar_hd,
        titratable_states=titratable_states,
        detected_ligands=detected_ligands,
        selected_ligand=selected_lig,
        reference_ligand_pdb_path=str(ref_pdb_path.resolve()) if ref_pdb_path else None,
        reference_ligand_sdf_path=str(ref_sdf_path.resolve()) if ref_sdf_path else None,
        suggested_box=DockingBox(
            center=box_center,
            size=(box_padding_size, box_padding_size, box_padding_size),
        ),
    )
