"""Protein receptor cleanup, chain/NMR model selection, metal/cofactor/water retention, pH protonation, and PDBQT export."""

from __future__ import annotations

import io
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import gemmi
import numpy as np
from openmm import app as omm_app
import pdbfixer
from rdkit import Chem
from rdkit.Chem import AllChem

from dockstudio.core.models import CoCrystalLigand, DockingBox, PreparedReceptor
from dockstudio.pdb.search import download_structure, fetch_ccd_ligand_info

CATALYTIC_METALS = frozenset({
    "ZN", "MG", "MN", "FE", "CA", "CU", "CO", "NI",
})

COMMON_COFACTORS = frozenset({
    "HEM", "HEC", "NAD", "NAP", "NDP", "FAD", "FMN",
    "ATP", "ADP", "GTP", "GDP", "SAH", "SAM", "PLP", "FMN", "COA",
})

WATER_RESNAMES = frozenset({"HOH", "WAT", "DOD"})

DEFAULT_SOLVENT_RES = frozenset({
    "HOH", "WAT", "DOD", "DMS", "DMSO", "SO4", "PO4", "GOL", "EDO",
    "ACT", "ACE", "CL", "NA", "K", "IOD", "PEG", "MPD", "TRS", "MES",
    "EPE", "CIT", "FMT", "BME", "UNX", "UNL",
}) | CATALYTIC_METALS

AROMATIC_RES_ATOMS = {
    "PHE": {"CG", "CD1", "CD2", "CE1", "CE2", "CZ"},
    "TYR": {"CG", "CD1", "CD2", "CE1", "CE2", "CZ"},
    "TRP": {"CG", "CD1", "CD2", "CE2", "CE3", "CZ2", "CZ3", "CH2"},
    "HIS": {"CG", "CD2", "CE1"},
    "HID": {"CG", "CD2", "CE1"},
    "HIE": {"CG", "CD2", "CE1"},
    "HIP": {"CG", "CD2", "CE1"},
}


def _count_models(structure_path: Path) -> int:
    if structure_path.suffix.lower() in (".cif", ".mmcif"):
        st = gemmi.read_structure(str(structure_path))
        return max(1, len(st))
    count = 0
    for line in structure_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith("MODEL "):
            count += 1
    return max(1, count)


def _read_as_pdb_lines(structure_path: Path, model_index: int = 1) -> List[str]:
    """Read a PDB or mmCIF file and return lines for the requested 1-indexed MODEL."""
    if structure_path.suffix.lower() in (".cif", ".mmcif"):
        st = gemmi.read_structure(str(structure_path))
        if len(st) > 1:
            idx = max(0, min(len(st) - 1, model_index - 1))
            single = gemmi.Structure()
            single.name = st.name
            single.cell = st.cell
            single.spacegroup_hm = st.spacegroup_hm
            single.add_model(st[idx])
            return single.make_minimal_pdb().splitlines(keepends=True)
        return st.make_minimal_pdb().splitlines(keepends=True)

    all_lines = structure_path.read_text(encoding="utf-8", errors="replace").splitlines(keepends=True)
    has_models = any(ln.startswith("MODEL ") for ln in all_lines)
    if not has_models:
        return all_lines

    selected: List[str] = []
    cur_model = 0
    in_target = False
    for ln in all_lines:
        if ln.startswith("MODEL "):
            cur_model += 1
            in_target = (cur_model == model_index)
            continue
        if ln.startswith("ENDMDL"):
            if in_target:
                break
            in_target = False
            continue
        if in_target or cur_model == 0:
            selected.append(ln)
    if not any(ln.startswith("ATOM  ") for ln in selected):
        # Fallback to first model if requested index out of bounds
        return _read_as_pdb_lines(structure_path, model_index=1) if model_index != 1 else all_lines
    return selected


def inspect_structure_metadata(
    structure_path: str | Path,
    model_index: int = 1,
    fetch_ccd: bool = False,
) -> Dict[str, Any]:
    """Quickly inspect chains, NMR model count, catalytic metals/cofactors, waters, and ligands."""
    path = Path(structure_path)
    num_models = _count_models(path)
    lines = _read_as_pdb_lines(path, model_index=model_index)

    chains_order: List[str] = []
    chains_seen: Set[str] = set()
    metals_cofactors: Set[str] = set()
    water_keys: Set[Tuple[str, str]] = set()

    for line in lines:
        if line.startswith("ATOM  "):
            ch = line[21:22].strip() or "A"
            if ch not in chains_seen:
                chains_seen.add(ch)
                chains_order.append(ch)
        elif line.startswith("HETATM"):
            resname = line[17:20].strip().upper()
            ch = line[21:22].strip() or "A"
            resseq = line[22:26].strip()
            if resname in WATER_RESNAMES:
                water_keys.add((ch, resseq))
            elif resname in CATALYTIC_METALS or resname in COMMON_COFACTORS:
                metals_cofactors.add(resname)

    ligands = inspect_pdb_ligands(path, fetch_ccd=fetch_ccd, model_index=model_index)
    return {
        "chains": chains_order,
        "num_models": num_models,
        "metals_cofactors": sorted(metals_cofactors),
        "water_count": len(water_keys),
        "ligands": ligands,
    }


def inspect_pdb_ligands(
    structure_path: str | Path,
    fetch_ccd: bool = True,
    min_heavy_atoms: int = 6,
    model_index: int = 1,
    chains: Optional[Sequence[str]] = None,
) -> List[CoCrystalLigand]:
    """Detect non-solvent co-crystal small-molecule ligands in a PDB/mmCIF file."""
    path = Path(structure_path)
    lines = _read_as_pdb_lines(path, model_index=model_index)
    wanted_chains = {c.strip().upper() for c in chains} if chains else None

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
        chain_id = line[21:22].strip() or "A"
        if wanted_chains is not None and chain_id.upper() not in wanted_chains:
            continue
        atom_name = line[12:16].strip()
        elem = line[76:78].strip().upper() if len(line) >= 78 else ""
        if elem == "H":
            continue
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
            sanitized = False
            try:
                if ligand.smiles:
                    template = Chem.MolFromSmiles(ligand.smiles)
                    if template is not None:
                        raw_mol = AllChem.AssignBondOrdersFromTemplate(template, raw_mol)
                Chem.SanitizeMol(raw_mol)
                sanitized = True
            except Exception:
                # Fallback for slightly distorted crystal ligands (e.g. 2.8 A resolution): keep geometry without kekulize error
                raw_mol = Chem.MolFromPDBBlock("".join(lig_lines), removeHs=True, sanitize=False)

            if raw_mol is not None:
                raw_mol.SetProp("_Name", f"{ligand.resname}_{ligand.chain_id}{ligand.resseq}")
                sdf_path = output_dir / f"ref_ligand_{ligand.resname}_{ligand.chain_id}{ligand.resseq}.sdf"
                writer = Chem.SDWriter(str(sdf_path))
                if not sanitized:
                    writer.SetKekulize(False)
                writer.write(raw_mol)
                writer.close()
    except Exception:
        sdf_path = None

    return pdb_path, sdf_path


def _filter_protein_and_hetatms(
    lines: List[str],
    chains: Optional[Sequence[str]] = None,
    keep_waters: bool = False,
    keep_resnames: Optional[Set[str]] = None,
    water_center: Optional[Tuple[float, float, float]] = None,
    water_radius_a: Optional[float] = 5.5,
) -> Tuple[List[str], List[str], np.ndarray, List[str], int]:
    """Filter protein ATOM lines and preserved HETATM (metals/cofactors/waters) separately."""
    wanted_chains = {c.strip().upper() for c in chains} if chains else None
    keep_set = {r.upper() for r in (keep_resnames or set())}

    protein_lines: List[str] = []
    hetatm_lines: List[str] = []
    coords: List[List[float]] = []
    seen_keys: Set[Tuple[str, str, str, str]] = set()
    kept_het_resnames: Set[str] = set()
    kept_water_count = 0
    w_center_arr = np.asarray(water_center, dtype=float) if water_center is not None else None

    for line in lines:
        if line.startswith("TER"):
            ch = line[21:22].strip().upper() if len(line) >= 22 else ""
            if wanted_chains is None or not ch or ch in wanted_chains:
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
        chain_norm = chain_id.strip().upper() or "A"
        if wanted_chains is not None and chain_norm not in wanted_chains:
            continue
        resseq = line[22:27]
        is_water = resname in WATER_RESNAMES

        try:
            x = float(line[30:38])
            y = float(line[38:46])
            z = float(line[46:54])
        except ValueError:
            continue

        atom_key = (chain_id, resseq, resname, atom_name)
        if atom_key in seen_keys:
            continue

        clean_line = line[:16] + " " + line[17:]
        if not clean_line.endswith("\n"):
            clean_line += "\n"

        if line.startswith("HETATM"):
            if is_water:
                if not keep_waters:
                    continue
                if w_center_arr is not None and water_radius_a is not None:
                    if float(np.linalg.norm(np.array([x, y, z]) - w_center_arr)) > water_radius_a:
                        continue
                seen_keys.add(atom_key)
                hetatm_lines.append(clean_line)
                kept_water_count += 1
            elif resname in keep_set:
                seen_keys.add(atom_key)
                hetatm_lines.append(clean_line)
                kept_het_resnames.add(resname)
            continue

        if is_water:
            continue
        seen_keys.add(atom_key)
        protein_lines.append(clean_line)
        coords.append([x, y, z])

    center = np.mean(coords, axis=0) if coords else np.zeros(3)
    return protein_lines, hetatm_lines, center, sorted(kept_het_resnames), kept_water_count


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


def _append_hetatms_to_pdb(protein_pdb_lines: List[str], hetatm_lines: List[str]) -> List[str]:
    """Cleanly append preserved catalytic metals, cofactors, or waters before END."""
    if not hetatm_lines:
        return protein_pdb_lines
    body = [ln for ln in protein_pdb_lines if not ln.startswith("END")]
    return body + hetatm_lines + ["END\n"]


def pdb_to_receptor_pdbqt(receptor_pdb: Path, output_pdbqt: Path) -> Tuple[Path, int]:
    """Convert a protonated receptor PDB (with optional catalytic metals/cofactors/waters) into Vina PDBQT."""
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
            if resname in CATALYTIC_METALS:
                elem = resname
            else:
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
        elif elem in ("F", "CL", "BR", "I", "MG", "ZN", "FE", "CA", "MN", "CU", "CO", "NI"):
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
    chains: Optional[Sequence[str]] = None,
    model_index: int = 1,
    keep_metals: bool = True,
    keep_waters: bool = False,
    keep_resnames: Optional[Set[str]] = None,
    water_radius_a: Optional[float] = 5.5,
    box_padding_size: float = 22.0,
) -> PreparedReceptor:
    """Download (if PDB ID), filter chains/model/metals/waters, protonate at target pH, and export Vina PDBQT."""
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

    meta = inspect_structure_metadata(raw_path, model_index=model_index, fetch_ccd=False)
    avail_chains: List[str] = meta["chains"]
    num_models: int = meta["num_models"]
    avail_metals_cofactors: List[str] = meta["metals_cofactors"]
    total_water_count: int = meta["water_count"]

    sel_chains = [c.strip().upper() for c in chains if c.strip()] if chains else avail_chains
    raw_lines = _read_as_pdb_lines(raw_path, model_index=model_index)
    detected_ligands = inspect_pdb_ligands(
        raw_path, fetch_ccd=True, model_index=model_index, chains=sel_chains if chains else None
    )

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

    effective_keep: Set[str] = {r.upper() for r in (keep_resnames or set())}
    if keep_metals:
        effective_keep |= CATALYTIC_METALS

    protein_lines, hetatm_lines, protein_center, kept_het_names, kept_waters_n = _filter_protein_and_hetatms(
        raw_lines,
        chains=sel_chains if chains else None,
        keep_waters=keep_waters,
        keep_resnames=effective_keep,
        water_center=selected_lig.center if selected_lig is not None else None,
        water_radius_a=water_radius_a if selected_lig is not None else None,
    )
    if not protein_lines:
        raise ValueError(f"No protein ATOM records found in {raw_path} (chains={sel_chains})")

    try:
        protonated_lines, titratable_states = _openmm_protonate(protein_lines, ph=ph)
        backend = "openmm_pdbfixer_amber14"
    except Exception as exc:
        protonated_lines = protein_lines
        titratable_states = {}
        backend = f"clean_only_fallback ({type(exc).__name__})"

    final_pdb_lines = _append_hetatms_to_pdb(protonated_lines, hetatm_lines)

    tag_parts = [pdb_id.lower()]
    if chains:
        tag_parts.append("ch" + "".join(sel_chains))
    if num_models > 1:
        tag_parts.append(f"m{model_index}")
    stem = "_".join(tag_parts)

    receptor_pdb = out_dir / f"{stem}_receptor_pH{ph:.1f}.pdb"
    receptor_pdb.write_text("".join(final_pdb_lines), encoding="utf-8")

    total_h = sum(
        1
        for line in final_pdb_lines
        if line.startswith(("ATOM  ", "HETATM"))
        and (
            (len(line) >= 78 and line[76:78].strip().upper() == "H")
            or re.sub(r"[^A-Za-z]", "", line[12:16].strip())[:1].upper() == "H"
        )
    )

    receptor_pdbqt = out_dir / f"{stem}_receptor_pH{ph:.1f}.pdbqt"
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
        available_chains=avail_chains,
        selected_chains=sel_chains,
        num_models=num_models,
        selected_model=model_index,
        available_metals_cofactors=avail_metals_cofactors,
        kept_metals_cofactors=kept_het_names,
        water_count=total_water_count,
        kept_waters=keep_waters and kept_waters_n > 0,
        detected_ligands=detected_ligands,
        selected_ligand=selected_lig,
        reference_ligand_pdb_path=str(ref_pdb_path.resolve()) if ref_pdb_path else None,
        reference_ligand_sdf_path=str(ref_sdf_path.resolve()) if ref_sdf_path else None,
        suggested_box=DockingBox(
            center=box_center,
            size=(box_padding_size, box_padding_size, box_padding_size),
        ),
    )
