"""Core data models shared across PDB search, preparation, docking, PPI, and MD modules."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple
from pydantic import BaseModel, Field


class PDBHit(BaseModel):
    pdb_id: str
    title: str = ""
    resolution: Optional[float] = None
    experimental_method: str = ""
    release_date: str = ""
    ligands: List[str] = Field(default_factory=list)


class CoCrystalLigand(BaseModel):
    resname: str
    chain_id: str
    resseq: str
    num_atoms: int
    center: Tuple[float, float, float]
    smiles: Optional[str] = None
    name: Optional[str] = None


class DockingBox(BaseModel):
    center: Tuple[float, float, float]
    size: Tuple[float, float, float] = (20.0, 20.0, 20.0)


class PreparedReceptor(BaseModel):
    pdb_id: str
    raw_path: str
    receptor_pdb_path: str
    receptor_pdbqt_path: str
    ph: float = 7.4
    backend: str
    total_hydrogens: int = 0
    polar_hd_donors: int = 0
    titratable_states: Dict[str, int] = Field(default_factory=dict)
    available_chains: List[str] = Field(default_factory=list)
    selected_chains: List[str] = Field(default_factory=list)
    num_models: int = 1
    selected_model: int = 1
    available_metals_cofactors: List[str] = Field(default_factory=list)
    kept_metals_cofactors: List[str] = Field(default_factory=list)
    water_count: int = 0
    kept_waters: bool = False
    detected_ligands: List[CoCrystalLigand] = Field(default_factory=list)
    selected_ligand: Optional[CoCrystalLigand] = None
    reference_ligand_pdb_path: Optional[str] = None
    reference_ligand_sdf_path: Optional[str] = None
    suggested_box: DockingBox


class PreparedLigand(BaseModel):
    name: str
    smiles: str
    input_smiles: Optional[str] = None
    sdf_path: str
    pdbqt_path: str
    num_heavy_atoms: int
    num_rotatable_bonds: int = 0
    net_charge: int = 0
    ph: float = 7.4
    ph_protonated: bool = False
    microstate_candidates: List[Dict[str, object]] = Field(default_factory=list)


class DockingPose(BaseModel):
    rank: int
    affinity_kcal_mol: float
    inter_kcal_mol: Optional[float] = None
    intra_kcal_mol: Optional[float] = None
    rmsd_lb: float = 0.0
    rmsd_ub: float = 0.0
    rmsd_to_reference: Optional[float] = None


class DockingResult(BaseModel):
    engine: str
    receptor_pdb_path: str
    docked_sdf_path: str
    docked_pdbqt_path: str
    box: DockingBox
    poses: List[DockingPose] = Field(default_factory=list)
    elapsed_seconds: float = 0.0
    flexible_residues: List[str] = Field(default_factory=list)
    flex_receptor_pdb_path: Optional[str] = None
    metal_coordination_active: bool = False
    metal_coordination_info: List[Dict[str, object]] = Field(default_factory=list)
    ensemble_summary: Optional[List[Dict[str, object]]] = None
    multi_pocket_summary: Optional[List[Dict[str, object]]] = None
