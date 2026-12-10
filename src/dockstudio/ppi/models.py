"""Pydantic data models for Protein-Protein Interaction (PPI) & PROTAC constrained docking."""

from __future__ import annotations

from typing import List, Optional, Tuple
from pydantic import BaseModel, Field


class ExitVectorConstraint(BaseModel):
    """PROTAC warhead exit-atom distance and orientation constraint bridging Protein A and Protein B."""

    anchor_a: Tuple[float, float, float]
    anchor_b: Tuple[float, float, float]
    vector_a: Optional[Tuple[float, float, float]] = None
    vector_b: Optional[Tuple[float, float, float]] = None
    min_linker_dist_a: float = 3.5
    max_linker_dist_a: float = 16.0
    preferred_linker_dist_a: Optional[float] = None


class PPIContact(BaseModel):
    chain_a: str
    resname_a: str
    resseq_a: str
    atom_a: str
    xyz_a: Tuple[float, float, float]
    chain_b: str
    resname_b: str
    resseq_b: str
    atom_b: str
    xyz_b: Tuple[float, float, float]
    distance_a: float
    interaction_type: str

    @property
    def pair_label(self) -> str:
        return f"{self.chain_a}:{self.resname_a}{self.resseq_a} — {self.chain_b}:{self.resname_b}{self.resseq_b}"


class PPIInterfaceMetrics(BaseModel):
    ppi_score: float
    clash_count: int = 0
    soft_clash_count: int = 0
    hbond_count: int = 0
    salt_bridge_count: int = 0
    hydrophobic_contact_count: int = 0
    approx_bsa_a2: float = 0.0
    exit_distance_a: Optional[float] = None
    interface_residues_a: List[str] = Field(default_factory=list)
    interface_residues_b: List[str] = Field(default_factory=list)
    contacts: List[PPIContact] = Field(default_factory=list)


class PPIDockingPose(BaseModel):
    rank: int
    rotation_quat: Tuple[float, float, float, float]  # (x, y, z, w) SciPy convention
    translation: Tuple[float, float, float]
    metrics: PPIInterfaceMetrics
    complex_pdb_path: Optional[str] = None
    transformed_ligand_b_sdf_path: Optional[str] = None
    l_rmsd_a: Optional[float] = None  # Mobile-protein Ca RMSD vs reference (CAPRI L-RMSD)
    cluster_size: int = 1
    interface_refined: bool = False
    clashes_before_refine: Optional[int] = None
    energy_delta_kcal_mol: Optional[float] = None


class PPIDockingResult(BaseModel):
    engine: str = "dockstudio_ppi_rigid"
    protein_a_pdb: str
    protein_b_pdb: str
    constrained: bool = False
    n_sampled: int = 0
    n_clash_free: int = 0
    elapsed_seconds: float = 0.0
    poses: List[PPIDockingPose] = Field(default_factory=list)
