"""Pydantic data models for PROTAC Linker Bridging and Ternary Complex Docking."""

from __future__ import annotations

from typing import List, Optional, Tuple
from pydantic import BaseModel, Field

from dockstudio.ppi.models import PPIInterfaceMetrics


class LinkerPreset(BaseModel):
    name: str
    description: str
    smiles: str  # Contains [*:1] (attaches to POI warhead) and [*:2] (attaches to E3 warhead)
    min_span_a: float
    max_span_a: float


class TernaryComplexPose(BaseModel):
    rank: int
    ppi_rank: int
    ternary_score: float
    ppi_metrics: PPIInterfaceMetrics
    rotation_quat: Tuple[float, float, float, float]
    translation: Tuple[float, float, float]
    linker_fitted: bool = False
    warhead_a_rmsd_a: Optional[float] = None
    warhead_b_rmsd_a: Optional[float] = None
    linker_clashes: int = 0
    linker_strain_kcal_mol: Optional[float] = None
    complex_pdb_path: Optional[str] = None
    protac_sdf_path: Optional[str] = None
    warhead_b_transformed_sdf_path: Optional[str] = None
    l_rmsd_a: Optional[float] = None
    protac_rmsd_a: Optional[float] = None
    interface_refined: bool = False
    clashes_before_refine: Optional[int] = None
    energy_delta_kcal_mol: Optional[float] = None


class TernaryDockingResult(BaseModel):
    poi_pdb: str
    e3_pdb: str
    warhead_a_sdf: str
    warhead_b_sdf: str
    protac_smiles: str
    n_ppi_sampled: int = 0
    n_ppi_clusters: int = 0
    elapsed_seconds: float = 0.0
    poses: List[TernaryComplexPose] = Field(default_factory=list)


class LinkerScreeningItem(BaseModel):
    rank: int = 0
    linker_name: str
    linker_smiles: str
    min_span_a: float = 0.0
    max_span_a: float = 0.0
    protac_smiles: str = ""
    status: str = "ok"  # "ok" | "no_fit" | "error"
    best_ternary_score: Optional[float] = None
    best_ppi_score: Optional[float] = None
    best_linker_strain_kcal_mol: Optional[float] = None
    best_linker_clashes: Optional[int] = None
    best_exit_dist_a: Optional[float] = None
    n_fitted_poses: int = 0
    elapsed_seconds: float = 0.0
    error: Optional[str] = None
    result: Optional[TernaryDockingResult] = None


class LinkerScreeningResult(BaseModel):
    poi_pdb: str
    e3_pdb: str
    warhead_a_sdf: str
    warhead_b_sdf: str
    n_ppi_sampled: int = 0
    n_ppi_clusters: int = 0
    elapsed_seconds: float = 0.0
    items: List[LinkerScreeningItem] = Field(default_factory=list)
