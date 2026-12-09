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
