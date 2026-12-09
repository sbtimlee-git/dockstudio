"""Abstract base class for pluggable docking backends (Vina, PPI, AI Co-folding)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Callable, Optional

from dockstudio.core.models import (
    DockingBox,
    DockingResult,
    PreparedLigand,
    PreparedReceptor,
)

ProgressCallback = Callable[[float, str], None]


class DockingEngine(ABC):
    """Common interface so Vina, smina/gnina, PPI, and Boltz-2 backends can be swapped cleanly."""

    name: str = "base"

    @abstractmethod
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
        progress_callback: Optional[ProgressCallback] = None,
    ) -> DockingResult:
        """Run docking and return standardized DockingResult with MD-ready SDF poses."""
        raise NotImplementedError
