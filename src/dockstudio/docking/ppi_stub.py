"""Phase 3 extension stub for Protein-Protein Docking (HADDOCK3 / LightDock / Boltz-2)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional


@dataclass
class PPIDockingConfig:
    receptor_pdb: str
    partner_pdb: str
    backend: str = "boltz2"  # Options: "boltz2", "haddock3", "lightdock"
    interface_residues_a: Optional[List[int]] = None
    interface_residues_b: Optional[List[int]] = None


class PPIDockingEngineStub:
    """Placeholder interface showing how Phase 3 PPI engines plug into DockStudio."""

    supported_backends = ("boltz2", "haddock3", "lightdock")

    def run(self, config: PPIDockingConfig) -> None:
        raise NotImplementedError(
            f"PPI backend '{config.backend}' is scheduled for Phase 3. "
            "Use receptor_pH7.4.pdb and partner_pH7.4.pdb produced by dockstudio.pdb.prepare."
        )
