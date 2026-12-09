"""External PPI / Co-folding backend extension slot (native rigid PPI is in dockstudio.ppi)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional


@dataclass
class PPIDockingConfig:
    receptor_pdb: str
    partner_pdb: str
    backend: str = "boltz2"  # External backends: "boltz2", "haddock3", "lightdock"
    interface_residues_a: Optional[List[int]] = None
    interface_residues_b: Optional[List[int]] = None


class PPIDockingEngineStub:
    """Extension hook for external GPU/CLI PPI backends (use dockstudio.ppi.PPIDockingEngine for local CPU)."""

    supported_backends = ("boltz2", "haddock3", "lightdock")

    def run(self, config: PPIDockingConfig) -> None:
        raise NotImplementedError(
            f"External backend '{config.backend}' is not configured yet. "
            "Use dockstudio.ppi.PPIDockingEngine or dockstudio.protac.PROTACDockingPipeline for local CPU docking."
        )
