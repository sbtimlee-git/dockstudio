"""Subprocess worker for AutoDock Vina supporting rigid and flexible side-chain docking with real-time progress."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from vina import Vina


def main() -> int:
    parser = argparse.ArgumentParser(description="Internal AutoDock Vina worker.")
    parser.add_argument("--receptor", required=True)
    parser.add_argument("--flex", default=None)
    parser.add_argument("--ligand", required=True)
    parser.add_argument("--center", nargs=3, type=float, required=True)
    parser.add_argument("--box-size", nargs=3, type=float, required=True)
    parser.add_argument("--exhaustiveness", type=int, default=8)
    parser.add_argument("--n-poses", type=int, default=9)
    parser.add_argument("--cpu", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-pdbqt", required=True)
    parser.add_argument("--out-meta", required=True)
    args = parser.parse_args()

    print("DOCKSTUDIO_STAGE:MAPS", flush=True)
    v = Vina(sf_name="vina", cpu=args.cpu, seed=args.seed, verbosity=1)
    if args.flex:
        v.set_receptor(args.receptor, args.flex)
    else:
        v.set_receptor(args.receptor)
    v.set_ligand_from_file(args.ligand)
    v.compute_vina_maps(center=args.center, box_size=args.box_size)

    print("DOCKSTUDIO_STAGE:SEARCH", flush=True)
    v.dock(exhaustiveness=args.exhaustiveness, n_poses=args.n_poses)

    print("\nDOCKSTUDIO_STAGE:WRITE", flush=True)
    energies = v.energies(n_poses=args.n_poses)
    v.write_poses(args.out_pdbqt, n_poses=args.n_poses, overwrite=True)

    Path(args.out_meta).write_text(
        json.dumps({"energies": [[float(x) for x in row] for row in energies]}),
        encoding="utf-8",
    )
    print("DOCKSTUDIO_STAGE:DONE", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
