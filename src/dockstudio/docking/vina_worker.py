"""Subprocess worker for AutoDock Vina supporting rigid, flexible side-chain, and AutoDock4Zn-style metal coordination."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

from vina import Vina

from dockstudio.docking.metal_maps import (
    augment_vina_maps_for_metals,
    detect_metal_coordination_sites,
)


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
    parser.add_argument("--sf", default="vina", choices=["vina", "vinardo"])
    parser.add_argument("--metal-coord", action="store_true")
    parser.add_argument("--maps-prefix", default=None)
    parser.add_argument("--out-pdbqt", required=True)
    parser.add_argument("--out-meta", required=True)
    args = parser.parse_args()

    print("DOCKSTUDIO_STAGE:MAPS", flush=True)
    if args.maps_prefix:
        v = Vina(sf_name=args.sf, cpu=args.cpu, seed=args.seed, verbosity=1)
        if args.flex:
            v.set_receptor(flex_pdbqt_filename=args.flex)
        v.load_maps(map_prefix_filename=args.maps_prefix)
        v.set_ligand_from_file(args.ligand)

        print("DOCKSTUDIO_STAGE:SEARCH", flush=True)
        v.dock(exhaustiveness=args.exhaustiveness, n_poses=args.n_poses)

        print("\nDOCKSTUDIO_STAGE:WRITE", flush=True)
        energies = v.energies(n_poses=args.n_poses)
        v.write_poses(args.out_pdbqt, n_poses=args.n_poses, overwrite=True)
    else:
        metal_sites = (
            detect_metal_coordination_sites(args.receptor, box_center=args.center, box_size=args.box_size)
            if args.metal_coord
            else []
        )

        if metal_sites:
            with tempfile.TemporaryDirectory() as td:
                prefix = str(Path(td) / "metal_rec")
                v_init = Vina(sf_name=args.sf, cpu=args.cpu, seed=args.seed, verbosity=0)
                if args.flex:
                    v_init.set_receptor(args.receptor, args.flex)
                else:
                    v_init.set_receptor(args.receptor)
                v_init.set_ligand_from_file(args.ligand)
                v_init.compute_vina_maps(center=args.center, box_size=args.box_size, force_even_voxels=True)
                v_init.write_maps(map_prefix_filename=prefix, overwrite=True)
                augment_vina_maps_for_metals(prefix, metal_sites)

                v = Vina(sf_name=args.sf, cpu=args.cpu, seed=args.seed, verbosity=1)
                if args.flex:
                    v.set_receptor(flex_pdbqt_filename=args.flex)
                v.load_maps(map_prefix_filename=prefix)
                v.set_ligand_from_file(args.ligand)

                print("DOCKSTUDIO_STAGE:SEARCH", flush=True)
                v.dock(exhaustiveness=args.exhaustiveness, n_poses=args.n_poses)

                print("\nDOCKSTUDIO_STAGE:WRITE", flush=True)
                energies = v.energies(n_poses=args.n_poses)
                v.write_poses(args.out_pdbqt, n_poses=args.n_poses, overwrite=True)
        else:
            v = Vina(sf_name=args.sf, cpu=args.cpu, seed=args.seed, verbosity=1)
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
