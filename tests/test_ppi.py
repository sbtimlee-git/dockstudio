"""Fast unit tests for DockStudio Step A PPI scoring and constrained sampling."""

from pathlib import Path
import numpy as np

from dockstudio.ppi import (
    ExitVectorConstraint,
    PPIDockingEngine,
    evaluate_ppi_interface,
    load_protein_structure,
)


def _write_mini_helix(path: Path, chain: str, offset: tuple[float, float, float]) -> Path:
    """Create a small 12-residue synthetic helix with polar, charged, and hydrophobic atoms."""
    ox, oy, oz = offset
    res_cycle = [
        ("ARG", "NH1", "N"),
        ("ASP", "OD1", "O"),
        ("LEU", "CD1", "C"),
        ("GLU", "OE1", "O"),
        ("LYS", "NZ", "N"),
        ("VAL", "CG1", "C"),
    ]
    lines = []
    serial = 0
    for i in range(12):
        rname, side_atom, side_el = res_cycle[i % len(res_cycle)]
        z = oz + i * 1.5
        ang = i * 1.745
        cx, cy = ox + 2.3 * np.cos(ang), oy + 2.3 * np.sin(ang)
        sx, sy = ox + 4.0 * np.cos(ang), oy + 4.0 * np.sin(ang)
        for aname, el, x, y, zz in [
            ("N", "N", cx - 0.6, cy, z - 0.4),
            ("CA", "C", cx, cy, z),
            ("C", "C", cx + 0.6, cy, z + 0.4),
            ("O", "O", cx + 1.2, cy + 0.3, z + 0.4),
            (side_atom, side_el, sx, sy, z),
        ]:
            serial += 1
            lines.append(
                f"ATOM  {serial:5d}  {aname:<3s} {rname:>3s} {chain}{i + 1:4d}    "
                f"{x:8.3f}{y:8.3f}{zz:8.3f}  1.00  0.00          {el:>2s}\n"
            )
    lines.append("END\n")
    path.write_text("".join(lines), encoding="utf-8")
    return path


def test_ppi_scorer_and_constrained_sampler(tmp_path: Path) -> None:
    pdb_a = _write_mini_helix(tmp_path / "protA.pdb", "A", (0.0, 0.0, 0.0))
    pdb_b = _write_mini_helix(tmp_path / "protB.pdb", "B", (11.0, 0.0, 0.0))

    pa = load_protein_structure(pdb_a)
    pb = load_protein_structure(pdb_b)
    metrics = evaluate_ppi_interface(pa, pb)
    assert metrics.clash_count == 0
    assert metrics.approx_bsa_a2 >= 0.0

    constraint = ExitVectorConstraint(
        anchor_a=(4.5, 0.0, 8.0),
        anchor_b=(6.5, 0.0, 8.0),
        min_linker_dist_a=4.0,
        max_linker_dist_a=12.0,
    )
    engine = PPIDockingEngine()
    res = engine.dock(
        protein_a_pdb=pdb_a,
        protein_b_pdb=pdb_b,
        output_dir=tmp_path / "out",
        constraint=constraint,
        n_samples=300,
        n_refine=8,
        n_poses=3,
        seed=7,
    )
    assert res.constrained is True
    assert len(res.poses) >= 1
    top = res.poses[0]
    assert top.complex_pdb_path and Path(top.complex_pdb_path).exists()
    assert top.metrics.exit_distance_a is not None
    assert 4.0 <= top.metrics.exit_distance_a <= 12.0


def test_unconstrained_ppi_and_ligand_b_export(tmp_path: Path) -> None:
    from rdkit import Chem
    from rdkit.Chem import AllChem
    from rdkit.Geometry import Point3D

    pdb_a = _write_mini_helix(tmp_path / "protA.pdb", "A", (0.0, 0.0, 0.0))
    pdb_b = _write_mini_helix(tmp_path / "protB.pdb", "B", (15.0, 0.0, 0.0))

    lig_b = Chem.AddHs(Chem.MolFromSmiles("c1ccccc1"))
    AllChem.EmbedMolecule(lig_b, AllChem.ETKDGv3())
    conf = lig_b.GetConformer()
    for i in range(lig_b.GetNumAtoms()):
        p = conf.GetAtomPosition(i)
        conf.SetAtomPosition(i, Point3D(p.x + 15.0, p.y, p.z + 6.0))
    lig_b_sdf = tmp_path / "ligB.sdf"
    w = Chem.SDWriter(str(lig_b_sdf))
    w.write(lig_b)
    w.close()

    engine = PPIDockingEngine()
    res = engine.dock(
        protein_a_pdb=pdb_a,
        protein_b_pdb=pdb_b,
        output_dir=tmp_path / "out_free",
        warhead_b_sdf=lig_b_sdf,
        constraint=None,
        n_samples=250,
        n_refine=5,
        n_poses=2,
        seed=11,
    )
    assert res.constrained is False
    assert len(res.poses) >= 1
    top = res.poses[0]
    assert top.complex_pdb_path and Path(top.complex_pdb_path).exists()
    assert top.transformed_ligand_b_sdf_path and Path(top.transformed_ligand_b_sdf_path).exists()

