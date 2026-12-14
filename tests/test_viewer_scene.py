"""Scene data for the 3D viewer, from a hand-built pocket."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from rdkit import Chem

from opendenovo.scoring.sbdd import pose_key
from opendenovo.service.viewer import (
    SceneUnavailable,
    build_scene,
    find_receptor,
    save_interactive_html,
    viewer_html,
)
from test_interactions import _away, _hexagon, _ligand, _ring_plane

SMILES = "[O-]C(=O)c1ccccc1"
RING = ("CG", "CD1", "CD2", "CE1", "CE2", "CZ")


def _pdb_line(serial: int, name: str, resname: str, num: int, xyz: np.ndarray) -> str:
    return (
        f"ATOM  {serial:5d} {name:<4s} {resname:>3s} A{num:4d}    "
        f"{xyz[0]:8.3f}{xyz[1]:8.3f}{xyz[2]:8.3f}  1.00  0.00          {name[0]:>2s}"
    )


@pytest.fixture()
def run_with_pose(tmp_path: Path) -> tuple[Path, Path]:
    """A folder with a receptor, a co-crystal ligand and one docked pose."""
    ligand = _ligand(SMILES)
    carboxylate = next(
        a.GetIdx() for a in ligand.GetAtoms() if a.GetFormalCharge() == -1
    )
    centre, normal = _ring_plane(ligand)
    lines, serial = [], 1
    for name, resname, num, xyz in (
        [("NZ", "LYS", 30, _away(ligand, carboxylate, 3.0))]
        + [
            (n, "PHE", 7, p)
            for n, p in zip(RING, _hexagon(centre - normal * 3.8, normal), strict=True)
        ]
        + [("GLY_far", "GLY", 99, centre + 40.0)]
    ):
        lines.append(
            _pdb_line(serial, name.replace("GLY_far", "CA"), resname, num, xyz)
        )
        serial += 1
    folder = tmp_path / "run"
    (folder / "docked_poses").mkdir(parents=True)
    (folder / "target").mkdir()
    receptor = folder / "target" / "receptor.pdb"
    receptor.write_text("\n".join(lines) + "\nEND\n", encoding="utf-8")
    ghost = Chem.AddHs(Chem.MolFromSmiles("c1ccccc1O"))
    from rdkit.Chem import AllChem

    AllChem.EmbedMolecule(ghost, randomSeed=1)
    reference = folder / "target" / "reference.sdf"
    with Chem.SDWriter(str(reference)) as writer:
        writer.write(ghost)
    ligand.SetProp("minimizedAffinity", "-7.25")
    with Chem.SDWriter(
        str(folder / "docked_poses" / f"{pose_key(SMILES)}.sdf")
    ) as writer:
        writer.write(ligand)
    (folder / "campaign.json").write_text(
        json.dumps(
            {"target": {"receptor_pdb": str(receptor), "reference_sdf": str(reference)}}
        ),
        encoding="utf-8",
    )
    return folder, receptor


def test_scene_has_the_protein_pose_cocrystal_and_interactions(
    run_with_pose: tuple[Path, Path],
) -> None:
    folder, receptor = run_with_pose
    assert find_receptor(folder) == receptor
    scene = build_scene(folder, SMILES)
    assert scene["receptor_format"] == "pdb" and "LYS" in scene["receptor"]
    assert "M  END" in scene["ligand"] and "M  END" in scene["cocrystal"]
    assert scene["energy"] == pytest.approx(-7.25)
    kinds = {i["kind"] for i in scene["interactions"]}
    assert {"salt_bridge", "pi_stack"} <= kinds
    assert scene["summary"]["salt_bridge"] == 1 and scene["summary"]["pi_stack"] == 1
    assert ["A", 30, "LYS"] in scene["pocket"] and ["A", 99, "GLY"] not in scene[
        "pocket"
    ]
    json.dumps(scene)  # Everything is plain data.


def test_scene_explains_what_is_missing(
    tmp_path: Path, run_with_pose: tuple[Path, Path]
) -> None:
    with pytest.raises(SceneUnavailable, match="no protein"):
        build_scene(tmp_path, SMILES)
    folder, _ = run_with_pose
    with pytest.raises(SceneUnavailable, match="pose"):
        build_scene(folder, "CCO")


def test_explicit_pose_path_wins_and_pdbqt_receptors_are_accepted(
    run_with_pose: tuple[Path, Path],
) -> None:
    folder, receptor = run_with_pose
    pose = next((folder / "docked_poses").iterdir())
    moved = folder / "elsewhere.sdf"
    moved.write_bytes(pose.read_bytes())
    pose.unlink()
    assert build_scene(folder, SMILES, pose_path=moved)["energy"] == pytest.approx(
        -7.25
    )
    (folder / "target" / "receptor.pdbqt").write_text(
        receptor.read_text(), encoding="utf-8"
    )
    manifest = json.loads((folder / "campaign.json").read_text())
    manifest["target"] = {"receptor_pdbqt": str(folder / "target" / "receptor.pdbqt")}
    (folder / "campaign.json").write_text(json.dumps(manifest), encoding="utf-8")
    assert build_scene(folder, SMILES, pose_path=moved)["receptor_format"] == "pdbqt"


def test_viewer_pages_load_the_library_or_carry_it(
    run_with_pose: tuple[Path, Path], tmp_path: Path
) -> None:
    scene = build_scene(*[run_with_pose[0]], SMILES)
    linked = viewer_html(scene)
    assert '<script src="3Dmol-min.js">' in linked and "setScene(" in linked
    assert "</script></script>" not in linked
    empty = viewer_html(None)
    assert "setScene({" not in empty and "window.setScene" in empty
    page = save_interactive_html(scene, tmp_path / "out" / "pose.html")
    text = page.read_text(encoding="utf-8")
    assert (
        "3dmol v3" in text.lower()
        and 'src="3Dmol-min.js"' not in text
        and "setScene(" in text
    )


def test_interaction_frequency_figure_counts_residues_over_the_top_poses(
    run_with_pose: tuple[Path, Path],
) -> None:
    from opendenovo.service.figures import (
        RunData,
        figure_catalogue,
        make_figure,
        render_png,
    )

    folder, _ = run_with_pose
    row = {"canonical_smiles": SMILES, "passed_all": True, "raw_score": 1.0}
    data = RunData(folder=folder, hits=[dict(row) for _ in range(4)])
    status = {spec.id: why for spec, why in figure_catalogue(data)}
    assert status["interaction_frequency"] is None
    png = render_png(make_figure("interaction_frequency", data), dpi=60)
    assert png.startswith(b"\x89PNG")

    bare = RunData(folder=folder.parent / "nowhere", hits=[dict(row)])
    assert "docked" in (
        dict((s.id, w) for s, w in figure_catalogue(bare))["interaction_frequency"]
        or ""
    )
