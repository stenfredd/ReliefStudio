import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from relief.adaptive import Partition, refine
from relief.bake import sharp_texels
from relief.creases import align, changed_edges
from relief.mesh import analyze, cross_faces, unit
from scripts.compare_scales import square
from scripts.crease_synthetic import experiment, triangle


def ridge(ids, bary):
    v = np.sign(bary[:, 1] - bary[:, 2])
    return unit(np.column_stack([v, -v, np.ones(len(ids))])), np.tile(
        [0.0, 0.0, 1.0], (len(ids), 1)
    )


def test_exact_and_offset_ridges():
    old, new = experiment()
    assert old["triangles"] == new["triangles"] == 1024
    assert new["flipped"] == 16
    assert new["rmse_relative"] < 1e-5 < old["rmse_relative"]
    assert new["crease_p95"] < 0.001 and old["crease_p95"] > 30
    assert new["all_ge20"] == 0
    for settings in ({"offset": 0.007}, {"slope": 0.68}):
        before, after = experiment(**settings)
        assert after["rmse_relative"] < before["rmse_relative"]
        assert after["all_ge20"] < before["all_ge20"]


def test_already_aligned_and_shallow_unchanged():
    for settings in ({"height": 0.1}, {"slope": -1.0, "offset": 0.375 / np.sqrt(2)}):
        before, after = experiment(**settings)
        assert after["flipped"] == 0
        assert after["rmse_relative"] == before["rmse_relative"]


def test_flipped_pair_coordinates_at_vertices_and_diagonals():
    mesh, part = triangle(1)
    result, aligned, stats = align(mesh, part, ridge, 25)
    assert stats["flipped"] == 1
    assert np.all(cross_faces(result.p, result.faces)[:, 2] > 0)
    assert np.array_equal(result.p, mesh.p)
    assert np.array_equal(result.uv, mesh.uv)
    changes = changed_edges(mesh.export(mesh.p), result.export(result.p))
    assert len(changes["added"]) == len(changes["removed"]) == 1
    np.testing.assert_array_equal(
        sorted(np.reshape(changes["added"], (2, 2)).tolist()), [[0.0, 0.0], [0.5, 0.5]]
    )
    u, v = np.indices((17, 17)).reshape(2, -1) / 16
    bary = np.column_stack([1 - u - v, u, v])
    bary = bary[bary[:, 0] >= 0]
    for current in (part, aligned):
        ids, local = current.coordinates(np.zeros(len(bary), int), bary)
        assert local.min() >= -1e-12
        np.testing.assert_allclose(
            np.einsum("ij,ijk->ik", local, current.corners[ids]), bary, atol=1e-12
        )
    with pytest.raises(ValueError, match="matching"):
        changed_edges(mesh.export(mesh.p), square(0).export(square(0).p))


@pytest.mark.parametrize("uniform", [True, False])
def test_parent_edges_and_mirrored_uv_are_preserved(uniform):
    base = square(0)
    # The two sides of the diagonal share positions but have separate UV charts.
    base.link = base.f.ravel().copy()
    base.uv = base.uv[base.link]
    base.uv *= 0.4
    base.uv[3:] = base.uv[3:, ::-1] + [0.6, 0]
    base.f = np.arange(6).reshape(2, 3)
    if uniform:
        mesh = base
        for _ in range(4):
            mesh = mesh.split()
        part = Partition.uniform(2, 4)
    else:
        mesh, part, _ = refine(base, 500, ridge)
    result, changed, stats = align(mesh, part, ridge, 25)
    assert stats["flipped"] > 0
    assert np.array_equal(changed.parent, part.parent)
    assert np.array_equal(mesh.link, result.link)

    def topology(a):
        return analyze(a.export(a.p)).report

    before, after = topology(mesh), topology(result)
    assert before["geometric"] == after["geometric"]
    assert before["seam_edges"] == after["seam_edges"] > 0
    source = base.p[base.faces[changed.parent]]
    np.testing.assert_allclose(
        changed.corners @ source, result.p[result.faces], atol=1e-12
    )
    rng = np.random.default_rng(42)
    ids = rng.integers(2, size=20000)
    bary = rng.dirichlet([1, 1, 1], size=len(ids))
    f, b = changed.coordinates(ids, bary)
    assert np.array_equal(changed.parent[f], ids)
    np.testing.assert_allclose(
        np.einsum("ij,ijk->ik", b, changed.corners[f]), bary, atol=1e-12
    )
    assert (b >= -1e-12).all()


def test_no_original_edge_changes():
    mesh = square(0)
    for angle in [0, 180, np.nan]:
        with pytest.raises(ValueError, match="angle"):
            align(mesh, Partition.initial(2), ridge, angle)
    result, _, stats = align(mesh, Partition.initial(2), ridge, 25)
    assert stats["internal_edges"] == stats["flipped"] == stats["source_faces"] == 0
    assert result is mesh


def test_sharp_mask_excludes_chart_edges_and_holes():
    ids = np.array([[0, 0, 1, -1], [0, 0, 1, 1]])
    field = np.zeros(ids.shape + (3,))
    field[:, :, 2] = 1
    field[0, 0] = field[0, 2] = field[1, 2] = field[1, 3] = [1, 0, 0]
    expected = np.array([[1, 1, 0, 0], [1, 0, 0, 0]], bool)
    np.testing.assert_array_equal(sharp_texels(ids, field), expected)
    np.testing.assert_array_equal(sharp_texels(ids.T, field.swapaxes(0, 1)), expected.T)


@pytest.mark.skipif(not Path("models/cacodemon.glb").exists(), reason="local model")
@pytest.mark.parametrize(
    "subdivision", [["--level", "2"], ["--budget", "6000", "--auto-focus"]]
)
def test_crease_cli(tmp_path, subdivision):
    out = tmp_path / "crease"
    cmd = [
        sys.executable,
        "-m",
        "relief",
        "normals",
        "models/cacodemon.glb",
        "--seed",
        "2500",
        *subdivision,
        "--crease-angle",
        "12",
        "--samples",
        "500",
        "--pin-folds",
        "--out",
        out,
    ]
    subprocess.run(cmd, check=True)
    report = json.loads((out / "report.json").read_text())
    assert report["creases"]["flipped"] > 0
    assert report["integrity"]["inverted"] == report["integrity"]["collapsed"] == 0
    assert report["seam_check"]["max_gap"] < 1e-10
