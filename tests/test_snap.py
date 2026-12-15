import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from relief.adaptive import Partition, refine
from relief.creases import align, signed_area
from relief.mesh import unit
from relief.snap import snap, uv_area
from scripts.compare_scales import square
from scripts.crease_synthetic import experiment


@pytest.mark.parametrize("params", [{"offset": 0.007}, {"slope": 0.68}])
def test_shifted_and_oblique_folds(params):
    _, before, after = experiment(**params, relocate=True)
    assert before["triangles"] == after["triangles"] == 1024
    assert 0 < after["moved"] < 32
    assert after["rmse_relative"] < 0.4 * before["rmse_relative"]
    assert after["crease_p95"] < 12 < before["crease_p95"]
    assert after["all_ge20"] < 0.1 * before["all_ge20"]


def test_centered_fold_unchanged():
    _, before, after = experiment(relocate=True)
    assert after["moved"] == 0
    assert after["rmse_relative"] == before["rmse_relative"]


def ridge(ids, bary):
    assert bary.min() >= -1e-12
    a = np.sign(bary[:, 1] - 0.71 * bary[:, 2] - 0.013)
    return unit(np.column_stack([a, -a, np.ones(len(ids))])), np.tile(
        [0.0, 0.0, 1.0], (len(ids), 1)
    )


@pytest.mark.parametrize("adaptive", [False, True])
def test_snap_coordinates_and_mirrored_uv(adaptive):
    base = square(0)
    base.link = base.f.ravel().copy()
    base.uv = base.uv[base.link] * 0.4
    base.uv[3:] = base.uv[3:, ::-1] + [0.6, 0]
    base.f = np.arange(6).reshape(2, 3)
    base.n = unit(base.n + base.p / 4)
    base.t = np.column_stack([np.ones(6), base.uv, [1, 1, 1, -1, -1, -1]])
    if adaptive:
        mesh, part, _ = refine(base, 768, ridge)
    else:
        mesh = base
        for _ in range(4):
            mesh = mesh.split()
        mesh.n = unit(mesh.n)
        part = Partition.uniform(2, 4)
    mesh, part, _ = align(mesh, part, ridge, 25)
    result, current, stats = snap(base, mesh, part, ridge, 25)
    assert stats["source_faces"] == 2 and stats["moved"] > 0
    assert stats["max_altitude_fraction"] <= 0.45 + 1e-12
    np.testing.assert_array_equal(result.f, mesh.f)
    np.testing.assert_array_equal(result.link, mesh.link)
    boundary = (part.corners == 0).any(axis=2)
    for old, new in ((mesh.uv, result.uv), (mesh.t, result.t)):
        np.testing.assert_array_equal(old[mesh.f[boundary]], new[mesh.f[boundary]])
    np.testing.assert_array_equal(
        mesh.p[mesh.faces[boundary]], result.p[mesh.faces[boundary]]
    )
    assert (uv_area(mesh.uv[mesh.f]) * uv_area(result.uv[result.f]) > 0).all()

    def areas(p):
        return signed_area(*p.corners.transpose(1, 0, 2))

    assert np.min(areas(current) / areas(part)) >= 0.5
    parent = base.f[current.parent]
    for attr in ("uv", "t"):
        expected = current.corners @ getattr(base, attr)[parent]
        np.testing.assert_allclose(
            getattr(result, attr)[result.f], expected, atol=1e-12
        )
    expected = current.corners @ base.p[base.link[parent]]
    np.testing.assert_allclose(result.p[result.faces], expected, atol=1e-12)
    expected = current.corners @ base.n[base.link[parent]]
    np.testing.assert_allclose(
        result.n[result.faces],
        unit(expected.reshape(-1, 3)).reshape(expected.shape),
        atol=1e-12,
    )
    rng = np.random.default_rng(42)
    # Include old and new vertices, where several triangles can contain a point.
    bary = np.concatenate(
        [
            rng.dirichlet(np.ones(3), 10000),
            part.corners.reshape(-1, 3),
            current.corners.reshape(-1, 3),
        ]
    )
    ids = np.concatenate(
        [rng.integers(2, size=10000), np.tile(np.repeat(part.parent, 3), 2)]
    )
    faces, weights = current.coordinates(ids, bary)
    assert weights.min() >= -1e-10
    np.testing.assert_array_equal(current.parent[faces], ids)
    np.testing.assert_allclose(
        np.einsum("ij,ijk->ik", weights, current.corners[faces]), bary, atol=1e-12
    )


def test_no_interior_or_smooth_ramp():
    base = square(0)
    for angle in [0, 180, np.inf, np.nan]:
        with pytest.raises(ValueError, match="angle"):
            snap(base, base, Partition.initial(2), ridge, angle)
    result, _, info = snap(base, base, Partition.initial(2), ridge, 12)
    assert result is base and info["interior"] == 0

    def ramp(ids, bary):
        t = 2 * bary[:, 1]
        return np.column_stack([np.sin(t), np.zeros_like(t), np.cos(t)]), None

    mesh = base.split().split().split()
    out, _, info = snap(base, mesh, Partition.uniform(2, 3), ramp, 3)
    assert info["interior"] > 0 and info["moved"] == 0
    assert out is mesh


@pytest.mark.skipif(not Path("models/cacodemon.glb").exists(), reason="local model")
@pytest.mark.parametrize(
    "options",
    [["--level", "3"], ["--budget", "6500", "--crease-angle", "12", "--auto-focus"]],
)
def test_snap_cli(tmp_path, options):
    output = tmp_path / "snap"
    cmd = [
        sys.executable,
        "-m",
        "relief",
        "normals",
        "models/cacodemon.glb",
        "--seed",
        "2500",
        *options,
        "--pin-folds",
        "--out",
        output,
        "--snap-angle",
    ]
    invalid = subprocess.run([*cmd, "nan"], check=False, capture_output=True, text=True)
    assert invalid.returncode == 2 and "--snap-angle" in invalid.stderr
    assert not output.exists()
    subprocess.run([*cmd, "12"], check=True)
    report = json.loads((output / "report.json").read_text())
    assert report["snap"]["moved"] > 0
    assert report["integrity"]["inverted"] == report["integrity"]["collapsed"] == 0
    assert report["seam_check"]["max_gap"] < 1e-10
