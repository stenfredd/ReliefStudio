import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from relief.guard import guard
from relief.mesh import cross_faces, dot, norm, unit
from relief.solve import boundary, constraints
from relief.xyz import XYZFit
from scripts.compare_scales import square
from scripts.compare_xyz import silhouettes


def test_xyz_gradient_and_projection():
    mesh = square(1)
    rng = np.random.default_rng(42)
    mesh.n = unit(rng.normal(size=mesh.n.shape))
    target = unit(rng.normal(size=(len(mesh.f), 3)))
    anchor = mesh.p + 0.02 * mesh.n
    fit = XYZFit(mesh, target, anchor, 0.2)
    d = rng.normal(0, 0.02, size=mesh.p.shape)
    grad, diag = fit.derivatives(d, *fit.geometry(d))

    def energy(x):
        return fit.loss(x, fit.geometry(x)[1])

    h = 1e-6
    numerical = np.array(
        [
            (energy(d + v) - energy(d - v)) / (2 * h)
            for v in h * np.eye(d.size).reshape(-1, *d.shape)
        ]
    )
    np.testing.assert_allclose(grad.ravel(), numerical, atol=1e-9, rtol=1e-6)
    assert np.all(diag > 0)
    projected = fit.project(100 * d)
    height = dot(projected, mesh.n)
    assert np.all(abs(height) <= 0.25 * fit.radius + 1e-12)
    assert np.all(
        norm(projected - height[:, None] * mesh.n) <= 0.2 * fit.radius + 1e-12
    )
    np.testing.assert_allclose(fit.project(projected), projected, atol=1e-14)


def test_lateral_recovery_of_shifted_peak():
    mesh = square(3)
    p = mesh.p.copy()
    x, y = p[:, :2].T
    p[:, 2] = 0.25 * np.exp(-30 * ((x - 0.5) ** 2 + (y - 0.5) ** 2))
    peak = np.argmin(norm(p[:, :2] - 0.5))
    truth = p.copy()
    truth[peak, 0] += 0.025
    target = unit(cross_faces(truth, mesh.faces))
    fixed = boundary(mesh.faces, len(p))
    results = []
    for limit in [0, 0.2]:
        fit = XYZFit(mesh, target, p, limit)
        correction, stats = fit.solve(fixed, 16)
        np.testing.assert_array_equal(correction[fixed], 0)
        assert np.all(np.diff(stats["loss"]) < 0)
        assert not fit.unsafe(fit.geometry(correction)[1]).any()
        if not limit:
            np.testing.assert_array_equal(correction[:, :2], 0)
        results.append((stats["loss"][-1], norm(p + correction - truth).max()))
    assert results[1][0] < results[0][0] / 2
    assert results[1][1] < 0.01 < results[0][1]


def test_folds_and_stationary_solution():
    mesh = square(2)
    mesh.n[0] *= -1
    base = cross_faces(mesh.p, mesh.faces)
    fixed, stats = constraints(mesh, mesh.faces, base, False, True)
    assert fixed[0] and stats["fold_vertices"] == 1
    for target in [unit(base), unit(base + [0.01, 0, 0])]:
        fit = XYZFit(mesh, target, mesh.p, 0.2)
        d, _ = fit.solve(fixed, 4)
        assert not d[0].any()
        if not target[:, 0].any():
            assert not d.any()
        else:
            assert d.any()


def test_vector_guard_rolls_back_to_anchor():
    mesh = square(0)
    origin = mesh.p.copy()
    origin[:, 2] += 1
    origin[1, 0] = 0.5
    delta = np.zeros_like(origin)
    delta[1, 0] = -1.5
    result, r = guard(
        mesh,
        delta,
        np.arange(2),
        np.array([12, 32]),
        False,
        origin=origin,
        edge_limit=0.25,
    )
    assert r["initial_inverted"] == 1 and r["source_faces"] == [12]
    assert 0 < r["max_edge_change"] <= 0.25
    assert 0.375 <= (origin + result)[1, 0] < 0.5
    np.testing.assert_array_equal((origin + result)[:, 2], 1)
    delta[1, 0] = 0.5
    result, r = guard(
        mesh, delta, np.arange(2), np.arange(2), False, origin=origin, edge_limit=0.25
    )
    assert r["initial_distorted_faces"] == 1 and r["initial_inverted"] == 0
    assert 0 < result[1, 0] <= 0.125


def test_silhouette_counts_overlapping_layers_and_ignores_edge_on_faces():
    mesh = square(0)
    src = mesh.export(mesh.p)
    src.faces = np.vstack([src.faces, src.faces[::-1]])
    x, y, z = silhouettes(src, np.array([0.5, 0.5, 0]), 2, 32)
    assert not x.any() and not y.any()
    assert z.sum() == 16**2


@pytest.mark.parametrize(
    "options",
    [
        ["--xyz-steps", "0"],
        ["--xyz-steps", "1", "--guard", "off"],
        ["--slide-limit", "0.1"],
        ["--xyz-steps", "1", "--slide-limit", "nan"],
        ["--xyz-steps", "1", "--slide-limit", "0.6"],
        ["--edge-limit", "0.25"],
        ["--xyz-steps", "1", "--edge-limit", "1"],
    ],
)
def test_bad_flags(options):
    cmd = [
        sys.executable,
        "-m",
        "relief",
        "normals",
        "no.glb",
        "--out",
        "unused",
        *options,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert result.returncode == 2 and "requires" in result.stderr


@pytest.mark.skipif(not Path("models/cacodemon.glb").exists(), reason="local model")
def test_xyz_cli(tmp_path):
    out = tmp_path / "model"
    cmd = [
        sys.executable,
        "-m",
        "relief",
        "normals",
        "models/cacodemon.glb",
        "--out",
        out,
        "--seed",
        "2500",
        "--pin-folds",
        "--budget",
        "6000",
        "--refit",
        "--xyz-steps",
        "6",
        "--edge-limit",
        "0.25",
        "--samples",
        "500",
    ]
    subprocess.run(cmd, check=True)
    stats = json.loads((out / "report.json").read_text())
    assert stats["triangles"] == 6000
    assert stats["integrity"]["inverted"] == stats["integrity"]["collapsed"] == 0
    assert stats["seam_check"]["samples"] > 0 and stats["seam_check"]["max_gap"] == 0
    assert stats["guard"]["max_edge_change"] <= 0.25
    assert 0 < stats["xyz"]["max_slide_fraction"] <= 0.2 + 1e-12
    assert "first_guard" in stats["xyz"] and "first_guard" in stats["refit"]
