import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from relief.adaptive import Partition
from relief.maps import face_targets
from relief.measure import angle
from relief.mesh import Mesh, cross_faces, unit
from relief.nonlinear import NormalFit
from relief.solve import boundary, integrate


def square(level=0):
    uv = np.array([[0.0, 0.0], [1, 0], [1, 1], [0, 1]])
    mesh = Mesh(
        np.c_[uv, np.zeros(4)],
        np.tile([0.0, 0.0, 1.0], (4, 1)),
        uv,
        None,
        np.array([[0, 1, 2], [0, 2, 3]]),
        np.arange(4),
    )
    for _ in range(level):
        mesh = mesh.split()
    return mesh


def test_analytic_gradient():
    mesh = square(1)
    rng = np.random.default_rng(42)
    mesh.p[:, 2] += rng.normal(0, 0.1, len(mesh.p))
    mesh.n = unit(mesh.n + rng.normal(0, 0.25, mesh.n.shape))
    target = unit(rng.normal(size=(len(mesh.f), 3)))
    fit = NormalFit(mesh, target, 1.7, 2.1)
    d = rng.normal(0, 0.018, len(mesh.p))
    gradient, diag = fit.derivatives(d, *fit.geometry(d))

    def energy(x):
        return fit.loss(x, fit.geometry(x)[1])

    h = 1e-6
    numerical = [(energy(d + v) - energy(d - v)) / (2 * h) for v in h * np.eye(len(d))]
    np.testing.assert_allclose(gradient, numerical, rtol=1e-6, atol=1e-9)
    assert np.all(diag > 0)


def test_refinement_preserves_constraints_and_reduces_loss():
    mesh = square(4)
    center = np.argmin(np.sum((mesh.p[:, :2] - 0.5) ** 2, axis=1))
    mesh.n[center] *= -1
    n = np.tile([0.0, 0.0, 1.0], (len(mesh.f), 1))
    x, y, _ = mesh.p[mesh.faces].mean(axis=1).T
    m = unit(np.c_[np.sin(5 * x), np.cos(8 * y), np.ones_like(x)])
    kwargs = {"length": np.sqrt(2), "lam": 0.01, "pin": True, "pin_folds": True}
    initial, _, _ = integrate(mesh, m, n, "h2", **kwargs)
    result, stats, _ = integrate(mesh, m, n, "h3", steps=5, **kwargs)
    hist = stats["refinement"]["loss"]
    fit = NormalFit(mesh, m, np.sqrt(2), 0.01)
    assert hist[0] == pytest.approx(fit.loss(initial, fit.geometry(initial)[1]))
    assert hist[-1] == pytest.approx(fit.loss(result, fit.geometry(result)[1]))
    assert 2 <= len(hist) <= 6 and np.all(np.diff(hist) < 0)
    assert np.all(result[boundary(mesh.faces, len(mesh.p))] == 0)
    assert result[center] == 0


def test_flat_stationary():
    mesh = square(2)
    normal = np.tile([0.0, 0.0, 1.0], (len(mesh.f), 1))
    d, stats, _ = integrate(mesh, normal, normal, "h3", 1)
    assert stats["refinement"]["reason"] == "stationary"
    np.testing.assert_array_equal(d, 0)


def test_local_backtracking_no_new_flips():
    mesh = square(2)
    rng = np.random.default_rng(123)
    mesh.n = unit(rng.normal(size=mesh.n.shape))
    m = unit(rng.normal(size=(len(mesh.f), 3)))
    fit = NormalFit(mesh, m, 1, 0.001)
    initial = np.zeros(len(mesh.p))
    d, info = fit.optimize(initial, np.zeros_like(initial, dtype=bool), 8)
    assert info["reverted_faces_total"] > 0
    assert not fit.unsafe(fit.geometry(d)[1]).any()
    assert info["loss"][-1] < info["loss"][0]


@pytest.mark.parametrize("samples", [1, 3])
def test_same_targets_on_equivalent_partitions(samples):
    mesh = square()
    part = Partition.initial(len(mesh.f))
    for _ in range(3):
        mesh, part = part.split(mesh, np.ones_like(mesh.f, dtype=bool))

    def sampler(ids, bary):
        return unit(bary**2 + ids[:, None]), unit(bary)

    a = face_targets(sampler, part.parent, part, None, samples)
    b = face_targets(sampler, part.parent, None, 3, samples)
    np.testing.assert_allclose(a, b, atol=1e-14)


@pytest.mark.parametrize("samples", [1, 3])
def test_steep_wave(samples):
    """Measure height and angle at common points away from fitting probes."""
    mesh = square(5)
    base = square()
    k = 24.0

    def surface(points):
        x, y, _ = points.T
        h = 2 / k * np.sin(k * x) * np.sin(k * y)
        normal = unit(
            np.c_[
                -2 * np.cos(k * x) * np.sin(k * y),
                -2 * np.sin(k * x) * np.cos(k * y),
                np.ones_like(x),
            ]
        )
        return h, normal

    def sampler(ids, bary):
        points = np.einsum("ij,ijk->ik", bary, base.p[base.faces[ids]])
        return surface(points)[1], np.tile([0.0, 0.0, 1.0], (len(ids), 1))

    rng = np.random.default_rng(42)
    test = rng.integers(len(mesh.f), size=20000)
    weights = rng.dirichlet(np.ones(3), len(test))
    faces = mesh.faces[test]
    truth, true_normals = surface(np.einsum("ij,ijk->ik", weights, mesh.p[faces]))
    m, n = face_targets(sampler, np.repeat([0, 1], 4**5), None, 5, samples)
    for method in ("h2", "h3"):
        d, _, _ = integrate(mesh, m, n, method, np.sqrt(2), lam=0.01, steps=8)
        h = np.einsum("ij,ij->i", d[faces], weights)
        normals = unit(cross_faces(mesh.p + d[:, None] * mesh.n, faces))
        rmse = np.std(h - truth) / np.ptp(truth)
        median, p95 = np.percentile(angle(normals, true_normals), [50, 95])
        print(samples, method, rmse, median, p95)
        assert rmse < 0.05
        if method == "h2":
            before = p95
        else:
            assert p95 < before


@pytest.mark.skipif(not Path("models/cacodemon.glb").exists(), reason="local model")
def test_cli_h3(tmp_path):
    cmd = [
        sys.executable,
        "-m",
        "relief",
        "normals",
        "models/cacodemon.glb",
        "--seed",
        "2770",
        "--samples",
        "500",
        "--budget",
        "2416",
        "--pin-folds",
        "--method",
        "h3",
        "--steps",
        "4",
        "--face-samples",
        "3",
        "--out",
        str(tmp_path / "h3"),
    ]
    subprocess.run(cmd, check=True)
    r = json.loads((tmp_path / "h3/report.json").read_text())
    assert r["triangles"] == 2416 and r["seam_check"]["max_gap"] < 1e-10
    assert r["integrity"]["inverted"] == r["integrity"]["collapsed"] == 0
    assert r["solver"]["refinement"]["steps"] == 4


@pytest.mark.parametrize(
    "options", [["--steps", "2"], ["--method", "h3", "--steps", "0"]]
)
def test_invalid_steps(options):
    cmd = [
        sys.executable,
        "-m",
        "relief",
        "normals",
        "example.glb",
        "--out",
        "unused",
        *options,
    ]
    result = subprocess.run(cmd, check=False, capture_output=True, text=True)
    assert result.returncode == 2 and "--steps requires" in result.stderr


@pytest.mark.parametrize("sign", [1, -1])
def test_refit_keeps_pins_bounds_and_outer_ring(sign):
    from relief.nonlinear import refit

    mesh = square(4)
    center = np.argmin(np.sum((mesh.p[:, :2] - 0.5) ** 2, axis=1))
    m = np.tile([0.0, 0.0, 1.0], (len(mesh.f), 1))
    d = np.full(len(mesh.p), sign * 0.04)
    limited = d.copy()
    limited[center] = 0
    candidate, report = refit(mesh, m, d, limited, 1.0, 1.0)
    assert report["changed_vertices"] > 0
    assert np.all(np.diff(report["loss"]) < 0)
    assert np.all(sign * candidate >= 0)
    assert np.all(abs(candidate) <= abs(limited))
    assert candidate[center] == 0
    outer = boundary(mesh.faces, len(d))
    np.testing.assert_array_equal(candidate[outer], d[outer])
    # Subset includes the transition triangles and the outer vertices stay fixed.
    full = NormalFit(mesh, m, 1.0, 1.0)

    def loss(offsets):
        return full.loss(offsets, full.geometry(offsets)[1])

    assert loss(limited) - loss(candidate) == pytest.approx(
        report["loss"][0] - report["loss"][-1]
    )
    unchanged, r = refit(mesh, m, d, d, 1.0, 1.0)
    assert r["changed_vertices"] == 0
    np.testing.assert_array_equal(unchanged, d)


def test_refit_projection_blocks_outward_step():
    mesh = square(1)
    target = unit(np.tile([1.0, 0.0, 1.0], (len(mesh.f), 1)))
    fit = NormalFit(mesh, target, 1.0, 0.01)
    d = np.zeros(len(mesh.p))
    result, stats = fit.optimize(d, np.zeros_like(d, dtype=bool), 5, bounded=True)
    np.testing.assert_array_equal(result, d)
    assert stats["steps"] == 0


def test_refit_requires_guard():
    args = [
        sys.executable,
        "-m",
        "relief",
        "normals",
        "unused.glb",
        "--out",
        "unused",
        "--refit",
        "--guard",
        "off",
    ]
    result = subprocess.run(args, check=False, text=True, capture_output=True)
    assert result.returncode == 2 and "--refit requires" in result.stderr


@pytest.mark.skipif(not Path("models/cacodemon.glb").exists(), reason="local model")
def test_cli_refit_rechecks_modified_patch(tmp_path):
    out = tmp_path / "patch"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "relief",
            "normals",
            "models/cacodemon.glb",
            "--seed",
            "2500",
            "--budget",
            "6000",
            "--samples",
            "500",
            "--pin-folds",
            "--refit",
            "--out",
            out,
        ],
        check=True,
    )
    report = json.loads((out / "report.json").read_text())
    assert report["refit"]["first_guard"]["limited_vertices"] > 0
    assert report["refit"]["changed_vertices"] > 0
    assert report["guard"]["initial_inverted"] == 0
    assert report["triangles"] == 6000
    assert report["seam_check"]["samples"] > 0 and report["seam_check"]["max_gap"] == 0
    assert report["integrity"]["inverted"] == report["integrity"]["collapsed"] == 0
