import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from relief.maps import face_probes, face_targets
from relief.mesh import unit
from relief.multiscale import edge_heights, project
from relief.solve import boundary, integrate
from scripts.compare_scales import experiment, square


def test_quadratic_midpoints():
    # Rotated quadratic with a cross term, evaluated on two irregular triangles.
    xy = np.array(
        [[[0.0, 0.0], [0.6, 0.2], [0.4, 0.57]], [[1.0, 0.2], [0.4, 0.57], [0.6, 0.2]]]
    )
    p = (xy + xy.mean(axis=1, keepdims=True)) / 2

    def height(a):
        x, y = a.transpose(2, 0, 1)
        return 0.25 * x * x - 0.1 * x * y + 0.06 * y * y + 0.2 * x

    x, y = p.transpose(2, 0, 1)
    m = unit(
        np.stack(
            [-(0.5 * x - 0.1 * y + 0.2), 0.1 * x - 0.12 * y, np.ones_like(x)], axis=-1
        )
    )
    n = np.zeros_like(m)
    n[:, :, 2] = 1
    points = np.dstack([xy, height(xy)])
    delta = edge_heights(points, m, n)
    other = xy[:, [1, 2, 0]]
    expected = height((xy + other) / 2) - (height(xy) + height(other)) / 2
    np.testing.assert_allclose(delta, expected, atol=1e-14)
    # Changing the linear starting surface cannot change the measured curvature.
    points[:, :, 2] = 0
    np.testing.assert_allclose(edge_heights(points, m, n), expected, atol=1e-14)


def test_grazing_normals_and_constant_projection():
    p = np.array([[[0.0, 0.0, 0.0], [1, 0, 0], [0, 1, 0]]])
    n = np.tile([0.0, 0.0, 1.0], (1, 3, 1))
    m = np.array([[[1.0, 0.0, 0.0], [0, 1, 0], [0, 0, -1]]])
    np.testing.assert_array_equal(edge_heights(p, m, n), 0)
    f = np.array([[0, 1, 2], [0, 2, 3]])
    d = project(f, np.array([1.0, 2.0]), np.full((2, 3), 0.2), np.zeros(4, bool))
    np.testing.assert_allclose(d, 0.2)


@pytest.mark.parametrize("noisy", [True, False])
def test_separated_frequencies(noisy):
    rows = list(experiment(13, noisy=noisy))
    for samples in (1, 3):
        baseline, _, half, full = [r for r in rows if r["samples"] == samples]
        assert baseline["fine_gain"] < half["fine_gain"] < full["fine_gain"]
        assert 0.93 < full["fine_gain"] < 1.04
        assert abs(baseline["coarse_gain"] - full["coarse_gain"]) < 0.003
        assert full["rmse"] < 0.85 * baseline["rmse"]


def test_strength_and_pins():
    mesh = square(3)
    mesh.n[mesh.link[5]] *= -1
    parent = np.repeat([0, 1], 4**3)

    def sampler(ids, bary):
        return unit(
            np.c_[bary[:, 0] * 0.2, bary[:, 1] * 0.4, np.ones(len(ids))]
        ), np.tile([0.0, 0.0, 1.0], (len(ids), 1))

    m, n = face_targets(sampler, parent, None, 3, 1)

    def solve(method, strength=0.0):
        return integrate(
            mesh,
            m,
            n,
            method,
            1.0,
            pin=True,
            pin_folds=True,
            probes=face_probes(sampler, parent, None, 3, 3),
            strength=strength,
        )[0]

    d = solve("h2")
    np.testing.assert_array_equal(solve("multiscale", 0), d)
    full = solve("multiscale", 1)
    np.testing.assert_allclose(solve("multiscale", 0.5), (d + full) / 2, atol=1e-12)
    assert np.max(abs(full - d)) > 0
    assert np.all(full[boundary(mesh.faces, len(d))] == 0)
    assert full[mesh.link[5]] == 0


@pytest.mark.skipif(not Path("models/cacodemon.glb").exists(), reason="local model")
def test_multiscale_cli(tmp_path):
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
        "multiscale",
        "--detail-strength",
        "0.5",
        "--face-samples",
        "3",
        "--out",
        str(tmp_path / "ms"),
    ]
    subprocess.run(cmd, check=True)
    r = json.loads((tmp_path / "ms/report.json").read_text())
    assert r["triangles"] == 2416 and r["seam_check"]["max_gap"] < 1e-10
    assert r["integrity"]["inverted"] == r["integrity"]["collapsed"] == 0
    assert r["solver"]["detail"]["rms_correction"] > 0
    assert r["solver"]["detail"]["strength"] == 0.5
    assert 0 < r["angles"]["all"]["smooth_deg"][0] < 15


def test_focus_reserves_budget_without_cracks():
    from relief.adaptive import refine
    from relief.mesh import analyze

    base = square(0)

    def sampler(ids, bary):
        n = np.tile([0.0, 0.0, 1.0], (len(ids), 1))
        return n, n

    mask = np.array([True, False])
    control, _, c = refine(base, 512, sampler, mask, 0)
    mesh, part, r = refine(base, 512, sampler, mask, 0.5)
    assert len(mesh.f) == len(control.f) == 512
    assert r["focus_after"] == mask[part.parent].sum()
    assert r["focus_after"] > c["focus_after"] > r["focus_before"]
    assert (part.parent == 1).any()
    assert analyze(mesh.export(mesh.p)).report["geometric"]["components"] == 1
    # All unpaired edges lie on the outside of the original unit square.
    from relief.mesh import edges

    a, b = edges(mesh.faces)
    key = np.minimum(a, b) * len(mesh.p) + np.maximum(a, b)
    _, at, count = np.unique(key, return_index=True, return_counts=True)
    open_edges = at[count == 1]
    midpoints = (mesh.p[a[open_edges]] + mesh.p[b[open_edges]]) / 2
    assert np.isin(midpoints[:, :2], [0.0, 1.0]).any(axis=1).all()
    with pytest.raises(ValueError, match="focus"):
        refine(base, 512, sampler, mask, 1.1)


def test_empty_probe_batches_rejected():
    mesh = square(0)
    n = np.tile([0.0, 0.0, 1.0], (len(mesh.f), 1))
    with pytest.raises(ValueError, match="Missing"):
        integrate(mesh, n, n, "multiscale", 1.0, probes=iter(()))


@pytest.mark.parametrize(
    "options",
    [
        ["--detail-strength", "1"],
        ["--method", "multiscale", "--detail-strength", "nan"],
        ["--focus-face", "10", "--level", "2"],
        ["--budget", "400", "--focus-face", "10", "--seed", "5"],
        ["--focus-share", ".1"],
        ["--auto-focus", "--level", "2"],
        ["--auto-focus", "--budget", "400", "--focus-face", "10"],
        ["--auto-focus", "--budget", "400", "--focus-share", ".1"],
    ],
)
def test_bad_flags(options):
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
    assert result.returncode == 2 and "requires" in result.stderr
