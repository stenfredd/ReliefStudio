import json
import subprocess
import sys

import numpy as np
import pytest

from relief import glb
from relief.adaptive import Partition
from relief.maps import edge_targets, face_targets, normal_image
from relief.mesh import dot, unit
from relief.solve import integrate
from scripts.compare_scales import square
from scripts.curved import cylinder, experiment, save_input, surface, texture, world


def test_neutral_codes_only_and_no_changes_to_input():
    raw = np.array(
        [
            [
                [127, 127, 255],
                [128, 128, 255],
                [127, 128, 255],
                [128, 127, 255],
                [128, 129, 255],
                [127, 127, 254],
                [126, 128, 255],
            ]
        ],
        dtype=np.uint8,
    )
    original = raw.copy()
    control, count = normal_image(raw)
    assert count == 0
    corrected, count = normal_image(raw, True)
    assert count == 4
    np.testing.assert_array_equal(raw, original)
    np.testing.assert_array_equal(corrected[0, :4, :2], 0.5)
    np.testing.assert_array_equal(corrected[0, :4, 2], 1.0)
    np.testing.assert_array_equal(corrected[:, 4:], control[:, 4:])


@pytest.mark.parametrize("samples", [2, 4, 8])
def test_exact_quadratic_edge_integral(samples):
    mesh = square(0)

    def sampler(ids, bary):
        x, y = np.einsum("ij,ijk->ik", bary, mesh.uv[mesh.f[ids]]).T
        return unit(np.column_stack([-x - y, -x + 0.6 * y, np.ones(len(x))])), np.tile(
            [0.0, 0.0, 1.0], (len(x), 1)
        )

    part = Partition.initial(2)
    m, n = face_targets(sampler, part.parent, part, None, 1)
    edges, stats = edge_targets(sampler, part, m, samples)
    assert stats == {"samples": samples, "half_edges": 6, "fallback": 0}
    np.testing.assert_allclose(edges[0, 2], edges[1, 0])
    d, _, _ = integrate(mesh, m, n, "h2", 1, lam=1e-9, edge_normals=edges)
    x, y = mesh.uv.T
    h = 0.5 * x**2 + x * y - 0.3 * y**2
    np.testing.assert_allclose(d - d[0], h, atol=1e-7)
    with pytest.raises(ValueError, match="Edge targets"):
        integrate(mesh, m, n, "h1", 1, edge_normals=edges)


def test_separate_chart_samples_and_grazing_fallback():
    part = Partition.initial(2)

    def sampler(ids, bary):
        assert np.all(bary.min(axis=1) == 0)
        m = np.tile([0.6, 0.0, 0.8], (len(ids), 1))
        m[ids == 1] = [-0.6, 0, 0.8]
        m[(bary[:, 2] == 0) & (ids == 0)] = [1, 0, 0]
        return m, np.tile([0.0, 0.0, 1.0], (len(ids), 1))

    fallback = np.array([[0.0, 0.0, 1.0]] * 2)
    edges, stats = edge_targets(sampler, part, fallback, 2)
    assert stats["fallback"] == 1
    np.testing.assert_array_equal(edges[0, 0], fallback[0])
    np.testing.assert_allclose(edges[0, 2], [0.6, 0, 0.8])
    np.testing.assert_allclose(edges[1, 0], [-0.6, 0, 0.8])
    with pytest.raises(ValueError, match="samples"):
        edge_targets(sampler, part, fallback, 3)


@pytest.mark.parametrize("case", ["groove", "ridge", "crossing"])
def test_cylinder_normals_agree_with_position_derivative(case):
    uv = np.random.default_rng(42).uniform(0.05, 0.95, (1000, 2))

    def displaced(points):
        p, n, _ = cylinder(points)
        return p + n * surface(points, case, 0.024)[0][:, None]

    direction = world(uv, surface(uv, case, 0.024)[1])
    tangents = [
        displaced(uv + step) - displaced(uv - step) for step in np.eye(2) * 1e-6
    ]
    geom = unit(np.cross(*tangents))
    assert dot(geom, direction).min() > 1 - 1e-10


def test_quantization_drift_and_edge_recovery():
    def results(neutral):
        return {
            r["mode"]: r for r, *_ in experiment("groove", 0.012, 256, neutral=neutral)
        }

    old, new = results(False), results(True)
    assert old["face1"]["rmse_relative"] > 0.05
    assert new["face1"]["rmse_relative"] < 0.015
    assert new["edge2"]["rmse_relative"] < 0.007
    assert all(
        r["inverted_or_collapsed"] == 0 and r["triangles"] == 8192 for r in new.values()
    )


@pytest.mark.parametrize(
    "options",
    [
        ["--level", "1"],
        ["--budget", "4096", "--snap-angle", "12", "--crease-angle", "12"],
    ],
)
def test_cylinder_cli(tmp_path, options):
    source = tmp_path / "scene.glb"
    save_input(source, "crossing", 0.012)
    _, info, image = glb.load(source)
    assert tuple(info["wrap"]) == (33071, 33071)
    np.testing.assert_array_equal(np.asarray(image), texture("crossing", 0.012, 256))
    output = tmp_path / "output"
    cmd = [
        sys.executable,
        "-m",
        "relief",
        "normals",
        source,
        *options,
        "--neutral-xy",
        "--edge-samples",
        "2",
        "--samples",
        "500",
        "--regularization",
        "0.01",
        "--out",
        output,
    ]
    bad = subprocess.run(
        [*cmd, "--method", "h3"], check=False, capture_output=True, text=True
    )
    assert (
        bad.returncode == 2 and "--edge-samples" in bad.stderr and not output.exists()
    )
    subprocess.run(cmd, check=True)
    report = json.loads((output / "report.json").read_text())
    assert report["neutral_pixels"] > 0
    assert report["edge_sampling"]["half_edges"] == 3 * report["triangles"]
    assert report["integrity"]["inverted"] == report["integrity"]["collapsed"] == 0
