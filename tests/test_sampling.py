import json
import subprocess
import sys

import numpy as np
import pytest

from relief.adaptive import Partition
from relief.maps import face_targets
from relief.mesh import unit
from relief.sampling import CENTER, DENSE, EDGE, THREE, auto_targets
from scripts.compare_scales import square
from scripts.curved import save_input


def test_sampling_choices_and_scale_invariance():
    mesh = square(0)
    part = Partition.initial(2)

    def field(ids, bary):
        x, y = np.einsum("ij,ijk->ik", bary, mesh.uv[mesh.f[ids]]).T
        a = np.where(ids == 0, x, -y)
        b = np.where(ids == 0, y, x)
        return unit(np.column_stack([a, b, np.ones(len(x))])), np.tile(
            [0.0, 0.0, 1.0], (len(x), 1)
        )

    for scale in [1, 1000]:
        mesh.p *= scale
        m, _, edges, modes, stats = auto_targets(mesh, part, field)
        np.testing.assert_array_equal(modes, [EDGE, THREE])
        assert stats["probes"] == 20
        np.testing.assert_allclose(edges[1], np.tile(m[1], (3, 1)))
        assert not np.allclose(edges[0], m[0])


def test_smooth_and_grazing_fallback():
    part = Partition.initial(2)

    def field(ids, bary):
        n = np.tile([0.0, 0.0, 1.0], (len(ids), 1))
        m = n.copy()
        m[(ids == 1) & (bary.max(axis=1) > 0.6)] = [1, 0, 0]
        return m, n

    _, _, edges, modes, stats = auto_targets(square(0), part, field)
    np.testing.assert_array_equal(modes, [CENTER, DENSE])
    assert stats["unsafe_faces"] == 1
    assert stats["probes"] == 26
    np.testing.assert_allclose(np.linalg.norm(edges, axis=2), 1)


def test_twelve_samples_equivalent_partitions():
    part = Partition.uniform(2, 3)

    def sampler(ids, bary):
        return unit(bary), unit(bary[:, ::-1])

    v = face_targets(sampler, part.parent, part, None, 12)
    w = face_targets(sampler, part.parent, None, 3, 12)
    np.testing.assert_allclose(v, w)


@pytest.mark.parametrize(
    "opts",
    [
        ["--level", "1"],
        ["--budget", "4096", "--snap-angle", "12", "--crease-angle", "12"],
    ],
)
def test_sampling_cli(tmp_path, opts):
    source = tmp_path / "test.glb"
    save_input(source, "crossing", 0.018)
    output = tmp_path / "out"
    cmd = [
        sys.executable,
        "-m",
        "relief",
        "normals",
        source,
        *opts,
        "--auto-sample",
        "--samples",
        "300",
        "--out",
        output,
    ]
    for conflict in (
        ["--face-samples", "1"],
        ["--edge-samples", "2"],
        ["--method", "h3"],
    ):
        r = subprocess.run(cmd + conflict, check=False, text=True, capture_output=True)
        assert r.returncode == 2 and "--auto-sample" in r.stderr
    subprocess.run(cmd, check=True)
    report = json.loads((output / "report.json").read_text())
    with np.load(output / "sampling.npz") as data:
        assert len(data["mode"]) == len(data["source_face"]) == report["triangles"]
        for k, name in enumerate(data["names"]):
            assert (data["mode"] == k).sum() == report["auto_sampling"]["counts"][name]
