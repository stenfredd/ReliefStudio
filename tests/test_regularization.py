import json

import numpy as np
import pytest
from test_scene import cli

from relief import regularization as reg
from relief.adaptive import Partition
from relief.mesh import Mesh, unit
from relief.nonlinear import NormalFit
from relief.solve import ConvergenceError
from scripts.compare_scales import square
from scripts.heldout import save_input


def example():
    # Identical local slopes on two patches. One is 100 times smaller and far away.
    s = square(2)
    p = np.vstack([s.p, s.p * 0.01 + [7, 0, 0]])
    mesh = Mesh(
        p,
        np.tile(s.n, (2, 1)),
        np.tile(s.uv, (2, 1)),
        None,
        np.vstack([s.f, s.f + len(s.p)]),
        np.arange(len(p)),
    )
    return mesh, Partition.initial(len(mesh.f))


def fit(mesh, part, slopes, radius=None):
    m = unit(
        np.column_stack(
            [
                -np.repeat(slopes, len(mesh.f) // 2),
                np.zeros(len(mesh.f)),
                np.ones(len(mesh.f)),
            ]
        )
    )
    n = np.tile([0.0, 0.0, 1.0], (len(m), 1))

    def sample(ids, bary):
        return m[ids], n[ids]

    return reg.choose(mesh, part, sample, m, n, None, radius)


def test_component_scale_and_separate_choices():
    mesh, part = example()
    d, lam, radius, info, group = fit(mesh, part, [0.04, 0.04])
    assert info["selected"] == [0.01, 0.01]
    np.testing.assert_allclose(d[group == 1] * 100, d[group == 0], atol=1e-8)
    np.testing.assert_allclose(lam[group == 1], 10000 * lam[group == 0])
    np.testing.assert_allclose(radius[group == 1] * 100, radius[group == 0])
    d, lam, radius, info, group = fit(mesh, part, [0.04, 0.0])
    assert info["selected"] == [0.01, 1000.0]
    assert np.all(d[group == 1] == 0)


def test_user_limit_and_large_slope():
    mesh, part = example()
    _, _, _, info, _ = fit(mesh, part, [0.04, 0.4])
    assert info["trials"][-1]["over_limit"] == [1]
    assert info["selected"][1] != 0.01
    # A user-specified absolute bound can tighten the large patch and relax
    # the small one. Both must obey the same scene-space radius.
    d, _, radius, info, group = fit(mesh, part, [0.04, 0.4], 0.002)
    assert np.all(radius == 0.002)
    assert info["trials"][-1]["over_limit"] == [0]
    assert info["selected"] == [1000.0, 0.01]
    assert np.max(np.abs(d[group == 1])) <= 0.002


def test_recover_from_weak_cg_failure(monkeypatch):
    mesh, part = example()
    solve = reg.integrate

    def fail_weak(*args, **kwargs):
        if np.min(args[5]) < 100:
            raise ConvergenceError("failed trial")
        return solve(*args, **kwargs)

    monkeypatch.setattr(reg, "integrate", fail_weak)
    _, _, _, info, _ = fit(mesh, part, [0.04, 0.04])
    assert info["selected"] == [1000.0, 1000.0]
    assert info["trials"][-1]["skipped"] == "failed trial"


def test_refit_subset_uses_local_penalty():
    mesh, part = example()
    _, lam, _, _, _ = fit(mesh, part, [0.04, 0.0])
    target = np.tile([0.0, 0.0, 1.0], (len(mesh.f), 1))
    subset = mesh.p[mesh.faces[:, 0], 0] > 2
    partial = NormalFit(mesh, target, 1, lam, subset)
    full = NormalFit(mesh, target, 1, lam)
    np.testing.assert_allclose(partial.penalty, full.penalty[partial.vertices])


@pytest.mark.parametrize("case,choice", [("neutral", 1000.0), ("dipole", 0.01)])
def test_two_maps_one_component(tmp_path, case, choice):
    path = tmp_path / "case.glb"
    save_input(path, case)
    out = tmp_path / "out"
    cmd = [
        "scene",
        path,
        "--out",
        out,
        "--auto-regularization",
        "--budget",
        "4096",
        "--neutral-xy",
    ]
    cli(*cmd, "--regularization", "1", error="not allowed")
    cli(*cmd, "--auto-sample", "--xyz-steps", "2")
    report = json.loads((out / "report.json").read_text())
    assert all(p["components"] == [0] for p in report["parts"])
    stats = report["auto_regularization"]
    assert stats["validation_probes"] == 3 * report["triangles"]
    assert stats["selected"] == [choice]
    assert stats["final_max_relative"][0] <= reg.MAX_SHIFT
    assert report["seam_check"]["max_gap"] < 1e-10
    assert report["parameters"]["regularization"] is None
