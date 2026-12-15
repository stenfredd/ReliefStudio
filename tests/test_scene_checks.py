import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from scripts import heldout, scenes


@pytest.mark.parametrize("case", heldout.CASES + heldout.REG_CASES)
def test_surface_derivatives(case):
    x, y = np.random.default_rng(42).random((2, 200))
    _, dx, dy = heldout.surface(case, x, y)
    eps = 1e-6
    for u, v, expected in [(eps, 0, dx), (0, eps, dy)]:
        plus = heldout.surface(case, x + u, y + v)[0]
        minus = heldout.surface(case, x - u, y - v)[0]
        np.testing.assert_allclose((plus - minus) / (2 * eps), expected, atol=1e-8)


def reconstruct(folder, case, config="weak-neutral"):
    path = folder / f"{case}.glb"
    heldout.save_input(path, case)
    output = folder / "run"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "relief",
            "scene",
            path,
            "--budget",
            "16384",
            *{**heldout.CONFIGS, **heldout.REG_CONFIGS}[config],
            "--out",
            output,
        ],
        check=True,
    )
    return output


@pytest.mark.skipif(not shutil.which("blender"), reason="requires Blender")
@pytest.mark.parametrize(
    ("case", "config"),
    [("dipole", "weak-neutral"), ("oblique", "auto-neutral"), ("tilt", "auto-wide")],
)
def test_exported_height_with_blender_rays(tmp_path, case, config):
    output = reconstruct(tmp_path, case, config)
    points = np.random.default_rng(20261216).uniform(0.01, 0.99, (4096, 2))
    samples = tmp_path / "points.npy"
    np.save(samples, points)
    subprocess.run(
        [
            "blender",
            "-b",
            "--factory-startup",
            "--python-exit-code",
            "1",
            "--python",
            Path(heldout.__file__).with_name("height_rays.py"),
            "--",
            samples,
            output,
        ],
        check=True,
    )
    result = heldout.measure(output, case, config, points)
    assert result["seam_gap"] < 1e-10
    assert result["rmse_percent"] < 1


def test_gallery_rejects_stale_results(tmp_path):
    folder = reconstruct(tmp_path, "neutral")
    r = scenes.checked(folder)
    assert r["displacement"]["max_relative"] == 0
    views = folder / "views"
    views.mkdir()
    for shot in ("front", "angle", "detail"):
        for kind in ("base", "result"):
            (views / f"{shot}-{kind}.png").write_bytes(b"fixture")
    (views / "manifest.json").write_text(json.dumps(scenes.manifest(folder)))
    out = tmp_path / "gallery" / "index.html"
    scenes.gallery([(folder, r)], out)
    assert "../run" in out.read_text() and "/*data*/" not in out.read_text()
    (views / "angle-base.png").write_bytes(b"changed")
    with pytest.raises(ValueError, match="Stale views"):
        scenes.gallery([(folder, r)], out)
    (folder / "result.glb").write_bytes(b"changed")
    with pytest.raises(ValueError, match="Mismatched"):
        scenes.checked(folder)
