import json
import subprocess
import sys
from dataclasses import replace
from io import BytesIO

import numpy as np
import pygltflib as gl
import pytest
from PIL import Image

from relief.bake import bake, rasterize
from relief.glb import save
from relief.mesh import unit
from scripts.compare_scales import square


def plane():
    mesh = square(0)
    src = mesh.export(mesh.p)
    src.tangent = np.tile([1.0, 0, 0, 1], (4, 1))
    return src


def test_raster_shared_edges_and_overlaps():
    src = plane()
    for size in [(9, 9), (7, 5), (600, 400)]:
        ids = rasterize(src, size)
        assert np.all(ids >= 0)
        flipped = replace(src, faces=src.faces[:, ::-1])
        np.testing.assert_array_equal(rasterize(flipped, size), ids)
        twice = replace(src, faces=src.faces[[0, 1, 0]])
        np.testing.assert_array_equal(rasterize(twice, size), np.where(ids == 0, -2, 1))


@pytest.mark.parametrize("mirror", [False, True])
@pytest.mark.parametrize("flip", [False, True])
def test_known_slope_in_rotated_frame(mirror, flip):
    # Object-space tangent is +Y, bitangent is -X or +X on the mirrored chart.
    src = plane()
    sign = -1 if mirror else 1
    src.uv = np.c_[src.pos[:, 1], src.pos[:, 0] if mirror else 1 - src.pos[:, 0]]
    src.tangent[:] = [0, 1, 0, sign]
    image = Image.new("RGB", (19, 9), (171, 90, 233))
    x, y, z = (np.array(image.getpixel((0, 0))) - 127.5) * [
        0.7,
        -0.7 if flip else 0.7,
        1,
    ]
    normal = np.array([-sign * y, x, z])
    result = square(2)
    result.p[:, 2] = -(result.p[:, :2] @ normal[:2]) / z
    out = result.export(result.p)
    out.faces = out.faces[::-1]
    report, maps = bake(src, out, image, scale=0.7, flip_green=flip)
    assert report["coverage"]["valid"] == 19 * 9
    for name in ("flat", "smooth"):
        assert report["angles"]["all"][name + "_deg"][1] < 0.0001
        np.testing.assert_array_equal(
            np.asarray(maps[name]), np.asarray(maps["target"])
        )


def test_coverage_exclusions_and_missing_tangents():
    src = plane()
    im = Image.new("RGB", (8, 8), (128, 128, 255))
    result = replace(src, faces=src.faces[[0]])
    report, maps = bake(src, result, im)
    coverage = report["coverage"]
    assert coverage["valid"] + coverage["result_missing"] == 64
    assert 0 < coverage["result_missing"] < 64
    mask = np.asarray(maps["flat"])[:, :, 3]
    assert np.count_nonzero(mask) == coverage["valid"]
    result = replace(src, faces=src.faces[[0, 1, 1]])
    assert (
        bake(src, result, im)[0]["coverage"]["result_overlap"]
        == coverage["result_missing"]
    )
    src.tangent[1, 3] = -1
    assert bake(src, src, im)[0]["coverage"]["mixed_handedness"] == coverage["valid"]
    with pytest.raises(ValueError, match="No unambiguous"):
        bake(src, replace(src, faces=src.faces[[0]]), im)
    with pytest.raises(ValueError, match="TANGENT"):
        bake(replace(src, tangent=None), result, im)
    with pytest.raises(ValueError, match="single UV"):
        rasterize(replace(src, uv=src.uv + 1), im.size)
    with pytest.raises(ValueError, match="Degenerate"):
        rasterize(replace(src, uv=src.uv * 0), im.size)


def test_geometry_independent_of_vertex_normals():
    src = plane()
    im = Image.new("RGB", (5, 9), (128, 128, 255))
    result = replace(src, normal=np.tile([0.0, 1.0, 0.0], (4, 1)))
    stats, maps = bake(src, result, im)
    assert stats["angles"]["all"]["flat_deg"][1] < 0.4
    assert stats["angles"]["all"]["smooth_deg"][0] > 89
    assert maps["smooth-error"].getpixel((1, 2)) != maps["flat-error"].getpixel((1, 2))


def make_wave(path):
    # A true height field with different frequencies and phases along U and V.
    y, x = (np.indices((96, 128)) + 0.5) / np.array([96, 128])[:, None, None]
    k = 2 * np.pi
    dx = 0.035 * k * np.cos(k * x)
    dy = -0.02 * 2 * k * np.sin(2 * k * y)
    rgb = unit(np.stack([-dx, -dy, np.ones_like(dx)], axis=-1))
    image = Image.fromarray(np.rint(127.5 * (1 + rgb)).astype(np.uint8))
    png = BytesIO()
    image.save(png, format="PNG")
    save(path, plane())
    doc = gl.GLTF2.load_binary(str(path))
    blob = doc.binary_blob()
    doc.images = [gl.Image(bufferView=len(doc.bufferViews), mimeType="image/png")]
    doc.bufferViews.append(
        gl.BufferView(buffer=0, byteOffset=len(blob), byteLength=len(png.getvalue()))
    )
    doc.textures = [gl.Texture(source=0)]
    doc.materials[0].normalTexture = gl.NormalMaterialTexture(index=0)
    doc.set_binary_blob(blob + png.getvalue())
    doc.buffers[0].byteLength = len(doc.binary_blob())
    doc.save_binary(str(path))


def test_end_to_end_wave(tmp_path):
    source = tmp_path / "wave.glb"
    make_wave(source)
    model = tmp_path / "wave"
    out = tmp_path / "bake"
    cmd = [sys.executable, "-m", "relief"]
    subprocess.run(
        [
            *cmd,
            "normals",
            source,
            "--level",
            "5",
            "--regularization",
            "0.01",
            "--out",
            model,
        ],
        check=True,
    )
    rebake = [*cmd, "bake", source, model / "result.glb", "--out", out]
    subprocess.run(rebake, check=True)
    report = json.loads((out / "report.json").read_text())
    assert report["coverage"]["valid"] == 128 * 96
    stats = report["angles"]["all"]
    assert stats["smooth_deg"][1] < stats["flat_deg"][1] < 3 < stats["neutral_deg"][0]
    assert (out / "compare.html").is_file()
    assert len(list(out.glob("*.png"))) == 5
    with Image.open(out / "smooth.png") as im:
        assert im.size == (128, 96) and im.mode == "RGBA"
    conflict = subprocess.run(rebake, check=False, capture_output=True, text=True)
    assert conflict.returncode == 2 and "already exists" in conflict.stderr


def test_hotspots_use_original_faces_and_stable_peak():
    from relief.bake import hotspots

    ids = np.array([3, 0, 0, 3, 3, 8])
    pixels = np.array([5, 6, 7, 17, 18, 19])
    angles = np.array([20, 2, 79, 45, 45, 19.9])
    assert hotspots(ids, pixels, 5, angles) == [
        {"source_face": 3, "count_ge20": 3, "max_deg": 45, "pixel": [2, 3]},
        {"source_face": 0, "count_ge20": 1, "max_deg": 79, "pixel": [2, 1]},
    ]
    assert hotspots(ids, pixels, 5, angles * 0) == []


def test_compare_moved_uv(tmp_path):
    source = tmp_path / "source.glb"
    make_wave(source)
    mesh = square(1)
    old, new = tmp_path / "old.glb", tmp_path / "new.glb"
    save(old, mesh.export(mesh.p))
    center = (mesh.uv == 0.5).all(axis=1)
    mesh.uv[center] += [0.125, -0.125]
    mesh.p[center, :2] = mesh.uv[center]
    save(new, mesh.export(mesh.p))
    cmd = [sys.executable, "-m", "relief", "bake", source]
    before, after = tmp_path / "before", tmp_path / "after"
    subprocess.run([*cmd, old, "--out", before], check=True)
    subprocess.run(
        [*cmd, new, "--compare", before, "--compare-glb", old, "--out", after],
        check=True,
    )
    report = json.loads((after / "report.json").read_text())
    assert report["uv_moves"] == 1
    assert report["angles"] == report["before"]["angles"]
    assert '"moves": [[0.5, 0.5, 0.625, 0.375]]' in (after / "compare.html").read_text()


def test_compare_bakes(tmp_path):
    source = tmp_path / "source.glb"
    make_wave(source)
    model = tmp_path / "mesh.glb"
    save(model, plane())
    cmd = [sys.executable, "-m", "relief", "bake", source, model]
    before = tmp_path / "before"
    after = tmp_path / "after"
    subprocess.run([*cmd, "--out", before], check=True)
    control = tmp_path / "control.glb"
    model.rename(control)
    save(model, replace(plane(), faces=np.array([[0, 1, 3], [1, 2, 3]])))
    compare = [*cmd, "--compare", before, "--compare-glb"]
    mismatch = subprocess.run(
        [*compare, model, "--out", after], check=False, capture_output=True, text=True
    )
    assert mismatch.returncode == 2 and "does not match" in mismatch.stderr
    assert not after.exists()
    subprocess.run([*compare, control, "--out", after], check=True)
    report = json.loads((after / "report.json").read_text())
    assert report["edge_changes"] == {"removed": 1, "added": 1}
    assert report["before"]["angles"] == report["angles"]
    for file in ("flat", "smooth", "flat-error", "smooth-error"):
        assert (after / f"before-{file}.png").read_bytes() == (
            before / f"{file}.png"
        ).read_bytes()
    half = plane()
    half.faces = half.faces[:1]
    save(model, half)
    result = subprocess.run(
        [*cmd, "--compare", before, "--out", tmp_path / "bad"],
        check=False,
        text=True,
        capture_output=True,
    )
    assert result.returncode == 2 and "coverage" in result.stderr
    assert not (tmp_path / "bad").exists()
