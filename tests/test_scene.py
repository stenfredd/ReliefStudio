import json
import subprocess
import sys
from dataclasses import replace

import numpy as np
import pygltflib as gl
import pytest
from PIL import Image
from test_bake import make_wave, plane

from relief import glb, guard
from relief.adaptive import Partition
from relief.bake import bake, raster_layer
from relief.scene import Part, Scene, instances, transform, weld_boundaries
from relief.solve import constraints


def cli(*args, error=None):
    cmd = [sys.executable, "-m", "relief", *args]
    proc = subprocess.run(cmd, check=False, capture_output=True, text=True)
    if error is None:
        assert proc.returncode == 0, proc.stderr
    else:
        assert proc.returncode == 2 and error in proc.stderr, proc.stderr
        assert "Traceback" not in proc.stderr
    return proc


def test_repeated_instances_and_bake(tmp_path):
    path = tmp_path / "source.glb"
    make_wave(path)
    doc = glb.document(path)
    matrix = np.eye(4)
    matrix[:3, 3] = [3, 1, 0]
    doc.nodes.extend(
        [
            gl.Node(mesh=0, scale=[-1, 2, 1], translation=[4, 0, 0]),
            gl.Node(children=[0, 1], matrix=matrix.T.ravel().tolist()),
        ]
    )
    doc.scenes[0].nodes = [2]
    doc.save_binary(str(path))
    folder = tmp_path / "model"
    cmd = [
        "scene",
        path,
        "--budget",
        "4096",
        "--regularization",
        "0.01",
        "--xyz-steps",
        "2",
        "--out",
        folder,
    ]
    cli(*cmd)
    cli(*cmd, error="already exists")
    report = json.loads((folder / "report.json").read_text())
    assert [p["node"] for p in report["parts"]] == [0, 1]
    result = folder / "result.glb"
    for mesh, x in enumerate([3, 6]):
        src, _, _ = glb.load(result, mesh)
        assert np.min(src.pos[:, 0]) == pytest.approx(x, abs=0.01)
        assert np.all(src.normal[:, 2] > 0.9)
    out = tmp_path / "check"
    cmd = ["bake", path, result, "--out", out]
    cli(*cmd, error="--node")
    cli(*cmd, "--node", "1")
    check = json.loads((out / "report.json").read_text())
    assert check["node"] == check["output_mesh"] == 1
    assert check["coverage"]["valid"] == 128 * 96
    assert check["angles"]["all"]["flat_deg"][0] < 4
    report["input_sha256"] = ""
    (folder / "report.json").write_text(json.dumps(report))
    cli(
        "bake",
        path,
        result,
        "--node",
        "0",
        "--out",
        tmp_path / "bad",
        error="does not match",
    )
    assert not (tmp_path / "bad").exists()


def test_reflected_trs():
    doc = gl.GLTF2(
        scenes=[gl.Scene(nodes=[0])],
        meshes=[gl.Mesh(primitives=[gl.Primitive()])],
        nodes=[
            gl.Node(
                mesh=0, scale=[-2, 1, 3], rotation=[0, 0, 1, 1], translation=[1, 2, 3]
            )
        ],
    )
    world = next(instances(doc))[-1]
    src = plane()
    src.normal[:] = [1, 1, 0]
    out = transform(src, world)
    np.testing.assert_allclose(out.pos[1], [1, 0, 3], atol=1e-12)
    np.testing.assert_allclose(out.normal[0], np.array([-2, -1, 0]) / np.sqrt(5))
    np.testing.assert_allclose(out.tangent[0], [0, -1, 0, -1], atol=1e-12)
    np.testing.assert_array_equal(out.faces, src.faces[:, [0, 2, 1]])
    doc.nodes[0].children = [0]
    with pytest.raises(ValueError, match="Cycle"):
        list(instances(doc))
    doc.nodes[0].scale[0] = 0
    with pytest.raises(ValueError, match="transform"):
        list(instances(doc))


def test_weld_requires_reversed_edges_and_unique_match():
    def part(x):
        src = plane()
        src.pos[:, 0] += x
        return Part("square", src, {})

    a, b = part(0), part(1.00001)
    assert weld_boundaries([a, b], 1e-6) == 0
    assert weld_boundaries([a, b, part(1)], 1e-4) == 0
    assert weld_boundaries([a, part(0)], 1e-4) == 0
    assert weld_boundaries([a, b], 1e-4) == 2
    np.testing.assert_array_equal(a.src.pos[[1, 2]], b.src.pos[[0, 3]])


def test_hard_corners_stay_split_and_fixed(tmp_path):
    path = tmp_path / "corner.glb"
    make_wave(path)
    doc = glb.document(path)
    src = plane()
    src.pos = src.pos[:, [2, 1, 0]] + [1, 0, 0]
    src.normal[:] = [-1, 0, 0]
    src.tangent[:] = [0, 0, 1, 1]
    # Two distinct mesh nodes sharing a right-angled geometric edge.
    other = tmp_path / "pair.glb"
    glb.save_parts(other, [("a", plane()), ("b", src)])
    pair = glb.document(other)
    blob = pair.binary_blob()
    image = doc.bufferViews[-1]
    data = doc.binary_blob()[image.byteOffset : image.byteOffset + image.byteLength]
    doc.images[0].bufferView = len(pair.bufferViews)
    pair.bufferViews.append(
        gl.BufferView(buffer=0, byteOffset=len(blob), byteLength=len(data))
    )
    pair.images, pair.textures, pair.materials = doc.images, doc.textures, doc.materials
    pair.set_binary_blob(blob + data)
    pair.buffers[0].byteLength = len(blob + data)
    pair.save_binary(str(other))
    scene = Scene(other)
    mesh = scene.directions(scene.base, Partition.initial(4))
    locked, stats = constraints(mesh, mesh.faces, None, False, False)
    assert stats["locked_vertices"] == 2 and len(mesh.p) == 6
    assert np.all(mesh.p[locked, 0] == 1)
    result = mesh.export(mesh.p)
    np.testing.assert_array_equal(result.pos[1], result.pos[4])
    np.testing.assert_array_equal(result.normal[1], [0, 0, 1])
    np.testing.assert_array_equal(result.normal[4], [-1, 0, 0])


def test_guard_uses_fixed_geometry(monkeypatch):
    def collisions(points, faces):
        assert len(faces) == 3 and np.min(faces[2]) == 4
        return {(0, 2)} if points[0, 2] > 0.75 else set()

    monkeypatch.setattr(guard, "intersections", collisions)
    src = plane()
    result, info = guard.limit(
        src.pos,
        src.faces,
        np.ones(4),
        src.normal,
        np.arange(2),
        True,
        fixed_points=src.pos[:3],
        fixed_faces=src.faces[:1],
    )
    assert result[0] == 0.5 and info["new_intersections"] == 0


def test_mirrored_uv_keeps_source_indices():
    src = plane()
    src = replace(
        src,
        pos=np.vstack([src.pos, src.pos + [0, 0, 1]]),
        normal=np.tile(src.normal, (2, 1)),
        tangent=np.tile(src.tangent, (2, 1)),
        uv=np.vstack([src.uv, src.uv[:, ::-1]]),
        faces=np.vstack([src.faces, src.faces + 4]),
    )
    image = Image.new("RGB", (9, 7), (128, 128, 255))
    with pytest.raises(ValueError, match="uv-side"):
        bake(src, src, image)
    for side, expected in (("positive", {0, 1}), ("negative", {2, 3})):
        assert set(raster_layer(src, image.size, side)) == expected
        assert bake(src, src, image, uv_side=side)[0]["coverage"]["valid"] == 63


def test_invalid_glb_and_budget_leave_no_output(tmp_path):
    path = tmp_path / "bad.glb"
    out = tmp_path / "out"
    path.write_bytes(b"glTF")
    cli("scene", path, "--out", out, error="Invalid GLB")
    make_wave(path)
    cli("scene", path, "--out", out, "--budget", "1", error="budget")
    assert not out.exists()


def test_pin_angle_requires_all_incident_faces():
    from relief.reconstruct import matching_vertices
    from scripts.compare_scales import square

    mesh = square(0)
    target = np.array([[0, 0, 1], [1, 0, 0]])
    np.testing.assert_array_equal(
        matching_vertices(mesh, target, 1), [False, True, False, False]
    )


def test_coincident_positions_must_preexist():
    from relief.reconstruct import check_positions

    p = np.array([[1.0, 0, 0], [1.0 + 1e-8, 0, 0]])
    with pytest.raises(ValueError, match="merged"):
        check_positions(p, p.astype("f4"))
    check_positions(p[[0, 0]], p.astype("f4"))


def test_scene_fixed_and_transparent_parts(tmp_path):
    import copy

    path = tmp_path / "source.glb"
    make_wave(path)
    doc = glb.document(path)
    for i, mode in enumerate(["OPAQUE", "BLEND"], start=1):
        doc.materials.append(gl.Material(alphaMode=mode))
        doc.meshes.append(copy.deepcopy(doc.meshes[0]))
        prim = doc.meshes[i].primitives[0]
        prim.material = i
        prim.attributes.TEXCOORD_0 = None
        doc.nodes.append(gl.Node(mesh=i, translation=[i * 4, 0, 0]))
        doc.scenes[0].nodes.append(i)
    doc.save_binary(str(path))
    folder = tmp_path / "result"
    proc = cli("scene", path, "--auto-sample", "--out", folder)
    assert str(folder / "result.glb") in proc.stderr
    assert "Восстановлено частей — 1 из 3" in proc.stderr
    assert "отсутствия карты нормалей — 1" in proc.stderr
    assert "Исключено прозрачных частей без карты нормалей — 1" in proc.stderr
    assert "Пересечения не проверялись" in proc.stderr
    assert proc.stdout.startswith(str(folder))
    r = json.loads((folder / "report.json").read_text())
    assert [p["status"] for p in r["parts"]] == [
        "reconstructed",
        "fixed_no_map",
        "excluded_transparent",
    ]
    assert r["parts"][1]["uv_placeholder"]
    fixed = glb.load(folder / "result.glb", 1)[0]
    np.testing.assert_allclose(fixed.pos, plane().pos + [4, 0, 0])
    assert not fixed.uv.any()
    with np.load(folder / "sampling.npz") as arrays:
        assert len(arrays["mode"]) == r["triangles"]


@pytest.mark.parametrize(
    ("name", "weld", "active", "fixed", "pairs"),
    [
        ("hell_knight", 1e-6, 3, 1, 138),
        ("hawkmoon", 0, 28, 4, 0),
    ],
)
def test_local_scenes(tmp_path, name, weld, active, fixed, pairs):
    from pathlib import Path

    source = Path("models") / f"{name}.glb"
    if not source.exists():
        pytest.skip("local model")
    out = tmp_path / "model"
    cli("scene", source, "--weld", str(weld), "--budget", "80000", "--out", out)
    report = json.loads((out / "report.json").read_text())
    assert report["welded_pairs"] == pairs
    assert sum(p["status"] == "reconstructed" for p in report["parts"]) == active
    assert len(glb.document(out / "result.glb").meshes) == active + fixed
    assert report["seam_check"]["max_gap"] < 1e-10
    assert report["hard_vertices"] > 0
    assert not report["integrity"]["problem_faces"]
    assert (
        report["angles"]["all"]["result_deg"][1]
        < report["angles"]["all"]["base_deg"][1]
    )


def test_xyz_bound_preserves_step_direction():
    from relief.reconstruct import limit_xyz

    offset = np.array([[1.0, 0, 0], [1.0, 0, 0], [0.0, 0, 0], [0.0, 0, 0], [0.8, 0, 0]])
    delta = np.array(
        [[0.0, 2, 0], [-4.0, 0, 0], [0.0, 0, 1], [0.0, 0, 0], [0.0, 1.0, 0]]
    )
    assert limit_xyz(offset, delta, 1) == 3
    np.testing.assert_allclose(
        delta, [[0, 0, 0], [-2, 0, 0], [0, 0, 1], [0, 0, 0], [0, 0.6, 0]]
    )


def test_displacement_bound_survives_xyz_and_export(tmp_path):
    source = tmp_path / "source.glb"
    make_wave(source)
    model = tmp_path / "output"
    cli(
        "scene",
        source,
        "--budget",
        "4096",
        "--regularization",
        "0.01",
        "--max-displacement",
        "0.001",
        "--xyz-steps",
        "10",
        "--out",
        model,
    )
    report = json.loads((model / "report.json").read_text())
    assert report["capped_height"] > 0
    assert report["capped_xyz"] > 0
    assert 0.00099 < report["displacement"]["max_relative"] <= 0.001
    out = glb.load(model / "result.glb")[0]
    disp = out.pos - np.c_[out.uv, np.zeros(len(out.uv))]
    assert np.max(np.linalg.norm(disp, axis=1)) <= 0.001 * np.sqrt(2)
