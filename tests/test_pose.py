"""Small rig fixtures without redistributing any of the user's models."""

import json
import shutil
import struct
import subprocess
import zipfile
from xml.etree import ElementTree

import numpy as np
import pygltflib as gl
import pytest

from relief import glb
from relief.studio.rig import palette, read_skin, strongest
from relief.studio.server import Workspace
from scripts.heldout import save_input


def rigged(path):
    save_input(path, "oblique")
    doc = glb.document(path)
    blob = bytearray(doc.binary_blob())

    def add(array, kind, component):
        doc.bufferViews.append(
            gl.BufferView(buffer=0, byteOffset=len(blob), byteLength=array.nbytes)
        )
        doc.accessors.append(
            gl.Accessor(
                bufferView=len(doc.bufferViews) - 1,
                componentType=component,
                type=kind,
                count=len(array),
            )
        )
        blob.extend(array.tobytes())
        return len(doc.accessors) - 1

    # Deliberately reverse the palette and insert an intermediate scene node.
    doc.nodes.extend(
        [
            gl.Node(name="Root", children=[3]),
            gl.Node(children=[4]),
            gl.Node(name="Elbow", translation=[0, 0.5, 0]),
        ]
    )
    doc.scenes[0].nodes.append(2)
    inv = np.array([np.eye(4), np.eye(4)], dtype="<f4")
    inv[0, 3, 1] = -0.5
    doc.skins = [gl.Skin(joints=[4, 2], inverseBindMatrices=add(inv, "MAT4", 5126))]
    for i in [0, 1]:
        doc.nodes[i].skin = 0
        doc.nodes[i].translation = [3, 0, 0]
        attrs = doc.meshes[i].primitives[0].attributes
        attrs.TANGENT = None
        attrs.JOINTS_0 = add(
            np.array(
                [[1, 0, 0, 0], [1, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]], dtype="<u2"
            ),
            "VEC4",
            5123,
        )
        attrs.WEIGHTS_0 = add(
            np.tile(np.array([1, 0, 0, 0], dtype="<f4"), (4, 1)), "VEC4", 5126
        )
    doc.buffers[0].byteLength = len(blob)
    doc.set_binary_blob(bytes(blob))
    doc.save_binary(str(path))


def test_transfer_and_export(tmp_path):
    path = tmp_path / "rig.glb"
    rigged(path)
    app = Workspace(tmp_path)
    info = app.post("model.glb", path.read_bytes())
    bones = info["rig"]["bones"]
    assert [b["name"] for b in bones] == ["", "Root", "Elbow"]
    assert bones[2]["parent"] == 1
    np.testing.assert_allclose(bones[2]["bind"][12:15], [3, 0.5, 0])
    zero = [[0, 0, 0]] * 3
    np.testing.assert_allclose(
        palette(info["rig"], zero), np.tile(np.eye(4), (3, 1, 1))
    )
    rotated = palette(info["rig"], [[0, 0, 0], [0, 0, 90], [90, 0, 0]])
    np.testing.assert_allclose(rotated[2] @ [3, 1, 0, 1], [2.5, 0, 0.5, 1], atol=1e-10)
    with pytest.raises(ValueError):
        palette(info["rig"], [[0, 0, 360]] * 3)
    try:
        app.start({"strength": 1, "budget": 600})
        app.process.wait(timeout=30)
        assert app.status()["state"] == "ready", app.status()
        joints, weights = read_skin(app.file("result.skin"))
        original = [glb.load(app.file("result.glb"), i)[0] for i in range(2)]
        pos = np.concatenate([p.pos for p in original])
        np.testing.assert_allclose(weights.sum(axis=1), 1, atol=1e-6)
        elbow = np.where(joints == 2, weights, 0).sum(axis=1)
        assert np.any((elbow > 0) & (elbow < 1))
        # A linear weight field is reproduced exactly, on both UV charts.
        np.testing.assert_allclose(elbow, pos[:, 1], atol=2e-6)
        _, first, link = np.unique(pos, axis=0, return_index=True, return_inverse=True)
        np.testing.assert_array_equal(weights[first[link]], weights)
        app.post(
            "export",
            json.dumps(
                {
                    "result": True,
                    "format": "glb",
                    "angles": [[0, 0, 0], [0, 0, 0], [90, 0, 0]],
                }
            ),
        )
        app.exporter.wait(timeout=20)
        assert app.status(True)["state"] == "ready", app.status(True)
        out = np.concatenate(
            [glb.load(app.file("posed.glb"), i)[0].pos for i in range(2)]
        )
        np.testing.assert_allclose(
            out[:, 2], (1 - elbow) * pos[:, 2] + elbow * (pos[:, 1] - 0.5), atol=1e-6
        )
        assert not glb.document(app.file("posed.glb")).skins
        assert app.status()["state"] == "ready"
        app.post("export", json.dumps({"result": True, "format": "stl", "height": 100}))
        app.cancel()
        assert app.status()["state"] == "ready"
        assert app.file("posed.stl") is None
    finally:
        app.cancel()


def test_combine_influences():
    j, w = strongest(
        np.array([[1, 2, 3, 4, 5, 5]]), np.array([[0.15, 0.2, 0.3, 0.1, 0.125, 0.125]])
    )
    assert j.tolist() == [[3, 5, 2, 1]]
    np.testing.assert_allclose(w, np.array([[0.3, 0.25, 0.2, 0.15]]) / 0.9)


@pytest.mark.parametrize("kind", ["stl", "3mf"])
def test_print_output(tmp_path, kind):
    app = Workspace(tmp_path)
    try:
        app.post(
            "export", json.dumps({"format": kind, "result": False, "height": 135.5})
        )
        app.exporter.wait(timeout=30)
        result = app.status(True)
        assert result["state"] == "ready", result
        assert result["intersections"] is None
        assert result["triangles"] == app.meta["triangles"]
        path = app.file("posed." + kind)
        if kind == "stl":
            data = path.read_bytes()
            assert len(data) == 84 + 50 * result["triangles"]
            assert struct.unpack_from("<I", data, 80) == (result["triangles"],)
            z = np.ndarray((result["triangles"], 3), "<f4", data, 104, (50, 12))
        else:
            with zipfile.ZipFile(path) as archive:
                model = ElementTree.fromstring(archive.read("3D/3dmodel.model"))
                assert model.attrib["unit"] == "millimeter"
                assert len(model.findall(".//{*}triangle")) == result["triangles"]
                z = np.array(
                    [float(v.attrib["z"]) for v in model.findall(".//{*}vertex")]
                )
        assert z.min() == 0
        assert z.max() == pytest.approx(135.5)
    finally:
        app.cancel()


def test_fbx_skeleton_and_embedded_normals(tmp_path):
    """Make an FBX fixture with embedded PNGs using Blender's own writer."""
    blender = shutil.which("blender")
    if not blender:
        pytest.skip("Blender not installed")
    rigged(tmp_path / "input.glb")
    subprocess.run(
        [
            blender,
            "-b",
            "--factory-startup",
            "--disable-autoexec",
            "--python-exit-code",
            "1",
            "--python-expr",
            """import bpy, os
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=os.path.abspath('input.glb'))
bpy.ops.export_scene.fbx(filepath=os.path.abspath('input.fbx'), bake_anim=False,
                         add_leaf_bones=False, path_mode='COPY', embed_textures=True)
""",
        ],
        cwd=tmp_path,
        check=True,
        timeout=45,
    )
    app = Workspace(tmp_path)
    info = app.post("model.fbx", (tmp_path / "input.fbx").read_bytes(), "input.fbx")
    assert info["maps"] == 2
    for i in range(2):
        np.testing.assert_array_equal(
            glb.load(tmp_path / "input.glb", i)[2],
            glb.load(app.folder / "converted.glb", i)[2],
        )
    bones = info["rig"]["bones"]
    elbow = next(i for i, b in enumerate(bones) if b["name"] == "Elbow")
    assert bones[elbow]["active"]
    angles = np.zeros((len(bones), 3))
    angles[elbow, 0] = 45
    original = palette(info["rig"], angles)
    enabled = [True] * len(info["fbx"]["parts"])
    updated = app.post("fbx-options", json.dumps({"up": "Z", "enabled": enabled}))
    assert info["rig"]["id"] == updated["rig"]["id"]
    rotated = palette(updated["rig"], angles)
    order = [1, 2, 0, 3]
    np.testing.assert_allclose(rotated, original[:, order][:, :, order], atol=1e-6)
