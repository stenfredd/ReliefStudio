"""Interchange tests with locally generated meshes, independent of models/."""

import base64
import json
import shutil

import numpy as np
import pytest

from relief import glb
from relief.studio.assets import prepare
from relief.studio.server import Workspace
from scripts.heldout import save_input


def export(app, kind):
    app.post("export", json.dumps({"result": False, "format": kind, "height": 125}))
    try:
        app.exporter.wait(timeout=45)
        status = app.status(True)
        assert status["state"] == "ready", status
        assert status["format"] == kind
        return app.file("posed." + kind).read_bytes()
    finally:
        app.cancel()


def test_gltf_data_uris(tmp_path):
    path = tmp_path / "input.glb"
    save_input(path, "oblique")
    doc = glb.document(path)
    blob = doc.binary_blob()

    def uri(data, mime="application/octet-stream"):
        return "data:" + mime + ";base64," + base64.b64encode(data).decode()

    # Two independent buffers plus PNG data outside the binary buffer views.
    split = doc.bufferViews[1].byteOffset
    doc.buffers[0].byteLength = split
    doc.buffers[0].uri = uri(blob[:split])
    doc.buffers.append(
        type(doc.buffers[0])(byteLength=len(blob) - split, uri=uri(blob[split:]))
    )
    for image in doc.images:
        view = doc.bufferViews[image.bufferView]
        start = view.byteOffset or 0
        image.uri = uri(blob[start : start + view.byteLength], "image/png")
        image.bufferView = None
    for view in doc.bufferViews[1:]:
        view.buffer = 1
        view.byteOffset -= split
    path = tmp_path / "model.gltf"
    path.write_text(doc.to_json())
    meta = prepare(path, tmp_path)
    assert meta["maps"] == 2
    for i in range(2):
        src = glb.load(tmp_path / "source.glb", i)[0]
        np.testing.assert_array_equal(
            src.pos, glb.load(tmp_path / "input.glb", i)[0].pos
        )
    doc.buffers[0].uri = "file:///unselected.bin"
    path.write_text(doc.to_json())
    with pytest.raises(ValueError, match="BIN"):
        prepare(path, tmp_path)


@pytest.mark.parametrize("kind", ["gltf", "obj", "fbx", "ply"])
def test_round_trip(tmp_path, kind):
    if kind in ("fbx", "ply") and not shutil.which("blender"):
        pytest.skip("Blender not installed")
    app = Workspace(tmp_path)
    path = tmp_path / "input.glb"
    save_input(path, "oblique")
    app.load(path, path.name)

    def corners():
        doc = glb.document(app.file("source.glb"))
        parts = [glb.read_primitive(doc, i, 0)[0] for i in range(len(doc.meshes))]
        return np.concatenate([np.c_[p.pos, p.uv][p.faces.ravel()] for p in parts])

    expected = corners()
    data = export(app, kind)
    info = app.post("model." + kind, data, "result." + kind)
    assert info["triangles"] == 4
    assert not info["rig"] and not info["maps"]
    actual = corners()
    for a, b in [(actual, expected), (expected, actual)]:
        for pt in a:
            assert np.min(np.linalg.norm(b - pt, axis=1)) < 1e-5
    if kind == "fbx":
        assert len(info["fbx"]["parts"]) == 2
        with pytest.raises(ValueError):
            app.post("fbx-options", b'{"up":"Z","enabled":[false,false]}')
        before = glb.load(app.file("source.glb"))[0].pos
        info = app.post("fbx-options", b'{"up":"Z","enabled":[true,false]}')
        assert info["triangles"] == 2
        np.testing.assert_allclose(
            glb.load(app.file("source.glb"))[0].pos, before[:, [1, 2, 0]]
        )
        info = app.post("fbx-options", b'{"up":"Y","enabled":[true,true]}')
        assert info["triangles"] == 4
        np.testing.assert_array_equal(corners(), actual)


def test_no_uv_and_missing_blender(tmp_path, monkeypatch):
    app = Workspace(tmp_path)
    raw = b"v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n"
    info = app.post("model.obj", raw)
    assert not info["slots"][0]["uv"]
    with pytest.raises(ValueError, match="UV"):
        app.start({})
    monkeypatch.setattr(shutil, "which", lambda _: None)
    with pytest.raises(ValueError, match="Blender"):
        app.post("model.fbx", b"invalid")
    assert app.meta["triangles"] == 1
    assert b"vt " not in export(app, "obj")
    assert app.file("posed.unknown") is None
    with pytest.raises(ValueError):
        app.post("model.unknown", raw)


@pytest.mark.skipif(not shutil.which("blender"), reason="Blender not installed")
def test_stl_print_reimport(tmp_path):
    app = Workspace(tmp_path)
    data = export(app, "stl")
    info = app.post("model.stl", data)
    assert not any(s["uv"] for s in info["slots"])
    doc = glb.document(app.file("source.glb"))
    src = glb.read_primitive(doc, 0, 0, allow_missing_uv=True)[0]
    assert np.ptp(src.pos[:, 1]) == pytest.approx(0.125)
    assert doc.meshes[0].primitives[0].attributes.TEXCOORD_0 is None


def test_mixed_obj_parts(tmp_path):
    app = Workspace(tmp_path)
    data = b"""v 0 0 0
v 1 0 0
v 0 1 0
vt 0 0
vt 0 1
vt 1 0
o base
f 1 2 3
o relief
f 1/1 2/2 3/3
"""
    info = app.post("model.obj", data)
    assert info["slots"] == [
        {"name": "base", "uv": False},
        {"name": "relief", "uv": True},
    ]
    again = app.post("model.obj", export(app, "obj"))
    assert again["slots"] == info["slots"]
