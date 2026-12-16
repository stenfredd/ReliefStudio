import json
import threading
from http.client import HTTPConnection
from io import BytesIO

import numpy as np
import pytest
from PIL import Image

from relief import glb
from relief.studio.assets import mapped_input, match_map, prepare, tangents
from relief.studio.server import Workspace, serve
from scripts.heldout import patch, save_input

QUAD = b"""
mtllib ignored.mtl
v 0 0 0
v 1 0 0
v 1 1 0
v 0 1 0
vt 0 0
vt 1 0
vt 1 1
vt 0 1
f -4/-4 -3/-3 -2/-2 -1/-1
"""


def picture():
    stream = BytesIO()
    Image.new("RGB", (32, 32), (153, 128, 245)).save(stream, format="PNG")
    return stream.getvalue()


def test_quad_with_no_normals(tmp_path):
    model = tmp_path / "test.obj"
    model.write_bytes(QUAD)
    meta = prepare(model, tmp_path)
    assert meta["triangles"] == 2
    source = glb.load(tmp_path / "source.glb")[0]
    np.testing.assert_array_equal(source.normal, np.tile([0, 0, 1], (4, 1)))
    np.testing.assert_array_equal(source.tangent, np.tile([1, 0, 0, -1], (4, 1)))
    np.testing.assert_array_equal(source.uv[:, 1], 1 - source.pos[:, 1])
    model.write_bytes(QUAD.replace(b"-4/-4", b"-4"))
    with pytest.raises(ValueError, match="UV"):
        prepare(model, tmp_path)


def test_tangent_handedness_split():
    src = patch(0)
    src.uv[3] = [1, 0]
    split = tangents(src)
    assert len(split.pos) == 6
    np.testing.assert_array_equal(
        split.tangent[split.faces, 3], [[1, 1, 1], [-1, -1, -1]]
    )
    np.testing.assert_array_equal(split.pos[split.faces], src.pos[src.faces])


def test_override_only_one_map(tmp_path):
    path = tmp_path / "original.glb"
    save_input(path, "oblique")
    original = path.read_bytes()
    meta = prepare(path, tmp_path)
    assert meta["maps"] == 2
    (tmp_path / "external.png").write_bytes(picture())
    output = tmp_path / "job.glb"
    mapped_input(tmp_path, meta, output, True, 1, 0.5)
    _, a, first = glb.load(output)
    _, b, second = glb.load(output, 1)
    assert a["scale"] == b["scale"] == 0.5
    assert a["wrap"] == b["wrap"] == [33071, 33071]
    assert first.size == (128, 256)
    assert second.size == (32, 32)
    assert second.getpixel((1, 1)) == (153, 128, 245)
    assert path.read_bytes() == original


@pytest.mark.parametrize(
    "rows,green", [(False, False), (True, True), (True, False), (False, True)]
)
def test_identify_and_orient_external_map(tmp_path, rows, green):
    source = tmp_path / "input.glb"
    save_input(source, "oblique")
    meta = prepare(source, tmp_path)
    original = np.array(Image.open(tmp_path / "map-1.png"))
    external = original.copy()
    if rows:
        external = external[::-1]
    if green:
        external[:, :, 1] = 255 - external[:, :, 1]
    Image.fromarray(external).save(tmp_path / "external.png")
    assert match_map(tmp_path, meta) == {
        "target": 1,
        "flipRows": rows,
        "directx": green,
    }
    out = tmp_path / "test.glb"
    mapped_input(tmp_path, meta, out, True, 1, 1, rows, green)
    np.testing.assert_array_equal(glb.load(out, 1)[2], original)
    np.testing.assert_array_equal(glb.load(out)[2], Image.open(tmp_path / "map-0.png"))
    np.testing.assert_array_equal(Image.open(tmp_path / "external.png"), external)


def test_ambiguous_or_flat_external_map(tmp_path):
    source = tmp_path / "input.glb"
    save_input(source, "oblique")
    meta = prepare(source, tmp_path)
    image = (tmp_path / "map-1.png").read_bytes()
    (tmp_path / "map-0.png").write_bytes(image)
    (tmp_path / "external.png").write_bytes(image)
    assert match_map(tmp_path, meta) is None
    (tmp_path / "external.png").write_bytes(picture())
    assert match_map(tmp_path, meta) is None


def test_glb_without_normal_or_tangent(tmp_path):
    path = tmp_path / "input.glb"
    glb.save(path, patch(0))
    doc = glb.document(path)
    attrs = doc.meshes[0].primitives[0].attributes
    attrs.NORMAL = attrs.TANGENT = None
    doc.save_binary(str(path))
    meta = prepare(path, tmp_path)
    assert meta["maps"] == 0
    src = glb.load(tmp_path / "source.glb")[0]
    assert src.tangent is not None
    np.testing.assert_array_equal(src.normal, np.tile([0, 0, 1], (4, 1)))


def test_studio_end_to_end(tmp_path):
    app = Workspace(tmp_path)
    original = (app.folder / "source.glb").read_bytes()
    with pytest.raises(ValueError):
        app.post("model.glb", b"bad")
    assert original == (app.folder / "source.glb").read_bytes()
    app.post("model.obj", QUAD)
    assert app.texture is None
    app.post("map", picture())
    options = json.dumps({"budget": 1024, "strength": 1, "directx": True})
    with pytest.raises(ValueError):
        app.post("start", b'{"budget":-2,"strength":1}')
    try:
        app.post("start", options)
        app.post("cancel", b"")
        assert app.status()["state"] == "idle"
        app.post("start", options)
        app.process.wait(timeout=30)
        status = app.status()
        assert status["state"] == "ready", status
        assert status["triangles"] == 1024
        output = glb.load(app.file("result.glb"))[0]
        assert np.ptp(output.pos[:, 2]) > 0.001
        assert not json.loads(app.file("report.json").read_text())["parameters"][
            "flip_green"
        ]
        assert glb.load(app.job / "input.glb")[2].getpixel((0, 0)) == (153, 127, 245)
        app.post("clear-model", b"")
        assert app.file("result.glb") is None
    finally:
        app.cancel()


def test_local_endpoints(tmp_path):
    with serve(Workspace(tmp_path)) as server:
        thread = threading.Thread(target=server.serve_forever)
        thread.start()
        try:

            def request(path, method="GET", headers=None):
                connection = HTTPConnection(server.host, timeout=5)
                try:
                    connection.request(method, path, headers=headers or {})
                    response = connection.getresponse()
                    return response.status, response.read()
                finally:
                    connection.close()

            assert request("/")[0] == 404
            assert request(server.prefix + "../server.py")[0] == 404
            assert request(server.prefix + "cancel", "POST")[0] == 403
            assert (
                request(server.prefix + "info", headers={"Host": "invalid"})[0] == 404
            )
            code, page = request(server.prefix)
            assert code == 200 and b"Relief Studio" in page
            assert request(server.prefix + "source.glb")[1][:4] == b"glTF"
        finally:
            server.shutdown()
            thread.join()
