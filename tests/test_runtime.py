"""Portable runtime selection without requiring a system Blender installation."""

import sys
import threading
from http.client import HTTPConnection

import pytest

from relief import runtime
from relief.studio.server import Workspace, serve


@pytest.mark.parametrize(
    "platform, relative",
    [
        ("linux", "blender/blender"),
        ("win32", "blender/blender.exe"),
        ("darwin", "Blender.app/Contents/MacOS/Blender"),
    ],
)
def test_bundle_paths(tmp_path, monkeypatch, platform, relative):
    executable = tmp_path / "Программа с пробелами" / relative
    root = tmp_path / "Программа с пробелами"
    executable.parent.mkdir(parents=True)
    executable.touch()
    monkeypatch.setattr(runtime, "BUNDLED", True)
    monkeypatch.setattr(sys, "prefix", str(root / "python"))
    monkeypatch.setattr(sys, "platform", platform)
    assert runtime.blender_path() == str(executable)
    command = runtime.python_command("relief.studio.worker")
    assert "-I" in command and command[-2:] == ["-m", "relief.studio.worker"]
    executable.unlink()
    assert runtime.blender_path() is None
    with pytest.raises(ValueError, match="Blender"):
        runtime.require_blender()


def test_browser_tab_close_and_reload(tmp_path):
    app = Workspace(tmp_path)
    app.follow_tab = True
    with serve(app) as server:
        thread = threading.Thread(target=server.serve_forever)
        thread.start()
        try:

            def request(path, method, headers=None):
                connection = HTTPConnection(server.host, timeout=5)
                try:
                    connection.request(
                        method, server.prefix + path, headers=headers or {}
                    )
                    response = connection.getresponse()
                    response.read()
                    return response.status
                finally:
                    connection.close()

            assert request("tab-closed", "POST") == 403
            assert not app.tab_closed.is_set()
            headers = {"Origin": "http://" + server.host, "X-Relief": "1"}
            assert request("tab-closed", "POST", headers) == 200
            assert app.tab_closed.is_set()
            assert request("info", "GET") == 200
            assert not app.tab_closed.is_set()
        finally:
            server.shutdown()
            thread.join()
