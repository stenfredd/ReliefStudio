"""Run with the extracted Python, never a development environment."""

import json
import sys
import tempfile
from pathlib import Path

from relief.runtime import BUNDLED, blender_path
from relief.studio.server import WEB, Workspace


def main():
    runtime = Path(sys.prefix).resolve()
    assert BUNDLED and WEB.resolve().is_relative_to(runtime)
    assert (WEB / "index.html").is_file()
    assert Path(blender_path()).resolve().is_relative_to(runtime.parent)
    print("Bundled Blender", blender_path(), flush=True)
    with tempfile.TemporaryDirectory(prefix="Relief Test ") as folder:
        app = Workspace(Path(folder))
        try:
            app.start({"strength": 1, "budget": 40000, "guard": True})
            app.process.wait(timeout=180)
            status = app.status()
            if status["state"] != "ready":
                print((app.job / "log").read_text(errors="replace"))
            assert status["state"] == "ready" and status["guard"], status
            print(status, flush=True)
            for kind in ("stl", "fbx"):
                app.export({"result": True, "format": kind, "check": kind == "stl"})
                app.exporter.wait(timeout=180)
                status = app.status(True)
                if status["state"] != "ready":
                    print((app.folder / "export/log").read_text(errors="replace"))
                assert status["state"] == "ready", status
                print(status, flush=True)
            data = app.file("posed.fbx").read_bytes()
            info = app.post("model.fbx", data, "test.fbx")
            assert info["triangles"] == status["triangles"]
            app.post("export", json.dumps({"result": False, "format": "3mf"}))
            app.cancel()
            assert not app.running()
        finally:
            app.cancel()


if __name__ == "__main__":
    main()
