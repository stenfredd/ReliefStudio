"""Loopback-only UI, with an isolated workspace for the lifetime of the window."""

import json
import mimetypes
import os
import secrets
import shutil
import signal
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote

from ..runtime import NO_WINDOW, blender_path, python_command
from .assets import match_map, prepare, read_map
from .example import example
from .formats import INPUTS, OUTPUTS, PRINT_OUTPUTS

MODEL_PATHS = {"model." + ext for ext in INPUTS}
EXPORT_PATHS = {"posed." + ext for ext in OUTPUTS + PRINT_OUTPUTS} | {"preview.glb"}

WEB = Path(__file__).with_name("web")
STATIC = {f.name: f for f in WEB.iterdir() if f.is_file()}
# ES modules require a JavaScript MIME type. Windows registry associations
# can override the stdlib defaults for .js and .css.
WEB_TYPES = {
    ".js": "text/javascript",
    ".css": "text/css",
    ".html": "text/html",
    ".svg": "image/svg+xml",
    ".woff2": "font/woff2",
}
ERRORS = {
    "No compatible primitives": "Нет пригодных частей с картой нормалей. Проверьте UV, выбранную часть и топологию модели.",
    "Combining scene": "Не удаётся объединить части. Отключите соединение границ или проверьте топологию.",
    "Invalid GLB": "Файл повреждён или не соответствует GLB 2.0.",
    "Expected uncompressed": "Нужна треугольная сетка без сжатия Draco.",
    "Expected untransformed": "Используйте карту без преобразования UV на канале TEXCOORD_0.",
    "Expected embedded": "Встройте текстуры в GLB при экспорте.",
    "CG did not converge": "Не удалось восстановить рельеф. Снизьте интенсивность или отключите автоподбор.",
    "Local backtracking": "Не удалось устранить дефекты. Снизьте интенсивность или увеличьте детализацию.",
    "Distinct vertex": "Слишком близкие вершины сливаются при экспорте. Проверьте масштаб модели.",
}


def readable(message):
    for key, text in ERRORS.items():
        if message.startswith(key):
            return text
    if message and any("А" <= c <= "я" for c in message):
        return message[:350]
    return "Проверьте файл, развёртку и настройки. " + message[:200]


def settings(values, meta, external):
    if not isinstance(values, dict):
        raise TypeError("Неверные настройки.")
    budget = values.get("budget")
    strength = values.get("strength")
    target = values.get("target", -1)
    if type(budget) is not int or not meta["triangles"] <= budget <= 8000000:
        raise ValueError("Проверьте число треугольников.")
    if type(strength) not in (int, float) or not 0.01 <= strength <= 2:
        raise ValueError("Проверьте интенсивность.")
    if type(target) is not int or not -1 <= target < len(meta["slots"]):
        raise ValueError("Укажите часть модели.")
    if external and target >= 0 and not meta["slots"][target]["uv"]:
        raise ValueError("У выбранной части нет UV-развёртки.")
    flags = ["--budget", str(budget)]
    for key, argv in {
        "guard": ["--guard", "blender"],
        "auto": ["--auto-regularization"],
        "neutral": ["--neutral-xy"],
        "xyz": ["--xyz-steps", "24"],
        "weld": ["--weld", "0.000001"],
    }.items():
        if values.get(key) is True:
            flags.extend(argv)
    # For mixed inputs only the external texture needs conversion from DirectX.
    directx = values.get("directx") is True
    if directx and not external:
        flags.append("--flip-green")
    return {
        "flags": flags,
        "directx": directx and external,
        "flip_rows": values.get("flipRows") is True and external,
        "strength": strength,
        "target": target,
        "external": external,
        "meta": meta,
    }


class Workspace:
    def __init__(self, root):
        self.root = root
        self.lock = threading.RLock()
        self.tab_closed = threading.Event()
        self.follow_tab = False
        self.process = None
        self.exporter = None
        self.meta = None
        self.texture = None
        self.model_name = self.map_name = ""
        self.job = None
        self.demo = True
        self.match = None
        self.load(None)

    def running(self):
        return any(p and p.poll() is None for p in (self.process, self.exporter))

    def cancel(self):
        for process in (self.process, self.exporter):
            if not process or process.poll() is not None:
                continue
            try:
                if os.name == "nt":
                    # Stop the Blender subprocess together with its Python worker.
                    subprocess.run(
                        [
                            str(
                                Path(os.environ["SystemRoot"]) / "System32/taskkill.exe"
                            ),
                            "/F",
                            "/T",
                            "/PID",
                            str(process.pid),
                        ],
                        creationflags=NO_WINDOW,
                        check=False,
                        timeout=5,
                    )
                else:
                    os.killpg(process.pid, signal.SIGTERM)
                process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                if os.name == "nt":
                    process.kill()
                else:
                    os.killpg(process.pid, signal.SIGKILL)
                process.wait()
            except ProcessLookupError:
                pass
            if process is self.process:
                self.process = None
        self.exporter = None

    def load(self, path, filename="", fbx_options=None):
        stage = self.root / "stage"
        if stage.exists():
            shutil.rmtree(stage)
        stage.mkdir()
        meta = example(stage) if path is None else prepare(path, stage, fbx_options)
        if path and self.texture and not self.demo:
            shutil.copyfile(self.folder / "external.png", stage / "external.png")
        else:
            self.texture = None if path else [1024, 1024]
        self.folder = self.root / "model"
        if self.folder.exists():
            shutil.rmtree(self.folder)
        stage.rename(self.folder)
        self.model_name = filename if path else "Vase.glb"
        if path is None:
            self.map_name = "Vase_normal.png"
        self.demo = path is None
        self.meta = meta
        self.match = match_map(self.folder, meta) if self.texture and path else None
        self.job = None
        self.process = None
        self.exporter = None

    def info(self):
        return dict(
            self.meta,
            example=self.demo,
            followTab=self.follow_tab,
            modelName=self.model_name,
            mapName=self.map_name,
            external=self.texture,
            match=self.match,
            blender=bool(blender_path()),
        )

    def start(self, params):
        if self.running():
            raise ValueError("Дождитесь окончания обработки.")
        if not any(slot["uv"] for slot in self.meta["slots"]):
            raise ValueError("Для рельефа нужна модель с UV-развёрткой.")
        if not self.texture and not self.meta["maps"]:
            raise ValueError("Добавьте карту нормалей.")
        if not self.meta["triangles"]:
            raise ValueError("Добавьте 3D-модель.")
        config = settings(params, self.meta, bool(self.texture))
        if self.job and self.job.exists():
            shutil.rmtree(self.job)
        self.job = self.folder / "job"
        self.process = self.launch("worker", self.job, config)

    def launch(self, module, folder, config):
        folder.mkdir()
        (folder / "config.json").write_text(json.dumps(config))
        with (folder / "log").open("w") as log:
            return subprocess.Popen(
                [*python_command("relief.studio." + module), str(folder)],
                stdout=log,
                stderr=log,
                start_new_session=os.name != "nt",
                creationflags=NO_WINDOW,
                env={**os.environ, "OPENBLAS_NUM_THREADS": "1"},
            )

    def export(self, params):
        if not isinstance(params, dict) or not self.meta["triangles"]:
            raise ValueError("Добавьте модель.")
        if params.get("result") and self.status()["state"] != "ready":
            raise ValueError("Сначала восстановите рельеф.")
        params["rig"] = self.meta.get("rig")
        folder = self.folder / "export"
        if folder.exists():
            shutil.rmtree(folder)
        self.exporter = self.launch("printing", folder, params)
        return self.status(True)

    def status(self, export=False):
        process = self.exporter if export else self.process
        folder = self.folder / "export" if export else self.job
        if process is None:
            return {"state": "idle"}
        if process.poll() is None:
            stage = folder / "progress"
            return {
                "state": "running",
                "label": stage.read_text(encoding="utf-8")
                if stage.exists()
                else "Запуск обработки",
            }
        if process.returncode:
            failure = folder / "failure"
            return {
                "state": "failed",
                "error": readable(
                    failure.read_text(encoding="utf-8")
                    if failure.exists()
                    else "Процесс был прерван. Попробуйте уменьшить детализацию."
                ),
            }
        if export:
            return {
                "state": "ready",
                **json.loads((folder / "report.json").read_text()),
            }
        report = json.loads((self.job / "output" / "report.json").read_text())
        fixed = sum(p["status"] != "reconstructed" for p in report["parts"])
        return {
            "state": "ready",
            "triangles": report["total_triangles"],
            "fixed": fixed,
            "warning": report.get("warning"),
            "size": report["result_bytes"],
            "guard": report["guard"]["bvh"],
        }

    def file(self, name):
        if name in STATIC:
            return STATIC[name]
        if name in ("source.glb", "source.skin"):
            return self.folder / name
        if name == "texture.png":
            return self.folder / ("external.png" if self.texture else "map-0.png")
        if name in ("result.glb", "result.skin", "report.json") and self.job:
            return self.job / "output" / name
        if name in EXPORT_PATHS and self.exporter and self.exporter.poll() == 0:
            return self.folder / "export" / name
        return None

    def post(self, name, body, filename=""):
        if name == "cancel":
            self.cancel()
            return self.status()
        if self.running():
            raise ValueError("Сначала остановите обработку.")
        self.exporter = None
        if name == "export":
            return self.export(json.loads(body))
        if name == "start":
            self.start(json.loads(body))
            return self.status()
        if name == "example":
            self.load(None)
        elif name == "fbx-options":
            options = json.loads(body)
            enabled = options.get("enabled")
            if (
                not self.meta.get("fbx")
                or not isinstance(enabled, list)
                or len(enabled) != len(self.meta["fbx"]["parts"])
                or not all(type(v) is bool for v in enabled)
                or not any(enabled)
            ):
                raise ValueError("Выберите хотя бы одну часть FBX.")
            self.load(self.folder / "converted.glb", self.model_name, options)
        elif name in MODEL_PATHS or name == "map":
            path = self.root / name
            path.write_bytes(body)
            try:
                if name == "map":
                    data, size = read_map(path)
                    (self.folder / "external.png").write_bytes(data)
                    self.map_name = filename
                    self.texture = list(size)
                    self.demo = False
                    self.match = match_map(self.folder, self.meta)
                else:
                    self.load(path, filename)
            finally:
                path.unlink(missing_ok=True)
        elif name == "clear-model":
            self.match = None
            self.meta = {
                "slots": [],
                "maps": 0,
                "vertices": 0,
                "triangles": 0,
                "skipped": 0,
            }
            if self.demo:
                self.texture = None
                (self.folder / "external.png").unlink(missing_ok=True)
            self.demo = False
            (self.folder / "source.glb").unlink(missing_ok=True)
            (self.folder / "source.skin").unlink(missing_ok=True)
        elif name == "clear-map":
            self.match = None
            self.texture = None
            self.demo = False
            (self.folder / "external.png").unlink(missing_ok=True)
        else:
            raise ValueError("Неизвестная команда.")
        self.process = None
        self.job = None
        return self.info()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def headers_for(self, size, kind, code=200):
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(size))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data: blob:; frame-ancestors 'none'; base-uri 'none'",
        )
        self.end_headers()

    def reply(self, value, code=200):
        data = json.dumps(value).encode()
        self.headers_for(len(data), "application/json", code)
        self.wfile.write(data)

    def handle_app(self, post):
        app = self.server.app
        if self.headers.get("Host") != self.server.host or not self.path.startswith(
            self.server.prefix
        ):
            return self.reply({}, 404)
        key = self.path[len(self.server.prefix) :].partition("?")[0] or "index.html"
        if post:
            if (
                self.headers.get("Origin") != "http://" + self.server.host
                or self.headers.get("X-Relief") != "1"
            ):
                return self.reply({}, 403)
            length = int(self.headers.get("Content-Length", "0"))
            limit = (
                256 * 1024**2
                if key.startswith("model.")
                else (
                    64 * 1024**2
                    if key == "map"
                    else (4 * 1024**2 if key == "export" else 8192)
                )
            )
            if not 0 <= length <= limit:
                return self.reply(
                    {
                        "error": "Файл слишком большой. Лимит для модели 256 МБ, для карты 64 МБ."
                    },
                    413,
                )
            data = self.rfile.read(length)
            if key == "tab-closed" and app.follow_tab:
                app.tab_closed.set()
                return self.reply({})
            filename = unquote(self.headers.get("X-Filename", ""))[:255]
            with app.lock:
                return self.reply(app.post(key, data, filename))
        with app.lock:
            if key == "info":
                app.tab_closed.clear()
                return self.reply(app.info())
            if key == "status":
                return self.reply(app.status())
            if key == "export-status":
                return self.reply(app.status(True))
            path = app.file(key)
            if not path or not path.is_file():
                return self.reply({}, 404)
            stream = path.open("rb")
        with stream:
            self.headers_for(
                os.fstat(stream.fileno()).st_size,
                WEB_TYPES.get(path.suffix)
                or mimetypes.guess_type(path)[0]
                or "application/octet-stream",
            )
            shutil.copyfileobj(stream, self.wfile)

    def dispatch(self, post):
        try:
            self.handle_app(post)
        except (BrokenPipeError, ConnectionResetError):
            pass
        except (
            ValueError,
            TypeError,
            IndexError,
            KeyError,
            AttributeError,
            OSError,
            ArithmeticError,
            RuntimeError,
        ) as exc:
            self.reply({"error": readable(str(exc))}, 400)

    def do_GET(self):
        self.dispatch(False)

    def do_POST(self):
        self.dispatch(True)


def serve(app, port=0):
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    server.app = app
    server.host = f"127.0.0.1:{server.server_port}"
    server.prefix = f"/{secrets.token_urlsafe(24)}/"
    return server
