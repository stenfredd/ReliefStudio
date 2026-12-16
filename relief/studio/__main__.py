"""Launch Relief as a private local desktop window."""

import argparse
import json
import os
import subprocess
import sys
import tempfile
import threading
import webbrowser
from pathlib import Path

from ..runtime import browser_path, python_command
from .formats import INPUTS
from .server import WEB, Workspace, serve


def install():
    folder = (
        Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local/share"))
        / "applications"
    )
    folder.mkdir(parents=True, exist_ok=True)
    file = folder / "relief-studio.desktop"
    if file.exists() and "X-Relief-Studio=true" not in file.read_text():
        raise FileExistsError(file)
    root = WEB.parents[2]
    command = " ".join(f'"{arg}"' for arg in python_command("relief.studio"))
    file.write_text(f"""[Desktop Entry]
Type=Application
Name=Relief Studio
Comment=Восстановление рельефа 3D-моделей по картам нормалей
Exec={command}
Path={root}
Icon={WEB / "logo.svg"}
Categories=Graphics;3DGraphics;
Terminal=false
X-Relief-Studio=true
""")
    print(file)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "model",
        nargs="?",
        type=Path,
        help="Открыть модель при запуске (" + ", ".join(INPUTS) + ")",
    )
    parser.add_argument(
        "--install", action="store_true", help="Добавить ярлык в меню приложений Linux"
    )
    parser.add_argument(
        "--no-open", action="store_true", help="Вывести адрес без запуска окна"
    )
    parser.add_argument("--port", type=int, default=0)
    args = parser.parse_args()
    if args.install:
        if sys.platform != "linux":
            parser.error("Ярлык --install предназначен для Linux.")
        return install()
    with tempfile.TemporaryDirectory(prefix="relief-") as tmp:
        app = Workspace(Path(tmp))
        if args.model:
            if not args.model.is_file() or args.model.suffix[1:].lower() not in INPUTS:
                parser.error("Укажите файл модели (" + ", ".join(INPUTS) + ").")
            if args.model.stat().st_size > 256 * 1024**2:
                parser.error("Лимит размера модели — 256 МБ.")
            try:
                app.load(args.model, args.model.name)
            except (ValueError, OSError, TypeError, KeyError, IndexError) as exc:
                parser.error(str(exc))
        with serve(app, args.port) as http:
            url = f"http://{http.host}{http.prefix}"
            if args.model and app.meta.get("rig"):
                url += "#pose"
            print(url, flush=True)
            server = threading.Thread(target=http.serve_forever, daemon=True)
            server.start()
            try:
                browser = browser_path()
                if not args.no_open and browser:
                    # A clean browser profile keeps sessions isolated. Ask where
                    # to save the model instead of silently choosing Downloads.
                    default = Path(tmp) / "browser" / "Default"
                    default.mkdir(parents=True)
                    (default / "Preferences").write_text(
                        json.dumps({"download": {"prompt_for_download": True}})
                    )
                    subprocess.run(
                        [
                            browser,
                            "--app=" + url,
                            "--no-first-run",
                            "--no-default-browser-check",
                            "--disable-background-networking",
                            "--disable-sync",
                            "--disable-extensions",
                            "--window-size=1440,930",
                            "--user-data-dir=" + str(Path(tmp) / "browser"),
                        ],
                        check=True,
                    )
                elif args.no_open:
                    server.join()
                else:
                    # Safari and other default browsers do not return a handle
                    # to the window. Allow a reload to reconnect before exit.
                    app.follow_tab = True
                    if not webbrowser.open(url):
                        parser.error(
                            "Не удалось запустить браузер. Используйте --no-open."
                        )
                    while True:
                        app.tab_closed.wait()
                        server.join(timeout=3)
                        if app.tab_closed.is_set():
                            break
            except KeyboardInterrupt:
                pass
            finally:
                http.shutdown()
                with app.lock:
                    app.cancel()


if __name__ == "__main__":
    main()
