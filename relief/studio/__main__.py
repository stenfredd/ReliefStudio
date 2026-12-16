"""Launch Relief as a private local desktop window."""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import webbrowser
from pathlib import Path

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
    file.write_text(f"""[Desktop Entry]
Type=Application
Name=Relief Studio
Comment=Восстановление рельефа 3D-моделей по картам нормалей
Exec="{sys.executable}" -m relief.studio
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
                browser = shutil.which("chromium") or shutil.which("google-chrome")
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
                else:
                    if not args.no_open:
                        webbrowser.open(url)
                    server.join()
            except KeyboardInterrupt:
                pass
            finally:
                http.shutdown()
                with app.lock:
                    app.cancel()


if __name__ == "__main__":
    main()
