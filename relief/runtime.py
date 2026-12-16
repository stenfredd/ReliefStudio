"""Find the private runtime in a release, or system tools in a checkout."""

import os
import shutil
import subprocess
import sys
from pathlib import Path

BUNDLED = (Path(sys.prefix) / "RELIEF_STUDIO").is_file()
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def blender_path():
    if not BUNDLED:
        return shutil.which("blender")
    base = Path(sys.prefix).parent
    path = (
        base
        / {
            "linux": "blender/blender",
            "win32": "blender/blender.exe",
            "darwin": "Blender.app/Contents/MacOS/Blender",
        }[sys.platform]
    )
    return str(path) if path.is_file() else None


def require_blender():
    path = blender_path()
    if not path:
        if BUNDLED:
            raise ValueError("Blender отсутствует в сборке. Распакуйте архив целиком.")
        raise ValueError(
            "Для этой операции нужен Blender. Установите его и перезапустите Studio."
        )
    return path


def python_command(module):
    # Workers must use this distribution's modules even if started from
    # a directory containing a Python checkout or user site customizations.
    flags = ["-I", "-B"] if BUNDLED else []
    return [sys.executable, *flags, "-X", "utf8", "-m", module]


def browser_path():
    if sys.platform == "win32":
        for key in ("ProgramFiles(x86)", "ProgramFiles", "LOCALAPPDATA"):
            if key not in os.environ:
                continue
            for name in (
                "Microsoft/Edge/Application/msedge.exe",
                "Google/Chrome/Application/chrome.exe",
            ):
                path = Path(os.environ[key]) / name
                if path.is_file():
                    return str(path)
        return None
    if sys.platform == "darwin":
        for base in (Path("/Applications"), Path.home() / "Applications"):
            for name in ("Google Chrome", "Chromium", "Microsoft Edge"):
                path = base / f"{name}.app/Contents/MacOS/{name}"
                if path.is_file():
                    return str(path)
    return shutil.which("chromium") or shutil.which("google-chrome")
