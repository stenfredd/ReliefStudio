"""Cross-build portable releases on Linux x86_64 using Python 3.12+."""

import argparse
import hashlib
import json
import plistlib
import shutil
import subprocess
import tarfile
import tempfile
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CACHE = ROOT / "runs/release-cache"
DIST = ROOT / "dist"
VERSION = "0.1.0-rc1"
PREFIX = f"ReliefStudio-{VERSION}"
TARGETS = {
    # suffix, Blender digest, CPython target, CPython digest
    "linux": (
        "linux-x64.tar.xz",
        "32949925325bb85ee4273ea4c05841aa7abad81c5549c1543409f6824bc182fe",
        "x86_64-unknown-linux-gnu",
        "af8720bd1e0d71d84f3da6cbf0d8ac93fc1bc381e868f173c880a3f134bd0b19",
    ),
    "windows": (
        "windows-x64.zip",
        "7545c1e6e505297e8ba63d2cd6939daeba6c90c91946a8f6b7ef741e334b8005",
        "x86_64-pc-windows-msvc",
        "2f672c11688b2da2978d8cdad544ae6b8260e015a913f0890b57855da0d7a69d",
    ),
    "macos": (
        "macos-arm64.dmg",
        "06033f8b57a87dc29cd93ad0046cb9b8aabfdcc7f03414bf31d652670da7288f",
        "aarch64-apple-darwin",
        "31560ea435133f1f81691492e56a84471e618ce242a835eb87e24c79c57c993c",
    ),
}
SOURCES = {
    "blender-5.3.1.tar.xz": "784779a55687f1aeefecf5505c53fb4dc33825835f8423893cca60100b454b4d",
    "blender-with-libraries-5.3.0.tar.xz": "7998a6a572c033af80fedd40697d44afa345c92807e52381a47bcf6ed8a48d53",
}


def run(*args, cwd=ROOT):
    subprocess.run(args, cwd=cwd, check=True)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fetch(url, expected, name=None):
    path = CACHE / (name or url.split("/")[-1])
    if not path.exists():
        print(f"Downloading {path.name}", flush=True)
        tmp = path.with_suffix(path.suffix + ".part")
        run("curl", "--proto", "=https", "-fsSL", "--retry", "3", url, "-o", tmp)
        if digest(tmp) != expected:
            raise ValueError(f"Bad SHA256 for {url}")
        tmp.replace(path)
    elif digest(path) != expected:
        raise ValueError(f"Bad SHA256 for {path}")
    return path


def install_python(target, root):
    _, _, triple, sha = TARGETS[target]
    name = f"cpython-3.14.11+20261215-{triple}-install_only_stripped.tar.gz"
    archive = fetch(
        f"https://github.com/astral-sh/python-build-standalone/releases/download/20261215/{name}",
        sha,
    )
    with tarfile.open(archive) as src:
        src.extractall(root, filter="data")
    runtime = root / "python"
    (runtime / "RELIEF_STUDIO").write_text(VERSION)
    lib = "Lib" if target == "windows" else "lib/python3.14"
    site = runtime / lib / "site-packages"
    wheels = json.loads((HERE / "wheels.json").read_text())
    for variants in wheels.values():
        with zipfile.ZipFile(
            fetch(*(variants.get("all") or variants[target]))
        ) as wheel:
            # Pinned wheels only contain files relative to site-packages.
            if any(".data/" in n for n in wheel.namelist()):
                raise ValueError(f"Unsupported wheel layout: {wheel.filename}")
            wheel.extractall(site)
    shutil.copytree(
        ROOT / "relief",
        site / "relief",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )
    notices = fetch(
        "https://codeload.github.com/astral-sh/python-build-standalone/tar.gz/refs/tags/20261215",
        "05b0f102c23732e11ebeab2a65e5e16c378cd786eaf59c4337772ec15f023fb0",
        "pbs-src.tar.gz",
    )
    with tarfile.open(notices) as src:
        for entry in src:
            if entry.isfile() and Path(entry.name).name.startswith("LICENSE"):
                (root / "licenses/python" / Path(entry.name).name).write_bytes(
                    src.extractfile(entry).read()
                )


def install_blender(target, root, work):
    suffix, sha, *_ = TARGETS[target]
    archive = fetch(
        f"https://download.blender.org/release/Blender5.3/blender-5.3.1-{suffix}", sha
    )
    if target == "linux":
        (root / "blender").mkdir()
        run("tar", "-xf", archive, "--strip-components=1", "-C", root / "blender")
    elif target == "windows":
        with zipfile.ZipFile(archive) as src:
            src.extractall(work)
        (work / archive.stem).rename(root / "blender")
    else:
        tool = fetch(
            "https://github.com/ip7z/7zip/releases/download/26.06/7z2606-linux-x64.tar.xz",
            "2b539cf067b2ad48e1baa5093dbaa8818b73542d1222a0ffde9dc5f2922ea62e",
            "7z.tar.xz",
        )
        with tarfile.open(tool) as src:
            src.extract("7zz", work, filter="data")
        run(work / "7zz", "x", "-y", archive, "Blender/Blender.app/*", cwd=work)
        (work / "Blender/Blender.app").rename(root / "Blender.app")


def windows_launcher(root, work):
    tool = fetch(
        "https://github.com/mstorsjo/llvm-mingw/releases/download/20261215/llvm-mingw-20261215-ucrt-ubuntu-22.04-x86_64.tar.xz",
        "7f4e94c4c3a22644d55d161c15c3c0cb4aae2373a83af87e460bb8c0af7058be",
    )
    run("tar", "-xf", tool, "-C", work)
    llvm = work / tool.name.removesuffix(".tar.xz")
    shutil.copyfile(llvm / "LICENSE.TXT", root / "licenses/llvm-mingw.txt")
    run(
        llvm / "bin/x86_64-w64-mingw32-clang",
        "-O2",
        "-municode",
        "-mwindows",
        "-Wl,--no-insert-timestamp",
        HERE / "windows.c",
        "-o",
        root / "Relief Studio.exe",
    )


def install_docs(root):
    # Keep relative links usable offline, including those in SOURCES.md.
    files = [
        "README.md",
        "SOURCES.md",
        "LICENSE",
        "relief/studio/README.md",
        "relief/studio/web/logo.svg",
        "docs/guide.md",
        "docs/cli.md",
        "docs/plan.md",
        "docs/research.md",
        "docs/relief-studio.jpg",
        "docs/print-check.jpg",
    ]
    for pattern in ("*.csv", "*.json"):
        files.extend(p.relative_to(ROOT) for p in (ROOT / "benchmarks").rglob(pattern))
    for name in files:
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, root / name)


def assemble(target, work):
    mac = target == "macos"
    app = work / ("Relief Studio.app" if mac else "ReliefStudio")
    root = app / "Contents/Resources" if mac else app
    (root / "licenses/python").mkdir(parents=True)
    (root / "packaging").mkdir()
    for file in ("wheels.json", "README.md", "windows.c", "build.py", "smoke.py"):
        shutil.copyfile(HERE / file, root / "packaging" / file)
    install_docs(root)
    shutil.copyfile(HERE / "README.txt", root / "README.txt")
    install_python(target, root)
    install_blender(target, root, work)
    if target == "windows":
        windows_launcher(root, work)
    else:
        launcher = app / "Relief-Studio"
        if mac:
            launcher = app / "Contents/MacOS/ReliefStudio"
            launcher.parent.mkdir()
            (app / "Contents/Info.plist").write_bytes(
                plistlib.dumps(
                    {
                        "CFBundleIdentifier": "org.reliefstudio.desktop",
                        "CFBundleExecutable": launcher.name,
                        "CFBundleName": "Relief Studio",
                        "CFBundlePackageType": "APPL",
                        "LSMinimumSystemVersion": "13.0",
                        "CFBundleVersion": "1",
                        "CFBundleShortVersionString": VERSION.split("-")[0],
                    }
                )
            )
        rel = "../Resources" if mac else "."
        launcher.write_text(f"""#!/bin/sh
set -eu
base=$(CDPATH= cd -- "$(dirname -- "$0")/{rel}" && pwd -P)
exec "$base/python/bin/python3" -I -B -X utf8 -m relief.studio "$@"
""")
        launcher.chmod(0o755)
    return app


def portable_metadata(entry):
    # Avoid recording the build machine's account name or group in a release.
    entry.uid = entry.gid = 0
    entry.uname = entry.gname = "root"
    return entry


def package(target):
    suffix = {
        "linux": "linux-x64.tar.gz",
        "macos": "macos-arm64.tar.gz",
        "windows": "windows-x64.zip",
    }[target]
    output = DIST / f"{PREFIX}-{suffix}"
    print(f"Building {output.name}", flush=True)
    with tempfile.TemporaryDirectory(dir=CACHE) as folder:
        work = Path(folder)
        app = assemble(target, work)
        archive = work / output.name
        if target == "windows":
            with zipfile.ZipFile(
                archive, "w", zipfile.ZIP_DEFLATED, compresslevel=2
            ) as dst:
                for file in sorted(app.rglob("*")):
                    if file.is_file():
                        dst.write(file, file.relative_to(work))
        else:
            with tarfile.open(archive, "w:gz", compresslevel=2) as dst:
                dst.add(app, arcname=app.name, filter=portable_metadata)
        archive.replace(output)
    return output


def sources():
    shutil.copyfile(ROOT / "SOURCES.md", DIST / "SOURCES.md")
    yield DIST / "SOURCES.md"
    path = DIST / f"{PREFIX}-source.tar.gz"
    run("git", "archive", "--format=tar.gz", f"--prefix={PREFIX}/", "-o", path, "HEAD")
    yield path
    for name, sha in SOURCES.items():
        path = DIST / name
        shutil.copyfile(fetch("https://download.blender.org/source/" + name, sha), path)
        yield path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", choices=[*TARGETS, "sources", "all"])
    args = parser.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    DIST.mkdir(exist_ok=True)
    targets = [*TARGETS, "sources"] if args.target == "all" else [args.target]
    for target in targets:
        outputs = sources() if target == "sources" else [package(target)]
        for path in outputs:
            checksum = f"{digest(path)}  {path.name}\n"
            path.with_name(path.name + ".sha256").write_text(checksum)
            print(checksum, end="", flush=True)


if __name__ == "__main__":
    main()
