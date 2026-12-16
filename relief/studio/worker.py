"""One cancellable reconstruction process per job."""

import argparse
import json
import sys
from pathlib import Path

from .. import reconstruct
from .assets import mapped_input
from .rig import transfer


def work(job):
    config = json.loads((job / "config.json").read_text())

    def progress(label):
        temp = job / "progress.tmp"
        temp.write_text(label)
        temp.replace(job / "progress")

    progress("Подготовка текстур")
    source = job / "input.glb"
    mapped_input(
        job.parent,
        config["meta"],
        source,
        config["external"],
        config["target"],
        config["strength"],
        flip_rows=config.get("flip_rows", False),
        directx=config.get("directx", False),
    )
    parser = argparse.ArgumentParser()
    reconstruct.register(parser.add_subparsers(dest="command"))
    args = parser.parse_args(
        ["scene", str(source), "--out", str(job / "output"), *config["flags"]]
    )

    def export_skin(folder, scene, mesh, partition):
        progress("Перенос весов костей")
        transfer(
            job.parent / "source.skin",
            folder / "result.skin",
            config["meta"],
            scene,
            mesh,
            partition,
        )

    reconstruct.run(args, progress, export_skin if config["meta"].get("rig") else None)


if __name__ == "__main__":
    path = Path(sys.argv[1])
    try:
        work(path)
    except Exception as exc:
        (path / "failure").write_text(str(exc)[:600])
        raise
