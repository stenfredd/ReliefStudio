"""Verify scene reports and render a local gallery using Blender."""

import argparse
import csv
import json
import os
import subprocess
import tempfile
from dataclasses import replace
from pathlib import Path
from urllib.parse import quote

from relief import glb
from relief.reconstruct import digest
from relief.scene import Scene


def render(folder, report):
    dest = folder / "views"
    params = report["parameters"]
    src = Scene(Path(params["input"]), params["weld"])
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp) / "base.glb"
        glb.save_parts(
            base,
            [(p.name, replace(p.src, tangent=None)) for p in src.active + src.fixed],
        )
        dest.mkdir(exist_ok=True, parents=True)
        subprocess.run(
            [
                "blender",
                "-b",
                "--factory-startup",
                "-t",
                "8",
                "--python-exit-code",
                "1",
                "--python",
                Path(__file__).with_name("render_scene.py"),
                "--",
                base,
                folder,
                dest,
            ],
            check=True,
        )

    (dest / "manifest.json").write_text(json.dumps(manifest(folder)) + "\n")


def manifest(folder):
    return {
        "report": digest(folder / "report.json"),
        **{
            name: digest(folder / "views" / name)
            for name in [
                f"{shot}-{kind}.png"
                for shot in ("front", "angle", "detail")
                for kind in ("base", "result")
            ]
        },
    }


def checked(folder):
    report = json.loads((folder / "report.json").read_text())
    p = report["parameters"]
    if (
        p["command"] != "scene"
        or report["input_sha256"] != digest(Path(p["input"]))
        or report["result_sha256"] != digest(folder / "result.glb")
    ):
        raise ValueError(f"Mismatched scene report: {folder}")
    return report


def row(folder, report):
    p = report["parameters"]
    parts = report["parts"]
    active = [part["angles"] for part in parts if "angles" in part]
    fixed = sum(part["status"].startswith("fixed_") for part in parts)
    selected = report.get("auto_regularization", {}).get("selected", [])
    angle = report["angles"]["all"]
    seam = report["angles"].get("seam_faces")
    return {
        "run": folder.name,
        "model": Path(p["input"]).name,
        "active": len(active),
        "fixed": fixed,
        "excluded": len(parts) - len(active) - fixed,
        "weld": p["weld"],
        "budget": p["budget"],
        "regularization": p["regularization"],
        "auto_regularization": p.get("auto_regularization", False),
        "components_1000": selected.count(1000),
        "components_10": selected.count(10),
        "components_001": selected.count(0.01),
        "limit": p.get("max_displacement"),
        "capped_height": report.get("capped_height"),
        "capped_xyz": report.get("capped_xyz"),
        "rms_relative": report.get("displacement", {}).get("rms_relative"),
        "max_relative": report.get("displacement", {}).get("max_relative"),
        "peak_rss_kib": report.get("peak_rss_kib"),
        "xyz_steps": p["xyz_steps"],
        "pin_angle": p.get("pin_angle", 0),
        "neutral_xy": p["neutral_xy"],
        "auto_sample": p["auto_sample"],
        "face_samples": p["face_samples"],
        "input_triangles": report["source_triangles"],
        "total_triangles": report["total_triangles"],
        "base_median": round(angle["base_deg"][0], 4),
        "result_median": round(angle["result_deg"][0], 4),
        "base_p95": round(angle["base_deg"][1], 4),
        "result_p95": round(angle["result_deg"][1], 4),
        "seam_base_p95": round(seam["base_deg"][1], 4) if seam else None,
        "seam_result_p95": round(seam["result_deg"][1], 4) if seam else None,
        "improved_median": sum(a["result_deg"][0] < a["base_deg"][0] for a in active),
        "improved_p95": sum(a["result_deg"][1] < a["base_deg"][1] for a in active),
        "bad_faces": len(report["integrity"]["problem_faces"]),
        "base_intersections": report["guard"]["base_intersections"],
        "new_intersections": report["guard"].get("new_intersections"),
        "max_gap": report["seam_check"].get("max_gap"),
        "seconds": round(sum(report["seconds"].values()), 3),
        "bytes": (folder / "result.glb").stat().st_size,
        "result_sha256": report["result_sha256"],
    }


def gallery(data, path):
    items = []
    for folder, report in data:
        if manifest(folder) != json.loads(
            (folder / "views" / "manifest.json").read_text()
        ):
            raise ValueError(f"Stale views in {folder}, use --render")
        items.append(
            dict(
                row(folder, report),
                parts=report["parts"],
                source=report["input_sha256"],
                flip=report["parameters"]["flip_green"],
                selected=report.get("auto_regularization", {}).get("selected", []),
                path=quote(os.path.relpath(folder.resolve(), path.parent.resolve())),
            )
        )
    page = Path(__file__).with_name("scenes.html").read_text()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        page.replace(
            "/*data*/", json.dumps(items, allow_nan=False).replace("<", "\\u003c")
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", nargs="+", type=Path)
    parser.add_argument(
        "--render", action="store_true", help="Отрисовать ракурсы в Blender"
    )
    parser.add_argument(
        "--gallery", type=Path, help="Локальная HTML-страница с просмотром результатов"
    )
    parser.add_argument("--csv", type=Path, help="Сводная таблица")
    args = parser.parse_args()
    data = [(folder, checked(folder)) for folder in args.folders]
    if args.render:
        for folder, report in data:
            render(folder, report)
    if args.gallery:
        gallery(data, args.gallery)
    if args.csv:
        rows = [row(*item) for item in data]
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with args.csv.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
