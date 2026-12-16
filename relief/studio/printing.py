"""Bake the current pose and write static geometry in a cancellable worker."""

import json
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np

from .. import glb
from ..mesh import cross_faces, norm, pairing, smooth_normals
from ..runtime import NO_WINDOW, require_blender
from .formats import OUTPUTS, PRINT_OUTPUTS, write_model
from .rig import deform, palette


def stl(path, points, faces):
    records = np.empty(
        min(len(faces), 65536),
        dtype=[("normal", "<f4", 3), ("triangle", "<f4", (3, 3)), ("attribute", "<u2")],
    )
    records["attribute"] = 0
    with path.open("wb") as stream:
        stream.write(b"Relief Studio | mm".ljust(80, b"\0"))
        stream.write(len(faces).to_bytes(4, "little"))
        for start in range(0, len(faces), len(records)):
            batch = faces[start : start + len(records)]
            normal = cross_faces(points, batch)
            values = records[: len(batch)]
            values["normal"] = normal / norm(normal)[:, None]
            values["triangle"] = points[batch]
            values.tofile(stream)


def three_mf(path, points, faces):
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED, compresslevel=2) as archive:
        archive.writestr(
            "[Content_Types].xml",
            """<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
<Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/></Types>""",
        )
        archive.writestr(
            "_rels/.rels",
            """<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
<Relationship Target="/3D/3dmodel.model" Id="rel0" Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/></Relationships>""",
        )
        with archive.open("3D/3dmodel.model", "w") as stream:
            stream.write(b"""<model unit="millimeter" xml:lang="ru-RU" xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02">
<resources><object id="1" type="model"><mesh><vertices>""")

            def rows(data, fmt):
                for i in range(0, len(data), 8192):
                    stream.write(
                        "".join(fmt % tuple(row) for row in data[i : i + 8192]).encode()
                    )

            rows(points, '<vertex x="%.9g" y="%.9g" z="%.9g"/>')
            stream.write(b"</vertices><triangles>")
            rows(faces, '<triangle v1="%d" v2="%d" v3="%d"/>')
            stream.write(
                b'</triangles></mesh></object></resources><build><item objectid="1"/></build></model>'
            )


def plate(points, height):
    low, high = points.min(axis=0), points.max(axis=0)
    if high[2] <= low[2]:
        raise ValueError("У модели нет высоты по вертикали.")
    origin = (high + low) * 0.5
    origin[2] = low[2]
    return ((points - origin) * (height / (high[2] - low[2]))).astype("<f4")


def print_mesh(parts, height):
    positions, faces = [], []
    offset = 0
    for _, part in parts:
        positions.append(part.pos)
        faces.append(part.faces + offset)
        offset += len(part.pos)
    # Right-handed glTF Y-up -> right-handed print bed Z-up.
    points = np.concatenate(positions)[:, [0, 2, 1]]
    points[:, 1] *= -1
    points = plate(points, height)
    points, link = np.unique(points, axis=0, return_inverse=True)
    return points, link[np.concatenate(faces)]


def write(folder, config):
    def progress(label):
        (folder / "progress").write_text(label, encoding="utf-8")

    kind = config["format"]
    height = config.get("height", 100)
    if kind not in OUTPUTS + PRINT_OUTPUTS or (
        kind in PRINT_OUTPUTS and not 1 <= height <= 3000
    ):
        raise ValueError("Проверьте высоту и формат файла.")
    base = folder.parent
    source = base / "job/output/result.glb" if config["result"] else base / "source.glb"
    progress("Применение позы")
    doc = glb.document(source)
    parts = []
    for i, mesh in enumerate(doc.meshes):
        part = glb.read_primitive(doc, i, 0, allow_missing_uv=True)[0]
        if mesh.primitives[0].attributes.TEXCOORD_0 is None:
            part.uv = None
        parts.append((mesh.name, part))
    if config.get("angles") is not None:
        matrices = palette(config["rig"], config["angles"])
        if np.any(matrices != np.eye(4)):
            deform(parts, source.with_suffix(".skin"), matrices)
    path = folder / ("posed." + kind)
    if kind in OUTPUTS:
        progress("Запись " + kind.upper())
        write_model(path, parts)
        return {"format": kind, "triangles": sum(len(p.faces) for _, p in parts)}
    progress("Подготовка сетки для печати")
    points, faces = print_mesh(parts, height)
    remesh = config.get("remesh", False)
    check = config.get("check", False)
    intersections = None
    if remesh or check:
        progress(
            "Объединение объёмов в Blender"
            if remesh
            else "Проверка пересечений в Blender"
        )
        np.savez(
            folder / "geometry.npz",
            points=points,
            faces=faces,
            remesh=remesh,
            check=check,
        )
        subprocess.run(
            [
                require_blender(),
                "-b",
                "--factory-startup",
                "--disable-autoexec",
                "--python-exit-code",
                "1",
                "--python",
                str(Path(__file__).with_name("print_blender.py")),
                "--",
                str(folder.resolve()),
            ],
            check=True,
            creationflags=NO_WINDOW,
        )
        with np.load(folder / "verified.npz") as data:
            if remesh:
                points, faces = (
                    plate(data["points"], height),
                    data["faces"].astype(np.int64),
                )
            if check:
                intersections = int(data["intersections"])
    if not np.isfinite(points).all() or len(faces) == 0:
        raise ValueError("Не удалось построить поверхность для печати.")
    progress("Поиск открытых границ")
    valid = norm(cross_faces(points, faces)) > 0
    removed = int((~valid).sum())
    faces = faces[valid]
    if not len(faces):
        raise ValueError("У модели не осталось граней.")
    stats = pairing(faces)[2]
    if remesh:
        # Convert the actual print triangles back into the viewer's frame,
        # without applying the pose a second time.
        original = np.concatenate([p.pos for _, p in parts])
        center = (original.min(0) + original.max(0)) / 2
        center[1] = original[:, 1].min()
        surface = points[:, [0, 2, 1]].astype(float)
        surface[:, 2] *= -1
        surface *= np.ptp(original[:, 1]) / height
        surface += center
        glb.save(
            folder / "preview.glb",
            glb.Source(
                surface,
                smooth_normals(surface, faces),
                np.zeros((len(surface), 2)),
                faces,
            ),
        )
    progress("Запись " + kind.upper())
    (stl if kind == "stl" else three_mf)(path, points, faces)
    return dict(
        format=kind,
        triangles=len(faces),
        size=np.ptp(points, axis=0).tolist(),
        removed=removed,
        intersections=intersections,
        **stats,
    )


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    try:
        report = write(folder, json.loads((folder / "config.json").read_text()))
        (folder / "report.json").write_text(json.dumps(report))
    except Exception as exc:
        message = (
            "Ошибка Blender. Попробуйте отключить проверку и объединение."
            if isinstance(exc, subprocess.CalledProcessError)
            else str(exc)
        )
        (folder / "failure").write_text(message[:600], encoding="utf-8")
        raise
