"""One static GLB from the normal-mapped parts of a scene."""

import hashlib
import json
import platform
import resource
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

import numpy as np
import PIL
import pygltflib
import scipy

from .adaptive import refine
from .creases import align
from .guard import guard
from .maps import face_targets
from .measure import evaluate, integrity, paired_seams
from .mesh import cross_faces, dot, pairing, unit
from .nonlinear import refit
from .regularization import choose
from .sampling import MODES, auto_targets
from .scene import Scene
from .snap import snap
from .solve import constraints, integrate
from .xyz import XYZFit


def register(commands):
    p = commands.add_parser(
        "scene", help="Восстановить статическую сцену с несколькими картами нормалей"
    )
    p.add_argument("input", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--budget",
        type=int,
        help="Общий бюджет для восстанавливаемых граней, по умолчанию в 16 раз больше исходного числа",
    )
    p.add_argument(
        "--weld",
        type=float,
        default=0,
        help="Допуск совмещения границ разных частей в долях диагонали",
    )
    p.add_argument("--guard", choices=("local", "blender"), default="local")
    p.add_argument("--neutral-xy", action="store_true")
    p.add_argument("--flip-green", action="store_true")
    p.add_argument(
        "--pin-angle",
        type=float,
        default=0,
        help="Закрепить вершины, если все прилегающие грани уже согласованы с картой в пределах порога в градусах",
    )
    p.add_argument(
        "--max-displacement",
        type=float,
        help="Ограничить сдвиг долей диагонали сцены. При автовыборе заменяет предел 5%% диагонали каждой компоненты",
    )
    reg = p.add_mutually_exclusive_group()
    reg.add_argument(
        "--regularization", type=float, help="Сила регуляризации, по умолчанию 1000"
    )
    reg.add_argument(
        "--auto-regularization",
        action="store_true",
        help="Сравнить три силы регуляризации для каждой связной поверхности",
    )
    p.add_argument("--xyz-steps", type=int, default=0)
    p.add_argument("--crease-angle", type=float, default=12)
    p.add_argument("--snap-angle", type=float, default=12)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument(
        "--face-samples", type=int, choices=(1, 3, 12), help="По умолчанию 3"
    )
    mode.add_argument("--auto-sample", action="store_true")


def versions():
    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "pillow": PIL.__version__,
        "pygltflib": pygltflib.__version__,
    }


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def matching_vertices(mesh, target, angle):
    faces = mesh.faces
    matches = dot(unit(cross_faces(mesh.p, faces)), target) >= np.cos(np.radians(angle))
    pin = np.ones(len(mesh.p), bool)
    pin[faces[~matches]] = False
    return pin


def check_positions(before, after):
    """Allow coincident disconnected corners only where they already existed."""
    _, first, groups = np.unique(after, axis=0, return_index=True, return_inverse=True)
    if len(first) != len(after) and not np.array_equal(before[first[groups]], before):
        raise ValueError("Distinct vertex positions merged at GLB precision")


def limit_xyz(offset, delta, radius):
    """Shorten the proposed step at its intersection with the displacement sphere."""
    length = np.linalg.norm(offset + delta, axis=1)
    outside = length > radius
    start, step = offset[outside], delta[outside]
    a = dot(step, step)
    b = dot(start, step)
    bound = np.broadcast_to(radius, length.shape)[outside]
    c = np.minimum(dot(start, start) - bound**2, 0)
    # A vertex on the sphere may have a zero step to machine precision.
    scale = (-b + np.sqrt(b * b - a * c)) / np.maximum(a, np.finfo(float).tiny)
    delta[outside] *= np.clip(scale, 0, 1)[:, None]
    return int(outside.sum())


def print_summary(folder, report):
    """Keep the original stdout line available for scripts."""
    counts = Counter(part["status"] for part in report["parts"])
    print(f"Модель сохранена в {folder / 'result.glb'}", file=sys.stderr)
    print(
        f"Восстановлено частей — {counts['reconstructed']} из {len(report['parts'])}. "
        f"Треугольников в GLB — {report['total_triangles']}.",
        file=sys.stderr,
    )
    for status, reason in (
        ("fixed_no_map", "Без смещения из-за отсутствия карты нормалей"),
        ("fixed_no_tangents", "Без смещения из-за отсутствия касательных"),
        ("fixed_topology", "Без смещения из-за проблем топологии"),
        ("fixed_uv", "Без смещения из-за вырожденных UV"),
        ("excluded_transparent", "Исключено прозрачных частей без карты нормалей"),
    ):
        if counts[status]:
            print(f"{reason} — {counts[status]}.", file=sys.stderr)
    if report["guard"]["bvh"]:
        print(
            f"Новых пересечений по проверке Blender — {report['guard']['new_intersections']}.",
            file=sys.stderr,
        )
    else:
        print(
            "Пересечения не проверялись. Для проверки добавьте --guard blender.",
            file=sys.stderr,
        )
    print(f"Подробный отчёт в {folder / 'report.json'}", file=sys.stderr)


def run(args, progress=None, export_extra=None):
    if args.out.exists():
        raise ValueError(f"Output already exists: {args.out}")
    if not args.auto_regularization and args.regularization is None:
        args.regularization = 1000.0
    if args.xyz_steps < 0 or (
        args.regularization is not None
        and (not np.isfinite(args.regularization) or args.regularization <= 0)
    ):
        raise ValueError("Invalid regularization or step count")
    if args.max_displacement is not None and not 0 < args.max_displacement <= 1:
        raise ValueError("--max-displacement must be positive and at most 1")
    if not 0 <= args.pin_angle <= 90:
        raise ValueError("--pin-angle must be between 0 and 90 degrees")
    start = time.perf_counter()
    if progress:
        progress("Чтение модели")
    scene = Scene(args.input, args.weld, args.neutral_xy, args.flip_green)
    base = scene.base
    ids = np.arange(len(base.f))
    if args.budget is None:
        args.budget = min(len(ids) * 16, 8_000_000)
    if not args.auto_sample and args.face_samples is None:
        args.face_samples = 3
    r = {
        "parameters": vars(args),
        "versions": versions(),
        "input_sha256": digest(args.input),
        "parts": scene.records,
        "source_triangles": len(ids),
        "welded_pairs": scene.welded,
        "source_topology": scene.top.report["geometric"],
        "diagonal": scene.length,
    }
    if progress:
        progress("Деление сетки")
    mesh, part, r["adaptive"] = refine(base, args.budget, scene.sample)
    if progress:
        progress("Уточнение рёбер")
    mesh, part, r["creases"] = align(mesh, part, scene.sample, args.crease_angle)
    mesh, part, r["snap"] = snap(base, mesh, part, scene.sample, args.snap_angle)
    mesh = scene.directions(mesh, part)
    faces = mesh.faces
    parent = part.parent
    ready = time.perf_counter()

    def sampler(index, weights):
        return scene.sample(index, weights, corrected=True)

    if progress:
        progress("Анализ карты нормалей")
    modes = edges = None
    if args.auto_sample:
        m, n, edges, modes, r["auto_sampling"] = auto_targets(mesh, part, sampler)
    else:
        m, n = face_targets(sampler, parent, part, None, args.face_samples)
    r["hard_vertices"] = int(mesh.locked.sum())
    if args.pin_angle:
        matches = matching_vertices(mesh, m, args.pin_angle)
        r["additional_pins"] = int((matches & ~mesh.locked).sum())
        mesh.locked |= matches
    if progress:
        progress("Восстановление формы")
    limit = args.max_displacement * scene.length if args.max_displacement else None
    if args.auto_regularization:
        d, lam, limit, tuning, group = choose(mesh, part, sampler, m, n, edges, limit)
        r["auto_regularization"] = tuning
        # The H2 and refit penalties already contain each component's scale.
        length = 1.0
        face_group = group[faces[:, 0]]
        for k, item in enumerate(scene.active):
            item.record["components"] = np.unique(
                face_group[scene.owner[parent] == k]
            ).tolist()
    else:
        length, lam = scene.length, args.regularization
        d, r["solver"], _ = integrate(
            mesh, m, n, "h2", length, lam, pin_folds=True, edge_normals=edges
        )
    del edges
    blender = args.guard == "blender"

    def check(value, origin=None):
        return guard(
            mesh,
            value,
            parent,
            ids,
            blender,
            origin=origin,
            edge_limit=0.25 if origin is not None else None,
            obstacles=scene.obstacles,
        )

    if limit is not None:
        # Reserve a rounding margin so the bound holds after float32 export.
        radius = limit - (
            np.finfo(np.float32).eps * np.sqrt(3) * (np.abs(mesh.p).max(axis=1) + limit)
        )
        if np.any(radius <= 0):
            raise ValueError(
                "Displacement limit is below GLB precision at this location"
            )
        r["capped_height"] = int((np.abs(d) > radius).sum())
        d = np.clip(d, -radius, radius)
    if progress:
        progress("Проверка геометрии")
    limited, r["guard"] = check(d)
    d, r["refit"] = refit(mesh, m, d, limited, length, lam)
    if r["refit"]["changed_vertices"]:
        r["refit"]["first_guard"] = r["guard"]
        d, r["guard"] = check(d)
    positions = mesh.p + d[:, None] * mesh.n
    if args.xyz_steps:
        if progress:
            progress("Уточнение положения вершин")
        fit = XYZFit(mesh, m, positions, 0.2)
        fixed, _ = constraints(mesh, faces, fit.base, False, True)
        delta, r["xyz"] = fit.solve(fixed, args.xyz_steps)
        r["xyz"]["first_guard"] = r["guard"]
        if limit is not None:
            r["capped_xyz"] = limit_xyz(positions - mesh.p, delta, radius)
        delta, r["guard"] = check(delta, positions)
        positions += delta
        del fit
    if not np.isfinite(positions).all():
        raise ValueError("Non-finite reconstructed coordinates")
    if progress:
        progress("Проверка и сохранение GLB")
    solved = time.perf_counter()
    points = positions.astype("<f4").astype(float)
    if not np.array_equal(points[mesh.locked], mesh.p[mesh.locked].astype("<f4")):
        raise ValueError("Moved a locked corner")
    check_positions(mesh.p, points)
    relative = np.linalg.norm(points - mesh.p, axis=1) / scene.length
    r["displacement"] = {
        "rms_relative": float(np.sqrt(np.mean(relative**2))),
        "max_relative": float(relative.max()),
    }
    if args.auto_regularization:
        maximum = np.zeros(len(tuning["selected"]))
        np.maximum.at(maximum, group, relative * scene.length)
        tuning["final_max_relative"] = (maximum / tuning["diagonal"]).tolist()
    if limit is not None and np.any(relative * scene.length > limit):
        raise ValueError("Displacement limit exceeded after GLB export rounding")
    if relative.max() > 0.05:
        r["warning"] = (
            f"Максимальное смещение {relative.max():.2%} диагонали. Проверьте форму или задайте --max-displacement."
        )
        print(r["warning"], file=sys.stderr)
    r["integrity"] = integrity(mesh, points, ids, parent)
    if r["integrity"]["problem_faces"]:
        raise ValueError("Invalid faces at export precision")
    r["triangles"] = len(mesh.f)
    r["vertices"] = len(mesh.p)
    r["topology"] = pairing(faces)[2]
    if r["topology"]["wrong_winding"] or r["topology"]["nonmanifold"]:
        raise ValueError("Nonmanifold or inconsistent output topology")
    result = mesh.export(points)
    core = np.ones(len(ids), bool)
    r["seam_check"] = paired_seams(result, scene.top, ids, core, None, part)
    if r["seam_check"].get("max_gap", 0) > 1e-8 * scene.length:
        raise ValueError("Open UV seam in the exported mesh")
    r["angles"] = evaluate(
        base,
        mesh,
        points,
        ids,
        core,
        scene.top,
        None,
        scene.sample,
        100000,
        part,
        result,
    )
    for k, item in enumerate(scene.active):
        metrics = evaluate(
            base,
            mesh,
            points,
            ids,
            scene.owner == k,
            scene.top,
            None,
            scene.sample,
            10000,
            part,
            result,
        )
        item.record["angles"] = metrics["all"]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out.parent) as temp:
        folder = Path(temp)
        path = folder / "result.glb"
        r["total_triangles"] = scene.export(path, result, parent)
        if export_extra:
            export_extra(folder, scene, mesh, part)
        r["result_sha256"] = digest(path)
        r["result_bytes"] = path.stat().st_size
        r["peak_rss_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        if modes is not None:
            np.savez_compressed(
                folder / "sampling.npz", mode=modes, names=MODES, source_face=parent
            )
        r["seconds"] = {
            "prepare": ready - start,
            "solve": solved - ready,
            "verify_export": time.perf_counter() - solved,
        }
        (folder / "report.json").write_text(
            json.dumps(r, default=str, indent=2, allow_nan=False) + "\n"
        )
        folder.rename(args.out)
    print_summary(args.out, r)
    if args.auto_regularization:
        strengths, counts = np.unique(tuning["selected"], return_counts=True)
        print(
            "Число связных поверхностей по силе регуляризации — "
            + ", ".join(
                f"λ={strength:g} × {count}"
                for strength, count in zip(strengths, counts, strict=True)
            )
        )
    print(
        args.out,
        json.dumps(
            {k: r[k] for k in ("total_triangles", "integrity", "seam_check", "seconds")}
        ),
    )
