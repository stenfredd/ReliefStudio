import argparse
import json
import os
import resource
import shutil
import time
from functools import partial
from pathlib import Path

# Avoid threaded BLAS overhead on repeated sparse solver vector products.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
from PIL import Image

from . import glb, reconstruct
from .adaptive import Partition, refine
from .bake import bake
from .creases import align, changed_edges
from .feedback import Preview
from .guard import guard
from .maps import (
    edge_targets,
    face_probes,
    face_targets,
    height_image,
    mean_copies,
    normal_image,
    sample,
    target,
)
from .measure import evaluate, integrity, paired_seams
from .mesh import analyze, norm, prepare
from .nonlinear import refit
from .sampling import MODES, auto_targets
from .scene import bake_pair
from .snap import snap
from .solve import constraints, integrate
from .xyz import XYZFit


def run_bake(args):
    started = time.perf_counter()
    if args.compare_glb and not args.compare:
        raise ValueError("--compare-glb requires --compare")
    if args.out.exists():
        raise ValueError(f"Output already exists: {args.out}")
    input_hash, result_hash = (
        reconstruct.digest(args.input),
        reconstruct.digest(args.result),
    )
    src, info, image, result, node, output_mesh = bake_pair(
        args, input_hash, result_hash
    )
    if image is None:
        raise ValueError("Selected primitive has no embedded normal map")
    report, maps = bake(
        src, result, image, info["scale"], args.flip_green, args.uv_side
    )
    report.update(
        parameters=vars(args),
        input_sha256=input_hash,
        result_sha256=result_hash,
        node=node,
        output_mesh=output_mesh,
        scale=info["scale"],
        triangles=len(result.faces),
        versions=reconstruct.versions(),
    )
    if args.compare:
        before = json.loads((args.compare / "report.json").read_text())
        if before.get("node") != node:
            raise ValueError("Both bakes must use the same scene instance")
        if before["parameters"].get("uv_side", "both") != args.uv_side:
            raise ValueError("Both bakes must use the same UV side")
        if before["input_sha256"] != report["input_sha256"] or any(
            before["parameters"][k] != vars(args)[k]
            for k in ("mesh", "primitive", "flip_green")
        ):
            raise ValueError(
                "Both bakes must use the same source primitive and channel convention"
            )
        with Image.open(args.compare / "target.png") as target_map:
            if not np.array_equal(target_map, maps["target"]):
                raise ValueError("Bakes have different target pixels or coverage")
        report["before"] = {
            k: before[k] for k in ("result_sha256", "triangles", "angles", "hotspots")
        }
        if args.compare_glb:
            if reconstruct.digest(args.compare_glb) != before["result_sha256"]:
                raise ValueError("Comparison GLB does not match the reference bake")
            control = glb.load(args.compare_glb, before.get("output_mesh", 0))[0]
            if (
                np.array_equal(control.faces, result.faces)
                and control.uv.shape == result.uv.shape
                and not np.array_equal(control.uv, result.uv)
            ):
                mask = (control.uv != result.uv).any(axis=1)
                segments = {
                    "moves": np.column_stack((control.uv[mask], result.uv[mask]))
                    .round(8)
                    .tolist()
                }
                report["uv_moves"] = int(mask.sum())
            else:
                segments = changed_edges(control, result)
                report["edge_changes"] = {k: len(v) for k, v in segments.items()}
    args.out.mkdir(parents=True, exist_ok=False)
    for name, data in maps.items():
        data.save(args.out / f"{name}.png", compress_level=2)
        if args.compare and name != "target":
            shutil.copyfile(
                args.compare / f"{name}.png", args.out / f"before-{name}.png"
            )
    report["seconds"] = time.perf_counter() - started
    report["peak_rss_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    (args.out / "report.json").write_text(
        json.dumps(report, default=str, indent=2, allow_nan=False) + "\n"
    )
    page = Path(__file__).with_name("bake.html").read_text()
    summary = {
        k: report[k] for k in ("size", "triangles", "coverage", "angles", "hotspots")
    }
    if args.compare:
        summary["before"] = report["before"]
        if args.compare_glb:
            summary["edges"] = segments
    serialized = json.dumps(summary, allow_nan=False).replace("<", "\\u003c")
    (args.out / "compare.html").write_text(page.replace("/*summary*/", serialized))
    print(args.out, json.dumps(report["angles"]["all"]))


def run(args):
    started = time.perf_counter()
    src, info, image = glb.load(args.input, args.mesh, args.primitive)
    top = analyze(src, info.get("size"))
    ids, core = top.region(args.seed, args.rings, args.padding)
    report = {
        "input_sha256": reconstruct.digest(args.input),
        "source": info,
        "topology": top.report,
        "region": {
            "core": int(core.sum()),
            "with_padding": len(ids),
            "seam": int(top.seam[ids[core]].sum()),
            "mixed": int(top.mixed[ids[core]].sum()),
        },
    }
    if args.seed is not None:
        report["region"].update(
            core_ids=ids[core].tolist(), padding_ids=ids[~core].tolist()
        )
    if args.command == "inspect":
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return
    if args.out.exists():
        raise ValueError(f"Output already exists: {args.out}")
    if args.budget is None and (
        args.level < 0 or args.level > 8 or len(ids) * 4**args.level > 8_000_000
    ):
        raise ValueError("Use a smaller patch or subdivision level (budget 8M faces)")
    report.update(
        parameters=vars(args),
        versions=reconstruct.versions(),
    )
    length = norm(np.ptp(src.pos, axis=0))
    partition = None
    preview = None
    if args.budget is None:
        mesh = prepare(src, top, ids, args.level)
        parent = np.repeat(np.arange(len(ids)), 4**args.level)
    ready = time.perf_counter()
    fields = {}
    sampling_modes = None
    if args.command == "height":
        data = height_image(args.map)
        wrap = 10497 if args.repeat else 33071
        values = (sample(data, mesh.uv, (wrap, wrap)) - args.midlevel) * args.scale
        d, gap = mean_copies(values, mesh.link)
        report.update(
            height_sha256=reconstruct.digest(args.map), height_gap_before_merge=gap
        )
    else:
        if image is None:
            raise ValueError("Selected primitive has no embedded normal map")
        if top.report["degenerate_uv"]:
            raise ValueError("Degenerate UV triangles. See inspect.")
        if (
            args.regularization <= 0
            or not np.isfinite(args.regularization)
            or args.samples < 1
        ):
            raise ValueError("Regularization and sample count must be positive")
        rgb = np.asarray(image.convert("RGB"))
        data, _ = normal_image(rgb)
        base = prepare(src, top, ids, 0)

        def sampler(which, bary, texture=data):
            return target(
                base, which, bary, texture, info["scale"], info["wrap"], args.flip_green
            )

        focus = None
        if args.focus_face is not None:
            region, _ = top.region(args.focus_face, args.rings, 0)
            focus = np.isin(ids, region)
            report["region"]["focus_ids"] = region.tolist()

        if args.budget is not None:
            if args.auto_focus:
                preview = Preview(
                    length,
                    args.regularization,
                    pin=args.seed is not None,
                    pin_folds=args.pin_folds,
                )
            mesh, partition, report["adaptive"] = refine(
                base,
                args.budget,
                sampler,
                focus,
                args.focus_share or 0.0,
                preview=preview,
            )
            parent = partition.parent
            ready = time.perf_counter()
        if (
            args.crease_angle is not None
            or args.snap_angle is not None
            or args.edge_samples
            or args.auto_sample
        ):
            if partition is None:
                partition = Partition.uniform(len(ids), args.level)
            if args.crease_angle is not None:
                mesh, partition, report["creases"] = align(
                    mesh, partition, sampler, args.crease_angle
                )
            if args.snap_angle is not None:
                mesh, partition, report["snap"] = snap(
                    base, mesh, partition, sampler, args.snap_angle
                )
            ready = time.perf_counter()
        solve_sampler = sampler
        if args.neutral_xy:
            corrected, report["neutral_pixels"] = normal_image(rgb, True)
            solve_sampler = partial(sampler, texture=corrected)

        edges = None
        if args.auto_sample:
            m, n, edges, sampling_modes, report["auto_sampling"] = auto_targets(
                mesh, partition, solve_sampler
            )
        else:
            m, n = face_targets(
                solve_sampler, parent, partition, args.level, args.face_samples
            )
            if args.edge_samples:
                edges, report["edge_sampling"] = edge_targets(
                    solve_sampler, partition, m, args.edge_samples
                )
        d, report["solver"], fields = integrate(
            mesh,
            m,
            n,
            args.method,
            length,
            args.regularization,
            pin=args.seed is not None,
            rtol=1e-8,
            maxiter=3000,
            pin_folds=args.pin_folds,
            steps=args.steps,
            probes=face_probes(solve_sampler, parent, partition, args.level, 3)
            if args.method == "multiscale"
            else None,
            strength=args.detail_strength,
            edge_normals=edges,
        )
        del edges
        if args.guard != "off":
            blender = args.guard == "blender"
            original = d
            d, report["guard"] = guard(mesh, original, parent, ids, blender)
            if args.refit:
                d, stats = refit(mesh, m, original, d, length, args.regularization)
                report["refit"] = stats
                if stats["changed_vertices"]:
                    stats["first_guard"] = report["guard"]
                    d, report["guard"] = guard(mesh, d, parent, ids, blender)
    if not np.isfinite(d).all():
        raise ValueError("Non-finite displacement")
    points = mesh.p + d[:, None] * mesh.n
    distance = abs(d)
    if args.command == "normals" and args.xyz_steps:
        started_xyz = time.perf_counter()
        fit = XYZFit(mesh, m, points, args.slide_limit)
        fixed, _ = constraints(
            mesh, fit.faces, fit.base, args.seed is not None, args.pin_folds
        )
        correction, stats = fit.solve(fixed, args.xyz_steps)
        if not np.isfinite(correction).all():
            raise ValueError("Non-finite XYZ correction")
        stats["first_guard"] = report["guard"]
        correction, report["guard"] = guard(
            mesh,
            correction,
            parent,
            ids,
            blender,
            origin=points,
            edge_limit=args.edge_limit,
        )
        stats.update(fit.metrics(correction, length))
        stats["seconds"] = time.perf_counter() - started_xyz
        report["xyz"] = stats
        del fit
        points += correction
        distance = norm(points - mesh.p)
    solved = time.perf_counter()
    p = points.astype("<f4").astype(float)
    report.update(
        vertices=len(p),
        triangles=len(mesh.f),
        diagonal=float(length),
        rms_relative=float(np.sqrt(np.mean(distance**2)) / length),
        max_relative=float(distance.max() / length),
        integrity=integrity(mesh, p, ids, parent),
    )
    exported = mesh.export(p)
    args.out.mkdir(parents=True, exist_ok=False)
    path = args.out / "result.glb"
    glb.save(path, exported)
    check, _, _ = glb.load(path)
    if not all(
        np.array_equal(a, b)
        for a, b in [
            (check.pos, exported.pos),
            (check.faces, mesh.f),
            (check.uv, mesh.uv.astype("<f4")),
        ]
    ):
        raise ValueError("GLB round trip failed")
    if args.command == "normals" and not report["integrity"]["collapsed"]:
        report["angles"] = evaluate(
            base,
            mesh,
            p,
            ids,
            core,
            top,
            args.level,
            sampler,
            args.samples,
            partition,
            check,
        )
        if focus is not None:
            report["focus_angles"] = evaluate(
                base,
                mesh,
                p,
                ids,
                focus,
                top,
                args.level,
                sampler,
                args.samples,
                partition,
                check,
            )
    report["seam_check"] = paired_seams(check, top, ids, core, args.level, partition)
    if preview is not None and preview.allocation is not None:
        preview.allocation.write(args.out / "allocation.csv", ids, parent)
    report["glb_bytes"] = path.stat().st_size
    if fields:
        np.savez(args.out / "islands.npz", **fields)
    if sampling_modes is not None:
        np.savez_compressed(
            args.out / "sampling.npz",
            mode=sampling_modes,
            names=MODES,
            source_face=ids[parent],
        )
    report["seconds"] = {
        "prepare": ready - started,
        "solve": solved - ready,
        "verify_export": time.perf_counter() - solved,
    }
    report["peak_rss_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    (args.out / "report.json").write_text(
        json.dumps(report, default=str, indent=2, allow_nan=False) + "\n"
    )
    print(
        path,
        json.dumps(
            {
                k: report[k]
                for k in ("triangles", "integrity", "angles", "solver", "seconds")
                if k in report
            }
        ),
    )


def main():
    parser = argparse.ArgumentParser(
        description="Восстановление рельефа статических сцен и примитивов GLB"
    )
    commands = parser.add_subparsers(dest="command", required=True)
    reconstruct.register(commands)
    for name in ("inspect", "height", "normals", "bake"):
        p = commands.add_parser(name)
        p.add_argument("input", type=Path)
        p.add_argument("--mesh", type=int, default=0)
        p.add_argument("--primitive", type=int, default=0)
        if name == "bake":
            p.add_argument(
                "--node",
                type=int,
                help="Узел исходной сцены, если сетка встречается несколько раз",
            )
            p.add_argument(
                "--uv-side",
                choices=("both", "positive", "negative"),
                default="both",
                help="Знак ориентированной площади для раздельной проверки зеркальных UV",
            )
            p.add_argument(
                "--compare-glb",
                type=Path,
                help="GLB контрольного запекания для показа изменённых рёбер или сдвигов UV",
            )
            p.add_argument(
                "--compare",
                type=Path,
                help="Каталог контрольного запекания для сравнения",
            )
            p.add_argument(
                "result", type=Path, help="Экспортированный GLB с той же UV-развёрткой"
            )
            p.add_argument(
                "--out", type=Path, required=True, help="Новый каталог результатов"
            )
            p.add_argument("--flip-green", action="store_true")
            continue
        p.add_argument(
            "--seed", type=int, help="Номер исходной грани для выбора участка"
        )
        p.add_argument("--rings", type=int, default=6)
        p.add_argument("--padding", type=int, default=2)
        if name != "inspect":
            p.add_argument(
                "--out", type=Path, required=True, help="Новый каталог результатов"
            )
            subdivision = p.add_mutually_exclusive_group()
            subdivision.add_argument(
                "--level",
                type=int,
                help="Уровень равномерного подразделения (по умолчанию 2)",
            )
            p.set_defaults(budget=None)
            if name == "normals":
                subdivision.add_argument(
                    "--budget",
                    type=int,
                    help="Максимальное число треугольников при адаптивном подразделении",
                )
        if name == "height":
            p.add_argument("--map", type=Path, required=True)
            p.add_argument("--scale", type=float, required=True)
            p.add_argument("--midlevel", type=float, required=True)
            p.add_argument("--repeat", action="store_true")
        if name == "normals":
            p.add_argument(
                "--auto-sample",
                action="store_true",
                help="Выбирать пробы внутри грани или вдоль рёбер по локальной согласованности наклонов H2",
            )
            p.add_argument(
                "--snap-angle",
                type=float,
                help="Сдвинуть внутренние вершины к перепадам нормалей от заданного угла в градусах",
            )
            p.add_argument(
                "--crease-angle",
                type=float,
                help="Ориентировать внутренние рёбра по перепадам нормалей от заданного угла в градусах",
            )
            p.add_argument(
                "--edge-limit",
                type=float,
                help="Допустимое относительное изменение длин рёбер при уточнении XYZ (например, 0.25)",
            )
            p.add_argument(
                "--xyz-steps",
                type=int,
                help="Число шагов уточнения координат XYZ после проверки геометрии",
            )
            p.add_argument(
                "--slide-limit",
                type=float,
                help="Предел бокового сдвига в долях кратчайшего ребра (0–0.5, по умолчанию 0.2)",
            )
            p.add_argument(
                "--method",
                choices=("h1", "h2", "relative", "h3", "multiscale"),
                default="h2",
            )
            p.add_argument(
                "--steps", type=int, help="Максимум шагов H3 (по умолчанию 8)"
            )
            p.add_argument(
                "--neutral-xy",
                action="store_true",
                help="Считать R,G из {127,128} при B=255 нулевым наклоном при решении",
            )
            p.add_argument(
                "--edge-samples",
                type=int,
                choices=(2, 4, 8),
                help="Число проб наклона по каждому ребру для H2",
            )
            p.add_argument(
                "--face-samples",
                type=int,
                choices=(1, 3, 12),
                help="Число выборок карты внутри грани",
            )
            p.add_argument(
                "--detail-strength",
                type=float,
                help="Коэффициент поправки multiscale (по умолчанию 1)",
            )
            p.add_argument(
                "--auto-focus",
                action="store_true",
                help="Направить последнее подразделение на участки с высокой ошибкой предварительной реконструкции",
            )
            p.add_argument(
                "--focus-face",
                type=int,
                help="Центр дополнительной детализации всей модели (с --budget и --rings)",
            )
            p.add_argument(
                "--focus-share",
                type=float,
                help="Доля добавляемых треугольников для выбранной области (0–1, по умолчанию 0.05)",
            )
            p.add_argument("--regularization", type=float, default=1000.0)
            p.add_argument("--samples", type=int, default=100000)
            p.add_argument(
                "--guard", choices=("off", "local", "blender"), default="local"
            )
            p.add_argument(
                "--refit",
                action="store_true",
                help="Уточнить рельеф вокруг ограниченных вершин и повторить проверку",
            )
            p.add_argument(
                "--pin-folds",
                action="store_true",
                help="Закрепить вершины с нормалью, направленной против соседней грани",
            )
            p.add_argument("--flip-green", action="store_true")
    try:
        args = parser.parse_args()
        if args.command == "scene":
            return reconstruct.run(args)
        if args.command == "bake":
            return run_bake(args)
        if args.command != "inspect" and args.budget is None and args.level is None:
            args.level = 2
        if args.command == "normals":
            if args.auto_sample and (
                args.method != "h2" or args.face_samples or args.edge_samples
            ):
                parser.error(
                    "--auto-sample requires H2 without --face-samples or --edge-samples"
                )
            if not args.auto_sample and args.face_samples is None:
                args.face_samples = 1
            if args.edge_samples and args.method != "h2":
                parser.error("--edge-samples requires --method h2")
            if args.snap_angle is not None and not 0 < args.snap_angle < 180:
                parser.error(
                    "--snap-angle requires a value between 0 and 180 degrees (exclusive)"
                )
            if args.crease_angle is not None and not 0 < args.crease_angle < 180:
                parser.error(
                    "--crease-angle requires a value between 0 and 180 degrees (exclusive)"
                )
            if args.edge_limit is not None and (
                args.xyz_steps is None or not 0 < args.edge_limit < 1
            ):
                parser.error(
                    "--edge-limit requires --xyz-steps and a value between 0 and 1 (exclusive)"
                )
            if args.xyz_steps is not None:
                if args.xyz_steps < 1 or args.guard == "off":
                    parser.error(
                        "--xyz-steps requires a positive count and --guard local or blender"
                    )
                if args.slide_limit is None:
                    args.slide_limit = 0.2
            if args.slide_limit is not None and (
                args.xyz_steps is None or not 0 <= args.slide_limit <= 0.5
            ):
                parser.error(
                    "--slide-limit requires --xyz-steps and a value between 0 and 0.5"
                )
            if args.refit and args.guard == "off":
                parser.error("--refit requires --guard local or blender")
            if args.auto_focus and (args.budget is None or args.focus_face is not None):
                parser.error(
                    "--auto-focus requires --budget and cannot be combined with --focus-face"
                )
            if args.focus_face is not None:
                if args.budget is None or args.seed is not None:
                    parser.error(
                        "--focus-face requires --budget and cannot be combined with --seed"
                    )
                if args.focus_share is None:
                    args.focus_share = 0.05
            elif args.focus_share is not None:
                parser.error("--focus-share requires --focus-face")
            if args.detail_strength is not None and (
                args.method != "multiscale"
                or not np.isfinite(args.detail_strength)
                or args.detail_strength < 0
            ):
                parser.error(
                    "--detail-strength requires --method multiscale and a nonnegative finite value"
                )
            if args.method == "multiscale" and args.detail_strength is None:
                args.detail_strength = 1.0
            if args.steps is not None and (args.method != "h3" or args.steps < 1):
                parser.error("--steps requires --method h3 and a positive integer")
            if args.method == "h3" and args.steps is None:
                args.steps = 8
        run(args)
    except (ValueError, OSError, IndexError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
