"""Blender background comparison for the supplied body, in mesh-local coordinates."""

import csv
import json
import math
import sys
from pathlib import Path

import bpy
from mathutils import Matrix, Vector

args = sys.argv[sys.argv.index("--") + 1 :]
resume = args[-1:] == ["--resume"]
source, folder, *extra = map(Path, args[:-1] if resume else args)
if len(extra) > 1:
    raise ValueError("Expected source, output directory and optional comparison GLB")
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.engine = "CYCLES"
scene.cycles.samples = 6
scene.cycles.use_denoising = True
scene.cycles.max_bounces = 2
scene.render.resolution_x = 720
scene.render.resolution_y = 720
scene.render.resolution_percentage = 100
scene.world = bpy.data.worlds.new("Studio")
scene.world.color = (0.075, 0.085, 0.11)


def imported(path, body=False):
    existing = set(scene.objects)
    bpy.ops.import_scene.gltf(filepath=str(path.resolve()))
    added = set(scene.objects) - existing
    mesh = next(
        x
        for x in added
        if x.type == "MESH" and (not body or len(x.data.polygons) == 25898)
    )
    mesh.parent = None
    mesh.modifiers.clear()
    mesh.animation_data_clear()
    mesh.matrix_world = Matrix.Rotation(-math.pi / 2, 4, "X")
    for obj in added - {mesh}:
        bpy.data.objects.remove(obj, do_unlink=True)
    return mesh


base = imported(source, True)
result = imported(folder / "result.glb")
reference = imported(extra[0]) if extra else None
assert result.data.uv_layers and len(result.data.polygons) >= len(base.data.polygons)
print("Verified Blender import", len(result.data.polygons), len(result.data.vertices))
material = base.data.materials[0]
nodes = material.node_tree
shader = next(node for node in nodes.nodes if node.type == "BSDF_PRINCIPLED")
normal = next(node for node in nodes.nodes if node.type == "NORMAL_MAP")
for socket in shader.inputs:
    for link in list(socket.links):
        nodes.links.remove(link)
shader.inputs["Base Color"].default_value = (0.48, 0.46, 0.43, 1)
shader.inputs["Roughness"].default_value = 0.75
shader.inputs["Metallic"].default_value = 0
result.data.materials[0] = material
if reference:
    reference.data.materials[0] = material


def allocation_map(path):
    """Color each original body triangle by its net gain at equal budget."""
    overlay = base.copy()
    overlay.data = base.data.copy()
    scene.collection.objects.link(overlay)
    for label, color in [("Gain", (0.03, 0.72, 0.52, 1)), ("Loss", (1, 0.24, 0.04, 1))]:
        tinted = bpy.data.materials.new(label)
        tinted.use_nodes = True
        tree = tinted.node_tree
        tree.nodes.clear()
        diffuse = tree.nodes.new("ShaderNodeBsdfDiffuse")
        diffuse.inputs["Color"].default_value = color
        output = tree.nodes.new("ShaderNodeOutputMaterial")
        tree.links.new(diffuse.outputs[0], output.inputs["Surface"])
        overlay.data.materials.append(tinted)
    faces = overlay.data.polygons
    with path.open(newline="") as stream:
        for face, row in zip(faces, csv.DictReader(stream), strict=True):
            if face.index != int(row["source_face"]):
                raise ValueError(
                    "Expected allocation for the entire body in source order"
                )
            delta = int(row["delta_vs_baseline"])
            face.material_index = 1 if delta > 0 else 2 if delta < 0 else 0
    overlay.data.update()
    return overlay


allocation = folder / "allocation.csv"
overlay = allocation_map(allocation) if allocation.is_file() else None
bpy.ops.object.camera_add()
cam = bpy.context.object
scene.camera = cam
cam.data.type = "ORTHO"
cam.data.clip_end = 4000
center = Vector((12, 0, 120))


def aim(obj, point):
    obj.rotation_euler = (point - obj.location).to_track_quat("-Z", "Y").to_euler()


def light(offset, power, size):
    bpy.ops.object.light_add(type="AREA", location=center + Vector(offset))
    obj = bpy.context.object
    obj.data.energy = power
    obj.data.shape = "DISK"
    obj.data.size = size
    aim(obj, center)
    return obj


key = light((260, -290, 390), 4000000, 280)
light((-300, 180, 180), 2500000, 220)
light((350, 260, 50), 1200000, 330)
for name, focus, offset, width in [
    ("body", center, (850, -430, 140), 450),
    ("seam", Vector((1, -44, 273)), (-350, -680, 620), 95),
    ("detail", Vector((-14, -46, 262)), (-350, -680, 620), 42),
]:
    cam.location = focus + Vector(offset)
    aim(cam, focus)
    cam.data.ortho_scale = width
    if name == "seam":
        key.location = center + Vector((340, -370, 280))
        aim(key, focus)
    if name == "detail":
        key.location = focus + Vector((320, -220, 40))
        key.data.size = 120
        key.data.energy = 1700000
        aim(key, focus)
    modes = ["base", "normal", "result"]
    if reference:
        modes.append("reference")
    if overlay:
        modes.append("allocation")
    for mode in modes:
        destination = folder / f"{name}-{mode}.png"
        if resume and destination.is_file() and destination.stat().st_size > 0:
            continue
        base.hide_render = mode not in ("base", "normal")
        result.hide_render = mode != "result"
        if reference:
            reference.hide_render = mode != "reference"
        if overlay:
            overlay.hide_render = mode != "allocation"
        if mode == "normal":
            link = nodes.links.new(normal.outputs[0], shader.inputs["Normal"])
        scene.render.filepath = str(destination.resolve())
        bpy.ops.render.render(write_still=True)
        if mode == "normal":
            nodes.links.remove(link)

page = Path(__file__).with_name("compare.html").read_text()
if overlay:
    page = page.replace(
        "<!-- allocation -->",
        '<option value="allocation">Распределение треугольников</option>',
    ).replace("<!-- data -->", '<a href="allocation.csv" download>Данные CSV</a>')
if reference:

    def method(path, fallback):
        report = path.parent / "report.json"
        if path.name == "result.glb" and report.is_file():
            params = json.loads(report.read_text()).get("parameters", {})
            name = params.get("method")
            if params.get("auto_sample"):
                return "Автовыбор проб"
            if params.get("face_samples") == 12:
                return "12 проб на грань"
            if params.get("edge_samples"):
                return f"Проб на ребро — {params['edge_samples']}"
            if name == "h2" and params.get("face_samples") == 3:
                return "Три пробы на грань"
            if params.get("snap_angle"):
                return f"Сдвиг к складкам от {float(params['snap_angle']):g}°"
            if params.get("crease_angle"):
                return f"Изломы от {float(params['crease_angle']):g}°"
            if params.get("xyz_steps"):
                return (
                    "Уточнение XYZ" if params.get("slide_limit") else "Вдоль нормалей"
                )
            if params.get("refit"):
                return (
                    "Автовыбор и уточнение"
                    if params.get("auto_focus")
                    else "С уточнением"
                )
            if params.get("auto_focus"):
                return "По ошибке реконструкции"
            if params.get("focus_share"):
                return "С акцентом на участок"
            if name == "multiscale":
                return "Multiscale"
            if name in ("h1", "h2", "h3", "relative"):
                return name.upper()
        return fallback

    before = method(extra[0], "Сравнение")
    after = method(folder / "result.glb", "Результат")
    if after == "С акцентом на участок":
        page = page.replace('value="detail"', 'value="detail" selected')

    def label(obj):
        return f"{len(obj.data.polygons):,}".replace(",", " ")

    page = page.replace(
        "<!-- comparison -->",
        f'<option value="reference" selected>{before} · {label(reference)} тр.</option>',
    )
    page = page.replace("Результат без текстур", f"{after} · {label(result)} тр.")
(folder / "compare.html").write_text(page)
