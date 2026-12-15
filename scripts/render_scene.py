"""Render matching views of a static GLB pair inside Blender."""

import json
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

source, folder, output = map(Path, sys.argv[sys.argv.index("--") + 1 :])
report = json.loads((folder / "report.json").read_text())
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.engine = "CYCLES"
scene.cycles.samples = 6
scene.cycles.use_denoising = True
scene.cycles.max_bounces = 2
scene.render.resolution_x = 920
scene.render.resolution_y = 920
scene.render.resolution_percentage = 100
scene.world = bpy.data.worlds.new("Studio")
scene.world.color = (0.055, 0.065, 0.085)
material = bpy.data.materials.new("Clay")
material.use_nodes = True
shader = next(n for n in material.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
shader.inputs["Base Color"].default_value = (0.55, 0.51, 0.46, 1)
shader.inputs["Roughness"].default_value = 0.74


def imported(path, key):
    existing = set(scene.objects)
    bpy.ops.import_scene.gltf(filepath=str(path.resolve()))
    meshes = [obj for obj in set(scene.objects) - existing if obj.type == "MESH"]
    counts = sorted(len(obj.data.polygons) for obj in meshes)
    expected = sorted(p[key] for p in report["parts"] if "output_mesh" in p)
    if counts != expected or not all(o.data.uv_layers for o in meshes):
        raise ValueError(f"Unexpected Blender import for {path}")
    for obj in meshes:
        obj.data.materials.clear()
        obj.data.materials.append(material)
    return meshes


base = imported(source, "input_triangles")
result = imported(folder / "result.glb", "triangles")
cloud = np.array(
    [obj.matrix_world @ Vector(corner) for obj in base for corner in obj.bound_box]
)
size = np.ptp(cloud, axis=0)
center = Vector((cloud.max(axis=0) + cloud.min(axis=0)) / 2)
scale = float(max(size))
bpy.ops.object.camera_add()
cam = bpy.context.object
scene.camera = cam
cam.data.type = "ORTHO"
cam.data.clip_start = scale / 1000
cam.data.clip_end = scale * 10


def aim(obj, point):
    obj.rotation_euler = (point - obj.location).to_track_quat("-Z", "Y").to_euler()


for offset, power, radius, color in [
    ((-0.8, -1.0, 1.3), 54, 0.68, (1, 0.93, 0.83)),
    ((1.3, -1, 0.42), 22, 1, (0.7, 0.83, 1)),
    ((0.4, 0.8, 0.76), 66, 0.56, (0.85, 0.91, 1)),
]:
    bpy.ops.object.light_add(type="AREA", location=center + Vector(offset) * scale)
    lamp = bpy.context.object
    lamp.data.energy = power * scale**2
    lamp.data.color = color
    lamp.data.shape = "DISK"
    lamp.data.size = scale * radius
    aim(lamp, center)


for shot, direction, zoom, up in [
    ("front", (0.08, -1, 0.08), 1.13, 0),
    ("angle", (0.73, -1, 0.37), 1.17, 0),
    ("detail", (-0.3, -1, 0.15), 0.44, 0.235 if size[2] > size[0] else 0.04),
]:
    focus = center + Vector((0, 0, size[2] * up))
    cam.location = focus + 3 * scale * Vector(direction).normalized()
    aim(cam, focus)
    cam.data.ortho_scale = scale * zoom
    for name, show in [("base", base), ("result", result)]:
        for obj in base + result:
            obj.hide_render = obj not in show
        scene.render.filepath = str((output / f"{shot}-{name}.png").resolve())
        bpy.ops.render.render(write_still=True)
