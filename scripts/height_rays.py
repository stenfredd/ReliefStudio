"""Blender-only vertical ray measurements of the held-out GLB surfaces."""

import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils.bvhtree import BVHTree

samples, *folders = map(Path, sys.argv[sys.argv.index("--") + 1 :])
points = np.load(samples)
bpy.ops.wm.read_factory_settings(use_empty=True)
for folder in folders:
    bpy.ops.import_scene.gltf(filepath=str((folder / "result.glb").resolve()))
    objects = [obj for obj in bpy.context.scene.objects if obj.type == "MESH"]
    if len(objects) != 2:
        raise ValueError("Expected two surface patches")
    vertices = []
    faces = []
    for obj in objects:
        offset = len(vertices)
        vertices.extend(obj.matrix_world @ v.co for v in obj.data.vertices)
        faces.extend(tuple(i + offset for i in p.vertices) for p in obj.data.polygons)
        bpy.data.objects.remove(obj, do_unlink=True)
    tree = BVHTree.FromPolygons(vertices, faces, all_triangles=True)
    # glTF (x, y, height) becomes Blender (x, -height, y).
    heights = np.empty(len(points))
    for i, (x, y) in enumerate(points):
        hit = tree.ray_cast((x, -1.0, y), (0, 1, 0), 2.0)[0]
        heights[i] = -hit.y if hit is not None else np.nan
    np.save(folder / "heights.npy", heights)
