"""Runs only inside a factory-startup Blender instance on raw arrays."""

import sys
from pathlib import Path

import bmesh
import bpy
import numpy as np
from mathutils.bvhtree import BVHTree

folder = Path(sys.argv[-1])
with np.load(folder / "geometry.npz") as data:
    points, faces = data["points"], data["faces"]
    check, remesh = bool(data["check"]), bool(data["remesh"])

if remesh:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    mesh = bpy.data.meshes.new("Print")
    mesh.from_pydata(points.tolist(), [], faces.tolist())
    mesh.update()
    obj = bpy.data.objects.new("Print", mesh)
    bpy.context.collection.objects.link(obj)
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)
    mesh.remesh_voxel_size = float(np.ptp(points, axis=0).max()) / 384
    bm = bmesh.new()
    bm.from_mesh(mesh)
    (folder / "progress").write_text("Соединение открытых границ", encoding="utf-8")
    bmesh.ops.remove_doubles(
        bm,
        verts=[v for v in bm.verts if v.is_boundary],
        dist=mesh.remesh_voxel_size * 0.35,
    )
    bmesh.ops.holes_fill(
        bm, edges=[edge for edge in bm.edges if edge.is_boundary], sides=0
    )
    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
    bm.to_mesh(mesh)
    bm.free()
    mesh.update()
    mesh.use_remesh_preserve_volume = False
    mesh.use_remesh_fix_poles = True
    (folder / "progress").write_text("Построение воксельной сетки", encoding="utf-8")
    if "FINISHED" not in bpy.ops.object.voxel_remesh():
        raise ValueError("Voxel remesh failed")
    mesh = obj.data
    # OpenVDB can leave small ambiguous cells at tangencies. Replace only
    # their one-ring neighbourhoods, never bridge large gaps in the result.
    bm = bmesh.new()
    bm.from_mesh(mesh)
    bad = {f for e in bm.edges if len(e.link_faces) > 2 for f in e.link_faces}
    if bad:
        bmesh.ops.delete(bm, geom=list(bad), context="FACES")
    borders = [e for e in bm.edges if e.is_boundary]
    if borders:
        bmesh.ops.holes_fill(bm, edges=borders, sides=48)
        bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
        bm.to_mesh(mesh)
        mesh.update()
    bm.free()
    mesh.calc_loop_triangles()
    points = np.empty((len(mesh.vertices), 3), dtype=np.float32)
    faces = np.empty((len(mesh.loop_triangles), 3), dtype=np.int32)
    mesh.vertices.foreach_get("co", points.ravel())
    mesh.loop_triangles.foreach_get("vertices", faces.ravel())
    # Triangulating adjacent n-gons can produce a coincident pair with
    # opposite winding. Cancel these zero-volume fins before checking the STL.
    _, first, groups, counts = np.unique(
        np.sort(faces, axis=1),
        axis=0,
        return_index=True,
        return_inverse=True,
        return_counts=True,
    )
    if (counts > 1).any():
        ordered = faces[
            np.arange(len(faces))[:, None],
            (faces.argmin(axis=1)[:, None] + np.arange(3)) % 3,
        ]
        sign = np.where(ordered[:, 1] < ordered[:, 2], 1, -1)
        winding = np.bincount(groups.ravel(), weights=sign)
        keep = first[winding != 0]
        faces = faces[keep]
        reverse = sign[keep] * winding[winding != 0] < 0
        faces[reverse] = faces[reverse, ::-1]
        used, faces = np.unique(faces, return_inverse=True)
        points, faces = points[used], faces.reshape(-1, 3)
    if not len(faces):
        raise ValueError("Empty volume")
    (folder / "progress").write_text("Проверка объединённой сетки", encoding="utf-8")

hits = -1
if check:
    tree = BVHTree.FromPolygons(points.tolist(), faces.tolist(), all_triangles=True)
    hits = sum(
        i < j and not set(faces[i]).intersection(faces[j])
        for i, j in tree.overlap(tree)
    )
np.savez(folder / "verified.npz", points=points, faces=faces, intersections=hits)
