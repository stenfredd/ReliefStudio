"""Private background Blender process for Studio model interchange."""

import sys
from pathlib import Path

import bpy
from bpy_extras import image_utils


def import_fbx(source):
    # The binary FBX importer packs embedded image bytes into the placeholder
    # returned by load_image. Never search the disk for a filename from FBX.
    def placeholder(*args, **kwargs):
        image = bpy.data.images.new("Image", width=1, height=1)
        image.source = "FILE"
        image.filepath = "//missing"
        return image

    image_utils.load_image = placeholder
    bpy.ops.import_scene.fbx(
        filepath=str(source),
        use_anim=False,
        use_custom_props=False,
        use_image_search=False,
    )
    for material in bpy.data.materials:
        if material.node_tree:
            nodes = material.node_tree.nodes
            for node in list(nodes):
                if node.type == "TEX_IMAGE" and not (
                    node.image and node.image.packed_file
                ):
                    nodes.remove(node)


def convert(source, target):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    kind = source.suffix.lower()
    if kind == ".glb":
        bpy.ops.import_scene.gltf(filepath=str(source))
        if target.suffix == ".fbx":
            bpy.ops.export_scene.fbx(
                filepath=str(target),
                object_types={"MESH"},
                bake_anim=False,
                use_mesh_modifiers=False,
                add_leaf_bones=False,
            )
        elif target.suffix == ".ply":
            bpy.ops.wm.ply_export(
                filepath=str(target), export_uv=True, export_normals=True
            )
        return
    if kind == ".fbx":
        import_fbx(source)
    elif kind == ".stl":
        bpy.ops.wm.stl_import(filepath=str(source), global_scale=0.001)
    elif kind == ".ply":
        bpy.ops.wm.ply_import(filepath=str(source))
    meshes = [obj for obj in bpy.context.scene.objects if obj.type == "MESH"]
    if not any(obj.data.polygons for obj in meshes):
        raise ValueError("No polygon mesh")
    bpy.ops.export_scene.gltf(
        filepath=str(target),
        export_format="GLB",
        export_animations=False,
        export_morph=False,
        export_tangents=True,
        export_skins=True,
    )


if __name__ == "__main__":
    convert(*(Path(p) for p in sys.argv[sys.argv.index("--") + 1 :]))
