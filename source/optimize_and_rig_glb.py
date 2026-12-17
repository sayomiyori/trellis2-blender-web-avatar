"""
Drop-in GLB Optimizer & Rig Wrapper for Hunyuan3D / Tripo / Meshy Meshes (Blender 5.3).
Normalizes any external 3D bust .glb to 1.0m height at origin, decimates high poly counts,
calibrates materials to matte-grunge roughness (0.65-0.88), wraps under AvatarRoot -> TorsoRig -> HeadRig
for the CoachAvatarWidget Three.js module, re-renders poster PNG, and exports dist/coach-avatar.glb.

Usage:
  "C:\\Program Files\\Blender Foundation\\Blender 5.3\\blender.exe" -b --python source\\optimize_and_rig_glb.py -- --input raw_hunyuan.glb --output dist\\coach-avatar.glb
"""
import argparse
import os
import sys

import bpy
from mathutils import Vector


ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DIST_DIR = os.path.join(ROOT_DIR, "dist")


def parse_args():
    argv = sys.argv
    argv = argv[argv.index("--") + 1:] if "--" in argv else []
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True, help="Path to raw .glb/.gltf/.obj from Hunyuan3D or Tripo")
    p.add_argument("--output", default=os.path.join(DIST_DIR, "coach-avatar.glb"))
    p.add_argument("--poster", default=os.path.join(DIST_DIR, "coach-avatar-poster.png"))
    p.add_argument("--max-tris", type=int, default=18000)
    return p.parse_args(argv)


def clear_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.context.scene.unit_settings.system = 'METRIC'
    bpy.context.scene.unit_settings.scale_length = 1.0


def import_model(path):
    ext = os.path.splitext(path)[1].lower()
    if ext in (".glb", ".gltf"):
        bpy.ops.import_scene.gltf(filepath=path)
    elif ext == ".obj":
        bpy.ops.wm.obj_import(filepath=path)
    elif ext == ".fbx":
        bpy.ops.import_scene.fbx(filepath=path)
    else:
        raise ValueError(f"Unsupported input format: {ext}")


def calibrate_matte_materials():
    for mat in bpy.data.materials:
        if not mat.use_nodes or not mat.node_tree:
            continue
        for node in mat.node_tree.nodes:
            if node.type == 'BSDF_PRINCIPLED':
                if "Metallic" in node.inputs:
                    node.inputs["Metallic"].default_value = min(0.05, node.inputs["Metallic"].default_value)
                if "Roughness" in node.inputs and not node.inputs["Roughness"].is_linked:
                    r = node.inputs["Roughness"].default_value
                    node.inputs["Roughness"].default_value = max(0.65, min(0.88, r if r > 0.1 else 0.74))
                if "Specular IOR Level" in node.inputs:
                    node.inputs["Specular IOR Level"].default_value = 0.28


def normalize_and_wrap(max_tris):
    meshes = [o for o in bpy.context.scene.objects if o.type == 'MESH']
    if not meshes:
        raise RuntimeError("No mesh objects found in imported file.")

    # Compute combined world bounding box
    min_v = Vector((1e9, 1e9, 1e9))
    max_v = Vector((-1e9, -1e9, -1e9))
    for obj in meshes:
        for corner in obj.bound_box:
            wc = obj.matrix_world @ Vector(corner)
            min_v.x = min(min_v.x, wc.x)
            min_v.y = min(min_v.y, wc.y)
            min_v.z = min(min_v.z, wc.z)
            max_v.x = max(max_v.x, wc.x)
            max_v.y = max(max_v.y, wc.y)
            max_v.z = max(max_v.z, wc.z)

    height = max(1e-4, max_v.z - min_v.z)
    scale_factor = 1.0 / height
    center_x = 0.5 * (min_v.x + max_v.x)
    center_y = 0.5 * (min_v.y + max_v.y)

    # Create clean pivot hierarchy expected by CoachAvatarWidget
    avatar_root = bpy.data.objects.new("AvatarRoot", None)
    torso_rig = bpy.data.objects.new("TorsoRig", None)
    head_rig = bpy.data.objects.new("HeadRig", None)
    for e in (avatar_root, torso_rig, head_rig):
        bpy.context.collection.objects.link(e)

    torso_rig.parent = avatar_root
    torso_rig.location = Vector((0.0, 0.0, 0.11))
    head_rig.parent = torso_rig
    head_rig.location = Vector((0.0, 0.0, 0.37))

    # Apply transforms cleanly and reparent under HeadRig so cursor-look & breathing work
    total_tris = sum(len(o.data.polygons) for o in meshes)
    ratio = min(1.0, max_tris / max(1, total_tris))

    for obj in meshes:
        bpy.context.view_layer.objects.active = obj
        obj.select_set(True)
        bpy.ops.object.parent_clear(type='CLEAR_KEEP_TRANSFORM')
        obj.location = (obj.location - Vector((center_x, center_y, min_v.z))) * scale_factor
        obj.scale = obj.scale * scale_factor
        bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)

        if ratio < 0.98:
            dec = obj.modifiers.new("Decimate", type='DECIMATE')
            dec.ratio = ratio
            bpy.ops.object.modifier_apply(modifier="Decimate")

        # Shift into HeadRig local space so rotation pivots nicely around neck/chest
        obj.parent = head_rig
        obj.matrix_parent_inverse = head_rig.matrix_world.inverted()
        obj.select_set(False)

    return avatar_root


def render_poster(poster_path):
    scene = bpy.context.scene
    col = bpy.data.collections.new("StudioRig")
    scene.collection.children.link(col)

    target = Vector((0.0, 0.0, 0.50))
    for name, loc, e in [
        ("LGT_Key", (-1.45, -2.10, 1.35), 110.0),
        ("LGT_Fill", (1.65, -1.90, 0.65), 55.0),
        ("LGT_Rim", (0.15, 1.65, 1.75), 85.0),
    ]:
        ld = bpy.data.lights.new(name, type='AREA')
        ld.energy = e
        ld.size = 2.4
        lo = bpy.data.objects.new(name, ld)
        col.objects.link(lo)
        lo.location = Vector(loc)
        lo.rotation_euler = (target - lo.location).to_track_quat('-Z', 'Y').to_euler()

    cd = bpy.data.cameras.new("CAM_Main")
    cd.lens = 45.0
    co = bpy.data.objects.new("CAM_Main", cd)
    col.objects.link(co)
    co.location = Vector((0.28, -1.68, 0.56))
    co.rotation_euler = (target - co.location).to_track_quat('-Z', 'Y').to_euler()
    scene.camera = co

    scene.render.engine = 'CYCLES'
    scene.cycles.samples = 48
    scene.cycles.use_denoising = True
    scene.render.film_transparent = True
    scene.view_settings.view_transform = 'Standard'
    scene.render.image_settings.media_type = 'IMAGE'
    scene.render.image_settings.file_format = 'PNG'
    scene.render.image_settings.color_mode = 'RGBA'
    scene.render.resolution_x = 768
    scene.render.resolution_y = 768
    scene.render.filepath = poster_path
    bpy.ops.render.render(write_still=True)


def select_tree(obj):
    obj.select_set(True)
    for c in obj.children:
        select_tree(c)


def main():
    args = parse_args()
    clear_scene()
    import_model(args.input)
    calibrate_matte_materials()
    root = normalize_and_wrap(args.max_tris)

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    bpy.ops.object.select_all(action='DESELECT')
    select_tree(root)
    bpy.ops.export_scene.gltf(
        filepath=args.output,
        export_format='GLB',
        use_selection=True,
        export_apply=True,
        export_yup=True,
        export_materials='EXPORT',
        export_animations=False,
    )
    print(f"OPTIMIZED_GLB: {args.output} ({os.path.getsize(args.output)} bytes)")
    render_poster(args.poster)
    print(f"RENDERED_POSTER: {args.poster}")


if __name__ == "__main__":
    main()
