"""
Procedural Matte-Grunge 3D Coach Bust Generator (Blender 5.3 — Historical Attempt 1).
Builds a lightweight procedural martial arts coach bust from parametric primitives
with named animation rig pivots for Three.js, packed subtle grunge PBR texture,
transparent Cycles GPU poster render, QA stills, and compact .glb export.

Usage:
  blender -b --python source/build_procedural_bust.py
"""
import math
import os
import sys

import bpy
import bmesh
import numpy as np
from mathutils import Euler, Matrix, Vector


ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SOURCE_DIR = os.path.join(ROOT_DIR, "source")
DIST_DIR = os.path.join(ROOT_DIR, "dist")


def ensure_dirs():
    os.makedirs(SOURCE_DIR, exist_ok=True)
    os.makedirs(DIST_DIR, exist_ok=True)


def srgb_to_linear(hex_str):
    h = hex_str.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4))

    def conv(c):
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4

    return (conv(r), conv(g), conv(b), 1.0)


def clear_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.unit_settings.system = 'METRIC'
    scene.unit_settings.scale_length = 1.0


def create_packed_grunge_image(name="Coach_GrungeNoise", size=128):
    """Create a subtle tileable fabric + scuff grayscale texture packed into .blend/.glb."""
    rng = np.random.default_rng(42)
    yy, xx = np.mgrid[0:size, 0:size]
    # Subtle woven fabric grid + soft blotchy scuffs
    weave = 0.5 + 0.07 * np.sin(xx * (2.0 * math.pi / 4.0)) * np.sin(yy * (2.0 * math.pi / 4.0))
    low_freq = rng.normal(0.0, 1.0, (size // 8, size // 8))
    low_up = np.kron(low_freq, np.ones((8, 8)))
    fine = rng.normal(0.0, 0.04, (size, size))
    val = np.clip(weave + 0.08 * low_up + fine, 0.15, 0.98)

    rgba = np.ones((size, size, 4), dtype=np.float32)
    rgba[:, :, 0] = val
    rgba[:, :, 1] = val
    rgba[:, :, 2] = val
    rgba[:, :, 3] = 1.0

    img = bpy.data.images.new(name, width=size, height=size, alpha=False)
    img.colorspace_settings.name = 'Non-Color'
    img.pixels.foreach_set(rgba.ravel())
    img.pack()
    return img


def make_matte_material(name, hex_color, roughness=0.72, specular=0.32, coat=0.0,
                        grunge_img=None, rough_range=(0.68, 0.88), color_scuff=0.06):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    base_col = srgb_to_linear(hex_color)
    if "Metallic" in bsdf.inputs:
        bsdf.inputs["Metallic"].default_value = 0.0
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = specular
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = coat

    if grunge_img is not None:
        tex_coord = nt.nodes.new("ShaderNodeTexCoord")
        mapping = nt.nodes.new("ShaderNodeMapping")
        mapping.inputs["Scale"].default_value = (2.5, 2.5, 2.5)
        nt.links.new(tex_coord.outputs["UV"], mapping.inputs["Vector"])

        tex = nt.nodes.new("ShaderNodeTexImage")
        tex.image = grunge_img
        nt.links.new(mapping.outputs["Vector"], tex.inputs["Vector"])

        # Roughness variation from grunge
        ramp_r = nt.nodes.new("ShaderNodeMapRange")
        ramp_r.inputs["From Min"].default_value = 0.2
        ramp_r.inputs["From Max"].default_value = 0.9
        ramp_r.inputs["To Min"].default_value = rough_range[0]
        ramp_r.inputs["To Max"].default_value = rough_range[1]
        nt.links.new(tex.outputs["Color"], ramp_r.inputs["Value"])
        nt.links.new(ramp_r.outputs["Result"], bsdf.inputs["Roughness"])

        # Subtle color scuff modulation
        mix = nt.nodes.new("ShaderNodeMix")
        mix.data_type = 'RGBA'
        mix.blend_type = 'MULTIPLY'
        mix.inputs["Factor"].default_value = color_scuff
        mix.inputs["A"].default_value = base_col
        nt.links.new(tex.outputs["Color"], mix.inputs["B"])
        nt.links.new(mix.outputs["Result"], bsdf.inputs["Base Color"])
    else:
        bsdf.inputs["Base Color"].default_value = base_col
        bsdf.inputs["Roughness"].default_value = roughness

    return mat


def create_materials():
    grunge = create_packed_grunge_image()
    mats = {
        "skin": make_matte_material("Mat_Skin", "#DFAA88", roughness=0.62, specular=0.30),
        "lip": make_matte_material("Mat_Lip", "#965846", roughness=0.65, specular=0.22),
        "hair": make_matte_material("Mat_Hair", "#2B211D", roughness=0.78, specular=0.20),
        "red": make_matte_material(
            "Mat_RedGrunge", "#CF1E2A", specular=0.26,
            grunge_img=grunge, rough_range=(0.66, 0.85), color_scuff=0.16
        ),
        "white": make_matte_material(
            "Mat_WhiteHoodie", "#DFDAD0", specular=0.22,
            grunge_img=grunge, rough_range=(0.74, 0.92), color_scuff=0.14
        ),
        "wrap": make_matte_material(
            "Mat_HandWrap", "#EAE5DC", specular=0.20,
            grunge_img=grunge, rough_range=(0.78, 0.94), color_scuff=0.10
        ),
        "pedestal": make_matte_material(
            "Mat_Pedestal", "#CEC8BE", specular=0.22,
            grunge_img=grunge, rough_range=(0.76, 0.90), color_scuff=0.10
        ),
        "charcoal": make_matte_material("Mat_Charcoal", "#23252A", roughness=0.76, specular=0.22),
        "eye_white": make_matte_material("Mat_EyeWhite", "#F4F2EE", roughness=0.24, specular=0.40),
        "eye_iris": make_matte_material("Mat_EyeIris", "#382218", roughness=0.14, specular=0.55, coat=0.55),
        "eye_pupil": make_matte_material("Mat_EyePupil", "#101012", roughness=0.10, specular=0.6, coat=0.65),
        "eye_shine": make_matte_material("Mat_EyeShine", "#FFFFFF", roughness=0.05, specular=0.8),
    }
    return mats


def make_empty(name, loc=(0, 0, 0), parent=None):
    emp = bpy.data.objects.new(name, None)
    emp.empty_display_type = 'PLAIN_AXES'
    emp.empty_display_size = 0.08
    bpy.context.collection.objects.link(emp)
    emp.location = Vector(loc)
    if parent is not None:
        emp.parent = parent
    return emp


def set_smooth(obj):
    if obj.type != 'MESH':
        return
    mesh = obj.data
    mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
    mesh.update()


def add_subsurf(obj, levels=2):
    mod = obj.modifiers.new(name="Subsurf", type='SUBSURF')
    mod.levels = levels
    mod.render_levels = levels
    return mod


def create_uv_sphere_part(name, radius, segs, rings, mat, scale=(1, 1, 1), loc=(0, 0, 0),
                          rot=(0, 0, 0), parent=None, subsurf=1):
    mesh = bpy.data.meshes.new(name + "Mesh")
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    obj.data.materials.append(mat)

    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=segs, v_segments=rings, radius=radius)
    for v in bm.verts:
        v.co.x *= scale[0]
        v.co.y *= scale[1]
        v.co.z *= scale[2]
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(mesh)
    bm.free()

    obj.location = Vector(loc)
    obj.rotation_euler = Euler(rot)
    if parent is not None:
        obj.parent = parent
    set_smooth(obj)
    if subsurf > 0:
        add_subsurf(obj, subsurf)
    return obj


def create_lathe_profile(name, profile_rz, segs, mat, loc=(0, 0, 0), parent=None, subsurf=1):
    """Build smooth closed/open rotational mesh from (radius, z) profile points."""
    mesh = bpy.data.meshes.new(name + "Mesh")
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    obj.data.materials.append(mat)

    bm = bmesh.new()
    rings = []
    for r, z in profile_rz:
        if r <= 1e-5:
            v_center = bm.verts.new((0.0, 0.0, z))
            rings.append([v_center])
        else:
            ring = []
            for s in range(segs):
                ang = 2.0 * math.pi * s / segs
                ring.append(bm.verts.new((r * math.cos(ang), r * math.sin(ang), z)))
            rings.append(ring)

    for i in range(len(rings) - 1):
        r0, r1 = rings[i], rings[i + 1]
        if len(r0) == 1 and len(r1) > 1:
            c = r0[0]
            for s in range(segs):
                bm.faces.new((c, r1[(s + 1) % segs], r1[s]))
        elif len(r0) > 1 and len(r1) == 1:
            c = r1[0]
            for s in range(segs):
                bm.faces.new((r0[s], r0[(s + 1) % segs], c))
        elif len(r0) > 1 and len(r1) > 1:
            for s in range(segs):
                sn = (s + 1) % segs
                bm.faces.new((r0[s], r0[sn], r1[sn], r1[s]))

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(mesh)
    bm.free()

    obj.location = Vector(loc)
    if parent is not None:
        obj.parent = parent
    set_smooth(obj)
    if subsurf > 0:
        add_subsurf(obj, subsurf)
    return obj


def create_curve_tube(name, points_radii, mat, bevel_res=1, parent=None, closed=False):
    curve_data = bpy.data.curves.new(name + "Curve", type='CURVE')
    curve_data.dimensions = '3D'
    curve_data.resolution_u = 8
    curve_data.bevel_depth = 1.0
    curve_data.bevel_resolution = bevel_res
    curve_data.use_fill_caps = True

    spline = curve_data.splines.new('NURBS')
    spline.points.add(len(points_radii) - 1)
    for i, (x, y, z, rad) in enumerate(points_radii):
        spline.points[i].co = (x, y, z, 1.0)
        spline.points[i].radius = rad
    spline.use_endpoint_u = not closed
    spline.use_cyclic_u = closed
    spline.order_u = min(4, len(points_radii))

    obj = bpy.data.objects.new(name, curve_data)
    bpy.context.collection.objects.link(obj)
    obj.data.materials.append(mat)
    if parent is not None:
        obj.parent = parent

    # Convert NURBS curve to clean mesh immediately so GLB & UV unwrap work consistently
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)
    bpy.ops.object.convert(target='MESH')
    obj.select_set(False)
    set_smooth(obj)
    return obj


def build_pedestal(root, mats):
    # Compact round matte pedestal resting on Z=0 up to Z=0.115
    ped_prof = [
        (0.0, 0.0),
        (0.245, 0.0),
        (0.255, 0.012),
        (0.252, 0.042),
        (0.228, 0.055),
        (0.215, 0.095),
        (0.195, 0.112),
        (0.0, 0.112),
    ]
    ped = create_lathe_profile("PedestalBase", ped_prof, 32, mats["pedestal"], parent=root, subsurf=1)

    # Thin crisp red accent stripe around pedestal waist
    ring_prof = [
        (0.233, 0.049),
        (0.236, 0.053),
        (0.234, 0.064),
        (0.227, 0.068),
    ]
    ring = create_lathe_profile("PedestalAccentRing", ring_prof, 32, mats["red"], parent=root, subsurf=0)
    return [ped, ring]


def build_torso_and_hoodie(torso_rig, mats):
    objs = []
    # Torso bust base (relative to TorsoRig at (0, 0, 0.11))
    # Chest spans Z = 0.0 to 0.36 above TorsoRig (world 0.11 to 0.47)
    mesh = bpy.data.meshes.new("TorsoHoodieMesh")
    torso = bpy.data.objects.new("TorsoHoodie", mesh)
    bpy.context.collection.objects.link(torso)
    torso.data.materials.append(mats["white"])
    torso.parent = torso_rig

    bm = bmesh.new()
    segs = 24
    # (rx, ry, z, y_shift)
    slices = [
        (0.0, 0.0, 0.00, 0.00),
        (0.16, 0.11, 0.01, 0.00),
        (0.205, 0.135, 0.06, -0.005),
        (0.245, 0.145, 0.16, -0.005),
        (0.270, 0.145, 0.25, 0.00),
        (0.230, 0.130, 0.32, 0.008),
        (0.125, 0.105, 0.365, 0.012),
        (0.0, 0.0, 0.368, 0.012),
    ]
    ring_verts = []
    for rx, ry, z, y_off in slices:
        if rx <= 1e-5:
            ring_verts.append([bm.verts.new((0.0, y_off, z))])
        else:
            ring = []
            for s in range(segs):
                a = 2.0 * math.pi * s / segs
                x = rx * math.cos(a)
                y = ry * math.sin(a) + y_off
                ring.append(bm.verts.new((x, y, z)))
            ring_verts.append(ring)

    for i in range(len(ring_verts) - 1):
        r0, r1 = ring_verts[i], ring_verts[i + 1]
        if len(r0) == 1:
            c = r0[0]
            for s in range(segs):
                bm.faces.new((c, r1[(s + 1) % segs], r1[s]))
        elif len(r1) == 1:
            c = r1[0]
            for s in range(segs):
                bm.faces.new((r0[s], r0[(s + 1) % segs], c))
        else:
            for s in range(segs):
                sn = (s + 1) % segs
                bm.faces.new((r0[s], r0[sn], r1[sn], r1[s]))

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(mesh)
    bm.free()
    set_smooth(torso)
    add_subsurf(torso, 1)
    objs.append(torso)

    # Compact athletic shoulder sleeves (natural width)
    for side, sx in (("L", 1.0), ("R", -1.0)):
        sleeve = create_uv_sphere_part(
            f"Sleeve_{side}", radius=0.092, segs=16, rings=10,
            mat=mats["white"], scale=(0.82, 0.88, 1.18),
            loc=(sx * 0.245, 0.004, 0.215),
            rot=(0.0, sx * math.radians(28.0), 0.0),
            parent=torso_rig, subsurf=1
        )
        objs.append(sleeve)

    # Recessed dark athletic tee inset tucked neatly at throat V-opening
    tee = create_uv_sphere_part(
        "UnderTeeChest", radius=0.088, segs=16, rings=10,
        mat=mats["charcoal"], scale=(0.86, 0.42, 0.96),
        loc=(0.0, -0.095, 0.305),
        rot=(math.radians(14.0), 0.0, 0.0),
        parent=torso_rig, subsurf=0
    )
    objs.append(tee)

    # Crimson gi-hoodie crossover lapels (clearly outside chest contour y=-0.155..-0.172)
    lapel_l = create_curve_tube(
        "Lapel_L",
        [
            (0.082, -0.048, 0.368, 0.022),
            (0.070, -0.132, 0.300, 0.023),
            (0.018, -0.165, 0.220, 0.022),
            (-0.032, -0.160, 0.140, 0.020),
            (-0.055, -0.142, 0.075, 0.018),
        ],
        mats["red"], bevel_res=1, parent=torso_rig
    )
    lapel_r = create_curve_tube(
        "Lapel_R",
        [
            (-0.082, -0.048, 0.368, 0.022),
            (-0.070, -0.132, 0.300, 0.023),
            (-0.018, -0.162, 0.215, 0.021),
        ],
        mats["red"], bevel_res=1, parent=torso_rig
    )
    objs.extend([lapel_l, lapel_r])

    # Cozy rolled hoodie collar around back & sides of neck
    hood_collar = create_curve_tube(
        "HoodieCollar",
        [
            (0.086, -0.035, 0.368, 0.034),
            (0.122, 0.025, 0.380, 0.042),
            (0.075, 0.105, 0.388, 0.050),
            (0.0, 0.125, 0.392, 0.052),
            (-0.075, 0.105, 0.388, 0.050),
            (-0.122, 0.025, 0.380, 0.042),
            (-0.086, -0.035, 0.368, 0.034),
        ],
        mats["white"], bevel_res=1, parent=torso_rig
    )
    objs.append(hood_collar)

    # Crimson hoodie drawstrings clearly resting outside chest
    for side, sx in (("L", 1.0), ("R", -1.0)):
        cord = create_curve_tube(
            f"Drawstring_{side}",
            [
                (sx * 0.055, -0.140, 0.295, 0.0082),
                (sx * 0.060, -0.168, 0.220, 0.0078),
                (sx * 0.056, -0.165, 0.135, 0.0082),
            ],
            mats["red"], bevel_res=1, parent=torso_rig
        )
        objs.append(cord)

    # Right Hand / Forearm Rig pivot (`HandR`) positioned neatly at character's right chest/shoulder
    # In character's local space, character's RIGHT is -X.
    hand_rig = make_empty("HandR", loc=(-0.23, -0.06, 0.17), parent=torso_rig)
    forearm = create_curve_tube(
        "Forearm_R",
        [
            (-0.05, 0.06, 0.04, 0.052),
            (-0.01, -0.03, -0.01, 0.044),
            (0.03, -0.09, 0.02, 0.038),
        ],
        mats["wrap"], bevel_res=2, parent=hand_rig
    )
    # Fist / relaxed hand + thumb with red wrist tape band
    fist = create_uv_sphere_part(
        "HandFist_R", radius=0.046, segs=16, rings=12,
        mat=mats["skin"], scale=(0.88, 1.05, 0.92),
        loc=(0.042, -0.105, 0.032),
        rot=(0.2, 0.1, -0.3),
        parent=hand_rig, subsurf=1
    )
    thumb = create_uv_sphere_part(
        "HandThumb_R", radius=0.020, segs=12, rings=8,
        mat=mats["skin"], scale=(0.85, 0.85, 1.55),
        loc=(0.058, -0.088, 0.072),
        rot=(0.25, -0.25, 0.0),
        parent=hand_rig, subsurf=1
    )
    wrist_tape = create_curve_tube(
        "WristTape_R",
        [
            (0.012, -0.072, 0.008, 0.041),
            (0.026, -0.086, 0.018, 0.041),
        ],
        mats["red"], bevel_res=2, parent=hand_rig
    )
    objs.extend([forearm, fist, thumb, wrist_tape])

    return objs, hand_rig


def build_head_and_face(head_rig, mats):
    objs = []
    # HeadRig pivot sits at base of neck (world Z = 0.48)
    # Neck
    neck_prof = [
        (0.076, -0.04),
        (0.072, 0.03),
        (0.068, 0.09),
        (0.072, 0.14),
    ]
    neck = create_lathe_profile("Neck", neck_prof, 20, mats["skin"], parent=head_rig, subsurf=1)
    objs.append(neck)

    # Stylized rounded friendly head (center around local Z = 0.215)
    mesh = bpy.data.meshes.new("HeadMesh")
    head = bpy.data.objects.new("Head", mesh)
    bpy.context.collection.objects.link(head)
    head.data.materials.append(mats["skin"])
    head.parent = head_rig

    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=26, v_segments=18, radius=0.148)
    for v in bm.verts:
        # Proportion into charming stylized head: slightly taller, warm cheeks, soft jaw
        x, y, z = v.co.x, v.co.y, v.co.z
        sx = 0.94
        sy = 1.00
        sz = 1.13
        # Taper chin softly when z < 0
        if z < 0:
            taper = max(0.72, 1.0 + z * 1.45)
            sx *= taper
            sy *= (0.88 + 0.12 * taper)
        # Flatten face front slightly for clean stylized eyes
        if y < -0.06:
            y = -0.06 + (y + 0.06) * 0.86
        v.co = Vector((x * sx, y * sy, z * sz + 0.215))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(mesh)
    bm.free()
    set_smooth(head)
    add_subsurf(head, 1)
    objs.append(head)

    # Friendly rounded ears
    for side, sx in (("L", 1.0), ("R", -1.0)):
        ear = create_uv_sphere_part(
            f"Ear_{side}", radius=0.032, segs=12, rings=10,
            mat=mats["skin"], scale=(0.45, 0.78, 1.25),
            loc=(sx * 0.136, 0.012, 0.210),
            rot=(0.0, sx * -0.18, sx * 0.22),
            parent=head_rig, subsurf=1
        )
        objs.append(ear)

    # Friendly rounded nose
    nose = create_uv_sphere_part(
        "Nose", radius=0.022, segs=14, rings=10,
        mat=mats["skin"], scale=(0.88, 1.05, 0.95),
        loc=(0.0, -0.142, 0.195),
        rot=(-0.15, 0.0, 0.0),
        parent=head_rig, subsurf=1
    )
    objs.append(nose)

    # Warm gentle half-smile curve
    smile = create_curve_tube(
        "Smile",
        [
            (-0.036, -0.128, 0.148, 0.0042),
            (-0.018, -0.137, 0.141, 0.0052),
            (0.0, -0.140, 0.139, 0.0054),
            (0.018, -0.137, 0.141, 0.0052),
            (0.036, -0.128, 0.148, 0.0042),
        ],
        mats["lip"], bevel_res=2, parent=head_rig
    )
    objs.append(smile)

    # Eyes (EyeL, EyeR pivots) + Eyelids (EyelidL, EyelidR pivots) + Brows (BrowL, BrowR pivots)
    eye_y = -0.121
    eye_z = 0.236
    eye_x = 0.050

    for side, sx in (("L", 1.0), ("R", -1.0)):
        eye_pivot = make_empty(f"Eye{side}", loc=(sx * eye_x, eye_y, eye_z), parent=head_rig)
        sclera = create_uv_sphere_part(
            f"EyeSclera_{side}", radius=0.024, segs=16, rings=12,
            mat=mats["eye_white"], scale=(1.0, 0.72, 1.05),
            loc=(0, 0, 0), parent=eye_pivot, subsurf=1
        )
        iris = create_uv_sphere_part(
            f"EyeIris_{side}", radius=0.0145, segs=14, rings=10,
            mat=mats["eye_iris"], scale=(1.0, 0.45, 1.05),
            loc=(0, -0.014, 0), parent=eye_pivot, subsurf=0
        )
        pupil = create_uv_sphere_part(
            f"EyePupil_{side}", radius=0.0085, segs=12, rings=8,
            mat=mats["eye_pupil"], scale=(1.0, 0.40, 1.05),
            loc=(0, -0.0185, 0), parent=eye_pivot, subsurf=0
        )
        shine = create_uv_sphere_part(
            f"EyeShine_{side}", radius=0.0038, segs=8, rings=6,
            mat=mats["eye_shine"], scale=(1.0, 0.5, 1.0),
            loc=(-0.005, -0.0205, 0.0055), parent=eye_pivot, subsurf=0
        )
        objs.extend([sclera, iris, pupil, shine])

        # Eyelid pivot sits slightly above eye center; scaling Z or rotating X down blinks naturally
        lid_pivot = make_empty(f"Eyelid{side}", loc=(sx * eye_x, eye_y, eye_z + 0.004), parent=head_rig)
        # Upper eyelid cap (half-dome sitting open at +25 deg, closes to 0/-25 deg)
        lid_mesh = bpy.data.meshes.new(f"EyelidCap_{side}Mesh")
        lid_obj = bpy.data.objects.new(f"EyelidCap_{side}", lid_mesh)
        bpy.context.collection.objects.link(lid_obj)
        lid_obj.data.materials.append(mats["skin"])
        lid_obj.parent = lid_pivot

        bm = bmesh.new()
        bmesh.ops.create_uvsphere(bm, u_segments=16, v_segments=10, radius=0.0265)
        # Keep only upper-back hemisphere cap so in resting state it hugs top of eye cleanly
        del_verts = [v for v in bm.verts if v.co.z < 0.009]
        if del_verts:
            bmesh.ops.delete(bm, geom=del_verts, context='VERTS')
        for v in bm.verts:
            v.co.y *= 0.80
            v.co.z *= 1.02
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        bm.to_mesh(lid_mesh)
        bm.free()
        set_smooth(lid_obj)
        lid_obj.rotation_euler = Euler((math.radians(-18.0), 0.0, 0.0))
        objs.append(lid_obj)

        # Expressive friendly eyebrow
        brow_pivot = make_empty(f"Brow{side}", loc=(sx * eye_x, eye_y - 0.016, eye_z + 0.041), parent=head_rig)
        brow = create_curve_tube(
            f"BrowCurve_{side}",
            [
                (-sx * 0.022, 0.003, -0.002, 0.0075),
                (0.0, -0.004, 0.005, 0.0085),
                (sx * 0.024, 0.008, -0.003, 0.0062),
            ],
            mats["hair"], bevel_res=2, parent=brow_pivot
        )
        objs.append(brow)

    # Stylized martial arts hair cap (trimmed cleanly above forehead/headband, covers crown & back)
    hair_mesh = bpy.data.meshes.new("HairCapMesh")
    hair_cap = bpy.data.objects.new("HairCap", hair_mesh)
    bpy.context.collection.objects.link(hair_cap)
    hair_cap.data.materials.append(mats["hair"])
    hair_cap.parent = head_rig

    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=20, v_segments=14, radius=0.144)
    for v in bm.verts:
        v.co.x *= 0.96
        v.co.y *= 1.02
        v.co.z = v.co.z * 0.92 + 0.282
    # Keep front forehead completely bare below headband (z < 0.305 and y < 0.02)
    del_verts = [v for v in bm.verts if v.co.z < 0.302 and v.co.y < 0.025]
    if del_verts:
        bmesh.ops.delete(bm, geom=del_verts, context='VERTS')
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(hair_mesh)
    bm.free()
    set_smooth(hair_cap)
    add_subsurf(hair_cap, 1)
    objs.append(hair_cap)

    tuft_specs = [
        ("HairTuft_Center", [(0.0, -0.055, 0.370, 0.036), (0.014, -0.112, 0.356, 0.024), (0.024, -0.142, 0.326, 0.008)]),
        ("HairTuft_FrontL", [(0.044, -0.070, 0.362, 0.032), (0.064, -0.112, 0.344, 0.022), (0.072, -0.132, 0.316, 0.008)]),
        ("HairTuft_FrontR", [(-0.042, -0.070, 0.362, 0.032), (-0.060, -0.112, 0.342, 0.022), (-0.068, -0.132, 0.315, 0.008)]),
        ("HairTuft_TopL", [(0.04, 0.01, 0.395, 0.040), (0.065, 0.035, 0.415, 0.024), (0.090, 0.052, 0.422, 0.007)]),
        ("HairTuft_TopC", [(0.0, 0.00, 0.398, 0.042), (-0.010, 0.026, 0.424, 0.026), (-0.022, 0.042, 0.435, 0.007)]),
        ("HairTuft_TopR", [(-0.05, 0.01, 0.392, 0.038), (-0.074, 0.035, 0.412, 0.022), (-0.098, 0.052, 0.418, 0.007)]),
        ("HairTuft_SideL", [(0.116, -0.012, 0.305, 0.026), (0.136, -0.008, 0.270, 0.018), (0.136, -0.004, 0.238, 0.008)]),
        ("HairTuft_SideR", [(-0.116, -0.012, 0.305, 0.026), (-0.136, -0.008, 0.270, 0.018), (-0.136, -0.004, 0.238, 0.008)]),
    ]
    for tname, pts in tuft_specs:
        objs.append(create_curve_tube(tname, pts, mats["hair"], bevel_res=1, parent=head_rig))

    # Red fabric headband around forehead (local Z = 0.295..0.328)
    band_pts = []
    n_band = 24
    for i in range(n_band):
        a = 2.0 * math.pi * i / n_band
        rx = 0.146
        ry = 0.150
        # Slight upward arch in back, low clean wrap across forehead
        z = 0.305 - 0.012 * math.sin(a)
        band_pts.append((rx * math.cos(a), ry * math.sin(a) + 0.006, z, 0.020))
    headband = create_curve_tube("Headband", band_pts, mats["red"], bevel_res=2, parent=head_rig, closed=True)
    objs.append(headband)

    # Headband knot & swaying ribbon tails on back-right (`HeadbandTails` pivot)
    tails_pivot = make_empty("HeadbandTails", loc=(-0.095, 0.125, 0.295), parent=head_rig)
    knot = create_uv_sphere_part(
        "HeadbandKnot", radius=0.024, segs=12, rings=8,
        mat=mats["red"], scale=(1.1, 0.9, 1.0),
        loc=(0, 0, 0), parent=tails_pivot, subsurf=0
    )
    tail_a = create_curve_tube(
        "HeadbandTail_A",
        [
            (0.0, 0.0, 0.0, 0.014),
            (-0.045, 0.032, -0.022, 0.012),
            (-0.085, 0.048, -0.055, 0.006),
        ],
        mats["red"], bevel_res=2, parent=tails_pivot
    )
    tail_b = create_curve_tube(
        "HeadbandTail_B",
        [
            (0.0, 0.0, 0.0, 0.013),
            (-0.032, 0.042, -0.040, 0.011),
            (-0.058, 0.062, -0.088, 0.005),
        ],
        mats["red"], bevel_res=2, parent=tails_pivot
    )
    objs.extend([knot, tail_a, tail_b])

    return objs


def smart_unwrap_all(mesh_objs):
    bpy.ops.object.select_all(action='DESELECT')
    for obj in mesh_objs:
        if obj.type != 'MESH' or len(obj.data.polygons) == 0:
            continue
        bpy.context.view_layer.objects.active = obj
        obj.select_set(True)
        bpy.ops.object.mode_set(mode='EDIT')
        bpy.ops.mesh.select_all(action='SELECT')
        bpy.ops.uv.smart_project(angle_limit=math.radians(66.0), island_margin=0.02)
        bpy.ops.object.mode_set(mode='OBJECT')
        obj.select_set(False)


def setup_studio_lighting_and_camera():
    col = bpy.data.collections.new("StudioRig")
    bpy.context.scene.collection.children.link(col)

    def add_area(name, loc, target, energy, size, color):
        ld = bpy.data.lights.new(name, type='AREA')
        ld.energy = energy
        ld.size = size
        ld.color = color
        lo = bpy.data.objects.new(name, ld)
        col.objects.link(lo)
        lo.location = Vector(loc)
        lo.rotation_euler = (Vector(target) - lo.location).to_track_quat('-Z', 'Y').to_euler()
        return lo

    target = (0.0, 0.0, 0.48)
    add_area("LGT_Key", (-1.45, -2.10, 1.35), target, energy=82.0, size=2.4, color=(1.0, 0.98, 0.95))
    add_area("LGT_Fill", (1.65, -1.90, 0.65), target, energy=44.0, size=2.8, color=(0.98, 0.98, 1.0))
    add_area("LGT_Rim", (0.15, 1.65, 1.75), target, energy=72.0, size=2.2, color=(1.0, 0.96, 0.96))

    world = bpy.data.worlds.new("MatteWorld")
    bpy.context.scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    bg.inputs["Color"].default_value = (0.94, 0.93, 0.91, 1.0)
    bg.inputs["Strength"].default_value = 0.38

    cd = bpy.data.cameras.new("CAM_Main")
    cd.lens = 45.0
    co = bpy.data.objects.new("CAM_Main", cd)
    col.objects.link(co)
    co.location = Vector((0.28, -1.68, 0.56))
    co.rotation_euler = (Vector(target) - co.location).to_track_quat('-Z', 'Y').to_euler()
    bpy.context.scene.camera = co
    return co


def configure_cycles(samples=56):
    scene = bpy.context.scene
    scene.render.engine = 'CYCLES'
    use_gpu = False
    device_type = None
    prefs = bpy.context.preferences.addons.get('cycles')
    if prefs:
        cprefs = prefs.preferences
        for dev_type in ('OPTIX', 'CUDA'):
            try:
                cprefs.compute_device_type = dev_type
                cprefs.get_devices()
                if any(d.type == dev_type for d in cprefs.devices):
                    for d in cprefs.devices:
                        d.use = (d.type == dev_type)
                    use_gpu = True
                    device_type = dev_type
                    break
            except Exception:
                pass
    scene.cycles.device = 'GPU' if use_gpu else 'CPU'
    scene.cycles.samples = samples
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.04
    scene.cycles.use_denoising = True
    scene.cycles.denoiser = 'OPTIX' if device_type == 'OPTIX' else 'OPENIMAGEDENOISE'
    scene.render.film_transparent = True
    scene.view_settings.view_transform = 'Standard'
    scene.view_settings.look = 'None'
    scene.view_settings.exposure = -0.18


def select_hierarchy_recursive(obj):
    obj.select_set(True)
    for child in obj.children:
        select_hierarchy_recursive(child)


def main():
    ensure_dirs()
    clear_scene()
    mats = create_materials()

    avatar_root = make_empty("AvatarRoot", loc=(0.0, 0.0, 0.0))
    ped_objs = build_pedestal(avatar_root, mats)

    torso_rig = make_empty("TorsoRig", loc=(0.0, 0.0, 0.11), parent=avatar_root)
    torso_objs, _hand_rig = build_torso_and_hoodie(torso_rig, mats)

    head_rig = make_empty("HeadRig", loc=(0.0, 0.0, 0.37), parent=torso_rig)
    head_objs = build_head_and_face(head_rig, mats)

    all_meshes = ped_objs + torso_objs + head_objs
    smart_unwrap_all(all_meshes)

    cam = setup_studio_lighting_and_camera()
    configure_cycles(samples=56)

    blend_path = os.path.join(SOURCE_DIR, "procedural_bust.blend")
    bpy.ops.wm.save_as_mainfile(filepath=blend_path)
    print(f"SAVED_BLEND: {blend_path}")

    # Export clean GLB preserving AvatarRoot -> TorsoRig -> HeadRig hierarchy
    bpy.ops.object.select_all(action='DESELECT')
    select_hierarchy_recursive(avatar_root)
    glb_path = os.path.join(DIST_DIR, "coach-avatar.glb")
    bpy.ops.export_scene.gltf(
        filepath=glb_path,
        export_format='GLB',
        use_selection=True,
        export_apply=True,
        export_yup=True,
        export_materials='EXPORT',
        export_animations=False,
    )
    glb_size = os.path.getsize(glb_path)
    print(f"EXPORTED_GLB: {glb_path} ({glb_size} bytes)")

    # Render transparent poster + QA shots
    scene = bpy.context.scene
    scene.render.image_settings.media_type = 'IMAGE'
    scene.render.image_settings.file_format = 'PNG'
    scene.render.image_settings.color_mode = 'RGBA'
    scene.render.film_transparent = True
    scene.render.resolution_percentage = 100

    # Shot 1: Poster 768x768 (soft 3/4 view matching widget framing)
    scene.render.resolution_x = 768
    scene.render.resolution_y = 768
    scene.cycles.samples = 64
    poster_path = os.path.join(DIST_DIR, "coach-avatar-poster.png")
    scene.render.filepath = poster_path
    bpy.ops.render.render(write_still=True)
    print(f"RENDERED_POSTER: {poster_path}")

    # Shot 2: Front QA
    target = Vector((0.0, 0.0, 0.48))
    cam.location = Vector((0.0, -1.68, 0.54))
    cam.rotation_euler = (target - cam.location).to_track_quat('-Z', 'Y').to_euler()
    scene.render.resolution_x = 640
    scene.render.resolution_y = 640
    scene.cycles.samples = 40
    qa_front = os.path.join(SOURCE_DIR, "qa_front.png")
    scene.render.filepath = qa_front
    bpy.ops.render.render(write_still=True)
    print(f"RENDERED_QA_FRONT: {qa_front}")

    # Shot 3: Left 3/4 QA
    cam.location = Vector((-0.68, -1.52, 0.60))
    cam.rotation_euler = (target - cam.location).to_track_quat('-Z', 'Y').to_euler()
    qa_3q = os.path.join(SOURCE_DIR, "qa_three_quarter.png")
    scene.render.filepath = qa_3q
    bpy.ops.render.render(write_still=True)
    print(f"RENDERED_QA_3Q: {qa_3q}")


if __name__ == "__main__":
    main()
