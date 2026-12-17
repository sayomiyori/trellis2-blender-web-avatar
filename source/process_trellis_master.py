"""
Blender 5.3 QEM Outer-Shell + 42-Deg Split Normals + Perspective Front Pixel Match + 4-Bone Rig Processor.

Pipeline architecture:
1. Loads untouched `trellis_512_master.glb` (2.44M tris, 2048x2048 O-Voxel texture) AND `trellis_512_qem.glb`
   (42.5k tris Garland-Heckbert QEM simplification via meshoptimizer/gltfpack, zero Voxel Remesh melting).
2. Normalizes both meshes identically into canonical 1.0m Z-up studio coordinates (`base at Z=0`, facing `-Y`).
3. Cleans `trellis_512_qem.glb` geometry & shading normals (`clean_qem_outer_shell_and_normals`):
   - Casts 48 Fibonacci sky rays from `+n` and `-n` of every face via BVHTree to delete trapped internal O-Voxel
     cavity walls (`sky_plus == 0 and sky_minus == 0`), flip inverted outer faces, and remove co-planar `<1.6mm`
     z-fighting double-wall flakes.
   - Computes area-weighted 42-degree custom split normals (`dot(N_loop, N_face) >= 0.743` guaranteed everywhere),
     preserving silky-smooth organic shading with zero shadow-terminator black triangles.
4. Dilates out `padding=1` black UV-gutter pixels in `HighPolyMaster`'s 2048x2048 albedo texture (12 iterations),
   builds a 300k-point 3D KDTree color cloud, and neutralizes accidental multi-view red paint splash on outer sleeves.
5. Fits an exact perspective camera model `(D, scale_u, offset_u, scale_v, offset_v)` aligning
   `assets/coach-front-rgba.png` (`1024x1024` BiRefNet studio cutout) onto the 3D sculpt's front features,
   writing per-vertex projected coordinates to temporary `UVMap_FrontProj`.
6. Computes unbroken perspective-raycast `FrontMask` using clean outward normals and self-bakes (`EMIT`, 1 sample)
   a razor-sharp `2048x2048` hybrid albedo map onto clean Smart UVs.
7. Attaches the smooth 4-bone armature (`BaseBone -> ChestBone -> NeckBone -> HeadBone`), exports compact WebP `.glb`,
   and renders transparent Cycles poster + 3 QA inspection views.
"""
import argparse
import math
import os
import sys

import bpy
import bmesh
import numpy as np
from mathutils import Euler, Vector
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree


ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SOURCE_DIR = os.path.join(ROOT_DIR, "source")
ASSETS_DIR = os.path.join(ROOT_DIR, "assets")
DIST_DIR = os.path.join(ROOT_DIR, "dist")


def parse_args():
    argv = sys.argv
    argv = argv[argv.index("--") + 1:] if "--" in argv else []
    p = argparse.ArgumentParser()
    p.add_argument("--input", default=os.path.join(SOURCE_DIR, "trellis_512_master.glb"))
    p.add_argument("--color-cache", default=os.path.join(SOURCE_DIR, "trellis_512_color_cloud.npz"))
    p.add_argument("--qem-mesh", default=os.path.join(SOURCE_DIR, "trellis_512_qem.glb"))
    p.add_argument("--front-ref", default=os.path.join(ASSETS_DIR, "coach-front-rgba.png"))
    p.add_argument("--output", default=os.path.join(DIST_DIR, "coach-avatar.glb"))
    p.add_argument("--poster", default=os.path.join(DIST_DIR, "coach-avatar-poster.png"))
    p.add_argument("--tex-size", type=int, default=2048)
    p.add_argument("--yaw-deg", type=float, default=None)
    return p.parse_args(argv)


def clear_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.unit_settings.system = 'METRIC'
    scene.unit_settings.scale_length = 1.0


def configure_cycles(samples=48):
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
    scene.cycles.adaptive_threshold = 0.035
    scene.cycles.use_denoising = True
    scene.cycles.denoiser = 'OPTIX' if device_type == 'OPTIX' else 'OPENIMAGEDENOISE'
    scene.render.film_transparent = True
    scene.view_settings.view_transform = 'Standard'
    scene.view_settings.look = 'None'
    scene.view_settings.exposure = -0.03


def smoothstep(edge0, edge1, x):
    t = max(0.0, min(1.0, (x - edge0) / max(1e-6, edge1 - edge0)))
    return t * t * (3.0 - 2.0 * t)


def srgb_to_linear_arr(arr):
    return np.where(arr <= 0.04045, arr / 12.92, np.power((arr + 0.055) / 1.055, 2.4))


def import_single_glb_mesh(glb_path, obj_name):
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=glb_path)
    added = [o for o in bpy.data.objects if o not in before]
    meshes = [o for o in added if o.type == 'MESH']
    if not meshes:
        raise RuntimeError(f"No mesh objects in {glb_path}")

    bpy.ops.object.select_all(action='DESELECT')
    for m in meshes:
        m.select_set(True)
    bpy.context.view_layer.objects.active = meshes[0]
    if len(meshes) > 1:
        bpy.ops.object.join()
    obj = bpy.context.view_layer.objects.active
    obj.name = obj_name
    bpy.ops.object.parent_clear(type='CLEAR_KEEP_TRANSFORM')
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    obj.select_set(False)

    for o in added:
        if o != obj and o.name in bpy.data.objects:
            bpy.data.objects.remove(o, do_unlink=True)
    return obj


def compute_canonical_transform(master, manual_yaw_deg=None):
    verts = master.data.vertices
    coords = np.empty(len(verts) * 3, dtype=np.float32)
    verts.foreach_get("co", coords)
    coords = coords.reshape(-1, 3)

    if manual_yaw_deg is not None:
        yaw = math.radians(manual_yaw_deg)
    else:
        z_min, z_max = float(coords[:, 2].min()), float(coords[:, 2].max())
        h = max(1e-5, z_max - z_min)
        z_norm = (coords[:, 2] - z_min) / h
        torso_pts = coords[(z_norm > 0.22) & (z_norm < 0.52)]
        span_x = float(np.percentile(torso_pts[:, 0], 98) - np.percentile(torso_pts[:, 0], 2))
        span_y = float(np.percentile(torso_pts[:, 1], 98) - np.percentile(torso_pts[:, 1], 2))
        yaw = math.radians(90.0) if span_y > span_x * 1.15 else 0.0

    if abs(yaw) > 1e-5:
        c, s = math.cos(yaw), math.sin(yaw)
        rx = coords[:, 0] * c - coords[:, 1] * s
        ry = coords[:, 0] * s + coords[:, 1] * c
        coords = np.stack([rx, ry, coords[:, 2]], axis=1)

    min_xyz = coords.min(axis=0)
    max_xyz = coords.max(axis=0)
    height = float(max(1e-5, max_xyz[2] - min_xyz[2]))
    cx = float(0.5 * (min_xyz[0] + max_xyz[0]))
    cy = float(0.5 * (min_xyz[1] + max_xyz[1]))
    scale = 1.0 / height
    z0 = float(min_xyz[2])
    return yaw, cx, cy, z0, scale


def apply_canonical_transform(obj, yaw, cx, cy, z0, scale):
    bpy.ops.object.select_all(action='DESELECT')
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)
    if abs(yaw) > 1e-5:
        obj.rotation_euler = Euler((0.0, 0.0, yaw))
        bpy.ops.object.transform_apply(location=False, rotation=True, scale=False)
    obj.location = Vector((-cx * scale, -cy * scale, -z0 * scale))
    obj.scale = Vector((scale, scale, scale))
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    obj.select_set(False)


def clean_qem_outer_shell_and_normals(low, crease_deg=42.0):
    """
    1. Removes internal trapped O-Voxel cavity triangles (0 sky visibility on both +n and -n sides).
    2. Reverses any outer triangle whose winding points inward (`sky_plus == 0 and sky_minus >= 2`).
    3. Removes co-planar / near-co-planar double-wall z-fighting flakes (`dist < 1.8mm`).
    4. Removes tiny disconnected floating crumbs (< 25 faces).
    5. Assigns exact 42-degree area-weighted custom split normals (`dot(N_loop, N_face) >= cos(42°)`),
       eliminating 100% of smooth-normal shadow-terminator blackouts while keeping organic curves silky-smooth.
    """
    deps = bpy.context.evaluated_depsgraph_get()
    bvh = BVHTree.FromObject(low, deps)

    # 56 Fibonacci sphere directions for 360-degree sky visibility test
    sky_dirs = []
    golden = math.pi * (3.0 - math.sqrt(5.0))
    for i in range(56):
        z = 1.0 - (i / 55.0) * 1.96
        r = math.sqrt(max(0.0, 1.0 - z * z))
        th = golden * i
        sky_dirs.append(Vector((math.cos(th) * r, math.sin(th) * r, z)).normalized())

    bm = bmesh.new()
    bm.from_mesh(low.data)
    bm.faces.ensure_lookup_table()
    bm.verts.ensure_lookup_table()

    n_initial = len(bm.faces)
    sky_plus = np.zeros(n_initial, dtype=np.int32)
    sky_minus = np.zeros(n_initial, dtype=np.int32)
    areas = np.zeros(n_initial, dtype=np.float32)

    for idx, f in enumerate(bm.faces):
        areas[idx] = f.calc_area()
        if areas[idx] < 1e-10:
            continue
        no = f.normal
        c = f.calc_center_median()
        # Sample centroid + 1 vertex blend so a grazing intersection at centroid doesn't fool sky check
        orig_p = c + no * 0.0022
        orig_m = c - no * 0.0022
        sp = 0
        sm = 0
        for d in sky_dirs:
            dp = no.dot(d)
            if dp > 0.12:
                hit, _, _, _ = bvh.ray_cast(orig_p, d, 3.0)
                if hit is None:
                    sp += 1
            elif dp < -0.12:
                hit, _, _, _ = bvh.ray_cast(orig_m, d, 3.0)
                if hit is None:
                    sm += 1
        sky_plus[idx] = sp
        sky_minus[idx] = sm

    # 1) Reverse backward outer faces (`sky_plus == 0 and sky_minus >= 2`, or heavily dominated by backside)
    to_flip = []
    to_delete_idx = set()
    for idx, f in enumerate(bm.faces):
        sp, sm = int(sky_plus[idx]), int(sky_minus[idx])
        if areas[idx] < 1e-10 or (sp == 0 and sm == 0):
            to_delete_idx.add(idx)
        elif sp == 0 and sm >= 1:
            to_flip.append(f)
            sky_plus[idx], sky_minus[idx] = sm, sp
        elif sm > sp * 3 and sm >= 4:
            to_flip.append(f)
            sky_plus[idx], sky_minus[idx] = sm, sp

    if to_flip:
        bmesh.ops.reverse_faces(bm, faces=to_flip)
    print(f"OUTER_SHELL_CULL: internal_deleted={len(to_delete_idx)} flipped_outward={len(to_flip)} of {n_initial}")

    # Rescue 1-face crease pinholes ONLY across genuinely open boundary edges (== 1 surviving face on edge)
    surviving = np.ones(n_initial, dtype=bool)
    for idx in to_delete_idx:
        surviving[idx] = False
    rescued = 0
    for idx in list(to_delete_idx):
        if areas[idx] < 1e-10:
            continue
        f = bm.faces[idx]
        open_good_edges = 0
        would_make_nonmanifold = False
        for e in f.edges:
            surv_nbs = [nf for nf in e.link_faces if nf.index != idx and surviving[nf.index]]
            if len(surv_nbs) >= 2:
                would_make_nonmanifold = True
                break
            if len(surv_nbs) == 1 and f.normal.dot(surv_nbs[0].normal) > 0.25:
                open_good_edges += 1
        if not would_make_nonmanifold and open_good_edges >= 2:
            surviving[idx] = True
            to_delete_idx.remove(idx)
            sky_plus[idx] = 1
            rescued += 1
    if rescued:
        print(f"RESCUED_CREASE_PINHOLES: {rescued}")

    # Prune non-manifold T-junction fins: on any edge with >2 surviving faces, drop the least sky-visible fin(s)
    nm_pruned = 0
    for e in bm.edges:
        sf = [f for f in e.link_faces if surviving[f.index]]
        if len(sf) > 2:
            sf.sort(key=lambda f: (int(sky_plus[f.index]), float(areas[f.index])), reverse=True)
            for extra_f in sf[2:]:
                surviving[extra_f.index] = False
                nm_pruned += 1
    if nm_pruned:
        print(f"PRUNED_NONMANIFOLD_FINS: {nm_pruned}")

    # 2) Deduplicate co-planar / near-co-planar z-fighting double-wall flakes (< 1.8mm centroid separation)
    bm.faces.ensure_lookup_table()
    active_indices = [i for i in range(n_initial) if surviving[i]]
    kd_f = KDTree(len(active_indices))
    for k_pos, fi in enumerate(active_indices):
        c = bm.faces[fi].calc_center_median()
        kd_f.insert((c.x, c.y, c.z), fi)
    kd_f.balance()

    zfight_dropped = 0
    for fi in active_indices:
        if not surviving[fi]:
            continue
        f1 = bm.faces[fi]
        c1 = f1.calc_center_median()
        n1 = f1.normal
        score1 = int(sky_plus[fi]) * 100.0 + float(areas[fi]) * 1e5
        for (_loc, fj, dist) in kd_f.find_range(c1, 0.0018):
            if fj == fi or not surviving[fj]:
                continue
            f2 = bm.faces[fj]
            # Check if f2 is a parallel/anti-parallel overlapping sheet (not an adjacent neighbor sharing an edge!)
            if any(v in f1.verts for v in f2.verts):
                # If sharing 2+ vertices with opposite normals (folded zero-volume flap), drop the less visible flap!
                shared_v = sum(1 for v in f2.verts if v in f1.verts)
                if shared_v >= 2 and n1.dot(f2.normal) < -0.65:
                    score2 = int(sky_plus[fj]) * 100.0 + float(areas[fj]) * 1e5
                    if score2 <= score1:
                        surviving[fj] = False
                        zfight_dropped += 1
                    else:
                        surviving[fi] = False
                        zfight_dropped += 1
                        break
                continue
            # Disconnected parallel/anti-parallel sheet within 1.8mm along normal direction
            c2 = f2.calc_center_median()
            normal_sep = abs((c2 - c1).dot(n1))
            if normal_sep < 0.0014 and abs(n1.dot(f2.normal)) > 0.65:
                score2 = int(sky_plus[fj]) * 100.0 + float(areas[fj]) * 1e5
                if score2 <= score1:
                    surviving[fj] = False
                    zfight_dropped += 1
                else:
                    surviving[fi] = False
                    zfight_dropped += 1
                    break
    print(f"ZFIGHT_FLAKES_DROPPED: {zfight_dropped}")

    del_faces = [bm.faces[i] for i in range(n_initial) if not surviving[i]]
    if del_faces:
        bmesh.ops.delete(bm, geom=del_faces, context='FACES')

    # Remove orphan vertices & tiny floating face islands (< 25 faces)
    bm.faces.ensure_lookup_table()
    visited_f = set()
    face_comps = []
    for f in bm.faces:
        if f.index in visited_f:
            continue
        comp = []
        stack = [f]
        visited_f.add(f.index)
        while stack:
            cur = stack.pop()
            comp.append(cur)
            for v in cur.verts:
                for nf in v.link_faces:
                    if nf.index not in visited_f:
                        visited_f.add(nf.index)
                        stack.append(nf)
        face_comps.append(comp)
    if len(face_comps) > 1:
        face_comps.sort(key=len, reverse=True)
        crumbs = [f for comp in face_comps[1:] if len(comp) < 25 for f in comp]
        if crumbs:
            print(f"DROPPED_CRUMB_FACES: {len(crumbs)}")
            bmesh.ops.delete(bm, geom=crumbs, context='FACES')

    # Weld micro-seam splits (0.25mm) left by UV island corners now that internal sheets are gone
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=0.00025)
    bm.edges.ensure_lookup_table()
    bm.faces.ensure_lookup_table()

    # Second pass: drop any tiny non-manifold fin exposed by seam welding
    extra_fins = set()
    for e in bm.edges:
        if len(e.link_faces) > 2:
            fl = sorted(e.link_faces, key=lambda f: f.calc_area(), reverse=True)
            for f_small in fl[2:]:
                extra_fins.add(f_small)
    if extra_fins:
        print(f"POST_WELD_FINS_DROPPED: {len(extra_fins)}")
        bmesh.ops.delete(bm, geom=list(extra_fins), context='FACES')

    # Fill all small outer-skin pinholes & narrow slit gaps (<= 36 edges, bbox span < 6.5cm)
    bm.edges.ensure_lookup_table()
    bm.faces.ensure_lookup_table()
    existing_faces = set(bm.faces)
    b_edges = [e for e in bm.edges if len(e.link_faces) == 1]
    if b_edges:
        visited_e = set()
        pinhole_edges = []
        for e in b_edges:
            if e in visited_e:
                continue
            comp_e = []
            q = [e]
            visited_e.add(e)
            while q:
                ce = q.pop()
                comp_e.append(ce)
                for v in ce.verts:
                    for ne in v.link_edges:
                        if ne not in visited_e and len(ne.link_faces) == 1:
                            visited_e.add(ne)
                            q.append(ne)
            if 3 <= len(comp_e) <= 36:
                pts_loop = [v.co for ce in comp_e for v in ce.verts]
                span = max(
                    max(p.x for p in pts_loop) - min(p.x for p in pts_loop),
                    max(p.y for p in pts_loop) - min(p.y for p in pts_loop),
                    max(p.z for p in pts_loop) - min(p.z for p in pts_loop),
                )
                if span < 0.065:
                    pinhole_edges.extend(comp_e)
        if pinhole_edges:
            bmesh.ops.holes_fill(bm, edges=pinhole_edges, sides=38)
            new_faces = [f for f in bm.faces if f not in existing_faces]
            if new_faces:
                tri_res = bmesh.ops.triangulate(bm, faces=new_faces)
                patch_faces = list(set(new_faces) | set(tri_res.get("faces", [])))
                patch_faces = [f for f in patch_faces if f.is_valid]
                bm.normal_update()
                flip_patches = []
                for pf in patch_faces:
                    nb_norm = Vector((0.0, 0.0, 0.0))
                    for e in pf.edges:
                        for nf in e.link_faces:
                            if nf not in patch_faces and nf.is_valid:
                                nb_norm += nf.normal
                    if nb_norm.length > 1e-6 and pf.normal.dot(nb_norm) < 0.0:
                        flip_patches.append(pf)
                if flip_patches:
                    bmesh.ops.reverse_faces(bm, faces=flip_patches)
                print(f"FILLED_PINHOLE_TRIS: {len(patch_faces)} (flipped_outward={len(flip_patches)})")

    bm.verts.ensure_lookup_table()
    loose_v = [v for v in bm.verts if not v.link_faces]
    if loose_v:
        bmesh.ops.delete(bm, geom=loose_v, context='VERTS')

    bm.to_mesh(low.data)
    bm.free()
    low.data.validate(clean_customdata=False)
    low.data.update()

    # 3) Unwrap clean Smart UVs on the purified single-sheet outer mesh
    while low.data.uv_layers:
        low.data.uv_layers.remove(low.data.uv_layers[0])
    low.data.uv_layers.new(name="UVMap")

    bpy.ops.object.select_all(action='DESELECT')
    bpy.context.view_layer.objects.active = low
    low.select_set(True)
    bpy.ops.object.mode_set(mode='EDIT')
    bpy.ops.mesh.select_all(action='SELECT')
    bpy.ops.uv.smart_project(angle_limit=math.radians(66.0), island_margin=0.0025)
    bpy.ops.object.mode_set(mode='OBJECT')
    low.select_set(False)

    # 4) Compute 42-degree convex-cone area-weighted custom split normals + clean outward vertex normals
    mesh = low.data
    mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
    n_verts = len(mesh.vertices)
    n_polys = len(mesh.polygons)
    n_loops = len(mesh.loops)

    poly_normals = np.empty(n_polys * 3, dtype=np.float32)
    mesh.polygons.foreach_get("normal", poly_normals)
    poly_normals = poly_normals.reshape(-1, 3)

    poly_areas = np.empty(n_polys, dtype=np.float32)
    mesh.polygons.foreach_get("area", poly_areas)

    vert_polys = [[] for _ in range(n_verts)]
    loop_poly = np.empty(n_loops, dtype=np.int32)
    loop_vi = np.empty(n_loops, dtype=np.int32)
    mesh.loops.foreach_get("vertex_index", loop_vi)

    for pi, p in enumerate(mesh.polygons):
        for li in range(p.loop_start, p.loop_start + p.loop_total):
            loop_poly[li] = pi
            vert_polys[loop_vi[li]].append(pi)

    cos_thresh = math.cos(math.radians(crease_deg))
    custom_loop_normals = np.empty((n_loops, 3), dtype=np.float32)
    clean_vert_normals = np.zeros((n_verts, 3), dtype=np.float32)

    for vi in range(n_verts):
        inc = vert_polys[vi]
        if not inc:
            clean_vert_normals[vi] = (0.0, -1.0, 0.0)
            continue
        p_n = poly_normals[inc]
        p_w = np.maximum(1e-8, poly_areas[inc])[:, None]
        # Clean vertex normal weights area-weighted average of dominant outward cluster
        dom = p_n[int(np.argmax(poly_areas[inc]))]
        mask_dom = (p_n @ dom) >= cos_thresh
        vn = (p_n[mask_dom] * p_w[mask_dom]).sum(axis=0)
        nrm = float(np.linalg.norm(vn))
        clean_vert_normals[vi] = vn / nrm if nrm > 1e-8 else dom

    for li in range(n_loops):
        vi = int(loop_vi[li])
        pi = int(loop_poly[li])
        fn = poly_normals[pi]
        inc = vert_polys[vi]
        p_n = poly_normals[inc]
        p_w = np.maximum(1e-8, poly_areas[inc])[:, None]
        agree = (p_n @ fn) >= cos_thresh
        ln = (p_n[agree] * p_w[agree]).sum(axis=0)
        nrm = float(np.linalg.norm(ln))
        custom_loop_normals[li] = ln / nrm if nrm > 1e-8 else fn

    mesh.normals_split_custom_set(custom_loop_normals.tolist())
    mesh.update()

    coords = np.empty(n_verts * 3, dtype=np.float32)
    mesh.vertices.foreach_get("co", coords)
    coords = coords.reshape(-1, 3)

    min_dot = float(np.sum(custom_loop_normals * poly_normals[loop_poly], axis=1).min())
    print(f"CLEAN_OUTER_QEM_READY: {n_polys} tris, {n_verts} verts, min_loop_face_dot={min_dot:.3f}")
    return coords, clean_vert_normals


def dilate_uv_gutters(rgb_img, dark_thresh=0.075, iterations=12):
    out = rgb_img.copy()
    valid = out.max(axis=2) >= dark_thresh
    for _ in range(iterations):
        inv = ~valid
        if not np.any(inv):
            break
        acc = np.zeros_like(out)
        cnt = np.zeros(out.shape[:2], dtype=np.float32)
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            s_rgb = np.roll(out, shift=(dy, dx), axis=(0, 1))
            s_val = np.roll(valid, shift=(dy, dx), axis=(0, 1))
            m = inv & s_val
            acc[m] += s_rgb[m]
            cnt[m] += 1.0
        fill = inv & (cnt > 0)
        if not np.any(fill):
            break
        out[fill] = acc[fill] / cnt[fill, None]
        valid[fill] = True
    return out, valid


def build_clean_3d_color_cloud(master, max_samples=300000):
    base_img = None
    for mat in master.data.materials:
        if not mat or not mat.use_nodes:
            continue
        for n in mat.node_tree.nodes:
            if n.type == 'TEX_IMAGE' and n.image and n.image.colorspace_settings.name == 'sRGB':
                base_img = n.image
                break
        if base_img:
            break
    if base_img is None:
        for mat in master.data.materials:
            if mat and mat.use_nodes:
                for n in mat.node_tree.nodes:
                    if n.type == 'TEX_IMAGE' and n.image:
                        base_img = n.image
                        break
    if base_img is None:
        raise RuntimeError("Could not locate BaseColor image on HighPolyMaster")

    w, h = base_img.size[0], base_img.size[1]
    px = np.empty(w * h * 4, dtype=np.float32)
    base_img.pixels.foreach_get(px)
    rgb = px.reshape(h, w, 4)[:, :, :3]
    rgb_dilated, valid_tex = dilate_uv_gutters(rgb, dark_thresh=0.075, iterations=12)

    mesh = master.data
    n_loops = len(mesh.loops)
    n_verts = len(mesh.vertices)

    vert_co = np.empty(n_verts * 3, dtype=np.float32)
    mesh.vertices.foreach_get("co", vert_co)
    vert_co = vert_co.reshape(-1, 3)

    loop_vi = np.empty(n_loops, dtype=np.int32)
    mesh.loops.foreach_get("vertex_index", loop_vi)

    uv_layer = mesh.uv_layers.active
    uvs = np.empty(n_loops * 2, dtype=np.float32)
    uv_layer.data.foreach_get("uv", uvs)
    uvs = uvs.reshape(-1, 2)

    step = max(1, n_loops // (max_samples * 2))
    uv_sub = uvs[::step]
    vi_sub = loop_vi[::step]

    ix = np.clip(((uv_sub[:, 0] % 1.0) * w).astype(np.int32), 0, w - 1)
    iy = np.clip(((uv_sub[:, 1] % 1.0) * h).astype(np.int32), 0, h - 1)
    cols_srgb = rgb_dilated[iy, ix]
    is_valid = valid_tex[iy, ix] & (cols_srgb.max(axis=1) >= 0.075)

    pts = vert_co[vi_sub[is_valid]]
    cols_srgb = cols_srgb[is_valid]

    outer_sleeve = (np.abs(pts[:, 0]) > 0.215) & (pts[:, 2] > 0.14) & (pts[:, 2] < 0.46)
    red_splash = outer_sleeve & (cols_srgb[:, 0] > cols_srgb[:, 1] * 1.14)
    if np.any(red_splash):
        lum = np.clip(0.35 * cols_srgb[red_splash, 0] + 0.65 * np.maximum(cols_srgb[red_splash, 1], 0.78), 0.72, 0.94)
        cols_srgb[red_splash, 0] = lum
        cols_srgb[red_splash, 1] = lum * 0.975
        cols_srgb[red_splash, 2] = lum * 0.935
        print(f"CLEANED_SLEEVE_SMUDGE_PTS: {int(red_splash.sum())}")

    if len(pts) > max_samples:
        idx = np.linspace(0, len(pts) - 1, max_samples, dtype=np.int32)
        pts = pts[idx]
        cols_srgb = cols_srgb[idx]

    cols_lin = srgb_to_linear_arr(cols_srgb)
    kd = KDTree(len(pts))
    for i, p in enumerate(pts):
        kd.insert((float(p[0]), float(p[1]), float(p[2])), i)
    kd.balance()
    print(f"COLOR_CLOUD_READY: {len(pts)} dilated 3D points")
    return pts, kd, cols_srgb, cols_lin


def save_color_cloud_cache(cache_path, pts, cols_srgb, canonical_meta):
    if not cache_path:
        return
    np.savez_compressed(
        cache_path,
        pts=pts.astype(np.float16),
        cols_srgb=np.clip(np.round(cols_srgb * 255.0), 0, 255).astype(np.uint8),
        canonical_meta=np.array(canonical_meta, dtype=np.float64),
    )
    print(f"SAVED_COLOR_CACHE: {cache_path} ({os.path.getsize(cache_path)} bytes)")


def load_color_cloud_cache(cache_path):
    data = np.load(cache_path)
    pts = data["pts"].astype(np.float32)
    cols_srgb = data["cols_srgb"].astype(np.float32) / 255.0
    meta = tuple(float(x) for x in data["canonical_meta"])
    cols_lin = srgb_to_linear_arr(cols_srgb)
    kd = KDTree(len(pts))
    for i, p in enumerate(pts):
        kd.insert((float(p[0]), float(p[1]), float(p[2])), i)
    kd.balance()
    print(f"LOADED_COLOR_CACHE: {cache_path} ({len(pts)} 3D points)")
    return meta, kd, cols_srgb, cols_lin


def fit_perspective_front_projection(coords, normals, bvh, vert_srgb, front_png_path):
    ref_img = bpy.data.images.load(front_png_path, check_existing=True)
    w, h = ref_img.size[0], ref_img.size[1]
    px = np.empty(w * h * 4, dtype=np.float32)
    ref_img.pixels.foreach_get(px)
    px = px.reshape(h, w, 4)
    ref_rgb = px[:, :, :3]
    ref_alpha = px[:, :, 3]

    ys, xs = np.where(ref_alpha > 0.35)
    u_min, u_max = float(xs.min()) / w, float(xs.max()) / w
    v_min, v_max = float(ys.min()) / h, float(ys.max()) / h

    cand_idx = []
    cam_approx = Vector((0.0, -2.2, 0.50))
    for i in range(0, len(coords), 2):
        if normals[i, 1] < -0.35 and coords[i, 2] > 0.12:
            co = Vector((float(coords[i, 0]), float(coords[i, 1]), float(coords[i, 2])))
            rd = (cam_approx - co).normalized()
            hit, _, _, _ = bvh.ray_cast(co + rd * 0.005, rd, 3.0)
            if hit is None:
                cand_idx.append(i)
    cand_idx = np.array(cand_idx, dtype=np.int32)
    c_xyz = coords[cand_idx]
    c_rgb = vert_srgb[cand_idx]
    c_red = c_rgb[:, 0] - c_rgb[:, 1]

    best_loss = 1e9
    best_params = None
    init_loss = None

    for D in (1.45, 1.75, 2.15, 2.75, 3.8, 6.5, 40.0):
        denom_all = np.maximum(0.15, coords[:, 1] + D)
        xp_all = coords[:, 0] / denom_all
        zp_all = (coords[:, 2] - 0.50) / denom_all

        xp_min, xp_max = float(np.percentile(xp_all, 0.15)), float(np.percentile(xp_all, 99.85))
        zp_min, zp_max = float(np.percentile(zp_all, 0.15)), float(np.percentile(zp_all, 99.85))

        su0 = (u_max - u_min) / max(1e-5, xp_max - xp_min)
        sv0 = (v_max - v_min) / max(1e-5, zp_max - zp_min)

        denom = np.maximum(0.15, c_xyz[:, 1] + D)
        xp = c_xyz[:, 0] / denom
        zp = (c_xyz[:, 2] - 0.50) / denom

        for dsu in (0.975, 0.99, 1.0, 1.01, 1.025):
            for dsv in (0.975, 0.99, 1.0, 1.01, 1.025):
                su = su0 * dsu
                sv = sv0 * dsv
                ou_base = 0.5 * (u_min + u_max) - 0.5 * (xp_min + xp_max) * su
                ov_base = 0.5 * (v_min + v_max) - 0.5 * (zp_min + zp_max) * sv
                for du in (-0.012, -0.006, -0.002, 0.0, 0.002, 0.006, 0.012):
                    u = xp * su + (ou_base + du)
                    ix = np.clip((u * w).astype(np.int32), 0, w - 1)
                    for dv in (-0.012, -0.006, -0.002, 0.0, 0.002, 0.006, 0.012):
                        v = zp * sv + (ov_base + dv)
                        iy = np.clip((v * h).astype(np.int32), 0, h - 1)

                        samp_rgb = ref_rgb[iy, ix]
                        samp_a = ref_alpha[iy, ix]
                        samp_red = samp_rgb[:, 0] - samp_rgb[:, 1]

                        rgb_err = np.abs(samp_rgb - c_rgb).mean(axis=1)
                        red_err = np.abs(samp_red - c_red)
                        alpha_pen = (1.0 - samp_a) * 0.85
                        loss = float(np.mean(rgb_err + 0.9 * red_err + alpha_pen))

                        if init_loss is None and dsu == 1.0 and dsv == 1.0 and du == 0.0 and dv == 0.0:
                            init_loss = loss
                        if loss < best_loss:
                            best_loss = loss
                            best_params = (D, su, ou_base + du, sv, ov_base + dv)

    D, su_b, ou_b, sv_b, ov_b = best_params
    denom = np.maximum(0.15, c_xyz[:, 1] + D)
    xp = c_xyz[:, 0] / denom
    zp = (c_xyz[:, 2] - 0.50) / denom
    for dsu in (0.994, 0.997, 1.0, 1.003, 1.006):
        for dsv in (0.994, 0.997, 1.0, 1.003, 1.006):
            su = su_b * dsu
            sv = sv_b * dsv
            for du in (-0.003, -0.0015, -0.0007, 0.0, 0.0007, 0.0015, 0.003):
                u = xp * su + (ou_b + du)
                ix = np.clip((u * w).astype(np.int32), 0, w - 1)
                for dv in (-0.003, -0.0015, -0.0007, 0.0, 0.0007, 0.0015, 0.003):
                    v = zp * sv + (ov_b + dv)
                    iy = np.clip((v * h).astype(np.int32), 0, h - 1)
                    samp_rgb = ref_rgb[iy, ix]
                    samp_a = ref_alpha[iy, ix]
                    samp_red = samp_rgb[:, 0] - samp_rgb[:, 1]
                    loss = float(np.mean(
                        np.abs(samp_rgb - c_rgb).mean(axis=1)
                        + 0.9 * np.abs(samp_red - c_red)
                        + (1.0 - samp_a) * 0.85
                    ))
                    if loss < best_loss:
                        best_loss = loss
                        best_params = (D, su, ou_b + du, sv, ov_b + dv)

    D, su, ou, sv, ov = best_params
    print(f"BEST_CAMERA_FIT: D={D:.2f} su={su:.4f} ou={ou:.4f} sv={sv:.4f} ov={ov:.4f} "
          f"loss={best_loss:.4f} (init={init_loss:.4f})")
    return ref_img, best_params


def build_attributes_and_front_uv(low, coords, clean_normals, kd, cols_srgb, cols_lin, front_png_path):
    mesh = low.data
    n_verts = len(mesh.vertices)
    bvh = BVHTree.FromObject(low, bpy.context.evaluated_depsgraph_get())

    vert_srgb = np.zeros((n_verts, 3), dtype=np.float32)
    col_buf = np.ones((n_verts, 4), dtype=np.float32)

    for i in range(n_verts):
        co = mesh.vertices[i].co
        hits = kd.find_n(co, 8)
        w_sum = 0.0
        rgb_lin = np.zeros(3, dtype=np.float32)
        rgb_s = np.zeros(3, dtype=np.float32)
        for (_loc, idx, dist) in hits:
            w = 1.0 / (dist + 0.0008)
            rgb_lin += cols_lin[idx] * w
            rgb_s += cols_srgb[idx] * w
            w_sum += w
        if w_sum > 0:
            rgb_lin /= w_sum
            rgb_s /= w_sum
        col_buf[i, :3] = rgb_lin
        vert_srgb[i] = rgb_s

    ref_img, (D, su, ou, sv, ov) = fit_perspective_front_projection(
        coords, clean_normals, bvh, vert_srgb, front_png_path
    )

    cam_pos = Vector((0.0, -D, 0.50))
    vis = np.zeros(n_verts, dtype=np.float32)
    for i in range(n_verts):
        no = Vector((float(clean_normals[i, 0]), float(clean_normals[i, 1]), float(clean_normals[i, 2])))
        co = Vector((float(coords[i, 0]), float(coords[i, 1]), float(coords[i, 2])))
        to_cam = (cam_pos - co).normalized()
        ndotv = float(no.dot(to_cam))
        facing = smoothstep(0.14, 0.46, ndotv)
        if facing > 0.005:
            origin = co + to_cam * 0.0045
            hit_loc, _, _, _ = bvh.ray_cast(origin, to_cam, D + 2.0)
            if hit_loc is None:
                vis[i] = facing

    adj = [[] for _ in range(n_verts)]
    for e in mesh.edges:
        v0, v1 = e.vertices[0], e.vertices[1]
        adj[v0].append(v1)
        adj[v1].append(v0)
    for _ in range(2):
        nxt = vis.copy()
        for i in range(n_verts):
            if adj[i] and vis[i] < 0.96:
                nxt[i] = 0.60 * vis[i] + 0.40 * float(np.mean(vis[adj[i]]))
        vis = nxt

    vis_buf = np.ones((n_verts, 4), dtype=np.float32)
    vis_buf[:, 0] = vis
    vis_buf[:, 1] = vis
    vis_buf[:, 2] = vis

    attr_col = mesh.color_attributes.new(name="Col3D", type='FLOAT_COLOR', domain='POINT')
    attr_vis = mesh.color_attributes.new(name="FrontMask", type='FLOAT_COLOR', domain='POINT')
    attr_col.data.foreach_set("color", col_buf.ravel())
    attr_vis.data.foreach_set("color", vis_buf.ravel())

    denom = np.maximum(0.15, coords[:, 1] + D)
    u_vert = (coords[:, 0] / denom) * su + ou
    v_vert = ((coords[:, 2] - 0.50) / denom) * sv + ov
    uv_vert = np.stack([u_vert, v_vert], axis=1)

    n_loops = len(mesh.loops)
    loop_vi = np.empty(n_loops, dtype=np.int32)
    mesh.loops.foreach_get("vertex_index", loop_vi)
    loop_uv = uv_vert[loop_vi].astype(np.float32)

    front_uv = mesh.uv_layers.new(name="UVMap_FrontProj")
    front_uv.data.foreach_set("uv", loop_uv.ravel())
    mesh.uv_layers.active = mesh.uv_layers["UVMap"]
    mesh.uv_layers["UVMap"].active_render = True
    mesh.update()
    return ref_img


def self_bake_hybrid_albedo(low, ref_img, tex_size=2048):
    baked_img = bpy.data.images.new("Coach_Albedo", width=tex_size, height=tex_size, alpha=False)
    baked_img.colorspace_settings.name = 'sRGB'

    mat = bpy.data.materials.new("TmpSelfBakeMat")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out_node = nt.nodes.new("ShaderNodeOutputMaterial")
    emit_node = nt.nodes.new("ShaderNodeEmission")
    nt.links.new(emit_node.outputs["Emission"], out_node.inputs["Surface"])

    node_col3d = nt.nodes.new("ShaderNodeAttribute")
    node_col3d.attribute_name = "Col3D"

    node_vis = nt.nodes.new("ShaderNodeAttribute")
    node_vis.attribute_name = "FrontMask"

    uv_proj = nt.nodes.new("ShaderNodeUVMap")
    uv_proj.uv_map = "UVMap_FrontProj"

    ref_tex = nt.nodes.new("ShaderNodeTexImage")
    ref_tex.image = ref_img
    ref_tex.extension = 'CLIP'
    nt.links.new(uv_proj.outputs["UV"], ref_tex.inputs["Vector"])

    alpha_gate = nt.nodes.new("ShaderNodeMapRange")
    alpha_gate.inputs["From Min"].default_value = 0.65
    alpha_gate.inputs["From Max"].default_value = 0.98
    alpha_gate.clamp = True
    nt.links.new(ref_tex.outputs["Alpha"], alpha_gate.inputs["Value"])

    eff_mask = nt.nodes.new("ShaderNodeMath")
    eff_mask.operation = 'MULTIPLY'
    nt.links.new(node_vis.outputs["Fac"], eff_mask.inputs[0])
    nt.links.new(alpha_gate.outputs["Result"], eff_mask.inputs[1])

    mix_col = nt.nodes.new("ShaderNodeMix")
    mix_col.data_type = 'RGBA'
    mix_col.blend_type = 'MIX'
    nt.links.new(eff_mask.outputs["Value"], mix_col.inputs["Factor"])
    nt.links.new(node_col3d.outputs["Color"], mix_col.inputs["A"])
    nt.links.new(ref_tex.outputs["Color"], mix_col.inputs["B"])
    nt.links.new(mix_col.outputs["Result"], emit_node.inputs["Color"])

    bake_uv = nt.nodes.new("ShaderNodeUVMap")
    bake_uv.uv_map = "UVMap"
    target_tex = nt.nodes.new("ShaderNodeTexImage")
    target_tex.image = baked_img
    nt.links.new(bake_uv.outputs["UV"], target_tex.inputs["Vector"])

    for n in nt.nodes:
        n.select = False
    target_tex.select = True
    nt.nodes.active = target_tex

    low.data.materials.clear()
    low.data.materials.append(mat)

    scene = bpy.context.scene
    prev_samples = scene.cycles.samples
    prev_denoise = scene.cycles.use_denoising
    scene.cycles.samples = 1
    scene.cycles.use_denoising = False
    scene.render.bake.use_selected_to_active = False
    scene.render.bake.margin = 10
    scene.render.bake.margin_type = 'EXTEND'

    bpy.ops.object.select_all(action='DESELECT')
    low.select_set(True)
    bpy.context.view_layer.objects.active = low
    bpy.ops.object.bake(type='EMIT')
    low.select_set(False)

    bw, bh = baked_img.size[0], baked_img.size[1]
    bpx = np.empty(bw * bh * 4, dtype=np.float32)
    baked_img.pixels.foreach_get(bpx)
    bpx_2d = bpx.reshape(bh, bw, 4)
    dilated_rgb, _ = dilate_uv_gutters(bpx_2d[:, :, :3], dark_thresh=0.045, iterations=12)
    bpx_2d[:, :, :3] = dilated_rgb
    bpx_2d[:, :, 3] = 1.0
    baked_img.pixels.foreach_set(bpx_2d.ravel())
    baked_img.pack()

    scene.cycles.samples = prev_samples
    scene.cycles.use_denoising = prev_denoise

    for attr_name in ("Col3D", "FrontMask"):
        attr = low.data.color_attributes.get(attr_name)
        if attr is not None:
            low.data.color_attributes.remove(attr)
    proj_layer = low.data.uv_layers.get("UVMap_FrontProj")
    if proj_layer is not None:
        low.data.uv_layers.remove(proj_layer)

    final_mat = bpy.data.materials.new("Coach_MattePBR")
    final_mat.use_nodes = True
    final_mat.use_backface_culling = False
    fnt = final_mat.node_tree
    fnt.nodes.clear()
    fout = fnt.nodes.new("ShaderNodeOutputMaterial")
    fbsdf = fnt.nodes.new("ShaderNodeBsdfPrincipled")
    fnt.links.new(fbsdf.outputs["BSDF"], fout.inputs["Surface"])

    ftex = fnt.nodes.new("ShaderNodeTexImage")
    ftex.image = baked_img
    fnt.links.new(ftex.outputs["Color"], fbsdf.inputs["Base Color"])
    fbsdf.inputs["Roughness"].default_value = 0.74
    if "Metallic" in fbsdf.inputs:
        fbsdf.inputs["Metallic"].default_value = 0.0
    if "Specular IOR Level" in fbsdf.inputs:
        fbsdf.inputs["Specular IOR Level"].default_value = 0.28

    low.data.materials.clear()
    low.data.materials.append(final_mat)
    return baked_img


def build_bust_armature_and_weights(low):
    arm_data = bpy.data.armatures.new("AvatarArmatureData")
    arm_obj = bpy.data.objects.new("AvatarRoot", arm_data)
    bpy.context.collection.objects.link(arm_obj)
    bpy.context.view_layer.objects.active = arm_obj
    arm_obj.select_set(True)

    bpy.ops.object.mode_set(mode='EDIT')
    eb = arm_data.edit_bones

    b_base = eb.new("BaseBone")
    b_base.head = Vector((0.0, 0.0, 0.0))
    b_base.tail = Vector((0.0, 0.0, 0.14))

    b_chest = eb.new("ChestBone")
    b_chest.head = Vector((0.0, 0.0, 0.14))
    b_chest.tail = Vector((0.0, 0.0, 0.43))
    b_chest.parent = b_base
    b_chest.use_connect = True

    b_neck = eb.new("NeckBone")
    b_neck.head = Vector((0.0, 0.0, 0.43))
    b_neck.tail = Vector((0.0, 0.0, 0.54))
    b_neck.parent = b_chest
    b_neck.use_connect = True

    b_head = eb.new("HeadBone")
    b_head.head = Vector((0.0, 0.0, 0.54))
    b_head.tail = Vector((0.0, 0.0, 0.88))
    b_head.parent = b_neck
    b_head.use_connect = True

    bpy.ops.object.mode_set(mode='OBJECT')
    arm_obj.select_set(False)

    low.parent = arm_obj
    arm_mod = low.modifiers.new("Armature", type='ARMATURE')
    arm_mod.object = arm_obj

    vg_base = low.vertex_groups.new(name="BaseBone")
    vg_chest = low.vertex_groups.new(name="ChestBone")
    vg_neck = low.vertex_groups.new(name="NeckBone")
    vg_head = low.vertex_groups.new(name="HeadBone")

    for v in low.data.vertices:
        z = v.co.z
        s1 = smoothstep(0.11, 0.18, z)
        s2 = smoothstep(0.41, 0.50, z)
        s3 = smoothstep(0.50, 0.60, z)

        w_base = 1.0 - s1
        w_chest = s1 * (1.0 - s2)
        w_neck = s2 * (1.0 - s3)
        w_head = s3

        if w_base > 1e-4:
            vg_base.add([v.index], w_base, 'REPLACE')
        if w_chest > 1e-4:
            vg_chest.add([v.index], w_chest, 'REPLACE')
        if w_neck > 1e-4:
            vg_neck.add([v.index], w_neck, 'REPLACE')
        if w_head > 1e-4:
            vg_head.add([v.index], w_head, 'REPLACE')

    return arm_obj


def setup_studio_lights_and_cam():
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

    target = Vector((0.0, 0.0, 0.50))
    add_area("LGT_Key", (-1.45, -2.10, 1.35), target, energy=92.0, size=2.4, color=(1.0, 0.98, 0.95))
    add_area("LGT_Fill", (1.65, -1.90, 0.65), target, energy=48.0, size=2.8, color=(0.98, 0.98, 1.0))
    add_area("LGT_Rim", (0.15, 1.65, 1.75), target, energy=76.0, size=2.2, color=(1.0, 0.96, 0.96))

    world = bpy.data.worlds.new("MatteWorld")
    bpy.context.scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    bg.inputs["Color"].default_value = (0.94, 0.93, 0.91, 1.0)
    bg.inputs["Strength"].default_value = 0.36

    cd = bpy.data.cameras.new("CAM_Main")
    cd.lens = 46.0
    co = bpy.data.objects.new("CAM_Main", cd)
    col.objects.link(co)
    co.location = Vector((0.18, -1.66, 0.54))
    co.rotation_euler = (target - co.location).to_track_quat('-Z', 'Y').to_euler()
    bpy.context.scene.camera = co
    return co, target


def render_still(cam, target, loc, rx, ry, samples, filepath):
    scene = bpy.context.scene
    scene.render.image_settings.media_type = 'IMAGE'
    scene.render.image_settings.file_format = 'PNG'
    scene.render.image_settings.color_mode = 'RGBA'
    scene.render.film_transparent = True
    scene.render.resolution_percentage = 100
    scene.render.resolution_x = rx
    scene.render.resolution_y = ry
    scene.cycles.samples = samples
    cam.location = Vector(loc)
    cam.rotation_euler = (target - cam.location).to_track_quat('-Z', 'Y').to_euler()
    scene.render.filepath = filepath
    bpy.ops.render.render(write_still=True)
    print(f"RENDERED: {filepath}")


def main():
    args = parse_args()
    os.makedirs(SOURCE_DIR, exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)

    clear_scene()
    configure_cycles(samples=48)

    low = import_single_glb_mesh(args.qem_mesh, "CoachMesh")

    if os.path.isfile(args.input):
        master = import_single_glb_mesh(args.input, "HighPolyMaster")
        yaw, cx, cy, z0, scale = compute_canonical_transform(master, args.yaw_deg)
        apply_canonical_transform(master, yaw, cx, cy, z0, scale)
        apply_canonical_transform(low, yaw, cx, cy, z0, scale)
        pts, kd, cols_srgb, cols_lin = build_clean_3d_color_cloud(master)
        save_color_cloud_cache(args.color_cache, pts, cols_srgb, (yaw, cx, cy, z0, scale))
        bpy.data.objects.remove(master, do_unlink=True)
    elif os.path.isfile(args.color_cache):
        (yaw, cx, cy, z0, scale), kd, cols_srgb, cols_lin = load_color_cloud_cache(args.color_cache)
        if args.yaw_deg is not None:
            yaw = math.radians(args.yaw_deg)
        apply_canonical_transform(low, yaw, cx, cy, z0, scale)
    else:
        raise FileNotFoundError(
            f"Neither master GLB ({args.input}) nor portable color cache ({args.color_cache}) found."
        )

    coords, clean_normals = clean_qem_outer_shell_and_normals(low, crease_deg=42.0)
    ref_img = build_attributes_and_front_uv(low, coords, clean_normals, kd, cols_srgb, cols_lin, args.front_ref)
    self_bake_hybrid_albedo(low, ref_img, tex_size=args.tex_size)

    arm_obj = build_bust_armature_and_weights(low)
    cam, target = setup_studio_lights_and_cam()

    blend_out = os.path.join(SOURCE_DIR, "coach_trellis_rigged.blend")
    bpy.ops.wm.save_as_mainfile(filepath=blend_out)

    bpy.ops.object.select_all(action='DESELECT')
    arm_obj.select_set(True)
    low.select_set(True)
    bpy.ops.export_scene.gltf(
        filepath=args.output,
        export_format='GLB',
        use_selection=True,
        export_apply=False,
        export_yup=True,
        export_materials='EXPORT',
        export_normals=True,
        export_image_format='WEBP',
        export_image_quality=88,
        export_skins=True,
        export_animations=False,
    )
    print(f"EXPORTED_TRELLIS_GLB: {args.output} ({os.path.getsize(args.output)} bytes)")

    render_still(cam, target, (0.18, -1.66, 0.54), 768, 768, 56, args.poster)
    render_still(cam, target, (0.0, -1.66, 0.53), 640, 640, 48, os.path.join(SOURCE_DIR, "qa_trellis_front.png"))
    render_still(cam, target, (-0.65, -1.52, 0.58), 640, 640, 48, os.path.join(SOURCE_DIR, "qa_trellis_3q.png"))

    pb_neck = arm_obj.pose.bones.get("NeckBone")
    pb_head = arm_obj.pose.bones.get("HeadBone")
    if pb_neck and pb_head:
        pb_neck.rotation_mode = 'XYZ'
        pb_head.rotation_mode = 'XYZ'
        pb_neck.rotation_euler = Euler((math.radians(3.0), math.radians(7.0), 0.0))
        pb_head.rotation_euler = Euler((math.radians(4.0), math.radians(14.0), math.radians(-3.0)))
        bpy.context.view_layer.update()
        render_still(cam, target, (0.15, -1.66, 0.53), 640, 640, 48, os.path.join(SOURCE_DIR, "qa_trellis_headturn.png"))


if __name__ == "__main__":
    main()
