# AGENTS.md — 3D AI Coach Avatar Pipeline

Project-specific instructions and invariants for AI coding agents working on this repository.

## 1. Architecture & Critical Geometric Invariants

- **Never sculpt organic facial anatomy with procedural `bpy` primitives** (`source/build_procedural_bust.py` is kept strictly as historical Attempt 1 reference). The production processor is [`source/process_trellis_master.py`](./source/process_trellis_master.py) operating on `TRELLIS.2` QEM geometry.
- **Never run `bpy.ops.mesh.normals_make_consistent` or `Solidify + Voxel Remesh` on `TRELLIS.2` `O-Voxel` meshes:**
  - `O-Voxel` outputs internal cavity sheets and non-manifold T-junctions; `normals_make_consistent` flips outer sheets inward, and `Solidify + Voxel Remesh` melts hair locks, drawstrings, and facial features.
  - Preserve the outer-shell purification stages in `clean_qem_outer_shell_and_normals()` (`BVHTree` 56-ray sky-visibility culling -> open-edge-only crease rescue -> T-fin pruning -> `0.25mm` weld -> `holes_fill` -> `42°` convex-cone custom split normals guaranteeing `dot(N_loop, N_face) >= 0.743`).
- **Offline Portability:** `source/*_master.glb` (`65MB+`) is git-ignored. `source/process_trellis_master.py` automatically falls back to tracked `source/trellis_512_color_cloud.npz` (`1.68 MB`) + `source/trellis_512_qem.glb` (`0.49 MB`) when the raw master is absent. Keep all paths relative to `ROOT_DIR` (`__file__`), never hardcoded to a workstation username, and strip `tEXt` local file metadata from committed PNGs.
- **Skeletal Rig Contract (`dist/coach-avatar-widget.js` <-> `dist/coach-avatar.glb`):**
  - Bones: `BaseBone` (`Z: 0..0.14`, keeps pedestal 100% planted), `ChestBone` (`0.14..0.43`, breathing + subtle yaw), `NeckBone` (`0.43..0.54`), `HeadBone` (`0.54..0.88`).
  - Do not rotate the root `scene` when `HeadBone` is present (`if (!head && !torso && !headBone)`), and keep `frustumCulled = false` on skinned meshes.

## 2. Multi-GPU Remote Worker Hygiene (when generating new 3D masters)

- Isolate ComfyUI / `TRELLIS.2` strictly to an idle GPU (`CUDA_VISIBLE_DEVICES=<idle_gpu_index>`) and terminate temporary workers immediately after generation so VRAM is released.
- Over Windows OpenSSH + VPN tunnels, pass `-n -T -o IPQoS=none -o BatchMode=yes` on `ssh` and `-o IPQoS=none` on `scp` to prevent DSCP `IPQoS=throughput` stalls, and pipe multi-line scripts via Base64.
- Never commit or print private IPs, hostnames, SSH keys, tokens, or `.env` secrets.

## 3. Verification Gates Before Committing

1. **Blender Rebuild & Visual QA:** Run `blender --background --python source/process_trellis_master.py` (zero glTF export warnings) and inspect `dist/coach-avatar-poster.png`, `source/qa_trellis_front.png`, `source/qa_trellis_3q.png`, and `source/qa_trellis_headturn.png` (crisp eyes/brows/drawstrings, 0 black shards, planted pedestal).
2. **JS Module Check:** `node --input-type=module --check < dist/coach-avatar-widget.js`.
3. **Browser Smoke Check:** Serve `dist/` via `python -m http.server 8765 --bind 127.0.0.1 --directory dist`, verify `data-render-active="3d"`, `0` console errors, all 6 states, and `Poster Fallback`.
