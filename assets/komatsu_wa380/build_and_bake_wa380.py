"""Blender 5.3.1 High-Detail Builder + Cycles PBR Baker + MuJoCo SimReady Exporter
for the Komatsu WA380 (FEL 021) Mining Wheel Loader.

Dual output:
  1. High-detail Cycles-baked GLB -> ../../docs/models/komatsu_wa380.glb
  2. Pure SimReady MuJoCo MJCF   -> ./model.xml + meshes/*.obj + textures/*.png
"""

from __future__ import annotations

import math
import pathlib
import time

import bpy
import bmesh
from mathutils import Euler, Vector
import numpy as np

ASSET_DIR = pathlib.Path(__file__).resolve().parent
REPO_ROOT = ASSET_DIR.parent.parent
GLB_OUT = REPO_ROOT / "docs" / "models" / "komatsu_wa380.glb"
MESH_DIR = ASSET_DIR / "meshes"
TEX_DIR = ASSET_DIR / "textures"
BAKE_DIR = ASSET_DIR / "baked_pbr"
for d in (MESH_DIR, TEX_DIR, BAKE_DIR):
  d.mkdir(parents=True, exist_ok=True)


def clear_scene() -> None:
  bpy.ops.wm.read_factory_settings(use_empty=True)


def mat_slot(name: str) -> bpy.types.Material:
  m = bpy.data.materials.get(name) or bpy.data.materials.new(name)
  m.use_nodes = True
  return m


def add_box(name, center, size, mat_name, rot=(0, 0, 0), bevel=0.02, col=None):
  mesh = bpy.data.meshes.new(name)
  bm = bmesh.new()
  bmesh.ops.create_cube(bm, size=1.0)
  bmesh.ops.scale(bm, vec=Vector(size), verts=bm.verts)
  if bevel > 0.0:
    bmesh.ops.bevel(bm, geom=bm.edges[:], offset=min(bevel, min(size) * 0.25), segments=2, affect="EDGES", clamp_overlap=True)
  bm.to_mesh(mesh)
  bm.free()
  obj = bpy.data.objects.new(name, mesh)
  obj.location = Vector(center)
  obj.rotation_euler = Euler(rot, "XYZ")
  obj.data.materials.append(mat_slot(mat_name))
  (col or bpy.context.scene.collection).objects.link(obj)
  return obj


def add_cyl(name, center, radius, length, mat_name, axis="Z", segs=24, bevel=0.0, col=None):
  mesh = bpy.data.meshes.new(name)
  bm = bmesh.new()
  bmesh.ops.create_cone(bm, cap_ends=True, segments=segs, radius1=radius, radius2=radius, depth=length)
  if bevel > 0.0:
    bmesh.ops.bevel(bm, geom=bm.edges[:], offset=bevel, segments=1, affect="EDGES", clamp_overlap=True)
  bm.to_mesh(mesh)
  bm.free()
  obj = bpy.data.objects.new(name, mesh)
  obj.location = Vector(center)
  if axis == "X":
    obj.rotation_euler = Euler((0, math.pi / 2, 0), "XYZ")
  elif axis == "Y":
    obj.rotation_euler = Euler((math.pi / 2, 0, 0), "XYZ")
  obj.data.materials.append(mat_slot(mat_name))
  (col or bpy.context.scene.collection).objects.link(obj)
  return obj


def add_tube(name, p0, p1, radius, mat_name, segs=12, col=None):
  v0, v1 = Vector(p0), Vector(p1)
  dv = v1 - v0
  L = dv.length
  if L < 1e-4:
    return None
  mesh = bpy.data.meshes.new(name)
  bm = bmesh.new()
  bmesh.ops.create_cone(bm, cap_ends=True, segments=segs, radius1=radius, radius2=radius, depth=L)
  bm.to_mesh(mesh)
  bm.free()
  obj = bpy.data.objects.new(name, mesh)
  obj.location = (v0 + v1) * 0.5
  obj.rotation_mode = "QUATERNION"
  obj.rotation_quaternion = Vector((0, 0, 1)).rotation_difference(dv.normalized())
  obj.data.materials.append(mat_slot(mat_name))
  (col or bpy.context.scene.collection).objects.link(obj)
  return obj


def add_extruded_poly(name, xz_pts, y_center, width_y, mat_name, bevel=0.02, col=None):
  mesh = bpy.data.meshes.new(name)
  bm = bmesh.new()
  y0, y1 = y_center - width_y * 0.5, y_center + width_y * 0.5
  vf = [bm.verts.new((x, y0, z)) for (x, z) in xz_pts]
  vb = [bm.verts.new((x, y1, z)) for (x, z) in xz_pts]
  bm.faces.new(vf)
  bm.faces.new(list(reversed(vb)))
  n = len(xz_pts)
  for i in range(n):
    j = (i + 1) % n
    bm.faces.new([vf[i], vf[j], vb[j], vb[i]])
  bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
  if bevel > 0.0:
    bmesh.ops.bevel(bm, geom=bm.edges[:], offset=bevel, segments=1, affect="EDGES", clamp_overlap=True)
  bm.to_mesh(mesh)
  bm.free()
  obj = bpy.data.objects.new(name, mesh)
  obj.data.materials.append(mat_slot(mat_name))
  (col or bpy.context.scene.collection).objects.link(obj)
  return obj


def build_loader_tire(prefix, center, radius, width, col):
  cx, cy, cz = center
  add_cyl(f"{prefix}_carc", (cx, cy, cz), radius * 0.96, width * 0.94, "M_TIRE", axis="Y", segs=28, bevel=0.05, col=col)
  n_lugs = 24
  for i in range(n_lugs):
    ang = 2.0 * math.pi * i / n_lugs
    lx = cx + math.cos(ang) * (radius * 0.96)
    lz = cz + math.sin(ang) * (radius * 0.96)
    for half in (-1, 1):
      add_box(
          f"{prefix}_lug_{i}_{half}",
          (lx, cy + half * width * 0.24, lz),
          (0.13, width * 0.44, 0.08),
          "M_TIRE",
          rot=(half * 0.20, -ang + math.pi / 2, 0.0),
          bevel=0.01,
          col=col,
      )
  add_cyl(f"{prefix}_rim", (cx, cy, cz), radius * 0.50, width * 0.88, "M_KOMATSU_YELLOW", axis="Y", segs=24, col=col)
  hs = 1.0 if cy > 0 else -1.0
  add_cyl(f"{prefix}_hub", (cx, cy + hs * width * 0.42, cz), radius * 0.28, 0.18, "M_DUST_YELLOW", axis="Y", segs=16, col=col)


def build_wa380() -> dict[str, bpy.types.Collection]:
  clear_scene()
  col_chassis = bpy.data.collections.new("chassis")
  col_boom = bpy.data.collections.new("boom_linkage")
  col_bucket = bpy.data.collections.new("bucket")
  for c in (col_chassis, col_boom, col_bucket):
    bpy.context.scene.collection.children.link(c)

  # --- 1. Four 23.5-25 Mining Tires (R = 0.80 m, W = 0.60 m, wheelbase = 3.30 m) ---
  R_T = 0.80
  W_T = 0.60
  build_loader_tire("t_fl", (1.65, 1.12, R_T), R_T, W_T, col_chassis)
  build_loader_tire("t_fr", (1.65, -1.12, R_T), R_T, W_T, col_chassis)
  build_loader_tire("t_rl", (-1.65, 1.12, R_T), R_T, W_T, col_chassis)
  build_loader_tire("t_rr", (-1.65, -1.12, R_T), R_T, W_T, col_chassis)

  # --- 2. Articulated Front & Rear Chassis Frames + Sloped Rear Engine Hood ---
  add_box("front_frame", (1.25, 0.0, 0.92), (1.75, 1.18, 0.64), "M_DARK_STEEL", bevel=0.03, col=col_chassis)
  add_box("front_tower", (1.35, 0.0, 1.65), (0.85, 1.10, 0.95), "M_KOMATSU_YELLOW", bevel=0.03, col=col_chassis)
  # Front fenders + twin angled headlight stalks (exact match to front photo!)
  for sy in (-1.08, 1.08):
    add_box(f"front_fender_{sy}", (1.30, sy, 1.68), (1.45, 0.62, 0.12), "M_KOMATSU_YELLOW", rot=(0, 0.16, 0), bevel=0.02, col=col_chassis)
    add_tube(f"hl_stalk_{sy}", (1.25, sy * 0.72, 1.85), (1.65, sy * 1.10, 2.18), 0.04, "M_KOMATSU_YELLOW", col=col_chassis)
    add_box(f"headlight_{sy}", (1.68, sy * 1.12, 2.22), (0.20, 0.34, 0.22), "M_KOMATSU_YELLOW", bevel=0.02, col=col_chassis)

  # Rear lower frame + heavy cast counterweight + sloped Komatsu WA380 engine hood
  add_box("rear_frame", (-1.60, 0.0, 0.96), (2.55, 1.38, 0.68), "M_DARK_STEEL", bevel=0.03, col=col_chassis)
  add_box("counterweight", (-3.15, 0.0, 1.05), (0.82, 2.45, 0.68), "M_DUST_STEEL", bevel=0.06, col=col_chassis)
  hood_poly = [(-3.05, 1.25), (-0.75, 1.25), (-0.75, 2.38), (-2.72, 2.26), (-3.05, 1.85)]
  add_extruded_poly("engine_hood", hood_poly, 0.0, 1.62, "M_KOMATSU_YELLOW", bevel=0.05, col=col_chassis)
  # Dark side stripe ("WA380") + rear radiator grille
  for sy in (-0.82, 0.82):
    add_box(f"hood_stripe_{sy}", (-1.85, sy, 2.02), (1.75, 0.03, 0.28), "M_DARK_STEEL", col=col_chassis)
    add_box(f"hood_vent_{sy}", (-2.55, sy, 1.68), (0.62, 0.03, 0.72), "M_DARK_STEEL", col=col_chassis)
  add_box("rear_grille", (-3.06, 0.0, 1.68), (0.06, 1.32, 0.82), "M_DARK_STEEL", col=col_chassis)
  # Air pre-cleaner + vertical exhaust stack + rear maintenance rail
  add_cyl("air_cleaner", (-1.45, 0.0, 2.58), 0.18, 0.44, "M_DARK_STEEL", axis="Z", segs=16, col=col_chassis)
  add_cyl("exhaust_stack", (-1.92, 0.0, 2.68), 0.09, 0.68, "M_DARK_STEEL", axis="Z", segs=14, col=col_chassis)

  # --- 3. Tall Panoramic ROPS Cab + Dual Red Fire Bottles + Yellow "FEL 021" Plates ---
  add_box("cab_deck", (-0.15, 0.0, 1.65), (1.65, 1.82, 0.24), "M_KOMATSU_YELLOW", bevel=0.03, col=col_chassis)
  for px in (-0.78, 0.45):
    for py in (-0.72, 0.72):
      add_tube(f"cab_post_{px}_{py}", (px, py, 1.75), (px - (0.14 if px > 0 else 0.0), py * 0.94, 3.28), 0.055, "M_DARK_STEEL", col=col_chassis)
  add_box("cab_roof", (-0.22, 0.0, 3.32), (1.35, 1.48, 0.14), "M_KOMATSU_YELLOW", bevel=0.03, col=col_chassis)
  # Slanted panoramic windshield + side/rear glass
  add_box("cab_windshield", (0.40, 0.0, 2.55), (0.06, 1.28, 1.32), "M_GLASS", rot=(0, -0.15, 0), col=col_chassis)
  add_box("cab_rear_win", (-0.80, 0.0, 2.55), (0.06, 1.28, 1.22), "M_GLASS", col=col_chassis)
  for sy in (-0.70, 0.70):
    add_box(f"cab_side_win_{sy}", (-0.18, sy, 2.55), (1.18, 0.06, 1.25), "M_GLASS", col=col_chassis)
    add_box(f"cab_mirror_{sy}", (0.42, sy * 1.35, 2.82), (0.10, 0.12, 0.34), "M_DARK_STEEL", bevel=0.01, col=col_chassis)
    # Side boarding ladder + yellow "FEL 021" plate + red fire suppression bottle behind cab!
    add_box(f"step_box_{sy}", (-0.35, sy * 1.32, 1.15), (0.58, 0.24, 0.85), "M_DARK_STEEL", bevel=0.015, col=col_chassis)
    add_box(f"decal_021_{sy}", (0.12, sy * 1.24, 1.98), (0.46, 0.04, 0.38), "M_DECAL_021", col=col_chassis)
    add_cyl(f"fire_tank_{sy}", (-0.98, sy * 1.18, 2.22), 0.16, 0.72, "M_RED_ACCENT", axis="Z", segs=14, col=col_chassis)
    # Cab safety handrail behind fire tank
    add_tube(f"cab_rail_{sy}", (-1.18, sy * 1.18, 1.72), (-1.18, sy * 1.18, 2.88), 0.03, "M_DARK_STEEL", col=col_chassis)

  # --- 4. Z-Bar Loader Lift Boom + Central Tilt Cylinder + Bellcrank (col_boom) ---
  arm_poly = [(1.15, 2.15), (1.55, 2.28), (3.48, 0.65), (3.32, 0.38), (1.35, 1.85)]
  for sy in (-0.56, 0.56):
    add_extruded_poly(f"boom_arm_{sy}", arm_poly, sy, 0.16, "M_KOMATSU_YELLOW", bevel=0.02, col=col_boom)
    # Lift cylinders
    add_tube(f"lift_cyl_{sy}", (1.15, sy, 1.18), (2.25, sy, 1.48), 0.09, "M_KOMATSU_YELLOW", segs=14, col=col_boom)
    add_tube(f"lift_rod_{sy}", (2.10, sy, 1.44), (2.68, sy, 1.56), 0.06, "M_CHROME", segs=12, col=col_boom)
  # Heavy cross-tube connecting left & right boom arms
  add_cyl("boom_crosstube", (2.35, 0.0, 1.42), 0.18, 1.16, "M_KOMATSU_YELLOW", axis="Y", segs=18, col=col_boom)
  # Z-bar bellcrank lever + central hydraulic tilt cylinder + push link
  add_box("bellcrank", (2.55, 0.0, 1.72), (0.26, 0.24, 1.12), "M_KOMATSU_YELLOW", rot=(0, 0.22, 0), bevel=0.02, col=col_boom)
  add_tube("tilt_cyl", (1.15, 0.0, 2.18), (2.15, 0.0, 2.22), 0.10, "M_KOMATSU_YELLOW", segs=14, col=col_boom)
  add_tube("tilt_rod", (2.05, 0.0, 2.22), (2.68, 0.0, 2.24), 0.065, "M_CHROME", segs=12, col=col_boom)
  add_tube("tilt_link", (2.42, 0.0, 1.24), (3.45, 0.0, 1.18), 0.08, "M_KOMATSU_YELLOW", segs=10, col=col_boom)

  # --- 5. 3.3 m^3 Flat-Edge Mining Bucket with Bolted Cutting Edge & White Side Wear Strips (col_bucket) ---
  W_BKT = 2.96
  bkt_side_poly = [(3.32, 0.06), (4.68, 0.04), (4.65, 0.18), (3.95, 1.48), (3.45, 1.45), (3.18, 0.52)]
  for sy in (-W_BKT * 0.5, W_BKT * 0.5):
    add_extruded_poly(f"bkt_cheek_{sy}", bkt_side_poly, sy, 0.09, "M_BUCKET_STEEL", bevel=0.015, col=col_bucket)
    # Bright worn pale-steel front cheek wear strip (signature detail from photo!)
    add_box(f"bkt_cheek_strip_{sy}", (4.30, sy, 0.78), (0.20, 0.11, 1.42), "M_WEAR_EDGE", rot=(0, -0.45, 0), bevel=0.01, col=col_bucket)
  # Bottom plate + curved back shell + top spill guard + bolted cutting edge
  add_box("bkt_bottom", (4.00, 0.0, 0.07), (1.38, W_BKT, 0.09), "M_BUCKET_STEEL", bevel=0.01, col=col_bucket)
  add_box("bkt_back", (3.38, 0.0, 0.78), (0.12, W_BKT, 1.32), "M_BUCKET_STEEL", rot=(0, -0.22, 0), bevel=0.015, col=col_bucket)
  add_box("bkt_spill_guard", (3.68, 0.0, 1.48), (0.55, W_BKT, 0.10), "M_DARK_STEEL", rot=(0, 0.15, 0), bevel=0.01, col=col_bucket)
  add_box("bkt_cutting_edge", (4.68, 0.0, 0.05), (0.22, W_BKT + 0.06, 0.06), "M_WEAR_EDGE", bevel=0.01, col=col_bucket)

  return {"chassis": col_chassis, "boom_linkage": col_boom, "bucket": col_bucket}


def create_decal_021_png() -> pathlib.Path:
  out = BAKE_DIR / "decal_021.png"
  h, w = 256, 320
  arr = np.zeros((h, w, 4), dtype=np.float32)
  arr[:, :, :] = [0.82, 0.76, 0.12, 1.0]
  arr[:10, :, :3] = 0.08; arr[-10:, :, :3] = 0.08
  arr[:, :10, :3] = 0.08; arr[:, -10:, :3] = 0.08
  # Bold "021" blocks
  arr[40:170, 32:52, :3] = 0.08; arr[40:170, 86:106, :3] = 0.08
  arr[40:60, 32:106, :3] = 0.08; arr[150:170, 32:106, :3] = 0.08
  arr[40:60, 126:200, :3] = 0.08; arr[95:115, 126:200, :3] = 0.08; arr[150:170, 126:200, :3] = 0.08
  arr[40:115, 126:146, :3] = 0.08; arr[95:170, 180:200, :3] = 0.08
  arr[40:170, 244:266, :3] = 0.08
  img = bpy.data.images.new("decal_021_gen", width=w, height=h, alpha=True)
  img.pixels.foreach_set(arr.ravel())
  img.filepath_raw = str(out)
  img.file_format = "PNG"
  img.save()
  return out


def setup_materials() -> None:
  decal_path = create_decal_021_png()

  def build_mat(name, base_rgb, dust_rgb, metallic, rough_base, dust_amt, ao_dist):
    mat = bpy.data.materials[name]
    nt = mat.node_tree; nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Metallic"].default_value = metallic
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    tc = nt.nodes.new("ShaderNodeTexCoord")
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 4.2
    noise.inputs["Detail"].default_value = 6.0
    nt.links.new(tc.outputs["Object"], noise.inputs["Vector"])

    geom = nt.nodes.new("ShaderNodeNewGeometry")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(geom.outputs["Normal"], sep.inputs["Vector"])
    dr = nt.nodes.new("ShaderNodeMapRange")
    dr.inputs["From Min"].default_value = 0.2
    dr.inputs["From Max"].default_value = 0.95
    dr.inputs["To Min"].default_value = dust_amt * 0.32
    dr.inputs["To Max"].default_value = dust_amt
    nt.links.new(sep.outputs["Z"], dr.inputs["Value"])

    md = nt.nodes.new("ShaderNodeMix")
    md.data_type = "RGBA"
    md.inputs[6].default_value = (*base_rgb, 1.0)
    md.inputs[7].default_value = (*dust_rgb, 1.0)
    nt.links.new(dr.outputs["Result"], md.inputs[0])

    ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
    ao.samples = 4
    ao.inputs["Distance"].default_value = ao_dist
    nt.links.new(md.outputs[2], ao.inputs["Color"])

    am = nt.nodes.new("ShaderNodeMix")
    am.data_type = "RGBA"
    am.blend_type = "MULTIPLY"
    am.inputs[0].default_value = 0.72
    nt.links.new(md.outputs[2], am.inputs[6])
    nt.links.new(ao.outputs["AO"], am.inputs[7])
    nt.links.new(am.outputs[2], bsdf.inputs["Base Color"])

    rm = nt.nodes.new("ShaderNodeMapRange")
    rm.inputs["To Min"].default_value = max(0.08, rough_base - 0.12)
    rm.inputs["To Max"].default_value = min(0.96, rough_base + 0.14)
    nt.links.new(noise.outputs["Fac"], rm.inputs["Value"])
    nt.links.new(rm.outputs["Result"], bsdf.inputs["Roughness"])

    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.12
    bump.inputs["Distance"].default_value = 0.015
    nt.links.new(noise.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

  build_mat("M_KOMATSU_YELLOW", (0.68, 0.48, 0.10), (0.54, 0.45, 0.30), 0.18, 0.56, 0.44, 0.95)
  build_mat("M_DUST_YELLOW", (0.55, 0.42, 0.18), (0.52, 0.44, 0.30), 0.20, 0.70, 0.58, 0.95)
  build_mat("M_DUST_STEEL", (0.30, 0.28, 0.24), (0.48, 0.42, 0.31), 0.32, 0.74, 0.55, 0.90)
  build_mat("M_BUCKET_STEEL", (0.24, 0.21, 0.18), (0.46, 0.39, 0.28), 0.50, 0.60, 0.48, 0.90)
  build_mat("M_WEAR_EDGE", (0.64, 0.62, 0.58), (0.52, 0.46, 0.36), 0.65, 0.45, 0.25, 0.70)
  build_mat("M_DARK_STEEL", (0.09, 0.09, 0.09), (0.32, 0.28, 0.21), 0.34, 0.66, 0.38, 0.90)
  build_mat("M_TIRE", (0.09, 0.09, 0.085), (0.38, 0.33, 0.24), 0.02, 0.88, 0.48, 0.80)
  build_mat("M_RED_ACCENT", (0.60, 0.08, 0.06), (0.42, 0.34, 0.24), 0.24, 0.42, 0.20, 0.70)
  build_mat("M_CHROME", (0.82, 0.84, 0.86), (0.50, 0.46, 0.38), 0.92, 0.14, 0.08, 0.50)

  mg = bpy.data.materials["M_GLASS"]
  nt = mg.node_tree; nt.nodes.clear()
  out = nt.nodes.new("ShaderNodeOutputMaterial")
  bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
  bsdf.inputs["Base Color"].default_value = (0.06, 0.13, 0.13, 1.0)
  bsdf.inputs["Roughness"].default_value = 0.08
  bsdf.inputs["Alpha"].default_value = 0.52
  nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

  md = bpy.data.materials["M_DECAL_021"]
  nt = md.node_tree; nt.nodes.clear()
  out = nt.nodes.new("ShaderNodeOutputMaterial")
  bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
  tex = nt.nodes.new("ShaderNodeTexImage")
  tex.image = bpy.data.images.load(str(decal_path))
  nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
  bsdf.inputs["Roughness"].default_value = 0.50
  nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])


def bake_and_export(collections: dict[str, bpy.types.Collection]) -> None:
  scene = bpy.context.scene
  scene.render.engine = "CYCLES"
  scene.cycles.device = "CPU"
  scene.cycles.samples = 4
  scene.cycles.use_denoising = False
  world = bpy.data.worlds.new("BakeWorld")
  scene.world = world
  world.use_nodes = True

  baked_objs = {}
  for gname, col in collections.items():
    objs = [o for o in col.objects if o.type == "MESH"]
    bpy.ops.object.select_all(action="DESELECT")
    for o in objs:
      o.select_set(True)
    bpy.context.view_layer.objects.active = objs[0]
    bpy.ops.object.join()
    obj = bpy.context.view_layer.objects.active
    obj.name = f"wa380_{gname}"

    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.smart_project(angle_limit=math.radians(66), island_margin=0.012)
    bpy.ops.object.mode_set(mode="OBJECT")

    res = 1024
    for ch, btype, cspace in (("basecolor", "DIFFUSE", "sRGB"), ("roughness", "ROUGHNESS", "Non-Color"), ("normal", "NORMAL", "Non-Color")):
      img = bpy.data.images.new(f"{gname}_{ch}", width=res, height=res, alpha=False)
      img.colorspace_settings.name = cspace
      for ms in obj.material_slots:
        if not ms.material:
          continue
        nt = ms.material.node_tree
        node = nt.nodes.new("ShaderNodeTexImage")
        node.image = img
        for n in nt.nodes:
          n.select = False
        node.select = True
        nt.nodes.active = node
      if btype == "DIFFUSE":
        scene.render.bake.use_pass_direct = False
        scene.render.bake.use_pass_indirect = False
        scene.render.bake.use_pass_color = True
      bpy.ops.object.bake(type=btype, margin=8)
      img.filepath_raw = str(BAKE_DIR / f"{gname}_{ch}.png")
      img.file_format = "PNG"
      img.save()

    bmat = bpy.data.materials.new(f"Baked_{gname}")
    bmat.use_nodes = True
    nt = bmat.node_tree; nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Metallic"].default_value = 0.24
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    t_col = nt.nodes.new("ShaderNodeTexImage")
    t_col.image = bpy.data.images.load(str(BAKE_DIR / f"{gname}_basecolor.png"))
    nt.links.new(t_col.outputs["Color"], bsdf.inputs["Base Color"])

    t_rgh = nt.nodes.new("ShaderNodeTexImage")
    t_rgh.image = bpy.data.images.load(str(BAKE_DIR / f"{gname}_roughness.png"))
    t_rgh.image.colorspace_settings.name = "Non-Color"
    nt.links.new(t_rgh.outputs["Color"], bsdf.inputs["Roughness"])

    t_nrm = nt.nodes.new("ShaderNodeTexImage")
    t_nrm.image = bpy.data.images.load(str(BAKE_DIR / f"{gname}_normal.png"))
    t_nrm.image.colorspace_settings.name = "Non-Color"
    nmap = nt.nodes.new("ShaderNodeNormalMap")
    nt.links.new(t_nrm.outputs["Color"], nmap.inputs["Color"])
    nt.links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])

    obj.data.materials.clear()
    obj.data.materials.append(bmat)
    baked_objs[gname] = obj
    print(f"[wa380] Baked {gname}: {len(obj.data.polygons)} polys")

  bpy.ops.object.select_all(action="SELECT")
  bpy.ops.export_scene.gltf(
      filepath=str(GLB_OUT),
      export_format="GLB",
      use_selection=True,
      export_yup=True,
      export_materials="EXPORT",
      export_image_format="JPEG",
      export_image_quality=85,
  )
  print(f"[wa380] Exported GLB -> {GLB_OUT} ({GLB_OUT.stat().st_size / 1024:.1f} KB)")

  for gname, obj in baked_objs.items():
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.wm.obj_export(
        filepath=str(MESH_DIR / f"{gname}_vis.obj"),
        export_selected_objects=True,
        forward_axis="Y",
        up_axis="Z",
        export_materials=False,
        export_uv=True,
        export_normals=True,
        export_triangulated_mesh=True,
    )
    for ch in ("basecolor", "roughness"):
      img = bpy.data.images.load(str(BAKE_DIR / f"{gname}_{ch}.png"))
      img.scale(256, 256)
      img.filepath_raw = str(TEX_DIR / f"{gname}_{ch}.png")
      img.file_format = "PNG"
      img.save()

  # Write pure SimReady MJCF (compatible with sim_plugin.py's wheel-loader actuator names!)
  xml = """<mujoco model="komatsu_wa380">
  <compiler angle="radian" meshdir="meshes" texturedir="textures" autolimits="true"/>
  <default>
    <default class="komatsu_wa380">
      <joint damping="25" armature="3.0"/>
      <default class="visual">
        <geom group="2" type="mesh" contype="0" conaffinity="0" density="0" mass="0"/>
      </default>
      <default class="collision">
        <geom group="3" contype="1" conaffinity="1" condim="4"
              friction="0.82 0.02 0.01" solref="0.015 1" solimp="0.9 0.95 0.002"
              rgba="0.25 0.70 0.35 0.40"/>
      </default>
      <default class="tire_col">
        <geom group="3" type="cylinder" contype="1" conaffinity="1" condim="4"
              friction="0.98 0.03 0.01" solref="0.015 1" solimp="0.9 0.95 0.002"
              rgba="0.90 0.80 0.15 0.45"/>
      </default>
    </default>
  </default>
  <asset>
    <texture name="ch_col" type="2d" file="chassis_basecolor.png" colorspace="sRGB"/>
    <texture name="ch_rgh" type="2d" file="chassis_roughness.png" colorspace="linear"/>
    <texture name="bm_col" type="2d" file="boom_linkage_basecolor.png" colorspace="sRGB"/>
    <texture name="bm_rgh" type="2d" file="boom_linkage_roughness.png" colorspace="linear"/>
    <texture name="bk_col" type="2d" file="bucket_basecolor.png" colorspace="sRGB"/>
    <texture name="bk_rgh" type="2d" file="bucket_roughness.png" colorspace="linear"/>
    <material name="wa_ch_mat" rgba="1 1 1 1" metallic="0.22" roughness="1.0">
      <layer texture="ch_col" role="rgb"/><layer texture="ch_rgh" role="roughness"/>
    </material>
    <material name="wa_bm_mat" rgba="1 1 1 1" metallic="0.22" roughness="1.0">
      <layer texture="bm_col" role="rgb"/><layer texture="bm_rgh" role="roughness"/>
    </material>
    <material name="wa_bk_mat" rgba="1 1 1 1" metallic="0.32" roughness="1.0">
      <layer texture="bk_col" role="rgb"/><layer texture="bk_rgh" role="roughness"/>
    </material>
    <mesh name="ch_vis" file="chassis_vis.obj" inertia="shell"/>
    <mesh name="bm_vis" file="boom_linkage_vis.obj" inertia="shell"/>
    <mesh name="bk_vis" file="bucket_vis.obj" inertia="shell"/>
  </asset>
  <worldbody>
    <body name="komatsu_wa380" childclass="komatsu_wa380">
      <geom name="chassis_visual" class="visual" mesh="ch_vis" material="wa_ch_mat"/>
      <geom name="rear_col" class="collision" type="box" pos="-1.75 0 1.45" size="1.55 0.88 0.72" mass="10200"/>
      <geom name="cab_col" class="collision" type="box" pos="-0.20 0 2.48" size="0.72 0.74 0.85" mass="1200"/>

      <site name="imu_site" group="4" type="box" pos="-0.4 0 1.4" size="0.1 0.1 0.08"/>
      <camera name="cab_driver" pos="0.42 0.0 2.68" xyaxes="0 -1 0 0.20 0 0.980" fovy="72"/>
      <camera name="roof_lidar" pos="0.10 0.0 3.45" xyaxes="0 -1 0 0.16 0 0.987" fovy="74"/>
      <camera name="rear_rgb" pos="-3.22 0.0 2.15" xyaxes="0 1 0 -0.25 0 0.968" fovy="72"/>

      <body name="rear_left_wheel" pos="-1.65 1.12 0.80">
        <joint name="rear_left_wheel_spin" type="hinge" axis="0 1 0" damping="18" armature="8"/>
        <geom class="tire_col" euler="1.5707963 0 0" size="0.80 0.30" mass="650"/>
      </body>
      <body name="rear_right_wheel" pos="-1.65 -1.12 0.80">
        <joint name="rear_right_wheel_spin" type="hinge" axis="0 1 0" damping="18" armature="8"/>
        <geom class="tire_col" euler="1.5707963 0 0" size="0.80 0.30" mass="650"/>
      </body>

      <body name="front_chassis" pos="0 0 0">
        <joint name="articulation_steer" type="hinge" pos="0 0 0.90" axis="0 0 1" range="-0.65 0.65" damping="25000" armature="500"/>
        <geom name="front_col" class="collision" type="box" pos="1.30 0 1.25" size="0.85 0.58 0.52" mass="2800"/>
        <body name="front_left_wheel" pos="1.65 1.12 0.80">
          <joint name="front_left_wheel_spin" type="hinge" axis="0 1 0" damping="18" armature="8"/>
          <geom class="tire_col" euler="1.5707963 0 0" size="0.80 0.30" mass="650"/>
        </body>
        <body name="front_right_wheel" pos="1.65 -1.12 0.80">
          <joint name="front_right_wheel_spin" type="hinge" axis="0 1 0" damping="18" armature="8"/>
          <geom class="tire_col" euler="1.5707963 0 0" size="0.80 0.30" mass="650"/>
        </body>
        <body name="boom" pos="0 0 0">
          <joint name="boom_lift" type="hinge" pos="1.35 0 2.05" axis="0 -1 0" range="-0.32 0.85" damping="14000" armature="350"/>
          <geom name="boom_visual" class="visual" mesh="bm_vis" material="wa_bm_mat"/>
          <geom name="boom_col" class="collision" type="box" pos="2.35 0 1.42" size="0.95 0.62 0.25" mass="1100"/>
          <body name="bucket" pos="0 0 0">
            <joint name="bucket_tilt" type="hinge" pos="3.40 0 0.52" axis="0 -1 0" range="-0.90 0.65" damping="7000" armature="180"/>
            <geom name="bucket_visual" class="visual" mesh="bk_vis" material="wa_bk_mat"/>
            <geom name="bucket_col" class="collision" type="box" pos="3.95 0 0.58" size="0.68 1.46 0.48" mass="1400"/>
          </body>
        </body>
      </body>
    </body>
  </worldbody>
  <contact>
    <exclude name="ex_rl" body1="komatsu_wa380" body2="rear_left_wheel"/>
    <exclude name="ex_rr" body1="komatsu_wa380" body2="rear_right_wheel"/>
    <exclude name="ex_fc" body1="komatsu_wa380" body2="front_chassis"/>
    <exclude name="ex_fl" body1="front_chassis" body2="front_left_wheel"/>
    <exclude name="ex_fr" body1="front_chassis" body2="front_right_wheel"/>
    <exclude name="ex_bm" body1="front_chassis" body2="boom"/>
    <exclude name="ex_bk" body1="boom" body2="bucket"/>
  </contact>
  <actuator>
    <velocity name="drive_rear_left" joint="rear_left_wheel_spin" kv="8000" forcerange="-32000 32000" ctrlrange="-15 15"/>
    <velocity name="drive_rear_right" joint="rear_right_wheel_spin" kv="8000" forcerange="-32000 32000" ctrlrange="-15 15"/>
    <velocity name="drive_front_left" joint="front_left_wheel_spin" kv="8000" forcerange="-32000 32000" ctrlrange="-15 15"/>
    <velocity name="drive_front_right" joint="front_right_wheel_spin" kv="8000" forcerange="-32000 32000" ctrlrange="-15 15"/>
    <position name="steer_actuator" joint="articulation_steer" kp="350000" kv="35000" forcerange="-220000 220000" ctrlrange="-0.65 0.65"/>
    <position name="boom_actuator" joint="boom_lift" kp="420000" kv="45000" forcerange="-350000 350000" ctrlrange="-0.32 0.85"/>
    <position name="bucket_actuator" joint="bucket_tilt" kp="220000" kv="22000" forcerange="-180000 180000" ctrlrange="-0.90 0.65"/>
  </actuator>
</mujoco>
"""
  (ASSET_DIR / "model.xml").write_text(xml, encoding="utf-8")
  print(f"[wa380] Wrote SimReady MJCF -> {ASSET_DIR / 'model.xml'}")


def main() -> None:
  t0 = time.time()
  cols = build_wa380()
  setup_materials()
  bake_and_export(cols)
  print(f"[wa380] ALL DONE in {time.time() - t0:.1f}s")


if __name__ == "__main__":
  main()
