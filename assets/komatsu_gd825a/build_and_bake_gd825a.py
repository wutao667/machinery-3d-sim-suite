"""Blender 5.3.1 High-Detail Builder + Cycles PBR Baker + MuJoCo SimReady Exporter
for the Komatsu GD825A (#03) Heavy Mining Motor Grader.

Dual output:
  1. High-detail Cycles-baked GLB -> ../../docs/models/komatsu_gd825a.glb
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
GLB_OUT = REPO_ROOT / "docs" / "models" / "komatsu_gd825a.glb"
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


def add_cyl(name, center, radius, length, mat_name, axis="Z", segs=22, bevel=0.0, col=None):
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


def build_grader_tire(prefix, center, radius, width, col):
  cx, cy, cz = center
  add_cyl(f"{prefix}_carc", (cx, cy, cz), radius * 0.96, width * 0.94, "M_TIRE", axis="Y", segs=28, bevel=0.05, col=col)
  n_lugs = 22
  for i in range(n_lugs):
    ang = 2.0 * math.pi * i / n_lugs
    lx = cx + math.cos(ang) * (radius * 0.96)
    lz = cz + math.sin(ang) * (radius * 0.96)
    add_box(f"{prefix}_lug_{i}", (lx, cy, lz), (0.12, width * 0.96, 0.08), "M_TIRE", rot=(0, -ang + math.pi / 2, 0.14 if i % 2 == 0 else -0.14), bevel=0.01, col=col)
  add_cyl(f"{prefix}_rim", (cx, cy, cz), radius * 0.50, width * 0.88, "M_KOMATSU_YELLOW", axis="Y", segs=24, col=col)
  hub_s = 1.0 if cy > 0 else -1.0
  add_cyl(f"{prefix}_hub", (cx, cy + hub_s * width * 0.42, cz), radius * 0.28, 0.18, "M_DUST_YELLOW", axis="Y", segs=16, col=col)


def build_gd825a() -> dict[str, bpy.types.Collection]:
  clear_scene()
  col_chassis = bpy.data.collections.new("chassis")
  col_blade = bpy.data.collections.new("blade_assembly")
  col_ripper = bpy.data.collections.new("rear_ripper")
  for c in (col_chassis, col_blade, col_ripper):
    bpy.context.scene.collection.children.link(c)

  # --- 1. Six Heavy 23.5-25 Grader Tires (R = 0.81 m, W = 0.60 m) ---
  R_T = 0.81
  W_T = 0.60
  # Front steerable axle (x = +3.95 m)
  build_grader_tire("t_fl", (3.95, 1.32, R_T), R_T, W_T, col_chassis)
  build_grader_tire("t_fr", (3.95, -1.32, R_T), R_T, W_T, col_chassis)
  # Rear tandem 4-wheel drive bogies (x = -1.75 m and x = -3.45 m)
  build_grader_tire("t_ml", (-1.75, 1.35, R_T), R_T, W_T, col_chassis)
  build_grader_tire("t_mr", (-1.75, -1.35, R_T), R_T, W_T, col_chassis)
  build_grader_tire("t_rl", (-3.45, 1.35, R_T), R_T, W_T, col_chassis)
  build_grader_tire("t_rr", (-3.45, -1.35, R_T), R_T, W_T, col_chassis)

  # Tandem drive chain cases (left & right)
  for sy in (-1.05, 1.05):
    add_box(f"tandem_case_{sy}", (-2.60, sy, 0.84), (2.25, 0.42, 0.62), "M_DUST_YELLOW", bevel=0.03, col=col_chassis)
  # Front axle beam + steering tie rod + leaning wheel knuckles
  add_box("front_axle", (3.95, 0.0, 0.72), (0.34, 2.25, 0.30), "M_DUST_YELLOW", bevel=0.025, col=col_chassis)
  add_tube("front_tierod", (3.72, -1.05, 0.68), (3.72, 1.05, 0.68), 0.045, "M_DARK_STEEL", col=col_chassis)

  # --- 2. Signature Long Gooseneck Front Spine Frame ---
  add_box("nose_block", (4.15, 0.0, 1.25), (0.85, 0.52, 0.92), "M_KOMATSU_YELLOW", bevel=0.03, col=col_chassis)
  add_box("gooseneck_top", (2.15, 0.0, 1.72), (3.45, 0.44, 0.48), "M_KOMATSU_YELLOW", rot=(0, -0.04, 0), bevel=0.03, col=col_chassis)
  add_tube("gooseneck_drop", (0.55, 0.0, 1.65), (-0.45, 0.0, 1.18), 0.28, "M_KOMATSU_YELLOW", segs=12, col=col_chassis)
  # Prominent Red Vertical Fire Suppression Tank mounted on very front nose (exact match to photo!)
  add_cyl("front_fire_tank", (4.68, 0.0, 1.22), 0.22, 0.96, "M_RED_ACCENT", axis="Z", segs=16, col=col_chassis)
  add_box("front_fire_bracket", (4.58, 0.0, 1.22), (0.14, 0.50, 0.85), "M_DARK_STEEL", bevel=0.01, col=col_chassis)
  # Front headlights & yellow #03 decal on nose side
  for sy in (-0.52, 0.52):
    add_box(f"headlight_arm_{sy}", (3.45, sy, 1.75), (0.18, 0.22, 0.16), "M_DARK_STEEL", bevel=0.01, col=col_chassis)
  for sy in (-0.28, 0.28):
    add_box(f"decal_03_nose_{sy}", (4.20, sy, 1.40), (0.34, 0.03, 0.34), "M_DECAL_03", col=col_chassis)

  # --- 3. Operator Cab (Centered ahead of Rear Engine Hood) + Rear Engine Bay ---
  add_box("cab_floor", (-0.35, 0.0, 1.55), (1.75, 1.55, 0.26), "M_DARK_STEEL", bevel=0.02, col=col_chassis)
  # Cab 4 ROPS pillars + sloped roof + roof AC condenser box
  for px in (-1.05, 0.40):
    for py in (-0.68, 0.68):
      add_tube(f"cab_post_{px}_{py}", (px, py, 1.65), (px - 0.06, py * 0.92, 3.25), 0.055, "M_DARK_STEEL", col=col_chassis)
  add_box("cab_roof", (-0.38, 0.0, 3.30), (1.78, 1.52, 0.16), "M_KOMATSU_YELLOW", bevel=0.03, col=col_chassis)
  add_box("cab_roof_ac", (-0.82, 0.0, 3.55), (0.58, 0.56, 0.34), "M_KOMATSU_YELLOW", bevel=0.02, col=col_chassis)
  # Cab glass panels
  add_box("cab_front_glass", (0.36, 0.0, 2.52), (0.06, 1.24, 1.28), "M_GLASS", rot=(0, -0.06, 0), col=col_chassis)
  add_box("cab_rear_glass", (-1.08, 0.0, 2.52), (0.06, 1.24, 1.15), "M_GLASS", col=col_chassis)
  for sy in (-0.66, 0.66):
    add_box(f"cab_side_glass_{sy}", (-0.36, sy, 2.52), (1.30, 0.06, 1.22), "M_GLASS", col=col_chassis)
    add_box(f"cab_mirror_{sy}", (0.38, sy * 1.32, 2.58), (0.10, 0.14, 0.34), "M_DARK_STEEL", bevel=0.01, col=col_chassis)
  # Side fire extinguishers mounted behind cab (matching photo!)
  for sy in (-0.92, 0.92):
    add_cyl(f"cab_fire_{sy}", (-1.22, sy, 2.48), 0.13, 0.62, "M_RED_ACCENT", axis="Z", segs=12, col=col_chassis)

  # Rear Engine Hood (x = -1.25..-4.25 m) + Exhaust Stack + Black Radiator Grille with "03"
  add_box("engine_hood", (-2.75, 0.0, 1.88), (2.95, 1.56, 1.48), "M_KOMATSU_YELLOW", bevel=0.04, col=col_chassis)
  add_box("rear_grille", (-4.24, 0.0, 1.92), (0.08, 1.22, 1.28), "M_DARK_STEEL", bevel=0.01, col=col_chassis)
  add_box("rear_decal_03", (-4.29, 0.0, 1.95), (0.04, 0.72, 0.56), "M_DECAL_03", col=col_chassis)
  for sy in (-0.80, 0.80):
    add_box(f"hood_decal_03_{sy}", (-2.85, sy, 2.15), (0.42, 0.03, 0.42), "M_DECAL_03", col=col_chassis)
  add_cyl("air_precleaner", (-1.85, 0.0, 2.82), 0.24, 0.45, "M_DARK_STEEL", axis="Z", segs=16, col=col_chassis)
  add_cyl("exhaust_stack", (-2.65, 0.0, 3.15), 0.11, 1.15, "M_DARK_STEEL", axis="Z", segs=14, col=col_chassis)

  # Twin tall vertical Blade Lift Cylinders rising above gooseneck (signature grader look!)
  for sy in (-0.78, 0.78):
    add_tube(f"lift_cyl_{sy}", (1.35, sy, 2.65), (1.15, sy, 1.15), 0.09, "M_KOMATSU_YELLOW", segs=14, col=col_chassis)
    add_tube(f"lift_rod_{sy}", (1.20, sy, 1.45), (1.10, sy, 0.78), 0.055, "M_CHROME", segs=12, col=col_chassis)
  # Saddle arch across gooseneck
  add_box("saddle_arch", (1.35, 0.0, 2.02), (0.48, 1.65, 0.26), "M_KOMATSU_YELLOW", bevel=0.025, col=col_chassis)

  # --- 4. Drawbar, Circle Turntable & 4.9 m Angled Curved Moldboard Blade (col_blade) ---
  # A-frame drawbar from front nose (x=3.85) back to circle ring (x=1.25)
  for sy in (-0.75, 0.75):
    add_tube(f"drawbar_{sy}", (3.85, 0.0, 0.92), (1.25, sy, 0.82), 0.09, "M_DUST_YELLOW", segs=10, col=col_blade)
  # Heavy toothed turntable circle ring
  add_cyl("circle_ring", (1.25, 0.0, 0.78), 0.92, 0.20, "M_DARK_STEEL", axis="Z", segs=28, bevel=0.02, col=col_blade)
  # 4.9 m Curved Steel Moldboard Blade angled at 24 deg!
  blade_yaw = math.radians(24.0)
  add_box("moldboard_main", (1.25, 0.0, 0.42), (0.14, 4.90, 0.68), "M_BLADE_STEEL", rot=(0, 0.22, blade_yaw), bevel=0.015, col=col_blade)
  add_box("moldboard_edge", (1.32, 0.0, 0.09), (0.08, 4.92, 0.16), "M_DARK_STEEL", rot=(0, 0.18, blade_yaw), bevel=0.01, col=col_blade)
  add_box("moldboard_rail", (1.14, 0.0, 0.52), (0.22, 4.40, 0.18), "M_DUST_YELLOW", rot=(0, 0, blade_yaw), bevel=0.02, col=col_blade)

  # --- 5. Heavy Rear 3-Shank Parallelogram Ripper (col_ripper, exact match to photos!) ---
  add_box("ripper_beam", (-5.55, 0.0, 0.85), (0.48, 2.75, 0.42), "M_DUST_YELLOW", bevel=0.03, col=col_ripper)
  for sy in (-0.75, 0.75):
    add_tube(f"rip_link_top_{sy}", (-4.20, sy, 1.32), (-5.45, sy, 1.05), 0.09, "M_DUST_YELLOW", segs=10, col=col_ripper)
    add_tube(f"rip_link_bot_{sy}", (-4.20, sy, 0.78), (-5.45, sy, 0.78), 0.10, "M_DUST_YELLOW", segs=10, col=col_ripper)
  add_tube("rip_cyl", (-4.25, 0.0, 1.62), (-5.42, 0.0, 1.05), 0.12, "M_KOMATSU_YELLOW", segs=14, col=col_ripper)
  # 5 shank pockets, 3 curved forged steel ripper shanks installed (exact match to photo!)
  for idx, sy in enumerate((-1.15, -0.58, 0.0, 0.58, 1.15)):
    add_box(f"rip_pocket_{idx}", (-5.78, sy, 0.85), (0.34, 0.24, 0.48), "M_DUST_YELLOW", bevel=0.02, col=col_ripper)
    if idx in (0, 2, 4):
      add_box(f"rip_shank_{idx}", (-5.82, sy, 0.38), (0.22, 0.10, 0.72), "M_BLADE_STEEL", rot=(0, 0.15, 0), bevel=0.015, col=col_ripper)
      add_box(f"rip_tooth_{idx}", (-5.70, sy, 0.08), (0.28, 0.12, 0.14), "M_DARK_STEEL", bevel=0.01, col=col_ripper)

  return {"chassis": col_chassis, "blade_assembly": col_blade, "rear_ripper": col_ripper}


def create_decal_03_png() -> pathlib.Path:
  out = BAKE_DIR / "decal_03.png"
  h, w = 256, 256
  arr = np.zeros((h, w, 4), dtype=np.float32)
  arr[:, :, :] = [0.76, 0.72, 0.14, 1.0]  # Yellow fleet badge
  arr[:10, :, :3] = 0.08; arr[-10:, :, :3] = 0.08
  arr[:, :10, :3] = 0.08; arr[:, -10:, :3] = 0.08
  # '0' on left
  arr[48:208, 34:56, :3] = 0.08
  arr[48:208, 92:114, :3] = 0.08
  arr[48:70, 34:114, :3] = 0.08
  arr[186:208, 34:114, :3] = 0.08
  # '3' on right
  arr[48:208, 198:220, :3] = 0.08
  arr[48:70, 142:220, :3] = 0.08
  arr[118:138, 152:220, :3] = 0.08
  arr[186:208, 142:220, :3] = 0.08
  img = bpy.data.images.new("decal_03_gen", width=w, height=h, alpha=True)
  img.pixels.foreach_set(arr.ravel())
  img.filepath_raw = str(out)
  img.file_format = "PNG"
  img.save()
  return out


def setup_materials() -> None:
  decal_path = create_decal_03_png()

  def build_mat(name, base_rgb, dust_rgb, metallic, rough_base, dust_amt, ao_dist):
    mat = bpy.data.materials[name]
    nt = mat.node_tree
    nt.nodes.clear()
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
    dr.inputs["To Min"].default_value = dust_amt * 0.35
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

  build_mat("M_KOMATSU_YELLOW", (0.66, 0.47, 0.11), (0.54, 0.45, 0.30), 0.18, 0.56, 0.45, 1.0)
  build_mat("M_DUST_YELLOW", (0.54, 0.42, 0.20), (0.52, 0.44, 0.31), 0.20, 0.72, 0.62, 1.0)
  build_mat("M_BLADE_STEEL", (0.28, 0.25, 0.21), (0.48, 0.41, 0.30), 0.48, 0.58, 0.45, 0.9)
  build_mat("M_DARK_STEEL", (0.09, 0.09, 0.09), (0.34, 0.29, 0.21), 0.32, 0.66, 0.38, 0.9)
  build_mat("M_TIRE", (0.09, 0.09, 0.085), (0.38, 0.33, 0.24), 0.02, 0.88, 0.48, 0.8)
  build_mat("M_RED_ACCENT", (0.60, 0.08, 0.06), (0.42, 0.34, 0.24), 0.24, 0.42, 0.20, 0.7)
  build_mat("M_CHROME", (0.80, 0.82, 0.84), (0.50, 0.45, 0.36), 0.92, 0.14, 0.08, 0.5)

  mg = bpy.data.materials["M_GLASS"]
  nt = mg.node_tree; nt.nodes.clear()
  out = nt.nodes.new("ShaderNodeOutputMaterial")
  bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
  bsdf.inputs["Base Color"].default_value = (0.06, 0.14, 0.14, 1.0)
  bsdf.inputs["Roughness"].default_value = 0.08
  bsdf.inputs["Alpha"].default_value = 0.52
  nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

  md = bpy.data.materials["M_DECAL_03"]
  nt = md.node_tree; nt.nodes.clear()
  out = nt.nodes.new("ShaderNodeOutputMaterial")
  bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
  tex = nt.nodes.new("ShaderNodeTexImage")
  tex.image = bpy.data.images.load(str(decal_path))
  nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
  bsdf.inputs["Roughness"].default_value = 0.52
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
    obj.name = f"gd825a_{gname}"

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
    bsdf.inputs["Metallic"].default_value = 0.22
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
    print(f"[gd825a] Baked {gname}: {len(obj.data.polygons)} polys")

  # Export GLB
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
  print(f"[gd825a] Exported GLB -> {GLB_OUT} ({GLB_OUT.stat().st_size / 1024:.1f} KB)")

  # Export MuJoCo OBJs + 256x256 PNGs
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

  # Write pure SimReady MJCF
  xml = """<mujoco model="komatsu_gd825a">
  <compiler angle="radian" meshdir="meshes" texturedir="textures" autolimits="true"/>
  <default>
    <default class="komatsu_gd825a">
      <joint damping="35" armature="5.0"/>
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
    <texture name="chassis_col" type="2d" file="chassis_basecolor.png" colorspace="sRGB"/>
    <texture name="chassis_rgh" type="2d" file="chassis_roughness.png" colorspace="linear"/>
    <texture name="blade_col" type="2d" file="blade_assembly_basecolor.png" colorspace="sRGB"/>
    <texture name="blade_rgh" type="2d" file="blade_assembly_roughness.png" colorspace="linear"/>
    <texture name="ripper_col" type="2d" file="rear_ripper_basecolor.png" colorspace="sRGB"/>
    <texture name="ripper_rgh" type="2d" file="rear_ripper_roughness.png" colorspace="linear"/>
    <material name="gd_chassis_mat" rgba="1 1 1 1" metallic="0.22" roughness="1.0">
      <layer texture="chassis_col" role="rgb"/><layer texture="chassis_rgh" role="roughness"/>
    </material>
    <material name="gd_blade_mat" rgba="1 1 1 1" metallic="0.28" roughness="1.0">
      <layer texture="blade_col" role="rgb"/><layer texture="blade_rgh" role="roughness"/>
    </material>
    <material name="gd_ripper_mat" rgba="1 1 1 1" metallic="0.22" roughness="1.0">
      <layer texture="ripper_col" role="rgb"/><layer texture="ripper_rgh" role="roughness"/>
    </material>
    <mesh name="chassis_vis" file="chassis_vis.obj" inertia="shell"/>
    <mesh name="blade_vis" file="blade_assembly_vis.obj" inertia="shell"/>
    <mesh name="ripper_vis" file="rear_ripper_vis.obj" inertia="shell"/>
  </asset>
  <worldbody>
    <body name="komatsu_gd825a" childclass="komatsu_gd825a">
      <geom name="chassis_visual" class="visual" mesh="chassis_vis" material="gd_chassis_mat"/>
      <geom name="engine_col" class="collision" type="box" pos="-2.4 0 1.85" size="1.9 0.85 0.85" mass="12500"/>
      <geom name="cab_col" class="collision" type="box" pos="-0.35 0 2.45" size="0.9 0.78 0.90" mass="2200"/>
      <geom name="spine_col" class="collision" type="box" pos="2.2 0 1.65" size="2.1 0.35 0.35" mass="3200"/>

      <site name="imu_site" group="4" type="box" pos="-0.4 0 1.6" size="0.1 0.1 0.08"/>
      <camera name="cab_driver" pos="0.38 0.0 2.65" xyaxes="0 -1 0 0.22 0 0.975" fovy="72"/>
      <camera name="roof_lidar" pos="0.15 0.0 3.55" xyaxes="0 -1 0 0.18 0 0.984" fovy="72"/>
      <camera name="rear_rgb" pos="-4.35 0.0 2.35" xyaxes="0 1 0 -0.25 0 0.968" fovy="72"/>

      <body name="w_fl" pos="3.95 1.32 0.81">
        <joint name="steer_fl" type="hinge" axis="0 0 1" range="-0.65 0.65" damping="18000" armature="400"/>
        <joint name="spin_fl" type="hinge" axis="0 1 0" damping="20" armature="10"/>
        <geom name="w_fl_col" class="tire_col" euler="1.5707963 0 0" size="0.81 0.30" mass="750"/>
      </body>
      <body name="w_fr" pos="3.95 -1.32 0.81">
        <joint name="steer_fr" type="hinge" axis="0 0 1" range="-0.65 0.65" damping="18000" armature="400"/>
        <joint name="spin_fr" type="hinge" axis="0 1 0" damping="20" armature="10"/>
        <geom name="w_fr_col" class="tire_col" euler="1.5707963 0 0" size="0.81 0.30" mass="750"/>
      </body>
      <body name="w_ml" pos="-1.75 1.35 0.81">
        <joint name="spin_ml" type="hinge" axis="0 1 0" damping="25" armature="12"/>
        <geom name="w_ml_col" class="tire_col" euler="1.5707963 0 0" size="0.81 0.30" mass="800"/>
      </body>
      <body name="w_mr" pos="-1.75 -1.35 0.81">
        <joint name="spin_mr" type="hinge" axis="0 1 0" damping="25" armature="12"/>
        <geom name="w_mr_col" class="tire_col" euler="1.5707963 0 0" size="0.81 0.30" mass="800"/>
      </body>
      <body name="w_rl" pos="-3.45 1.35 0.81">
        <joint name="spin_rl" type="hinge" axis="0 1 0" damping="25" armature="12"/>
        <geom name="w_rl_col" class="tire_col" euler="1.5707963 0 0" size="0.81 0.30" mass="800"/>
      </body>
      <body name="w_rr" pos="-3.45 -1.35 0.81">
        <joint name="spin_rr" type="hinge" axis="0 1 0" damping="25" armature="12"/>
        <geom name="w_rr_col" class="tire_col" euler="1.5707963 0 0" size="0.81 0.30" mass="800"/>
      </body>

      <body name="blade_assembly" pos="0 0 0">
        <joint name="blade_lift" type="slide" axis="0 0 1" range="-0.15 0.45" damping="45000" armature="600"/>
        <geom name="blade_visual" class="visual" mesh="blade_vis" material="gd_blade_mat"/>
        <geom name="blade_col" class="collision" type="box" pos="1.25 0 0.42" size="0.22 2.40 0.34" mass="2200"/>
      </body>
      <body name="rear_ripper" pos="0 0 0">
        <joint name="ripper_lift" type="hinge" pos="-4.20 0 1.05" axis="0 -1 0" range="-0.35 0.25" damping="35000" armature="500"/>
        <geom name="ripper_visual" class="visual" mesh="ripper_vis" material="gd_ripper_mat"/>
        <geom name="ripper_col" class="collision" type="box" pos="-5.55 0 0.85" size="0.35 1.35 0.25" mass="1800"/>
      </body>
    </body>
  </worldbody>
  <contact>
    <exclude name="ex_fl" body1="komatsu_gd825a" body2="w_fl"/>
    <exclude name="ex_fr" body1="komatsu_gd825a" body2="w_fr"/>
    <exclude name="ex_ml" body1="komatsu_gd825a" body2="w_ml"/>
    <exclude name="ex_mr" body1="komatsu_gd825a" body2="w_mr"/>
    <exclude name="ex_rl" body1="komatsu_gd825a" body2="w_rl"/>
    <exclude name="ex_rr" body1="komatsu_gd825a" body2="w_rr"/>
    <exclude name="ex_bl" body1="komatsu_gd825a" body2="blade_assembly"/>
    <exclude name="ex_rp" body1="komatsu_gd825a" body2="rear_ripper"/>
  </contact>
  <actuator>
    <velocity name="drive_ml" joint="spin_ml" kv="12000" forcerange="-48000 48000" ctrlrange="-14 14"/>
    <velocity name="drive_mr" joint="spin_mr" kv="12000" forcerange="-48000 48000" ctrlrange="-14 14"/>
    <velocity name="drive_rl" joint="spin_rl" kv="12000" forcerange="-48000 48000" ctrlrange="-14 14"/>
    <velocity name="drive_rr" joint="spin_rr" kv="12000" forcerange="-48000 48000" ctrlrange="-14 14"/>
    <position name="steer_l" joint="steer_fl" kp="350000" kv="35000" forcerange="-180000 180000" ctrlrange="-0.65 0.65"/>
    <position name="steer_r" joint="steer_fr" kp="350000" kv="35000" forcerange="-180000 180000" ctrlrange="-0.65 0.65"/>
    <position name="blade_act" joint="blade_lift" kp="650000" kv="65000" forcerange="-280000 280000" ctrlrange="-0.15 0.45"/>
    <position name="ripper_act" joint="ripper_lift" kp="480000" kv="48000" forcerange="-220000 220000" ctrlrange="-0.35 0.25"/>
  </actuator>
</mujoco>
"""
  (ASSET_DIR / "model.xml").write_text(xml, encoding="utf-8")
  print(f"[gd825a] Wrote SimReady MJCF -> {ASSET_DIR / 'model.xml'}")


def main() -> None:
  t0 = time.time()
  cols = build_gd825a()
  setup_materials()
  bake_and_export(cols)
  print(f"[gd825a] ALL DONE in {time.time() - t0:.1f}s")


if __name__ == "__main__":
  main()
