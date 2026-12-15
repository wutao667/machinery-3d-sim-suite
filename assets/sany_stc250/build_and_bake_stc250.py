"""Blender 5.3.1 High-Detail Builder + Cycles PBR Baker + MuJoCo SimReady Exporter
for the SANY STC250T5 (三一重工 25吨级三桥应急救援汽车起重机, 总质量 34,200 kg).

Dual output:
  1. High-detail Cycles-baked GLB -> ../../docs/models/sany_stc250.glb
  2. Pure SimReady MuJoCo MJCF   -> ./model.xml + meshes/*.obj + textures/*.png
"""

from __future__ import annotations

import math
import pathlib
import time

import bpy
import bmesh
from mathutils import Euler, Vector

ASSET_DIR = pathlib.Path(__file__).resolve().parent
REPO_ROOT = ASSET_DIR.parent.parent
GLB_OUT = REPO_ROOT / "docs" / "models" / "sany_stc250.glb"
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


def add_tube(name, p0, p1, radius, mat_name, segs=10, col=None):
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


def build_truck_wheel(prefix, center, radius, width, col):
  cx, cy, cz = center
  add_cyl(f"{prefix}_tire", (cx, cy, cz), radius, width, "M_TIRE", axis="Y", segs=28, bevel=0.035, col=col)
  add_cyl(f"{prefix}_rim", (cx, cy, cz), radius * 0.54, width * 0.96, "M_SILVER_RIM", axis="Y", segs=22, col=col)
  hs = 1.0 if cy > 0 else -1.0
  add_cyl(f"{prefix}_hub", (cx, cy + hs * width * 0.44, cz), radius * 0.28, 0.14, "M_SLATE_GREY", axis="Y", segs=16, col=col)


def build_stc250() -> dict[str, bpy.types.Collection]:
  clear_scene()
  col_carrier = bpy.data.collections.new("carrier")
  col_turret = bpy.data.collections.new("turret")
  col_boom = bpy.data.collections.new("boom_and_jib")
  for c in (col_carrier, col_turret, col_boom):
    bpy.context.scene.collection.children.link(c)

  # --- 1. 3-Axle Carrier Chassis (12.0 m carrier, R_wheel = 0.55 m) ---
  R_W = 0.55
  build_truck_wheel("w_fl", (3.20, 1.12, R_W), R_W, 0.34, col_carrier)
  build_truck_wheel("w_fr", (3.20, -1.12, R_W), R_W, 0.34, col_carrier)
  # Tandem rear dual wheels
  for ax, rx in (("m", -1.65), ("r", -3.05)):
    for sy in (0.86, 1.18, -0.86, -1.18):
      build_truck_wheel(f"w_{ax}_{sy}", (rx, sy, R_W), R_W, 0.30, col_carrier)

  # Rear vertically-mounted spare tire on tailgate (exact match to photo!)
  add_cyl("spare_tire", (-5.28, 0.0, 1.18), 0.54, 0.34, "M_TIRE", axis="X", segs=26, bevel=0.03, col=col_carrier)
  add_cyl("spare_rim", (-5.32, 0.0, 1.18), 0.30, 0.30, "M_SILVER_RIM", axis="X", segs=20, col=col_carrier)

  # Slate-grey carrier deck, side tool cabinets & 4 outrigger jack boxes
  add_box("carrier_deck", (-0.65, 0.0, 1.38), (8.90, 2.52, 0.24), "M_SLATE_GREY", bevel=0.025, col=col_carrier)
  add_box("carrier_frame", (-0.65, 0.0, 0.92), (8.60, 1.10, 0.65), "M_DARK_STEEL", bevel=0.02, col=col_carrier)
  # Side storage cabinets between axles
  for sy in (-1.12, 1.12):
    add_box(f"cabinet_{sy}", (-0.15, sy, 0.96), (1.45, 0.30, 0.78), "M_SLATE_GREY", bevel=0.02, col=col_carrier)
  # 4 Outrigger boxes (front x=0.85, rear x=-4.85) with round foot pads
  for ox in (0.85, -4.85):
    add_box(f"outrigger_box_{ox}", (ox, 0.0, 1.05), (0.58, 2.54, 0.68), "M_SLATE_GREY", bevel=0.02, col=col_carrier)
    for sy in (-1.18, 1.18):
      add_cyl(f"outrigger_leg_{ox}_{sy}", (ox, sy, 0.72), 0.11, 0.65, "M_SLATE_GREY", axis="Z", segs=12, col=col_carrier)
      add_cyl(f"outrigger_pad_{ox}_{sy}", (ox, sy, 0.38), 0.24, 0.05, "M_DARK_STEEL", axis="Z", segs=14, col=col_carrier)
  # Red & white reflective deck trim strip + rear taillights
  for sy in (-1.27, 1.27):
    add_box(f"deck_stripe_{sy}", (-0.65, sy, 1.44), (8.80, 0.02, 0.07), "M_RESCUE_RED", col=col_carrier)
  add_box("rear_bumper", (-5.12, 0.0, 1.05), (0.18, 2.52, 0.62), "M_SLATE_GREY", bevel=0.02, col=col_carrier)
  for sy in (-0.95, 0.95):
    add_box(f"taillight_{sy}", (-5.22, sy, 0.88), (0.05, 0.38, 0.14), "M_RESCUE_RED", col=col_carrier)

  # Low-Profile Full-Width Yellow SANY Carrier Cab (x = +3.75..5.75) + Black Front Fascia
  add_box("cab_lower", (4.75, 0.0, 1.28), (1.98, 2.48, 0.86), "M_SANY_YELLOW", bevel=0.04, col=col_carrier)
  add_box("cab_upper", (4.62, 0.0, 2.02), (1.76, 2.46, 0.82), "M_SANY_YELLOW", bevel=0.04, col=col_carrier)
  add_box("cab_front_mask", (5.75, 0.0, 1.38), (0.08, 1.52, 0.66), "M_DARK_STEEL", bevel=0.015, col=col_carrier)
  add_box("cab_windshield", (5.54, 0.0, 2.04), (0.08, 2.28, 0.72), "M_GLASS", rot=(0, -0.14, 0), col=col_carrier)
  for sy in (-1.24, 1.24):
    add_box(f"cab_door_win_{sy}", (4.78, sy, 2.02), (1.15, 0.05, 0.68), "M_GLASS", col=col_carrier)
    add_box(f"cab_mirror_{sy}", (5.42, sy * 1.15, 2.05), (0.12, 0.10, 0.38), "M_DARK_STEEL", bevel=0.01, col=col_carrier)
  add_box("front_bumper", (5.72, 0.0, 0.72), (0.28, 2.48, 0.24), "M_SLATE_GREY", bevel=0.02, col=col_carrier)
  # Yellow Engine Cover Behind Cab + Red Rescue Panel (exact match to photo!)
  add_box("engine_cover", (2.65, 0.0, 1.72), (2.05, 2.38, 0.56), "M_SANY_YELLOW", bevel=0.03, col=col_carrier)
  for sy in (-1.20, 1.20):
    add_box(f"eng_red_panel_{sy}", (2.65, sy, 1.74), (1.45, 0.03, 0.36), "M_RESCUE_RED", col=col_carrier)

  # --- 2. 360° Slewing Turret, Upper Cab & Counterweight (col_turret, slew center x=-2.20) ---
  add_cyl("slew_ring", (-2.20, 0.0, 1.58), 0.78, 0.24, "M_DARK_STEEL", axis="Z", segs=26, col=col_turret)
  add_box("turret_base", (-2.75, 0.0, 1.98), (3.10, 1.85, 0.58), "M_SANY_YELLOW", bevel=0.04, col=col_turret)
  # Boom pivot A-frame pedestals
  for sy in (-0.42, 0.42):
    add_box(f"turret_ped_{sy}", (-3.25, sy, 2.55), (1.85, 0.22, 0.92), "M_SANY_YELLOW", rot=(0, -0.32, 0), bevel=0.03, col=col_turret)
  # Upper Crane Operator Cab on Left Side (y = +0.98)
  add_box("upper_cab", (-1.55, 0.96, 2.48), (1.65, 0.86, 1.28), "M_SLATE_GREY", bevel=0.03, col=col_turret)
  add_box("upper_cab_win", (-0.72, 0.96, 2.58), (0.06, 0.72, 0.92), "M_GLASS", rot=(0, -0.15, 0), col=col_turret)
  # Rear Counterweight Slab + Red "中国安能救援" Banner + Winch Drum Housing on Top!
  add_box("counterweight", (-4.85, 0.0, 2.32), (1.15, 2.48, 0.82), "M_SANY_YELLOW", bevel=0.04, col=col_turret)
  add_box("cw_red_banner", (-5.44, 0.0, 2.32), (0.04, 2.36, 0.62), "M_RESCUE_RED", col=col_turret)
  add_box("winch_box", (-4.35, 0.0, 2.95), (1.45, 0.92, 0.56), "M_SANY_YELLOW", bevel=0.03, col=col_turret)
  # Hydraulic oil cooler box on right side of turret
  add_box("turret_cooler", (-3.15, -0.95, 2.25), (0.68, 0.42, 0.62), "M_SANY_YELLOW", bevel=0.02, col=col_turret)

  # --- 3. Crimson Red 5-Section Telescopic Main Boom + Side Lattice Fly Jib + Hook Block (col_boom) ---
  # Single massive dark-grey hydraulic luffing cylinder under boom
  add_tube("luff_cyl", (-1.85, 0.0, 1.98), (1.45, 0.0, 2.45), 0.14, "M_SLATE_GREY", segs=16, col=col_boom)
  add_tube("luff_rod", (1.20, 0.0, 2.42), (2.25, 0.0, 2.58), 0.10, "M_CHROME", segs=14, col=col_boom)
  # Main 5-section telescoping red boom (x = -3.45 to +6.95, z = 2.98)
  add_box("boom_sec1", (1.45, 0.0, 2.96), (9.80, 0.68, 0.78), "M_RESCUE_RED", rot=(0, -0.025, 0), bevel=0.05, col=col_boom)
  add_box("boom_head", (6.55, 0.0, 3.08), (1.10, 0.74, 0.86), "M_RESCUE_RED", bevel=0.04, col=col_boom)
  # Side-Stowed Red Lattice Fly Jib (副臂) mounted along RIGHT side of main boom (exact match to photos!)
  jib_y0, jib_y1 = -0.46, -1.06
  jib_z0, jib_z1 = 2.74, 3.24
  for jy in (jib_y0, jib_y1):
    for jz in (jib_z0, jib_z1):
      add_tube(f"jib_chord_{jy}_{jz}", (-0.85, jy, jz), (6.45, jy, jz + 0.14), 0.032, "M_RESCUE_RED", segs=8, col=col_boom)
  for k in range(10):
    x0 = -0.75 + k * 0.72
    x1 = x0 + 0.72
    z_off = k * 0.014
    add_tube(f"jib_diag_r_{k}", (x0, jib_y1, jib_z0 + z_off), (x1, jib_y1, jib_z1 + z_off), 0.022, "M_RESCUE_RED", segs=6, col=col_boom)
    add_tube(f"jib_diag_t_{k}", (x0, jib_y0, jib_z1 + z_off), (x1, jib_y1, jib_z1 + z_off), 0.022, "M_RESCUE_RED", segs=6, col=col_boom)
    add_tube(f"jib_vert_{k}", (x0, jib_y1, jib_z0 + z_off), (x0, jib_y1, jib_z1 + z_off), 0.022, "M_RESCUE_RED", segs=6, col=col_boom)

  # Heavy Striped Crane Hook Block (吊钩) hanging in front of bumper (exact match to front/side photos!)
  for wy in (-0.12, 0.12):
    add_tube(f"hoist_wire_{wy}", (6.65, wy, 2.75), (6.65, wy, 1.55), 0.018, "M_DARK_STEEL", segs=6, col=col_boom)
  add_box("hook_block", (6.65, 0.0, 1.32), (0.56, 0.34, 0.64), "M_DARK_STEEL", bevel=0.04, col=col_boom)
  add_box("hook_stripe", (6.65, 0.0, 1.32), (0.58, 0.36, 0.16), "M_SANY_YELLOW", bevel=0.01, col=col_boom)
  add_cyl("hook_shank", (6.65, 0.0, 0.90), 0.07, 0.24, "M_DARK_STEEL", axis="Z", segs=12, col=col_boom)
  add_box("hook_curve", (6.65, 0.0, 0.72), (0.28, 0.11, 0.22), "M_DARK_STEEL", bevel=0.03, col=col_boom)

  return {"carrier": col_carrier, "turret": col_turret, "boom_and_jib": col_boom}


def setup_materials() -> None:
  def build_mat(name, base_rgb, grime_rgb, metallic, rough_base, grime_amt, ao_dist):
    mat = bpy.data.materials[name]
    nt = mat.node_tree; nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Metallic"].default_value = metallic
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    tc = nt.nodes.new("ShaderNodeTexCoord")
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 4.0
    noise.inputs["Detail"].default_value = 5.0
    nt.links.new(tc.outputs["Object"], noise.inputs["Vector"])

    geom = nt.nodes.new("ShaderNodeNewGeometry")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(geom.outputs["Position"], sep.inputs["Vector"])
    mr = nt.nodes.new("ShaderNodeMapRange")
    mr.inputs["From Min"].default_value = 0.0
    mr.inputs["From Max"].default_value = 1.4
    mr.inputs["To Min"].default_value = grime_amt
    mr.inputs["To Max"].default_value = grime_amt * 0.12
    nt.links.new(sep.outputs["Z"], mr.inputs["Value"])

    md = nt.nodes.new("ShaderNodeMix")
    md.data_type = "RGBA"
    md.inputs[6].default_value = (*base_rgb, 1.0)
    md.inputs[7].default_value = (*grime_rgb, 1.0)
    nt.links.new(mr.outputs["Result"], md.inputs[0])

    ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
    ao.samples = 4
    ao.inputs["Distance"].default_value = ao_dist
    nt.links.new(md.outputs[2], ao.inputs["Color"])

    am = nt.nodes.new("ShaderNodeMix")
    am.data_type = "RGBA"
    am.blend_type = "MULTIPLY"
    am.inputs[0].default_value = 0.68
    nt.links.new(md.outputs[2], am.inputs[6])
    nt.links.new(ao.outputs["AO"], am.inputs[7])
    nt.links.new(am.outputs[2], bsdf.inputs["Base Color"])

    rm = nt.nodes.new("ShaderNodeMapRange")
    rm.inputs["To Min"].default_value = max(0.08, rough_base - 0.10)
    rm.inputs["To Max"].default_value = min(0.95, rough_base + 0.12)
    nt.links.new(noise.outputs["Fac"], rm.inputs["Value"])
    nt.links.new(rm.outputs["Result"], bsdf.inputs["Roughness"])

    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.08
    bump.inputs["Distance"].default_value = 0.012
    nt.links.new(noise.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

  # Clean glossy rescue truck crane livery (SANY yellow + Crimson Red + Slate Grey)
  build_mat("M_SANY_YELLOW", (0.76, 0.54, 0.12), (0.32, 0.28, 0.22), 0.20, 0.38, 0.18, 0.85)
  build_mat("M_RESCUE_RED", (0.68, 0.07, 0.09), (0.28, 0.14, 0.12), 0.22, 0.36, 0.14, 0.85)
  build_mat("M_SLATE_GREY", (0.20, 0.22, 0.25), (0.26, 0.25, 0.23), 0.30, 0.52, 0.24, 0.85)
  build_mat("M_DARK_STEEL", (0.09, 0.09, 0.10), (0.20, 0.20, 0.19), 0.36, 0.60, 0.25, 0.80)
  build_mat("M_TIRE", (0.08, 0.08, 0.085), (0.22, 0.21, 0.19), 0.02, 0.85, 0.32, 0.70)
  build_mat("M_SILVER_RIM", (0.65, 0.67, 0.70), (0.38, 0.38, 0.36), 0.75, 0.30, 0.15, 0.60)
  build_mat("M_CHROME", (0.84, 0.86, 0.88), (0.50, 0.50, 0.50), 0.94, 0.12, 0.05, 0.50)

  mg = bpy.data.materials["M_GLASS"]
  nt = mg.node_tree; nt.nodes.clear()
  out = nt.nodes.new("ShaderNodeOutputMaterial")
  bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
  bsdf.inputs["Base Color"].default_value = (0.05, 0.08, 0.10, 1.0)
  bsdf.inputs["Roughness"].default_value = 0.06
  bsdf.inputs["Alpha"].default_value = 0.50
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
    obj.name = f"stc250_{gname}"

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
    print(f"[stc250] Baked {gname}: {len(obj.data.polygons)} polys")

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
  print(f"[stc250] Exported GLB -> {GLB_OUT} ({GLB_OUT.stat().st_size / 1024:.1f} KB)")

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

  # Write pure SimReady MJCF (3-axle truck carrier + 360° slewing crane turret + luffing boom!)
  xml = """<mujoco model="sany_stc250">
  <compiler angle="radian" meshdir="meshes" texturedir="textures" autolimits="true"/>
  <default>
    <default class="sany_stc250">
      <joint damping="35" armature="6.0"/>
      <default class="visual">
        <geom group="2" type="mesh" contype="0" conaffinity="0" density="0" mass="0"/>
      </default>
      <default class="collision">
        <geom group="3" contype="1" conaffinity="1" condim="4"
              friction="0.85 0.02 0.01" solref="0.015 1" solimp="0.9 0.95 0.002"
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
    <texture name="car_col" type="2d" file="carrier_basecolor.png" colorspace="sRGB"/>
    <texture name="car_rgh" type="2d" file="carrier_roughness.png" colorspace="linear"/>
    <texture name="tur_col" type="2d" file="turret_basecolor.png" colorspace="sRGB"/>
    <texture name="tur_rgh" type="2d" file="turret_roughness.png" colorspace="linear"/>
    <texture name="bm_col" type="2d" file="boom_and_jib_basecolor.png" colorspace="sRGB"/>
    <texture name="bm_rgh" type="2d" file="boom_and_jib_roughness.png" colorspace="linear"/>
    <material name="crane_car_mat" rgba="1 1 1 1" metallic="0.24" roughness="1.0">
      <layer texture="car_col" role="rgb"/><layer texture="car_rgh" role="roughness"/>
    </material>
    <material name="crane_tur_mat" rgba="1 1 1 1" metallic="0.24" roughness="1.0">
      <layer texture="tur_col" role="rgb"/><layer texture="tur_rgh" role="roughness"/>
    </material>
    <material name="crane_bm_mat" rgba="1 1 1 1" metallic="0.24" roughness="1.0">
      <layer texture="bm_col" role="rgb"/><layer texture="bm_rgh" role="roughness"/>
    </material>
    <mesh name="car_vis" file="carrier_vis.obj" inertia="shell"/>
    <mesh name="tur_vis" file="turret_vis.obj" inertia="shell"/>
    <mesh name="bm_vis" file="boom_and_jib_vis.obj" inertia="shell"/>
  </asset>
  <worldbody>
    <body name="sany_stc250" childclass="sany_stc250">
      <geom name="carrier_visual" class="visual" mesh="car_vis" material="crane_car_mat"/>
      <geom name="deck_col" class="collision" type="box" pos="-0.65 0 1.12" size="4.4 1.24 0.38" mass="14500"/>
      <geom name="cab_col" class="collision" type="box" pos="4.75 0 1.65" size="0.98 1.22 0.78" mass="2500"/>

      <site name="imu_site" group="4" type="box" pos="0 0 1.3" size="0.1 0.1 0.08"/>
      <camera name="cab_driver" pos="5.58 0.55 2.08" xyaxes="0 -1 0 0.15 0 0.988" fovy="72"/>
      <camera name="roof_lidar" pos="5.10 0.0 2.55" xyaxes="0 -1 0 0.14 0 0.990" fovy="74"/>
      <camera name="rear_rgb" pos="-5.48 0.0 1.45" xyaxes="0 1 0 -0.22 0 0.975" fovy="72"/>

      <body name="w_fl" pos="3.20 1.12 0.55">
        <joint name="steer_fl" type="hinge" axis="0 0 1" range="-0.60 0.60" damping="18000" armature="400"/>
        <joint name="spin_fl" type="hinge" axis="0 1 0" damping="20" armature="10"/>
        <geom class="tire_col" euler="1.5707963 0 0" size="0.55 0.17" mass="450"/>
      </body>
      <body name="w_fr" pos="3.20 -1.12 0.55">
        <joint name="steer_fr" type="hinge" axis="0 0 1" range="-0.60 0.60" damping="18000" armature="400"/>
        <joint name="spin_fr" type="hinge" axis="0 1 0" damping="20" armature="10"/>
        <geom class="tire_col" euler="1.5707963 0 0" size="0.55 0.17" mass="450"/>
      </body>
      <body name="w_ml" pos="-1.65 1.02 0.55"><joint name="spin_ml" type="hinge" axis="0 1 0"/><geom class="tire_col" euler="1.5707963 0 0" size="0.55 0.30" mass="750"/></body>
      <body name="w_mr" pos="-1.65 -1.02 0.55"><joint name="spin_mr" type="hinge" axis="0 1 0"/><geom class="tire_col" euler="1.5707963 0 0" size="0.55 0.30" mass="750"/></body>
      <body name="w_rl" pos="-3.05 1.02 0.55"><joint name="spin_rl" type="hinge" axis="0 1 0"/><geom class="tire_col" euler="1.5707963 0 0" size="0.55 0.30" mass="750"/></body>
      <body name="w_rr" pos="-3.05 -1.02 0.55"><joint name="spin_rr" type="hinge" axis="0 1 0"/><geom class="tire_col" euler="1.5707963 0 0" size="0.55 0.30" mass="750"/></body>

      <!-- 360-deg Slewing Crane Turret -->
      <body name="turret" pos="0 0 0">
        <joint name="turret_slew" type="hinge" pos="-2.20 0 1.60" axis="0 0 1" damping="45000" armature="1800"/>
        <geom name="turret_visual" class="visual" mesh="tur_vis" material="crane_tur_mat"/>
        <geom name="cw_col" class="collision" type="box" pos="-4.85 0 2.32" size="0.58 1.24 0.42" mass="6800"/>

        <!-- Luffing 5-Section Telescopic Main Boom -->
        <body name="boom_and_jib" pos="0 0 0">
          <joint name="boom_luff" type="hinge" pos="-3.45 0 2.90" axis="0 -1 0" range="0.0 1.25" damping="80000" armature="2500"/>
          <geom name="boom_visual" class="visual" mesh="bm_vis" material="crane_bm_mat"/>
          <geom name="boom_col" class="collision" type="box" pos="1.55 0 2.98" size="4.9 0.35 0.38" mass="6500"/>
        </body>
      </body>
    </body>
  </worldbody>
  <contact>
    <exclude name="ex_fl" body1="sany_stc250" body2="w_fl"/>
    <exclude name="ex_fr" body1="sany_stc250" body2="w_fr"/>
    <exclude name="ex_ml" body1="sany_stc250" body2="w_ml"/>
    <exclude name="ex_mr" body1="sany_stc250" body2="w_mr"/>
    <exclude name="ex_rl" body1="sany_stc250" body2="w_rl"/>
    <exclude name="ex_rr" body1="sany_stc250" body2="w_rr"/>
    <exclude name="ex_tu" body1="sany_stc250" body2="turret"/>
    <exclude name="ex_bm" body1="turret" body2="boom_and_jib"/>
  </contact>
  <actuator>
    <velocity name="drive_ml" joint="spin_ml" kv="15000" forcerange="-55000 55000" ctrlrange="-18 18"/>
    <velocity name="drive_mr" joint="spin_mr" kv="15000" forcerange="-55000 55000" ctrlrange="-18 18"/>
    <velocity name="drive_rl" joint="spin_rl" kv="15000" forcerange="-55000 55000" ctrlrange="-18 18"/>
    <velocity name="drive_rr" joint="spin_rr" kv="15000" forcerange="-55000 55000" ctrlrange="-18 18"/>
    <position name="steer_l" joint="steer_fl" kp="350000" kv="35000" forcerange="-180000 180000" ctrlrange="-0.60 0.60"/>
    <position name="steer_r" joint="steer_fr" kp="350000" kv="35000" forcerange="-180000 180000" ctrlrange="-0.60 0.60"/>
    <position name="slew_act" joint="turret_slew" kp="650000" kv="85000" forcerange="-350000 350000" ctrlrange="-3.14 3.14"/>
    <position name="luff_act" joint="boom_luff" kp="2500000" kv="250000" forcerange="-1400000 1400000" ctrlrange="0.0 1.25"/>
  </actuator>
</mujoco>
"""
  (ASSET_DIR / "model.xml").write_text(xml, encoding="utf-8")
  print(f"[stc250] Wrote SimReady MJCF -> {ASSET_DIR / 'model.xml'}")


def main() -> None:
  t0 = time.time()
  cols = build_stc250()
  setup_materials()
  bake_and_export(cols)
  print(f"[stc250] ALL DONE in {time.time() - t0:.1f}s")


if __name__ == "__main__":
  main()
