"""Blender 5.3.1 High-Detail Builder + Cycles PBR Baker + MuJoCo SimReady Exporter
for the Sunward SWE215ERC (山河智能 SWE215ERC 中国安能应急救援液压挖掘机).

Dual output:
  1. High-detail Cycles-baked GLB -> ../../docs/models/sunward_swe215erc.glb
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
GLB_OUT = REPO_ROOT / "docs" / "models" / "sunward_swe215erc.glb"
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


def add_extruded_poly(name, xz_pts, y_center, width_y, mat_name, bevel=0.025, col=None):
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


def build_track_side(prefix: str, sy: float, col):
  # Track frame beam + drive sprocket + front idler + grouser shoes
  add_box(f"{prefix}_beam", (0.0, sy, 0.44), (3.65, 0.44, 0.42), "M_MUD_TRACK", bevel=0.03, col=col)
  add_cyl(f"{prefix}_sprocket", (-1.82, sy, 0.44), 0.42, 0.54, "M_MUD_TRACK", axis="Y", segs=22, col=col)
  add_cyl(f"{prefix}_idler", (1.82, sy, 0.44), 0.40, 0.54, "M_MUD_TRACK", axis="Y", segs=22, col=col)
  # Bottom & top track plates + 24 beveled grouser shoes
  add_box(f"{prefix}_belt_bot", (0.0, sy, 0.06), (3.68, 0.60, 0.11), "M_DARK_STEEL", bevel=0.01, col=col)
  add_box(f"{prefix}_belt_top", (0.0, sy, 0.84), (3.68, 0.60, 0.10), "M_DARK_STEEL", bevel=0.01, col=col)
  for i in range(18):
    gx = -1.70 + i * (3.40 / 17.0)
    add_box(f"{prefix}_shoe_b_{i}", (gx, sy, 0.02), (0.14, 0.62, 0.04), "M_MUD_TRACK", bevel=0.005, col=col)
    add_box(f"{prefix}_shoe_t_{i}", (gx, sy, 0.90), (0.14, 0.62, 0.04), "M_MUD_TRACK", bevel=0.005, col=col)
  # Curved end shoes
  for sx in (-1.82, 1.82):
    for k in range(5):
      ang = -math.pi * 0.45 + k * (math.pi * 0.90 / 4.0)
      cx = sx + (1.0 if sx > 0 else -1.0) * math.cos(ang) * 0.43
      cz = 0.44 + math.sin(ang) * 0.43
      add_box(f"{prefix}_eshoe_{sx}_{k}", (cx, sy, cz), (0.12, 0.60, 0.05), "M_MUD_TRACK", rot=(0, -ang + math.pi / 2, 0), col=col)


def build_swe215() -> dict[str, bpy.types.Collection]:
  clear_scene()
  col_under = bpy.data.collections.new("undercarriage")
  col_house = bpy.data.collections.new("upper_house")
  col_arm = bpy.data.collections.new("boom_arm_bucket")
  for c in (col_under, col_house, col_arm):
    bpy.context.scene.collection.children.link(c)

  # --- 1. Undercarriage (X-frame + Dual Crawler Tracks + Slew Ring) ---
  build_track_side("trk_l", 1.18, col_under)
  build_track_side("trk_r", -1.18, col_under)
  add_box("x_carbody", (0.0, 0.0, 0.56), (1.75, 2.15, 0.34), "M_DARK_STEEL", bevel=0.03, col=col_under)
  add_cyl("slew_ring", (0.0, 0.0, 0.88), 0.72, 0.32, "M_DARK_STEEL", axis="Z", segs=26, col=col_under)

  # --- 2. 360° Slewing Upper House (Orange-Red Rescue Livery + Cab + Sensor Roof) ---
  # Main deck & rounded rear counterweight
  add_box("house_base", (-0.42, 0.0, 1.24), (3.45, 2.68, 0.42), "M_RESCUE_ORANGE", bevel=0.05, col=col_house)
  add_box("engine_hood_r", (-0.85, -0.45, 1.82), (2.55, 1.68, 0.92), "M_RESCUE_ORANGE", bevel=0.08, col=col_house)
  add_box("hood_top_bulge", (-0.85, -0.25, 2.34), (1.85, 1.25, 0.22), "M_RESCUE_ORANGE", bevel=0.06, col=col_house)
  # Heavy curved rear counterweight (x = -2.45) + rescue red banner
  add_cyl("counterweight_round", (-1.85, 0.0, 1.68), 1.34, 1.05, "M_RESCUE_ORANGE", axis="Z", segs=28, bevel=0.08, col=col_house)
  add_box("rear_rescue_banner", (-3.16, 0.0, 1.68), (0.06, 2.05, 0.72), "M_RESCUE_RED", bevel=0.01, col=col_house)
  # Exhaust pipe + air intake + remote-control GNSS/beacon sensor pods on roof & tail
  add_cyl("exhaust_pipe", (-1.35, -0.35, 2.75), 0.075, 0.65, "M_DARK_STEEL", axis="Z", segs=12, col=col_house)
  add_box("rear_sensor_box", (-2.05, 0.0, 2.52), (0.28, 0.34, 0.28), "M_RESCUE_ORANGE", bevel=0.02, col=col_house)
  for sy in (-0.85, 0.72):
    add_cyl(f"gnss_ant_{sy}", (-1.95, sy, 2.62), 0.08, 0.22, "M_DARK_STEEL", axis="Z", segs=12, col=col_house)

  # Left-Side Operator Cab (y = +0.76, x = +0.42) + Lower Rock Guard Mesh + Roof Warning Beacon
  add_box("cab_body", (0.42, 0.76, 2.15), (1.72, 1.02, 1.52), "M_RESCUE_ORANGE", bevel=0.04, col=col_house)
  add_box("cab_front_win", (1.29, 0.76, 2.38), (0.05, 0.86, 0.88), "M_GLASS", col=col_house)
  add_box("cab_front_guard", (1.33, 0.76, 1.74), (0.04, 0.86, 0.42), "M_DARK_STEEL", col=col_house)
  add_box("cab_side_win_l", (0.42, 1.28, 2.24), (1.42, 0.05, 1.12), "M_GLASS", col=col_house)
  add_box("cab_side_win_r", (0.48, 0.24, 2.28), (1.22, 0.05, 1.02), "M_GLASS", col=col_house)
  add_box("cab_roof_sensor", (0.72, 0.76, 3.06), (0.36, 0.32, 0.28), "M_RESCUE_ORANGE", bevel=0.02, col=col_house)
  add_cyl("cab_beacon", (0.25, 0.76, 3.02), 0.07, 0.16, "M_RESCUE_RED", axis="Z", segs=12, col=col_house)

  # --- 3. Articulated 3-Link Hydraulic Digging Arm + 5-Tooth Ribbed Bucket (col_arm) ---
  # Curved gooseneck main boom (origin near x=0.25, y=-0.12, z=1.55 -> apex x=2.95, z=4.55 -> tip x=5.15, z=4.35)
  boom_poly = [
      (0.15, 1.38), (0.65, 1.38), (2.95, 3.92), (5.20, 4.18),
      (5.25, 4.62), (2.75, 4.65), (0.05, 1.88),
  ]
  add_extruded_poly("main_boom", boom_poly, -0.12, 0.44, "M_RESCUE_ORANGE", bevel=0.03, col=col_arm)
  # Twin Boom Lift Cylinders + Chrome Rods
  for sy in (-0.42, 0.18):
    add_tube(f"boom_cyl_{sy}", (0.85, sy, 1.35), (2.15, sy, 2.95), 0.095, "M_RESCUE_ORANGE", segs=14, col=col_arm)
    add_tube(f"boom_rod_{sy}", (1.85, sy, 2.58), (2.55, sy, 3.45), 0.06, "M_CHROME", segs=12, col=col_arm)
  # Stick (Arm) Cylinder mounted along top spine of boom
  add_tube("stick_cyl", (2.25, -0.12, 4.48), (4.15, -0.12, 4.78), 0.095, "M_RESCUE_ORANGE", segs=14, col=col_arm)
  add_tube("stick_rod", (3.95, -0.12, 4.75), (5.35, -0.12, 4.92), 0.06, "M_CHROME", segs=12, col=col_arm)
  # Hydraulic hose bundle curving over boom spine
  add_tube("hose_1", (0.75, -0.12, 2.35), (2.65, -0.12, 4.78), 0.045, "M_DARK_STEEL", segs=10, col=col_arm)

  # Vertical Dipper Stick / Arm (x=5.20, z=4.95 down to bucket pin x=5.05, z=1.55)
  stick_poly = [(4.92, 4.45), (5.38, 4.98), (5.58, 4.45), (5.22, 1.45), (4.88, 1.48)]
  add_extruded_poly("dipper_stick", stick_poly, -0.12, 0.34, "M_RESCUE_ORANGE", bevel=0.025, col=col_arm)
  # Bucket Curl Cylinder along front of dipper stick + H-link
  add_tube("bkt_cyl", (5.42, -0.12, 4.25), (5.32, -0.12, 2.65), 0.085, "M_RESCUE_ORANGE", segs=14, col=col_arm)
  add_tube("bkt_rod", (5.32, -0.12, 2.80), (5.25, -0.12, 1.92), 0.055, "M_CHROME", segs=12, col=col_arm)
  add_box("bkt_hlink", (5.12, -0.12, 1.72), (0.34, 0.38, 0.28), "M_BUCKET_STEEL", bevel=0.02, col=col_arm)

  # Heavy 1.1 m^3 Ribbed Rock Bucket with 5 Forged Teeth (exact match to front photo!)
  # Curved bucket shell
  bkt_side_poly = [(5.00, 1.55), (5.85, 1.35), (6.02, 0.72), (5.72, 0.15), (4.85, 0.18), (4.55, 0.85)]
  for sy in (-0.64, 0.40):
    add_extruded_poly(f"bkt_side_{sy}", bkt_side_poly, sy, 0.08, "M_BUCKET_STEEL", bevel=0.015, col=col_arm)
  # Back/bottom curved plate + 5 horizontal external wear ribs (signature detail!)
  add_box("bkt_back", (5.82, -0.12, 0.82), (0.14, 1.10, 1.05), "M_BUCKET_STEEL", rot=(0, 0.25, 0), bevel=0.02, col=col_arm)
  add_box("bkt_bot", (5.28, -0.12, 0.20), (0.95, 1.10, 0.12), "M_BUCKET_STEEL", rot=(0, -0.08, 0), bevel=0.015, col=col_arm)
  for r in range(5):
    add_box(f"bkt_rib_{r}", (5.88 - r * 0.04, -0.12, 0.38 + r * 0.21), (0.09, 1.12, 0.07), "M_DARK_STEEL", rot=(0, 0.22, 0), bevel=0.008, col=col_arm)
  # 5 Forged Digging Teeth along cutting lip
  for t in range(5):
    ty = -0.54 + t * 0.21
    add_box(f"bkt_tooth_{t}", (4.76, ty, 0.12), (0.32, 0.09, 0.10), "M_DARK_STEEL", rot=(0, 0.18, 0), bevel=0.01, col=col_arm)

  return {"undercarriage": col_under, "upper_house": col_house, "boom_arm_bucket": col_arm}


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
    noise.inputs["Scale"].default_value = 4.5
    noise.inputs["Detail"].default_value = 6.0
    nt.links.new(tc.outputs["Object"], noise.inputs["Vector"])

    geom = nt.nodes.new("ShaderNodeNewGeometry")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(geom.outputs["Position"], sep.inputs["Vector"])
    # Low-height mud splatter + noise wear
    mr = nt.nodes.new("ShaderNodeMapRange")
    mr.inputs["From Min"].default_value = 0.0
    mr.inputs["From Max"].default_value = 1.65
    mr.inputs["To Min"].default_value = grime_amt
    mr.inputs["To Max"].default_value = grime_amt * 0.20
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
    am.inputs[0].default_value = 0.72
    nt.links.new(md.outputs[2], am.inputs[6])
    nt.links.new(ao.outputs["AO"], am.inputs[7])
    nt.links.new(am.outputs[2], bsdf.inputs["Base Color"])

    rm = nt.nodes.new("ShaderNodeMapRange")
    rm.inputs["To Min"].default_value = max(0.08, rough_base - 0.14)
    rm.inputs["To Max"].default_value = min(0.96, rough_base + 0.14)
    nt.links.new(noise.outputs["Fac"], rm.inputs["Value"])
    nt.links.new(rm.outputs["Result"], bsdf.inputs["Roughness"])

    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.12
    bump.inputs["Distance"].default_value = 0.015
    nt.links.new(noise.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

  # Sunward Rescue Vermilion Orange-Red + Dark Gravel Mud Weathering!
  build_mat("M_RESCUE_ORANGE", (0.72, 0.19, 0.11), (0.24, 0.22, 0.19), 0.18, 0.50, 0.55, 0.95)
  build_mat("M_RESCUE_RED", (0.64, 0.07, 0.07), (0.22, 0.20, 0.18), 0.15, 0.46, 0.45, 0.80)
  build_mat("M_MUD_TRACK", (0.16, 0.15, 0.14), (0.28, 0.26, 0.23), 0.30, 0.84, 0.70, 0.90)
  build_mat("M_BUCKET_STEEL", (0.26, 0.26, 0.25), (0.32, 0.30, 0.27), 0.52, 0.62, 0.52, 0.85)
  build_mat("M_DARK_STEEL", (0.10, 0.10, 0.10), (0.24, 0.22, 0.20), 0.38, 0.68, 0.42, 0.85)
  build_mat("M_CHROME", (0.82, 0.84, 0.86), (0.45, 0.44, 0.42), 0.94, 0.14, 0.08, 0.50)

  mg = bpy.data.materials["M_GLASS"]
  nt = mg.node_tree; nt.nodes.clear()
  out = nt.nodes.new("ShaderNodeOutputMaterial")
  bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
  bsdf.inputs["Base Color"].default_value = (0.05, 0.09, 0.10, 1.0)
  bsdf.inputs["Roughness"].default_value = 0.08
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
    obj.name = f"swe215_{gname}"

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
    print(f"[swe215] Baked {gname}: {len(obj.data.polygons)} polys")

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
  print(f"[swe215] Exported GLB -> {GLB_OUT} ({GLB_OUT.stat().st_size / 1024:.1f} KB)")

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

  # Write pure SimReady MJCF (differential crawler tracks + 360° slew turret + boom/arm pitch!)
  xml = """<mujoco model="sunward_swe215erc">
  <compiler angle="radian" meshdir="meshes" texturedir="textures" autolimits="true"/>
  <default>
    <default class="sunward_swe215erc">
      <joint damping="45" armature="8.0"/>
      <default class="visual">
        <geom group="2" type="mesh" contype="0" conaffinity="0" density="0" mass="0"/>
      </default>
      <default class="collision">
        <geom group="3" contype="1" conaffinity="1" condim="4"
              friction="0.85 0.02 0.01" solref="0.015 1" solimp="0.9 0.95 0.002"
              rgba="0.25 0.70 0.35 0.40"/>
      </default>
      <default class="track_roller">
        <geom group="3" type="cylinder" contype="1" conaffinity="1" condim="4"
              friction="1.05 0.03 0.01" solref="0.015 1" solimp="0.9 0.95 0.002"
              rgba="0.90 0.80 0.15 0.45"/>
      </default>
    </default>
  </default>
  <asset>
    <texture name="under_col" type="2d" file="undercarriage_basecolor.png" colorspace="sRGB"/>
    <texture name="under_rgh" type="2d" file="undercarriage_roughness.png" colorspace="linear"/>
    <texture name="house_col" type="2d" file="upper_house_basecolor.png" colorspace="sRGB"/>
    <texture name="house_rgh" type="2d" file="upper_house_roughness.png" colorspace="linear"/>
    <texture name="arm_col" type="2d" file="boom_arm_bucket_basecolor.png" colorspace="sRGB"/>
    <texture name="arm_rgh" type="2d" file="boom_arm_bucket_roughness.png" colorspace="linear"/>
    <material name="exc_under_mat" rgba="1 1 1 1" metallic="0.28" roughness="1.0">
      <layer texture="under_col" role="rgb"/><layer texture="under_rgh" role="roughness"/>
    </material>
    <material name="exc_house_mat" rgba="1 1 1 1" metallic="0.20" roughness="1.0">
      <layer texture="house_col" role="rgb"/><layer texture="house_rgh" role="roughness"/>
    </material>
    <material name="exc_arm_mat" rgba="1 1 1 1" metallic="0.24" roughness="1.0">
      <layer texture="arm_col" role="rgb"/><layer texture="arm_rgh" role="roughness"/>
    </material>
    <mesh name="under_vis" file="undercarriage_vis.obj" inertia="shell"/>
    <mesh name="house_vis" file="upper_house_vis.obj" inertia="shell"/>
    <mesh name="arm_vis" file="boom_arm_bucket_vis.obj" inertia="shell"/>
  </asset>
  <worldbody>
    <body name="sunward_swe215erc" childclass="sunward_swe215erc">
      <geom name="under_visual" class="visual" mesh="under_vis" material="exc_under_mat"/>
      <geom name="carbody_col" class="collision" type="box" pos="0 0 0.56" size="1.5 1.15 0.28" mass="5800"/>

      <!-- 6 Differential Track Rollers (3 Left, 3 Right) -->
      <body name="trk_l0" pos="-1.5 1.18 0.34"><joint name="trk_l0_spin" type="hinge" axis="0 1 0"/><geom class="track_roller" euler="1.5707963 0 0" size="0.34 0.28" mass="650"/></body>
      <body name="trk_l1" pos="0.0 1.18 0.34"><joint name="trk_l1_spin" type="hinge" axis="0 1 0"/><geom class="track_roller" euler="1.5707963 0 0" size="0.34 0.28" mass="650"/></body>
      <body name="trk_l2" pos="1.5 1.18 0.34"><joint name="trk_l2_spin" type="hinge" axis="0 1 0"/><geom class="track_roller" euler="1.5707963 0 0" size="0.34 0.28" mass="650"/></body>
      <body name="trk_r0" pos="-1.5 -1.18 0.34"><joint name="trk_r0_spin" type="hinge" axis="0 1 0"/><geom class="track_roller" euler="1.5707963 0 0" size="0.34 0.28" mass="650"/></body>
      <body name="trk_r1" pos="0.0 -1.18 0.34"><joint name="trk_r1_spin" type="hinge" axis="0 1 0"/><geom class="track_roller" euler="1.5707963 0 0" size="0.34 0.28" mass="650"/></body>
      <body name="trk_r2" pos="1.5 -1.18 0.34"><joint name="trk_r2_spin" type="hinge" axis="0 1 0"/><geom class="track_roller" euler="1.5707963 0 0" size="0.34 0.28" mass="650"/></body>

      <!-- 360-deg Slewing Upper House -->
      <body name="upper_house" pos="0 0 0">
        <joint name="house_slew" type="hinge" pos="0 0 0.90" axis="0 0 1" damping="28000" armature="1200"/>
        <geom name="house_visual" class="visual" mesh="house_vis" material="exc_house_mat"/>
        <geom name="house_col" class="collision" type="box" pos="-0.6 0 1.85" size="1.8 1.28 0.72" mass="9500"/>
        <site name="imu_site" group="4" type="box" pos="0 0 1.5" size="0.1 0.1 0.08"/>
        <camera name="cab_driver" pos="1.32 0.76 2.42" xyaxes="0 -1 0 0.18 0 0.984" fovy="72"/>
        <camera name="roof_lidar" pos="0.72 0.76 3.18" xyaxes="0 -1 0 0.15 0 0.988" fovy="74"/>
        <camera name="rear_rgb" pos="-3.22 0.0 2.10" xyaxes="0 1 0 -0.22 0 0.975" fovy="72"/>

        <!-- Articulated Boom + Stick + Bucket Assembly -->
        <body name="boom_arm_bucket" pos="0 0 0">
          <joint name="boom_pitch" type="hinge" pos="0.35 -0.12 1.62" axis="0 -1 0" range="-0.45 0.55" damping="45000" armature="1500"/>
          <geom name="arm_visual" class="visual" mesh="arm_vis" material="exc_arm_mat"/>
          <geom name="bucket_col" class="collision" type="box" pos="5.25 -0.12 0.78" size="0.65 0.55 0.58" mass="3200"/>
        </body>
      </body>
    </body>
  </worldbody>
  <contact>
    <exclude name="ex_l0" body1="sunward_swe215erc" body2="trk_l0"/>
    <exclude name="ex_l1" body1="sunward_swe215erc" body2="trk_l1"/>
    <exclude name="ex_l2" body1="sunward_swe215erc" body2="trk_l2"/>
    <exclude name="ex_r0" body1="sunward_swe215erc" body2="trk_r0"/>
    <exclude name="ex_r1" body1="sunward_swe215erc" body2="trk_r1"/>
    <exclude name="ex_r2" body1="sunward_swe215erc" body2="trk_r2"/>
    <exclude name="ex_uh" body1="sunward_swe215erc" body2="upper_house"/>
    <exclude name="ex_ar" body1="upper_house" body2="boom_arm_bucket"/>
  </contact>
  <actuator>
    <velocity name="drive_l0" joint="trk_l0_spin" kv="14000" forcerange="-45000 45000" ctrlrange="-8 8"/>
    <velocity name="drive_l1" joint="trk_l1_spin" kv="14000" forcerange="-45000 45000" ctrlrange="-8 8"/>
    <velocity name="drive_l2" joint="trk_l2_spin" kv="14000" forcerange="-45000 45000" ctrlrange="-8 8"/>
    <velocity name="drive_r0" joint="trk_r0_spin" kv="14000" forcerange="-45000 45000" ctrlrange="-8 8"/>
    <velocity name="drive_r1" joint="trk_r1_spin" kv="14000" forcerange="-45000 45000" ctrlrange="-8 8"/>
    <velocity name="drive_r2" joint="trk_r2_spin" kv="14000" forcerange="-45000 45000" ctrlrange="-8 8"/>
    <position name="slew_act" joint="house_slew" kp="450000" kv="55000" forcerange="-220000 220000" ctrlrange="-3.14 3.14"/>
    <position name="boom_act" joint="boom_pitch" kp="950000" kv="95000" forcerange="-420000 420000" ctrlrange="-0.45 0.55"/>
  </actuator>
</mujoco>
"""
  (ASSET_DIR / "model.xml").write_text(xml, encoding="utf-8")
  print(f"[swe215] Wrote SimReady MJCF -> {ASSET_DIR / 'model.xml'}")


def main() -> None:
  t0 = time.time()
  cols = build_swe215()
  setup_materials()
  bake_and_export(cols)
  print(f"[swe215] ALL DONE in {time.time() - t0:.1f}s")


if __name__ == "__main__":
  main()
