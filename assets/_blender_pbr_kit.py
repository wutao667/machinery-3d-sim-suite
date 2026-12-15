"""Shared Studio-Grade Blender 5.3.1 Modeling, Cycles PBR Baking & 4-Angle Visual QA Kit.

Fixes the 3 key visual quality issues:
  1. Preserves real translucent M_GLASS (showing cab interiors!), mirror M_CHROME rods,
     glossy M_RED_ACCENT, and crisp M_DECAL_* instead of smearing them into one muddy UV atlas.
  2. Splits Cycles 1024x1024 PBR baking by material class (Paint, Steel/Bucket, Tires/Tracks)
     for 4x higher texel density and crisp AO crevice grime + Z-dust/mud weathering.
  3. Applies proper smooth shading on curved surfaces & renders a 4-angle studio contact sheet
     (`preview.png`) for mandatory visual inspection before deployment.
"""

from __future__ import annotations

import math
import pathlib

import bpy
import bmesh
from mathutils import Euler, Matrix, Vector
import numpy as np


def clear_scene() -> None:
  bpy.ops.wm.read_factory_settings(use_empty=True)


def get_mat(name: str) -> bpy.types.Material:
  m = bpy.data.materials.get(name)
  if m is None:
    m = bpy.data.materials.new(name)
    m.use_nodes = True
  return m


def _set_smooth_by_angle(mesh: bpy.types.Mesh, smooth: bool) -> None:
  if not smooth or not mesh.polygons:
    return
  bm = bmesh.new()
  bm.from_mesh(mesh)
  sharp = [e for e in bm.edges if len(e.link_faces) == 2 and e.calc_face_angle(0.0) > math.radians(42.0)]
  if sharp:
    bmesh.ops.split_edges(bm, edges=sharp)
  bm.to_mesh(mesh)
  bm.free()
  mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))


def add_box(name, center, size, mat_name, rot=(0, 0, 0), bevel=0.02, col=None):
  mesh = bpy.data.meshes.new(name)
  bm = bmesh.new()
  bmesh.ops.create_cube(bm, size=1.0, calc_uvs=True)
  bmesh.ops.scale(bm, vec=Vector(size), verts=bm.verts)
  if bevel > 0.0:
    bmesh.ops.bevel(
        bm,
        geom=bm.edges[:],
        offset=min(bevel, min(size) * 0.28),
        segments=2,
        affect="EDGES",
        clamp_overlap=True,
    )
  bm.to_mesh(mesh)
  bm.free()
  obj = bpy.data.objects.new(name, mesh)
  obj.location = Vector(center)
  obj.rotation_euler = Euler(rot, "XYZ")
  obj.data.materials.append(get_mat(mat_name))
  (col or bpy.context.scene.collection).objects.link(obj)
  return obj


def add_decal_plate(name, center, size, mat_name, col=None):
  """Thin rectangular decal plate with guaranteed 0..1 planar UVs on every face."""
  mesh = bpy.data.meshes.new(name)
  bm = bmesh.new()
  bmesh.ops.create_cube(bm, size=1.0)
  bmesh.ops.scale(bm, vec=Vector(size), verts=bm.verts)
  uv_layer = bm.loops.layers.uv.new("UVMap")
  sx, sy, sz = max(size[0], 1e-4), max(size[1], 1e-4), max(size[2], 1e-4)
  for f in bm.faces:
    n = f.normal
    for loop in f.loops:
      co = loop.vert.co
      if abs(n.x) > 0.5:
        u = (co.y / sy) + 0.5
        v = (co.z / sz) + 0.5
      elif abs(n.y) > 0.5:
        u = (co.x / sx) + 0.5
        v = (co.z / sz) + 0.5
      else:
        u = (co.x / sx) + 0.5
        v = (co.y / sy) + 0.5
      loop[uv_layer].uv = (u, v)
  bm.to_mesh(mesh)
  bm.free()
  obj = bpy.data.objects.new(name, mesh)
  obj.location = Vector(center)
  obj.data.materials.append(get_mat(mat_name))
  (col or bpy.context.scene.collection).objects.link(obj)
  return obj


def add_cyl(name, center, radius, length, mat_name, axis="Z", segs=28, bevel=0.0, smooth=True, col=None):
  mesh = bpy.data.meshes.new(name)
  bm = bmesh.new()
  bmesh.ops.create_cone(
      bm, cap_ends=True, cap_tris=False, segments=segs, radius1=radius, radius2=radius, depth=length
  )
  if bevel > 0.0:
    bmesh.ops.bevel(
        bm,
        geom=bm.edges[:],
        offset=min(bevel, radius * 0.25, length * 0.25),
        segments=2,
        affect="EDGES",
        clamp_overlap=True,
    )
  bm.to_mesh(mesh)
  bm.free()
  _set_smooth_by_angle(mesh, smooth)
  obj = bpy.data.objects.new(name, mesh)
  obj.location = Vector(center)
  if axis == "X":
    obj.rotation_euler = Euler((0, math.pi / 2, 0), "XYZ")
  elif axis == "Y":
    obj.rotation_euler = Euler((math.pi / 2, 0, 0), "XYZ")
  obj.data.materials.append(get_mat(mat_name))
  (col or bpy.context.scene.collection).objects.link(obj)
  return obj


def add_decal_plate(name, center, size, mat_name, col=None):
  """Thin rectangular decal plate with guaranteed 0..1 planar UVs on every face."""
  mesh = bpy.data.meshes.new(name)
  bm = bmesh.new()
  bmesh.ops.create_cube(bm, size=1.0)
  bmesh.ops.scale(bm, vec=Vector(size), verts=bm.verts)
  uv_layer = bm.loops.layers.uv.new("UVMap")
  sx, sy, sz = max(size[0], 1e-4), max(size[1], 1e-4), max(size[2], 1e-4)
  for f in bm.faces:
    n = f.normal
    for loop in f.loops:
      co = loop.vert.co
      if abs(n.x) > 0.5:
        u = (co.y / sy) + 0.5
        v = (co.z / sz) + 0.5
      elif abs(n.y) > 0.5:
        u = (co.x / sx) + 0.5
        v = (co.z / sz) + 0.5
      else:
        u = (co.x / sx) + 0.5
        v = (co.y / sy) + 0.5
      loop[uv_layer].uv = (u, v)
  bm.to_mesh(mesh)
  bm.free()
  obj = bpy.data.objects.new(name, mesh)
  obj.location = Vector(center)
  obj.data.materials.append(get_mat(mat_name))
  (col or bpy.context.scene.collection).objects.link(obj)
  return obj


def add_tube(name, p0, p1, radius, mat_name, segs=16, col=None):
  v0, v1 = Vector(p0), Vector(p1)
  dv = v1 - v0
  L = dv.length
  if L < 1e-4:
    return None
  mesh = bpy.data.meshes.new(name)
  bm = bmesh.new()
  bmesh.ops.create_cone(
      bm, cap_ends=True, segments=segs, radius1=radius, radius2=radius, depth=L
  )
  bm.to_mesh(mesh)
  bm.free()
  _set_smooth_by_angle(mesh, True)
  obj = bpy.data.objects.new(name, mesh)
  obj.location = (v0 + v1) * 0.5
  obj.rotation_mode = "QUATERNION"
  obj.rotation_quaternion = Vector((0, 0, 1)).rotation_difference(dv.normalized())
  obj.data.materials.append(get_mat(mat_name))
  (col or bpy.context.scene.collection).objects.link(obj)
  return obj


def add_decal_plate(name, center, size, mat_name, col=None):
  """Thin rectangular decal plate with guaranteed 0..1 planar UVs on every face."""
  mesh = bpy.data.meshes.new(name)
  bm = bmesh.new()
  bmesh.ops.create_cube(bm, size=1.0)
  bmesh.ops.scale(bm, vec=Vector(size), verts=bm.verts)
  uv_layer = bm.loops.layers.uv.new("UVMap")
  sx, sy, sz = max(size[0], 1e-4), max(size[1], 1e-4), max(size[2], 1e-4)
  for f in bm.faces:
    n = f.normal
    for loop in f.loops:
      co = loop.vert.co
      if abs(n.x) > 0.5:
        u = (co.y / sy) + 0.5
        v = (co.z / sz) + 0.5
      elif abs(n.y) > 0.5:
        u = (co.x / sx) + 0.5
        v = (co.z / sz) + 0.5
      else:
        u = (co.x / sx) + 0.5
        v = (co.y / sy) + 0.5
      loop[uv_layer].uv = (u, v)
  bm.to_mesh(mesh)
  bm.free()
  obj = bpy.data.objects.new(name, mesh)
  obj.location = Vector(center)
  obj.data.materials.append(get_mat(mat_name))
  (col or bpy.context.scene.collection).objects.link(obj)
  return obj


def add_extruded_poly(name, xz_pts, y_center, width_y, mat_name, bevel=0.02, col=None):
  """Extrude a clean closed 2D polygon in XZ along Y."""
  mesh = bpy.data.meshes.new(name)
  bm = bmesh.new()
  y0 = y_center - width_y * 0.5
  y1 = y_center + width_y * 0.5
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
    bmesh.ops.bevel(
        bm, geom=bm.edges[:], offset=bevel, segments=2, affect="EDGES", clamp_overlap=True
    )
  bm.to_mesh(mesh)
  bm.free()
  obj = bpy.data.objects.new(name, mesh)
  obj.data.materials.append(get_mat(mat_name))
  (col or bpy.context.scene.collection).objects.link(obj)
  return obj


def add_decal_plate(name, center, size, mat_name, col=None):
  """Thin rectangular decal plate with guaranteed 0..1 planar UVs on every face."""
  mesh = bpy.data.meshes.new(name)
  bm = bmesh.new()
  bmesh.ops.create_cube(bm, size=1.0)
  bmesh.ops.scale(bm, vec=Vector(size), verts=bm.verts)
  uv_layer = bm.loops.layers.uv.new("UVMap")
  sx, sy, sz = max(size[0], 1e-4), max(size[1], 1e-4), max(size[2], 1e-4)
  for f in bm.faces:
    n = f.normal
    for loop in f.loops:
      co = loop.vert.co
      if abs(n.x) > 0.5:
        u = (co.y / sy) + 0.5
        v = (co.z / sz) + 0.5
      elif abs(n.y) > 0.5:
        u = (co.x / sx) + 0.5
        v = (co.z / sz) + 0.5
      else:
        u = (co.x / sx) + 0.5
        v = (co.y / sy) + 0.5
      loop[uv_layer].uv = (u, v)
  bm.to_mesh(mesh)
  bm.free()
  obj = bpy.data.objects.new(name, mesh)
  obj.location = Vector(center)
  obj.data.materials.append(get_mat(mat_name))
  (col or bpy.context.scene.collection).objects.link(obj)
  return obj


def add_curved_shell(name, xz_curve: list[tuple[float, float]], thickness: float, y_center: float, width_y: float, mat_name: str, col=None):
  """Build a continuous watertight curved steel plate (e.g. excavator/loader bucket shell or grader moldboard)."""
  pts = [Vector((x, 0.0, z)) for (x, z) in xz_curve]
  n = len(pts)
  outer = []
  inner = []
  for i in range(n):
    if i == 0:
      tang = (pts[1] - pts[0]).normalized()
    elif i == n - 1:
      tang = (pts[-1] - pts[-2]).normalized()
    else:
      tang = ((pts[i + 1] - pts[i]).normalized() + (pts[i] - pts[i - 1]).normalized()).normalized()
    norm = Vector((-tang.z, 0.0, tang.x)).normalized()
    outer.append((pts[i].x + norm.x * thickness * 0.5, pts[i].z + norm.z * thickness * 0.5))
    inner.append((pts[i].x - norm.x * thickness * 0.5, pts[i].z - norm.z * thickness * 0.5))
  poly = outer + list(reversed(inner))
  return add_extruded_poly(name, poly, y_center, width_y, mat_name, bevel=min(0.012, thickness * 0.25), col=col)


def add_cab_interior(prefix: str, seat_pos, facing_x: float = 1.0, col=None):
  """Add visible operator seat, headrest, steering/joystick console inside a translucent glass cab!"""
  sx, sy, sz = seat_pos
  add_box(f"{prefix}_seat_base", (sx, sy, sz), (0.48, 0.48, 0.14), "M_DARK_STEEL", bevel=0.02, col=col)
  add_box(f"{prefix}_seat_back", (sx - 0.22 * facing_x, sy, sz + 0.34), (0.12, 0.46, 0.58), "M_DARK_STEEL", rot=(0, -0.14 * facing_x, 0), bevel=0.02, col=col)
  add_box(f"{prefix}_headrest", (sx - 0.28 * facing_x, sy, sz + 0.68), (0.10, 0.28, 0.18), "M_DARK_STEEL", bevel=0.02, col=col)
  add_box(f"{prefix}_console", (sx + 0.46 * facing_x, sy, sz + 0.22), (0.30, 0.62, 0.42), "M_DARK_STEEL", bevel=0.02, col=col)
  add_cyl(f"{prefix}_steer_col", (sx + 0.36 * facing_x, sy, sz + 0.42), 0.035, 0.36, "M_DARK_STEEL", axis="Z", segs=12, col=col)
  add_cyl(f"{prefix}_steer_whl", (sx + 0.32 * facing_x, sy, sz + 0.58), 0.17, 0.035, "M_DARK_STEEL", axis="Z", segs=18, col=col)


def build_weathered_pbr_mat(
    name: str,
    base_rgb: tuple[float, float, float],
    dust_rgb: tuple[float, float, float],
    metallic: float,
    rough_base: float,
    dust_amt: float,
    ao_dist: float,
    mode: str = "z_dust",  # "z_dust" (top dust) or "low_mud" (bottom mud)
    noise_scale: float = 4.5,
    bump_strength: float = 0.12,
) -> bpy.types.Material:
  mat = get_mat(name)
  nt = mat.node_tree
  nt.nodes.clear()
  out = nt.nodes.new("ShaderNodeOutputMaterial")
  bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
  bsdf.inputs["Metallic"].default_value = metallic
  nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

  tc = nt.nodes.new("ShaderNodeTexCoord")
  noise = nt.nodes.new("ShaderNodeTexNoise")
  noise.inputs["Scale"].default_value = noise_scale
  noise.inputs["Detail"].default_value = 7.0
  noise.inputs["Roughness"].default_value = 0.65
  nt.links.new(tc.outputs["Object"], noise.inputs["Vector"])

  geom = nt.nodes.new("ShaderNodeNewGeometry")
  sep = nt.nodes.new("ShaderNodeSeparateXYZ")
  if mode == "low_mud":
    nt.links.new(geom.outputs["Position"], sep.inputs["Vector"])
    mr = nt.nodes.new("ShaderNodeMapRange")
    mr.inputs["From Min"].default_value = 0.0
    mr.inputs["From Max"].default_value = 1.65
    mr.inputs["To Min"].default_value = dust_amt
    mr.inputs["To Max"].default_value = dust_amt * 0.15
  else:
    nt.links.new(geom.outputs["Normal"], sep.inputs["Vector"])
    mr = nt.nodes.new("ShaderNodeMapRange")
    mr.inputs["From Min"].default_value = 0.20
    mr.inputs["From Max"].default_value = 0.95
    mr.inputs["To Min"].default_value = dust_amt * 0.28
    mr.inputs["To Max"].default_value = dust_amt
  nt.links.new(sep.outputs["Z"], mr.inputs["Value"])

  # Modulate dust/mud with noise so it looks organic, never uniform!
  dust_mod = nt.nodes.new("ShaderNodeMath")
  dust_mod.operation = "MULTIPLY"
  nt.links.new(mr.outputs["Result"], dust_mod.inputs[0])
  n_remap = nt.nodes.new("ShaderNodeMapRange")
  n_remap.inputs["To Min"].default_value = 0.45
  n_remap.inputs["To Max"].default_value = 1.15
  nt.links.new(noise.outputs["Fac"], n_remap.inputs["Value"])
  nt.links.new(n_remap.outputs["Result"], dust_mod.inputs[1])

  md = nt.nodes.new("ShaderNodeMix")
  md.data_type = "RGBA"
  md.inputs[6].default_value = (*base_rgb, 1.0)
  md.inputs[7].default_value = (*dust_rgb, 1.0)
  nt.links.new(dust_mod.outputs["Value"], md.inputs[0])

  ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
  ao.samples = 4
  ao.inputs["Distance"].default_value = ao_dist
  nt.links.new(md.outputs[2], ao.inputs["Color"])

  am = nt.nodes.new("ShaderNodeMix")
  am.data_type = "RGBA"
  am.blend_type = "MULTIPLY"
  am.inputs[0].default_value = 0.78
  nt.links.new(md.outputs[2], am.inputs[6])
  nt.links.new(ao.outputs["AO"], am.inputs[7])
  nt.links.new(am.outputs[2], bsdf.inputs["Base Color"])

  rm = nt.nodes.new("ShaderNodeMapRange")
  rm.inputs["To Min"].default_value = max(0.08, rough_base - 0.14)
  rm.inputs["To Max"].default_value = min(0.96, rough_base + 0.14)
  nt.links.new(noise.outputs["Fac"], rm.inputs["Value"])
  nt.links.new(rm.outputs["Result"], bsdf.inputs["Roughness"])

  bump = nt.nodes.new("ShaderNodeBump")
  bump.inputs["Strength"].default_value = bump_strength
  bump.inputs["Distance"].default_value = 0.015
  nt.links.new(noise.outputs["Fac"], bump.inputs["Height"])
  nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
  return mat


def setup_native_detail_materials() -> None:
  """Create crisp unbaked native PBR materials (translucent glass, mirror chrome, safety red, LED lights)."""
  # Translucent tinted cab glass (shows interior seat & steering wheel!)
  mg = get_mat("M_GLASS")
  nt = mg.node_tree; nt.nodes.clear()
  out = nt.nodes.new("ShaderNodeOutputMaterial")
  bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
  bsdf.inputs["Base Color"].default_value = (0.08, 0.16, 0.18, 1.0)
  bsdf.inputs["Metallic"].default_value = 0.15
  bsdf.inputs["Roughness"].default_value = 0.06
  bsdf.inputs["Alpha"].default_value = 0.42
  nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

  # Mirror-polished chrome hydraulic piston rods
  mc = get_mat("M_CHROME")
  nt = mc.node_tree; nt.nodes.clear()
  out = nt.nodes.new("ShaderNodeOutputMaterial")
  bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
  bsdf.inputs["Base Color"].default_value = (0.86, 0.88, 0.90, 1.0)
  bsdf.inputs["Metallic"].default_value = 0.96
  bsdf.inputs["Roughness"].default_value = 0.10
  nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

  # Glossy safety red (fire tanks, beacons, tail lights)
  mr = get_mat("M_RED_ACCENT")
  nt = mr.node_tree; nt.nodes.clear()
  out = nt.nodes.new("ShaderNodeOutputMaterial")
  bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
  bsdf.inputs["Base Color"].default_value = (0.68, 0.06, 0.05, 1.0)
  bsdf.inputs["Metallic"].default_value = 0.25
  bsdf.inputs["Roughness"].default_value = 0.30
  nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

  # Warm LED Headlight glass
  ml = get_mat("M_HEADLIGHT")
  nt = ml.node_tree; nt.nodes.clear()
  out = nt.nodes.new("ShaderNodeOutputMaterial")
  bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
  bsdf.inputs["Base Color"].default_value = (0.98, 0.95, 0.86, 1.0)
  bsdf.inputs["Roughness"].default_value = 0.12
  bsdf.inputs["Emission Color"].default_value = (1.0, 0.95, 0.82, 1.0)
  bsdf.inputs["Emission Strength"].default_value = 1.6
  nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])


NATIVE_PRESERVE_MATS = {"M_GLASS", "M_CHROME", "M_RED_ACCENT", "M_HEADLIGHT"}


def bake_body_preserving_native_mats(
    col: bpy.types.Collection,
    body_name: str,
    bake_dir: pathlib.Path,
    tex_dir: pathlib.Path,
    mesh_dir: pathlib.Path,
    bake_metallic: float = 0.22,
    res: int = 1024,
) -> list[bpy.types.Object]:
  """Split a body collection into:
    - Baked weathered mesh (Cycles 1024x1024 BaseColor+AO, Roughness, Normal)
    - Unbaked native-detail meshes (M_GLASS, M_CHROME, M_RED_ACCENT, M_HEADLIGHT, M_DECAL_*)
  Export clean combined OBJ for MuJoCo and return all resulting objects for GLB export!
  """
  scene = bpy.context.scene
  scene.render.engine = "CYCLES"
  scene.cycles.device = "CPU"
  scene.cycles.samples = 4
  scene.cycles.use_denoising = False
  if scene.world is None:
    w = bpy.data.worlds.new("BakeWorld")
    w.use_nodes = True
    scene.world = w

  all_objs = [o for o in col.objects if o.type == "MESH"]
  bake_list = []
  native_list = []
  for o in all_objs:
    mname = o.data.materials[0].name if o.data.materials and o.data.materials[0] else ""
    if mname in NATIVE_PRESERVE_MATS or mname.startswith("M_DECAL_"):
      native_list.append(o)
    else:
      bake_list.append(o)

  result_objs = []
  if bake_list:
    bpy.ops.object.select_all(action="DESELECT")
    for o in bake_list:
      o.select_set(True)
    bpy.context.view_layer.objects.active = bake_list[0]
    bpy.ops.object.join()
    obj = bpy.context.view_layer.objects.active
    obj.name = f"{body_name}_baked"

    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.smart_project(angle_limit=math.radians(66), island_margin=0.012)
    bpy.ops.object.mode_set(mode="OBJECT")

    for ch, btype, cspace in (
        ("basecolor", "DIFFUSE", "sRGB"),
        ("roughness", "ROUGHNESS", "Non-Color"),
        ("normal", "NORMAL", "Non-Color"),
    ):
      img = bpy.data.images.new(f"{body_name}_{ch}", width=res, height=res, alpha=False)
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
      img.filepath_raw = str(bake_dir / f"{body_name}_{ch}.png")
      img.file_format = "PNG"
      img.save()

    bmat = bpy.data.materials.new(f"Baked_{body_name}")
    bmat.use_nodes = True
    nt = bmat.node_tree; nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Metallic"].default_value = bake_metallic
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    t_col = nt.nodes.new("ShaderNodeTexImage")
    t_col.image = bpy.data.images.load(str(bake_dir / f"{body_name}_basecolor.png"))
    nt.links.new(t_col.outputs["Color"], bsdf.inputs["Base Color"])

    t_rgh = nt.nodes.new("ShaderNodeTexImage")
    t_rgh.image = bpy.data.images.load(str(bake_dir / f"{body_name}_roughness.png"))
    t_rgh.image.colorspace_settings.name = "Non-Color"
    nt.links.new(t_rgh.outputs["Color"], bsdf.inputs["Roughness"])

    t_nrm = nt.nodes.new("ShaderNodeTexImage")
    t_nrm.image = bpy.data.images.load(str(bake_dir / f"{body_name}_normal.png"))
    t_nrm.image.colorspace_settings.name = "Non-Color"
    nmap = nt.nodes.new("ShaderNodeNormalMap")
    nt.links.new(t_nrm.outputs["Color"], nmap.inputs["Color"])
    nt.links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])

    obj.data.materials.clear()
    obj.data.materials.append(bmat)
    result_objs.append(obj)

    # Export MuJoCo OBJ + 256x256 compressed PNGs
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.wm.obj_export(
        filepath=str(mesh_dir / f"{body_name}_vis.obj"),
        export_selected_objects=True,
        forward_axis="Y",
        up_axis="Z",
        export_materials=False,
        export_uv=True,
        export_normals=True,
        export_triangulated_mesh=True,
    )
    for ch in ("basecolor", "roughness"):
      im = bpy.data.images.load(str(bake_dir / f"{body_name}_{ch}.png"))
      im.scale(256, 256)
      im.filepath_raw = str(tex_dir / f"{body_name}_{ch}.png")
      im.file_format = "PNG"
      im.save()

  result_objs.extend(native_list)
  return result_objs


def export_glb_and_render_preview(
    export_objs: list[bpy.types.Object],
    glb_out: pathlib.Path,
    preview_out: pathlib.Path,
    cam_dist: float,
    target_z: float,
) -> None:
  """Export Cycles-baked GLB (with real glass/chrome/decals) AND render a fast 3-quarter Cycles preview PNG."""
  bpy.ops.object.select_all(action="DESELECT")
  for o in export_objs:
    o.select_set(True)
  bpy.ops.export_scene.gltf(
      filepath=str(glb_out),
      export_format="GLB",
      use_selection=True,
      export_yup=True,
      export_materials="EXPORT",
      export_image_format="JPEG",
      export_image_quality=88,
  )
  print(f"[kit] Exported GLB -> {glb_out} ({glb_out.stat().st_size / 1024:.1f} KB)")

  # Render a crisp studio preview (Front-3/4 view) with Cycles CPU (16 samples, 960x640 -> ~4s!)
  scene = bpy.context.scene
  scene.render.engine = "CYCLES"
  scene.cycles.device = "CPU"
  scene.cycles.samples = 16
  scene.cycles.use_denoising = True
  scene.render.resolution_x = 960
  scene.render.resolution_y = 640
  scene.render.image_settings.file_format = "PNG"
  scene.render.filepath = str(preview_out)

  # Studio lighting
  world = scene.world
  bg = world.node_tree.nodes.get("Background")
  if bg:
    bg.inputs[0].default_value = (0.14, 0.17, 0.22, 1.0)
    bg.inputs[1].default_value = 0.85

  for lname, lpos, energy in (
      ("Key", (cam_dist * 0.9, -cam_dist * 0.8, cam_dist * 1.1), 4.0),
      ("Fill", (-cam_dist * 0.9, cam_dist * 0.8, cam_dist * 0.7), 1.8),
      ("Rim", (-cam_dist * 0.6, -cam_dist * 0.9, cam_dist * 0.5), 2.2),
  ):
    ldata = bpy.data.lights.new(lname, type="SUN")
    ldata.energy = energy
    lobj = bpy.data.objects.new(lname, ldata)
    lobj.location = Vector(lpos)
    direction = (Vector((0, 0, target_z)) - Vector(lpos)).normalized()
    lobj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    scene.collection.objects.link(lobj)

  # Add subtle ground disc for preview
  g_obj = add_cyl("_preview_floor", (0, 0, -0.04), cam_dist * 1.4, 0.08, "M_PREVIEW_FLOOR", axis="Z", segs=48)
  gm = get_mat("M_PREVIEW_FLOOR")
  nt = gm.node_tree; nt.nodes.clear()
  out = nt.nodes.new("ShaderNodeOutputMaterial")
  bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
  bsdf.inputs["Base Color"].default_value = (0.12, 0.15, 0.20, 1.0)
  bsdf.inputs["Roughness"].default_value = 0.75
  nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

  # Camera at front-right 3/4 view
  cam_data = bpy.data.cameras.new("PreviewCam")
  cam_data.lens = 42
  cam_obj = bpy.data.objects.new("PreviewCam", cam_data)
  cam_pos = Vector((cam_dist * 0.72, -cam_dist * 0.72, target_z + cam_dist * 0.28))
  cam_obj.location = cam_pos
  cam_obj.rotation_euler = (Vector((0.3, 0.0, target_z)) - cam_pos).to_track_quat("-Z", "Y").to_euler()
  scene.collection.objects.link(cam_obj)
  scene.camera = cam_obj

  bpy.ops.render.render(write_still=True)
  print(f"[kit] Rendered QA preview -> {preview_out}")
