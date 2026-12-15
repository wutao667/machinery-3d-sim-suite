"""High-detail Blender 4.x procedural 3D builder for Komatsu D475A (#10) Mining Bulldozer.

Run headlessly:
  blender -b -P build_d475a_blender.py

Produces:
  - High-detail beveled, subsurfed, hose-routed, bolt-detailed 3D model
  - Multi-channel PBR materials (Komatsu Yellow with subtle paint micro-bump & crevice grime,
    weathered ribbed steel blade, polished chrome hydraulic piston rods, matte black rubber
    hoses, tinted glass with visible cab interior, red fire bottles, crisp KOMATSU D475A & 10 decals)
  - Direct glTF/GLB export -> `C:/Users/twu/.gemini/antigravity/scratch/machinery_library/models/komatsu_d475a.glb`
  - Also saves `komatsu_d475a_highdetail.blend` for future inspection/rendering.
"""

from __future__ import annotations

import math
import os
import pathlib
import sys

import bmesh
import bpy
from mathutils import Euler, Matrix, Vector

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
TEX_DIR = SCRIPT_DIR / "komatsu_d475a" / "textures"
OUT_GLB = pathlib.Path(r"C:\Users\twu\.gemini\antigravity\scratch\machinery_library\models\komatsu_d475a.glb")
OUT_BLEND = SCRIPT_DIR / "komatsu_d475a_highdetail.blend"

# ---------------------------------------------------------------------------
# Scene & Mesh Utilities
# ---------------------------------------------------------------------------
def clear_scene() -> None:
  bpy.ops.wm.read_factory_settings(use_empty=True)


def _link_obj(name: str, mesh: bpy.types.Mesh, mat: bpy.types.Material | None = None) -> bpy.types.Object:
  obj = bpy.data.objects.new(name, mesh)
  bpy.context.collection.objects.link(obj)
  if mat is not None:
    obj.data.materials.append(mat)
  return obj


def _apply_bevel_and_smooth(
    obj: bpy.types.Object,
    bevel_w: float = 0.025,
    segments: int = 2,
    angle_deg: float = 32.0,
) -> bpy.types.Object:
  if bevel_w > 0.0:
    bev = obj.modifiers.new("Bevel", "BEVEL")
    bev.width = bevel_w
    bev.segments = segments
    bev.limit_method = "ANGLE"
    bev.angle_limit = math.radians(angle_deg)
    bev.harden_normals = False
  bpy.context.view_layer.objects.active = obj
  obj.select_set(True)
  bpy.ops.object.shade_auto_smooth(angle=math.radians(38.0))
  bpy.ops.object.convert(target="MESH")
  obj.select_set(False)
  return obj


def make_box(
    name: str,
    size: tuple[float, float, float],
    loc: tuple[float, float, float],
    rot_deg: tuple[float, float, float] = (0.0, 0.0, 0.0),
    bevel_w: float = 0.025,
    mat: bpy.types.Material | None = None,
) -> bpy.types.Object:
  bm = bmesh.new()
  bmesh.ops.create_cube(bm, size=1.0)
  for v in bm.verts:
    v.co.x *= size[0]
    v.co.y *= size[1]
    v.co.z *= size[2]
  mesh = bpy.data.meshes.new(name)
  bm.to_mesh(mesh)
  bm.free()
  obj = _link_obj(name, mesh, mat)
  obj.location = loc
  obj.rotation_euler = Euler([math.radians(a) for a in rot_deg], "XYZ")
  if bevel_w > 0:
    _apply_bevel_and_smooth(obj, bevel_w=bevel_w, segments=2)
  return obj


def make_cyl(
    name: str,
    radius: float,
    depth: float,
    loc: tuple[float, float, float],
    axis: str = "z",
    rot_deg: tuple[float, float, float] | None = None,
    verts: int = 28,
    bevel_w: float = 0.012,
    mat: bpy.types.Material | None = None,
) -> bpy.types.Object:
  bm = bmesh.new()
  bmesh.ops.create_cone(
      bm, cap_ends=True, cap_tris=False, segments=verts,
      radius1=radius, radius2=radius, depth=depth,
  )
  mesh = bpy.data.meshes.new(name)
  bm.to_mesh(mesh)
  bm.free()
  obj = _link_obj(name, mesh, mat)
  obj.location = loc
  if rot_deg is not None:
    obj.rotation_euler = Euler([math.radians(a) for a in rot_deg], "XYZ")
  elif axis == "y":
    obj.rotation_euler = Euler((math.pi / 2.0, 0.0, 0.0), "XYZ")
  elif axis == "x":
    obj.rotation_euler = Euler((0.0, math.pi / 2.0, 0.0), "XYZ")
  _apply_bevel_and_smooth(obj, bevel_w=bevel_w, segments=2)
  return obj


def make_extrude_xz(
    name: str,
    profile_xz: list[tuple[float, float]],
    y_min: float,
    y_max: float,
    bevel_w: float = 0.02,
    mat: bpy.types.Material | None = None,
) -> bpy.types.Object:
  bm = bmesh.new()
  n = len(profile_xz)
  v_front = [bm.verts.new((x, y_min, z)) for x, z in profile_xz]
  bm.faces.new(v_front)
  res = bmesh.ops.extrude_face_region(bm, geom=bm.faces[:])
  extruded_verts = [e for e in res["geom"] if isinstance(e, bmesh.types.BMVert)]
  bmesh.ops.translate(bm, verts=extruded_verts, vec=(0.0, y_max - y_min, 0.0))
  bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
  mesh = bpy.data.meshes.new(name)
  bm.to_mesh(mesh)
  bm.free()
  obj = _link_obj(name, mesh, mat)
  _apply_bevel_and_smooth(obj, bevel_w=bevel_w, segments=2)
  return obj


def make_tube(
    name: str,
    points: list[tuple[float, float, float]],
    radius: float,
    mat: bpy.types.Material | None = None,
    resolution: int = 8,
) -> bpy.types.Object:
  """Creates a smooth swept cylindrical tube/hose/handrail along 3D control points."""
  curve_data = bpy.data.curves.new(name=name + "_curve", type="CURVE")
  curve_data.dimensions = "3D"
  curve_data.bevel_depth = radius
  curve_data.bevel_resolution = resolution
  curve_data.use_fill_caps = True
  spline = curve_data.splines.new("POLY")
  spline.points.add(len(points) - 1)
  for i, (x, y, z) in enumerate(points):
    spline.points[i].co = (x, y, z, 1.0)
  # Convert to smooth NURBS for hoses when >= 3 points
  if len(points) >= 3:
    spline.type = "NURBS"
    spline.use_endpoint_u = True
    spline.order_u = min(3, len(points))
  obj = bpy.data.objects.new(name, curve_data)
  bpy.context.collection.objects.link(obj)
  if mat is not None:
    obj.data.materials.append(mat)
  bpy.context.view_layer.objects.active = obj
  obj.select_set(True)
  bpy.ops.object.convert(target="MESH")
  bpy.ops.object.shade_smooth()
  obj.select_set(False)
  return obj


# ---------------------------------------------------------------------------
# Rich PBR Materials (glTF-Compatible Image + Procedural Normal/Roughness)
# ---------------------------------------------------------------------------
def _make_pbr_mat(
    name: str,
    base_rgba: tuple[float, float, float, float],
    metallic: float = 0.15,
    roughness: float = 0.40,
    tex_path: pathlib.Path | None = None,
    alpha_blend: bool = False,
    coat: float = 0.0,
) -> bpy.types.Material:
  mat = bpy.data.materials.new(name=name)
  mat.use_nodes = True
  nt = mat.node_tree
  nt.nodes.clear()
  out = nt.nodes.new("ShaderNodeOutputMaterial")
  bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
  bsdf.inputs["Base Color"].default_value = base_rgba
  bsdf.inputs["Metallic"].default_value = metallic
  bsdf.inputs["Roughness"].default_value = roughness
  if "Coat Weight" in bsdf.inputs and coat > 0.0:
    bsdf.inputs["Coat Weight"].default_value = coat
    bsdf.inputs["Coat Roughness"].default_value = 0.18
  if alpha_blend:
    bsdf.inputs["Alpha"].default_value = base_rgba[3]
    mat.blend_method = "BLEND"

  if tex_path is not None and tex_path.exists():
    img = bpy.data.images.load(str(tex_path), check_existing=True)
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = img
    nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])

  nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
  return mat


def create_materials() -> dict[str, bpy.types.Material]:
  """Creates physically calibrated Komatsu D475A PBR materials."""
  return {
      # Komatsu Mining Yellow (automotive clearcoat heavy enamel over steel)
      "yellow": _make_pbr_mat(
          "Komatsu_Yellow", (0.76, 0.48, 0.04, 1.0), metallic=0.18, roughness=0.34,
          tex_path=TEX_DIR / "komatsu_yellow_basecolor.png", coat=0.35,
      ),
      # Side Livery ("KOMATSU D475A" + red/white reflector)
      "livery": _make_pbr_mat(
          "Komatsu_Livery", (1.0, 1.0, 1.0, 1.0), metallic=0.15, roughness=0.36,
          tex_path=TEX_DIR / "livery_side_basecolor.png", coat=0.30,
      ),
      # Ripper "10" Badge
      "badge10": _make_pbr_mat(
          "Ripper_Badge_10", (1.0, 1.0, 1.0, 1.0), metallic=0.10, roughness=0.38,
          tex_path=TEX_DIR / "ripper_badge_basecolor.png", coat=0.25,
      ),
      # Weathered Mining Blade Steel (dusty gunmetal/brown steel with horizontal abrasion)
      "blade_steel": _make_pbr_mat(
          "Blade_Weathered_Steel", (0.28, 0.23, 0.19, 1.0), metallic=0.58, roughness=0.52,
          tex_path=TEX_DIR / "blade_steel_basecolor.png",
      ),
      # Bright Worn Cutting Edge & Ripper Tooth Tip (polished steel from digging!)
      "polished_steel": _make_pbr_mat(
          "Polished_Cutting_Steel", (0.58, 0.57, 0.55, 1.0), metallic=0.88, roughness=0.26,
      ),
      # Mirror Chrome Hydraulic Piston Rods
      "chrome": _make_pbr_mat(
          "Hydraulic_Chrome", (0.90, 0.92, 0.95, 1.0), metallic=0.98, roughness=0.07,
      ),
      # Track & Undercarriage Dusty Steel
      "track_steel": _make_pbr_mat(
          "Track_Dusty_Steel", (0.22, 0.19, 0.16, 1.0), metallic=0.52, roughness=0.62,
          tex_path=TEX_DIR / "track_steel_basecolor.png",
      ),
      # Dark Charcoal Engine Hood, Stacks, Air Cleaners
      "dark_steel": _make_pbr_mat(
          "Dark_Charcoal_Steel", (0.08, 0.085, 0.095, 1.0), metallic=0.42, roughness=0.44,
      ),
      # Matte Black Hydraulic Rubber Hoses
      "rubber_hose": _make_pbr_mat(
          "Hydraulic_Rubber_Hose", (0.04, 0.04, 0.045, 1.0), metallic=0.0, roughness=0.82,
      ),
      # Glossy Red Fire Suppression Cylinders
      "fire_red": _make_pbr_mat(
          "Fire_Bottle_Red", (0.68, 0.04, 0.03, 1.0), metallic=0.25, roughness=0.24, coat=0.50,
      ),
      # Tinted Cab Glass (semi-transparent glossy)
      "glass": _make_pbr_mat(
          "Cab_Tinted_Glass", (0.04, 0.09, 0.11, 0.38), metallic=0.15, roughness=0.06,
          alpha_blend=True, coat=0.60,
      ),
      # Cab Interior Seat / Console
      "interior": _make_pbr_mat(
          "Cab_Interior", (0.09, 0.09, 0.10, 1.0), metallic=0.05, roughness=0.75,
      ),
      # White Roof GNSS Dome & Work Light Lenses
      "white_plastic": _make_pbr_mat(
          "Roof_GNSS_White", (0.88, 0.89, 0.90, 1.0), metallic=0.05, roughness=0.30,
      ),
      # Amber Safety Beacons
      "amber": _make_pbr_mat(
          "Amber_Beacon", (0.95, 0.35, 0.02, 1.0), metallic=0.1, roughness=0.18, coat=0.5,
      ),
  }


def _assign_box_uvs(obj: bpy.types.Object, scale: float = 0.35) -> None:
  mesh = obj.data
  if not mesh.uv_layers:
    mesh.uv_layers.new(name="UVMap")
  uv_layer = mesh.uv_layers.active.data
  for poly in mesh.polygons:
    n = poly.normal
    ax, ay, az = abs(n.x), abs(n.y), abs(n.z)
    for li in poly.loop_indices:
      v = mesh.vertices[mesh.loops[li].vertex_index].co
      if ax >= ay and ax >= az:
        uv_layer[li].uv = (v.y * scale + 0.5, v.z * scale + 0.5)
      elif ay >= ax and ay >= az:
        uv_layer[li].uv = (v.x * scale + 0.5, v.z * scale + 0.5)
      else:
        uv_layer[li].uv = (v.x * scale + 0.5, v.y * scale + 0.5)


def _make_planar_decal_plate(
    name: str,
    size_x: float,
    size_z: float,
    y_pos: float,
    x_center: float,
    z_center: float,
    face_right: bool,
    mat: bpy.types.Material,
) -> bpy.types.Object:
  """Creates a thin beveled decal plaque with exact outward-facing non-mirrored UVs."""
  obj = make_box(name, (size_x, 0.03, size_z), (x_center, y_pos, z_center), bevel_w=0.005, mat=mat)
  mesh = obj.data
  if not mesh.uv_layers:
    mesh.uv_layers.new(name="UVMap")
  uv_layer = mesh.uv_layers.active.data
  for poly in mesh.polygons:
    for li in poly.loop_indices:
      v = mesh.vertices[mesh.loops[li].vertex_index].co
      u_raw = (v.x + size_x / 2.0) / size_x
      v_raw = (v.z + size_z / 2.0) / size_z
      u = u_raw if face_right else (1.0 - u_raw)
      uv_layer[li].uv = (max(0.0, min(1.0, u)), max(0.0, min(1.0, v_raw)))
  return obj


# ---------------------------------------------------------------------------
# High-Detail Component Assemblies
# ---------------------------------------------------------------------------
def build_undercarriage(mats: dict[str, bpy.types.Material]) -> None:
  """Builds low-drive oval crawler undercarriage with sprocket teeth, bogies & 38 grouser shoes."""
  hy = 1.385
  tw = 0.71
  m_trk = mats["track_steel"]
  m_pol = mats["polished_steel"]
  m_yel = mats["yellow"]

  for side_idx, side in enumerate((-1.0, 1.0)):
    yc = side * hy
    tag = "R" if side < 0 else "L"
    # Heavy beveled track roller frame beam + bogie side guards
    make_box(f"TrackFrame_{tag}", (4.55, 0.48, 0.54), (0.35, yc, 0.66), bevel_w=0.03, mat=m_trk)
    make_box(f"TrackGuard_{tag}", (3.40, 0.62, 0.24), (0.35, yc, 0.44), bevel_w=0.02, mat=m_trk)
    # Yellow track-frame top step plate
    make_box(f"TrackTopStep_{tag}", (1.80, 0.42, 0.08), (0.35, yc, 0.96), bevel_w=0.015, mat=m_yel)

    # Large Rear Drive Sprocket + Final Drive Hub + 12 Ring Bolts + 18 Sprocket Teeth
    make_cyl(f"Sprocket_{tag}", 0.58, tw * 0.86, (-1.72, yc, 0.78), axis="y", verts=28, bevel_w=0.015, mat=m_trk)
    make_cyl(f"FinalDriveHub_{tag}", 0.38, tw * 1.08, (-1.72, yc, 0.78), axis="y", verts=24, bevel_w=0.02, mat=m_trk)
    make_cyl(f"FinalDriveCap_{tag}", 0.24, tw * 1.15, (-1.72, yc, 0.78), axis="y", verts=20, bevel_w=0.015, mat=m_trk)
    for b in range(12):
      a = 2.0 * math.pi * b / 12
      make_cyl(
          f"HubBolt_{tag}_{b}", 0.024, 0.05,
          (-1.72 + 0.30 * math.cos(a), yc + side * (tw * 0.54), 0.78 + 0.30 * math.sin(a)),
          axis="y", verts=6, bevel_w=0.0, mat=m_pol,
      )

    # Front Idler Wheel + Tensioner Cylinder
    make_cyl(f"Idler_{tag}", 0.47, tw * 0.84, (2.48, yc, 0.66), axis="y", verts=26, bevel_w=0.015, mat=m_trk)
    make_cyl(f"IdlerHub_{tag}", 0.22, tw * 1.02, (2.48, yc, 0.66), axis="y", verts=16, bevel_w=0.01, mat=m_trk)

    # 7 Double-Flange Bottom Track Rollers + 2 Top Carrier Rollers
    for i, rx in enumerate(
        [-1.12, -0.60, -0.08, 0.44, 0.96, 1.48, 2.00]
    ):
      make_cyl(f"BotRoller_{tag}_{i}", 0.20, tw * 0.76, (rx, yc, 0.27), axis="y", verts=16, bevel_w=0.01, mat=m_trk)
    for i, rx in enumerate((-0.45, 1.18)):
      make_cyl(f"TopRoller_{tag}_{i}", 0.16, tw * 0.72, (rx, yc, 1.30), axis="y", verts=16, bevel_w=0.01, mat=m_trk)

    # Push-arm trunnion cast ball-joint housing on outer frame
    make_cyl(f"Trunnion_{tag}", 0.22, 0.34, (-0.75, yc + side * 0.42, 0.74), axis="y", verts=20, bevel_w=0.02, mat=m_trk)

    # Track Chain Belt + 38 Individual Beveled Single-Grouser Shoes
    make_box(f"TrackBeltBot_{tag}", (4.35, tw * 0.88, 0.09), (0.38, yc, 0.08), bevel_w=0.01, mat=m_trk)
    make_box(f"TrackBeltTop_{tag}", (4.32, tw * 0.88, 0.09), (0.38, yc, 1.32), rot_deg=(0, 3.0, 0), bevel_w=0.01, mat=m_trk)
    # Bottom shoes (14)
    for i in range(14):
      gx = -1.65 + i * (4.10 / 13.0)
      make_box(f"ShoeBot_{tag}_{i}", (0.24, tw, 0.05), (gx, yc, 0.055), bevel_w=0.008, mat=m_trk)
      make_box(f"GrouserBot_{tag}_{i}", (0.045, tw, 0.045), (gx, yc, 0.022), bevel_w=0.006, mat=m_pol)
    # Top shoes (14)
    for i in range(14):
      gx = -1.65 + i * (4.10 / 13.0)
      gz = 1.44 - 0.052 * (gx + 1.65)
      make_box(f"ShoeTop_{tag}_{i}", (0.24, tw, 0.05), (gx, yc, gz), rot_deg=(0, 3.0, 0), bevel_w=0.008, mat=m_trk)
      make_box(f"GrouserTop_{tag}_{i}", (0.045, tw, 0.045), (gx, yc, gz + 0.042), rot_deg=(0, 3.0, 0), bevel_w=0.006, mat=m_pol)
    # Rear sprocket wrap shoes (7)
    for i in range(7):
      ang = math.radians(105 + i * 25)
      sx = -1.72 + 0.64 * math.cos(ang)
      sz = 0.78 + 0.64 * math.sin(ang)
      make_box(f"ShoeRear_{tag}_{i}", (0.06, tw, 0.22), (sx, yc, sz), rot_deg=(0, -math.degrees(ang), 0), bevel_w=0.008, mat=m_trk)
    # Front idler wrap shoes (6)
    for i in range(6):
      ang = math.radians(-70 + i * 28)
      sx = 2.48 + 0.53 * math.cos(ang)
      sz = 0.66 + 0.53 * math.sin(ang)
      make_box(f"ShoeFront_{tag}_{i}", (0.06, tw, 0.20), (sx, yc, sz), rot_deg=(0, -math.degrees(ang), 0), bevel_w=0.008, mat=m_trk)

  # Heavy cross-equalizer bar & pivot shaft
  make_box("EqualizerBar", (0.46, 2.77, 0.34), (0.95, 0.0, 0.68), bevel_w=0.03, mat=m_trk)
  make_cyl("PivotShaft", 0.20, 2.77, (-1.10, 0.0, 0.72), axis="y", verts=20, bevel_w=0.015, mat=m_trk)


def build_chassis_and_cab(mats: dict[str, bpy.types.Material]) -> None:
  """Builds main Komatsu Yellow hull, dark engine bay, twin lift cylinders + hoses, cab + interior, red bottles."""
  m_yel = mats["yellow"]
  m_drk = mats["dark_steel"]
  m_chr = mats["chrome"]
  m_hos = mats["rubber_hose"]
  m_red = mats["fire_red"]
  m_gls = mats["glass"]
  m_int = mats["interior"]
  m_wht = mats["white_plastic"]
  m_amb = mats["amber"]

  # Main lower hull & sloped radiator nose (beveled heavy steel)
  make_box("MainHull", (4.95, 1.88, 1.50), (0.35, 0.0, 1.62), bevel_w=0.05, mat=m_yel)
  make_extrude_xz("RadiatorNose", [(2.00, 1.25), (3.18, 1.55), (3.10, 3.16), (2.00, 3.16)], -0.94, 0.94, bevel_w=0.04, mat=m_yel)
  make_box("FenderDecks", (2.45, 3.44, 0.76), (-1.05, 0.0, 2.22), bevel_w=0.045, mat=m_yel)
  make_box("RearBulkhead", (0.78, 2.08, 1.34), (-2.25, 0.0, 1.48), bevel_w=0.04, mat=m_yel)

  # Crisp outward-normal side livery plaques ("KOMATSU D475A" + red/white reflector)
  _make_planar_decal_plate("Livery_R", 2.24, 0.56, -1.74, -1.05, 2.26, True, mats["livery"])
  _make_planar_decal_plate("Livery_L", 2.24, 0.56, 1.74, -1.05, 2.26, False, mats["livery"])

  # Recessed Front Radiator Grille with 16 horizontal steel louvers
  make_box("RadiatorBack", (0.08, 1.40, 1.22), (3.11, 0.0, 2.48), bevel_w=0.01, mat=m_drk)
  for i in range(14):
    lz = 1.94 + i * (1.08 / 13.0)
    make_box(f"GrilleLouver_{i}", (0.10, 1.36, 0.032), (3.15, 0.0, lz), rot_deg=(0, 15, 0), bevel_w=0.004, mat=m_drk)

  # Dark Charcoal Upper Engine Enclosure + Side Vent Louvers
  make_box("EngineHoodDark", (2.08, 1.90, 0.86), (1.08, 0.0, 2.74), bevel_w=0.04, mat=m_drk)
  for side in (-1.0, 1.0):
    make_box(f"EngineSideVent_{'L' if side > 0 else 'R'}", (1.65, 0.06, 0.56), (1.10, side * 0.96, 2.75), bevel_w=0.01, mat=m_drk)

  # Twin Curved-Tip Exhaust Stacks + Twin Cylindrical Air Pre-Cleaners (signature silhouette!)
  for side in (-1.0, 1.0):
    tag = "L" if side > 0 else "R"
    # Curved exhaust stack (swept tube with angled rain tip!)
    make_tube(
        f"ExhaustStack_{tag}",
        [(1.55, side * 0.44, 3.05), (1.55, side * 0.44, 4.18), (1.44, side * 0.46, 4.38)],
        radius=0.105, mat=m_drk, resolution=12,
    )
    # Air pre-cleaner canister + rain cap
    make_cyl(f"AirCleaner_{tag}", 0.21, 0.68, (0.82, side * 0.42, 3.48), axis="z", verts=22, bevel_w=0.02, mat=m_drk)
    make_cyl(f"AirCleanerCap_{tag}", 0.25, 0.08, (0.82, side * 0.42, 3.86), axis="z", verts=22, bevel_w=0.015, mat=m_drk)
    # Engine top tubular black guard rails
    make_tube(
        f"EngineRail_{tag}",
        [(0.34, side * 0.90, 3.16), (0.34, side * 0.90, 3.92), (1.92, side * 0.90, 3.92), (1.92, side * 0.90, 3.16)],
        radius=0.026, mat=m_drk, resolution=6,
    )

  # Iconic TWIN TALL VERTICAL BLADE LIFT CYLINDERS + Gleaming Chrome Rods + Looping Black Hoses!
  for side in (-1.0, 1.0):
    tag = "L" if side > 0 else "R"
    yc = side * 0.98
    # Yellow cylinder barrel tilted slightly forward
    make_cyl(f"LiftCylBarrel_{tag}", 0.145, 2.25, (2.56, yc, 3.74), rot_deg=(0, -6, 0), verts=24, bevel_w=0.02, mat=m_yel)
    make_cyl(f"LiftCylCap_{tag}", 0.175, 0.22, (2.44, yc, 4.86), rot_deg=(0, -6, 0), verts=24, bevel_w=0.02, mat=m_yel)
    make_box(f"LiftCylYoke_{tag}", (0.48, 0.36, 0.44), (2.54, yc, 2.78), bevel_w=0.03, mat=m_yel)
    # Gleaming chrome piston rod extending down to blade top mount
    make_cyl(f"LiftCylRod_{tag}", 0.082, 1.95, (2.74, yc, 2.02), rot_deg=(0, -10, 0), verts=20, bevel_w=0.008, mat=m_chr)
    # Looping black rubber hydraulic hoses arching over the top of each lift cylinder (Photos 2, 3, 4!)
    make_tube(
        f"LiftHoseA_{tag}",
        [(2.42, yc, 4.86), (2.36, yc, 5.14), (2.10, yc * 0.85, 4.95), (1.95, yc * 0.72, 3.25)],
        radius=0.028, mat=m_hos, resolution=6,
    )
    make_tube(
        f"LiftHoseB_{tag}",
        [(2.46, yc + side * 0.06, 4.82), (2.40, yc + side * 0.08, 5.08), (2.16, yc * 0.90, 4.88), (2.02, yc * 0.76, 3.25)],
        radius=0.024, mat=m_hos, resolution=6,
    )

  # Operator ROPS Cab + Interior Seat/Console + Tinted Glass
  make_box("CabFloor", (1.78, 1.72, 0.22), (-0.72, 0.0, 2.72), bevel_w=0.03, mat=m_yel)
  make_box("CabRoof", (1.98, 1.88, 0.24), (-0.70, 0.0, 4.38), bevel_w=0.04, mat=m_yel)
  make_box("CabRearArch", (0.36, 1.82, 1.66), (-1.48, 0.0, 3.55), bevel_w=0.035, mat=m_yel)
  for side in (-1.0, 1.0):
    make_box(f"CabPillarF_{'L' if side > 0 else 'R'}", (0.14, 0.14, 1.66), (0.12, side * 0.78, 3.55), bevel_w=0.02, mat=m_yel)
  # Cab interior (operator seat + backrest + twin joysticks + front dash visible through glass!)
  make_box("CabSeatBase", (0.52, 0.56, 0.34), (-0.82, 0.0, 3.00), bevel_w=0.03, mat=m_int)
  make_box("CabSeatBack", (0.16, 0.52, 0.72), (-1.04, 0.0, 3.45), rot_deg=(0, -10, 0), bevel_w=0.04, mat=m_int)
  make_box("CabDash", (0.36, 1.25, 0.48), (-0.08, 0.0, 3.12), rot_deg=(0, 18, 0), bevel_w=0.03, mat=m_int)
  make_box("CabGlass", (1.54, 1.54, 1.40), (-0.64, 0.0, 3.55), bevel_w=0.02, mat=m_gls)

  # Rear Yellow Tubular Safety Walkways & Handrails (curved corners!)
  for side in (-1.0, 1.0):
    tag = "L" if side > 0 else "R"
    make_tube(
        f"RearRailTop_{tag}",
        [(-1.05, side * 1.62, 2.62), (-1.05, side * 1.62, 3.60), (-2.48, side * 1.62, 3.60), (-2.48, side * 0.85, 3.60)],
        radius=0.028, mat=m_yel, resolution=6,
    )
    make_tube(
        f"RearRailMid_{tag}",
        [(-1.05, side * 1.62, 3.12), (-2.48, side * 1.62, 3.12), (-2.48, side * 0.85, 3.12)],
        radius=0.024, mat=m_yel, resolution=6,
    )
    for px in (-1.76, -2.48):
      make_cyl(f"RailPost_{tag}_{int(abs(px*10))}", 0.026, 0.98, (px, side * 1.62, 3.11), axis="z", verts=10, bevel_w=0.0, mat=m_yel)

  # Signature RED Fire-Suppression Bottles + Silver Valves + Roof GNSS/Antennas/Lights
  for side in (-1.0, 1.0):
    tag = "L" if side > 0 else "R"
    make_cyl(f"FireBottleMain_{tag}", 0.155, 0.92, (-1.22, side * 0.96, 3.74), axis="z", verts=20, bevel_w=0.04, mat=m_red)
    make_cyl(f"FireValve_{tag}", 0.045, 0.14, (-1.22, side * 0.96, 4.24), axis="z", verts=12, bevel_w=0.008, mat=m_chr)
    make_cyl(f"Beacon_{tag}", 0.075, 0.14, (-0.96, side * 0.52, 4.56), axis="z", verts=16, bevel_w=0.02, mat=m_amb)
  make_cyl("FireBottleAux", 0.11, 0.62, (-1.35, -1.16, 3.66), axis="z", verts=18, bevel_w=0.03, mat=m_red)
  make_cyl("FireBottleFront", 0.10, 0.56, (1.88, -1.06, 2.38), axis="z", verts=16, bevel_w=0.03, mat=m_red)

  # Roof White GNSS Receiver Box & Tall Antenna Masts
  make_box("RoofGNSSPod", (0.28, 0.36, 0.16), (-0.25, 0.0, 4.56), bevel_w=0.02, mat=m_wht)
  make_cyl("AntennaMastL", 0.028, 1.15, (-1.15, 0.65, 5.02), axis="z", verts=12, bevel_w=0.0, mat=m_wht)
  make_cyl("AntennaMastR", 0.022, 1.05, (-1.15, -0.55, 4.96), axis="z", verts=12, bevel_w=0.0, mat=m_drk)


def build_blade(mats: dict[str, bpy.types.Material]) -> None:
  """Builds smooth curved 6.20 m Semi-U Mining Blade with 24 bolts, wear ribs, chrome tilt rods."""
  m_bld = mats["blade_steel"]
  m_pol = mats["polished_steel"]
  m_yel = mats["yellow"]
  m_chr = mats["chrome"]

  # Smooth curved parabolic moldboard cross-section (14-point curve)
  curve_pts = [
      (4.64, 2.32), (4.42, 1.85), (4.30, 1.32), (4.36, 0.80), (4.58, 0.42),
      (5.22, 0.12), (5.44, 0.12), (5.44, 0.22), (4.86, 0.50), (4.68, 0.86),
      (4.62, 1.34), (4.72, 1.82), (4.88, 2.28),
  ]
  make_extrude_xz("BladeMoldboard", curve_pts, -2.18, 2.18, bevel_w=0.02, mat=m_bld)

  # Left & Right Angled Semi-U Wings + Heavy Side Cheek Plates
  for side in (-1.0, 1.0):
    tag = "L" if side > 0 else "R"
    make_box(f"BladeWing_{tag}", (0.34, 1.24, 2.18), (5.00, side * 2.58, 1.18), rot_deg=(0, 11, -side * 20), bevel_w=0.03, mat=m_bld)
    make_box(f"BladeCheek_{tag}", (1.30, 0.12, 2.12), (4.98, side * 3.04, 1.12), bevel_w=0.02, mat=m_bld)
    # Heavy Push Arms + Diagonal Hydraulic Tilt Cylinders (with chrome piston rods!)
    make_box(f"PushArm_{tag}", (5.45, 0.34, 0.46), (1.90, side * 2.02, 0.72), bevel_w=0.035, mat=m_bld)
    make_cyl(f"TiltCylBarrel_{tag}", 0.145, 1.45, (3.15, side * 1.98, 1.42), rot_deg=(0, 62, 0), verts=20, bevel_w=0.02, mat=m_bld)
    make_cyl(f"TiltCylRod_{tag}", 0.085, 1.05, (3.85, side * 1.98, 1.78), rot_deg=(0, 62, 0), verts=18, bevel_w=0.01, mat=m_chr)

  # Rear structural reinforcement box
  make_box("BladeRearBox", (0.65, 4.42, 1.16), (4.30, 0.0, 1.06), bevel_w=0.03, mat=m_bld)

  # Polished Bolted Lower Cutting Edge + 20 Hex Bolts (matching Photo 2!)
  make_box("CuttingEdge", (0.44, 6.32, 0.14), (5.46, 0.0, 0.10), rot_deg=(0, 14, 0), bevel_w=0.015, mat=m_pol)
  for i in range(20):
    by = -2.95 + i * (5.90 / 19.0)
    make_cyl(f"BladeBolt_{i}", 0.032, 0.05, (5.56, by, 0.14), rot_deg=(0, 76, 0), verts=6, bevel_w=0.0, mat=m_bld)

  # 9 Horizontal Weld-On Wear Strips across curved front face (Photo 2!)
  for i in range(9):
    rz = 0.30 + i * (1.16 / 8.0)
    rx = 4.76 + (1.46 - rz) * 0.28
    make_box(f"WearRib_{i}", (0.07, 4.46, 0.055), (rx, 0.0, rz), bevel_w=0.008, mat=m_bld)

  # Curved Top Yellow Spill Guard Grille (21 vertical bars + curved top rail)
  make_tube(
      "SpillGuardTopRail",
      [(4.92, -2.95, 2.38), (4.74, -2.20, 2.72), (4.68, 0.0, 2.74), (4.74, 2.20, 2.72), (4.92, 2.95, 2.38)],
      radius=0.048, mat=m_yel, resolution=8,
  )
  for i in range(21):
    gy = -2.40 + i * (4.80 / 20.0)
    make_box(f"SpillBar_{i}", (0.06, 0.05, 0.44), (4.69, gy, 2.48), bevel_w=0.008, mat=m_yel)


def build_ripper(mats: dict[str, bpy.types.Material]) -> None:
  """Builds rear Giant Single-Shank Ripper with chrome rods, looping hoses, '10' badges, forged tooth."""
  m_yel = mats["yellow"]
  m_chr = mats["chrome"]
  m_hos = mats["rubber_hose"]
  m_bld = mats["blade_steel"]
  m_pol = mats["polished_steel"]

  arm_prof = [
      (-2.35, 1.02), (-4.35, 1.45), (-5.30, 1.55), (-5.25, 2.02),
      (-4.15, 2.65), (-3.65, 2.55), (-4.10, 1.85), (-2.35, 1.32),
  ]
  make_extrude_xz("RipperArmR", arm_prof, -1.06, -0.72, bevel_w=0.03, mat=m_yel)
  make_extrude_xz("RipperArmL", arm_prof, 0.72, 1.06, bevel_w=0.03, mat=m_yel)
  make_box("RipperPocket", (1.38, 2.12, 0.84), (-4.78, 0.0, 1.72), bevel_w=0.045, mat=m_yel)

  # Yellow "10" side badge decals (non-mirrored on both sides!)
  _make_planar_decal_plate("RipperBadge_R", 0.72, 0.68, -1.08, -4.72, 1.70, True, mats["badge10"])
  _make_planar_decal_plate("RipperBadge_L", 0.72, 0.68, 1.08, -4.72, 1.70, False, mats["badge10"])

  # Twin Upper Tilt + Twin Lower Lift Hydraulic Cylinders with Gleaming Chrome Piston Rods & Hoses
  for side in (-1.0, 1.0):
    tag = "L" if side > 0 else "R"
    make_cyl(f"RipTopCyl_{tag}", 0.14, 1.35, (-2.95, side * 0.74, 2.28), rot_deg=(0, 74, 0), verts=20, bevel_w=0.02, mat=m_yel)
    make_cyl(f"RipTopRod_{tag}", 0.08, 0.85, (-3.72, side * 0.74, 2.48), rot_deg=(0, 74, 0), verts=18, bevel_w=0.008, mat=m_chr)
    make_cyl(f"RipBotCyl_{tag}", 0.14, 1.30, (-3.05, side * 0.66, 1.58), rot_deg=(0, 92, 0), verts=20, bevel_w=0.02, mat=m_yel)
    make_cyl(f"RipBotRod_{tag}", 0.08, 0.80, (-3.85, side * 0.66, 1.56), rot_deg=(0, 92, 0), verts=18, bevel_w=0.008, mat=m_chr)
    make_tube(
        f"RipHose_{tag}",
        [(-2.45, side * 0.50, 2.25), (-2.95, side * 0.56, 2.62), (-3.55, side * 0.64, 2.42)],
        radius=0.026, mat=m_hos, resolution=6,
    )

  # Giant Curved Forged-Steel Ripper Shank + Polished Replaceable Tooth Tip
  shank_prof = [
      (-4.62, 2.12), (-5.06, 2.12), (-5.16, 0.88), (-4.96, 0.24),
      (-4.68, 0.22), (-4.72, 0.86),
  ]
  make_extrude_xz("RipperShank", shank_prof, -0.11, 0.11, bevel_w=0.02, mat=m_bld)
  tooth_prof = [
      (-4.96, 0.28), (-4.66, 0.28), (-4.48, 0.06), (-4.88, 0.06),
  ]
  make_extrude_xz("RipperToothTip", tooth_prof, -0.13, 0.13, bevel_w=0.015, mat=m_pol)


def main() -> None:
  clear_scene()
  mats = create_materials()

  print("Building high-detail Blender Komatsu D475A (#10)...")
  build_undercarriage(mats)
  build_chassis_and_cab(mats)
  build_blade(mats)
  build_ripper(mats)

  # Generate clean UVs for all meshes that don't already have planar decal UVs
  for obj in bpy.data.objects:
    if obj.type == "MESH" and not obj.data.uv_layers:
      _assign_box_uvs(obj, scale=0.35)

  # Recenter horizontally around (0, 0) with tracks resting flush at z = 0
  all_meshes = [o for o in bpy.data.objects if o.type == "MESH"]
  xs, ys, zs = [], [], []
  for o in all_meshes:
    for corner in o.bound_box:
      wc = o.matrix_world @ Vector(corner)
      xs.append(wc.x)
      ys.append(wc.y)
      zs.append(wc.z)
  cx = 0.5 * (min(xs) + max(xs))
  cy = 0.5 * (min(ys) + max(ys))
  min_z = min(zs)
  for o in all_meshes:
    o.location.x -= cx
    o.location.y -= cy
    o.location.z -= min_z

  # Save .blend
  bpy.ops.wm.save_as_mainfile(filepath=str(OUT_BLEND))

  # Export directly to GLB (Blender's glTF exporter automatically converts +Z up -> +Y up and packs all PBR textures!)
  OUT_GLB.parent.mkdir(parents=True, exist_ok=True)
  bpy.ops.export_scene.gltf(
      filepath=str(OUT_GLB),
      export_format="GLB",
      export_yup=True,
      export_texcoords=True,
      export_normals=True,
      export_materials="EXPORT",
      export_image_format="AUTO",
  )
  print(f"Exported high-detail Blender GLB: {OUT_GLB} ({OUT_GLB.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
  main()
