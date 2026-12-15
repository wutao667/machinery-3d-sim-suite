"""Blender 5.3.1 High-Detail Builder + Cycles PBR Baker + MuJoCo SimReady Exporter
for the 300-Ton Electric-Drive Mining Haul Truck (#101).

Dual output:
  1. High-detail Cycles-baked GLB -> ../../docs/models/haul_truck_101.glb
  2. Pure SimReady MuJoCo MJCF   -> ./model.xml + meshes/*.obj + textures/*.png
"""

from __future__ import annotations

import math
import os
import pathlib
import sys
import time

import bpy
import bmesh
from mathutils import Euler, Matrix, Vector

ASSET_DIR = pathlib.Path(__file__).resolve().parent
REPO_ROOT = ASSET_DIR.parent.parent
GLB_OUT = REPO_ROOT / "docs" / "models" / "haul_truck_101.glb"
MESH_DIR = ASSET_DIR / "meshes"
TEX_DIR = ASSET_DIR / "textures"
BAKE_DIR = ASSET_DIR / "baked_pbr"
MESH_DIR.mkdir(parents=True, exist_ok=True)
TEX_DIR.mkdir(parents=True, exist_ok=True)
BAKE_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Scene & Geometry Helpers
# ---------------------------------------------------------------------------
def clear_scene() -> None:
  bpy.ops.wm.read_factory_settings(use_empty=True)


def make_mat_placeholder(name: str) -> bpy.types.Material:
  mat = bpy.data.materials.get(name) or bpy.data.materials.new(name)
  mat.use_nodes = True
  return mat


def add_box(name: str, center, size, mat_name: str, rot=(0, 0, 0), bevel: float = 0.025, col=None):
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
  obj.data.materials.append(make_mat_placeholder(mat_name))
  (col or bpy.context.scene.collection).objects.link(obj)
  return obj


def add_cyl(name: str, center, radius: float, length: float, mat_name: str, axis="Z", segs: int = 24, bevel: float = 0.0, col=None):
  mesh = bpy.data.meshes.new(name)
  bm = bmesh.new()
  bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=segs, radius1=radius, radius2=radius, depth=length)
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
  obj.data.materials.append(make_mat_placeholder(mat_name))
  (col or bpy.context.scene.collection).objects.link(obj)
  return obj


def add_tube(name: str, p0, p1, radius: float, mat_name: str, segs: int = 10, col=None):
  v0, v1 = Vector(p0), Vector(p1)
  dv = v1 - v0
  L = dv.length
  if L < 1e-4:
    return None
  mid = (v0 + v1) * 0.5
  mesh = bpy.data.meshes.new(name)
  bm = bmesh.new()
  bmesh.ops.create_cone(bm, cap_ends=True, segments=segs, radius1=radius, radius2=radius, depth=L)
  bm.to_mesh(mesh)
  bm.free()
  obj = bpy.data.objects.new(name, mesh)
  obj.location = mid
  obj.rotation_mode = "QUATERNION"
  obj.rotation_quaternion = Vector((0, 0, 1)).rotation_difference(dv.normalized())
  obj.data.materials.append(make_mat_placeholder(mat_name))
  (col or bpy.context.scene.collection).objects.link(obj)
  return obj


def add_extruded_poly(name: str, xz_pts: list[tuple[float, float]], y_center: float, width_y: float, mat_name: str, bevel: float = 0.03, col=None):
  """Extrude a 2D polygon in the XZ plane along Y."""
  mesh = bpy.data.meshes.new(name)
  bm = bmesh.new()
  y0 = y_center - width_y * 0.5
  y1 = y_center + width_y * 0.5
  v_front = [bm.verts.new((x, y0, z)) for (x, z) in xz_pts]
  v_back = [bm.verts.new((x, y1, z)) for (x, z) in xz_pts]
  bm.faces.new(v_front)
  bm.faces.new(list(reversed(v_back)))
  n = len(xz_pts)
  for i in range(n):
    j = (i + 1) % n
    bm.faces.new([v_front[i], v_front[j], v_back[j], v_back[i]])
  bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
  if bevel > 0.0:
    bmesh.ops.bevel(bm, geom=bm.edges[:], offset=bevel, segments=1, affect="EDGES", clamp_overlap=True)
  bm.to_mesh(mesh)
  bm.free()
  obj = bpy.data.objects.new(name, mesh)
  obj.data.materials.append(make_mat_placeholder(mat_name))
  (col or bpy.context.scene.collection).objects.link(obj)
  return obj


def build_giant_tire(prefix: str, center, radius: float, width: float, is_rear: bool, col):
  """Build a detailed 53/80R63 mining haul truck tire with deep chevron lugs & planetary hub."""
  cx, cy, cz = center
  # Main tire carcass
  add_cyl(f"{prefix}_carcass", (cx, cy, cz), radius * 0.96, width * 0.96, "M_TIRE", axis="Y", segs=32, bevel=0.08, col=col)
  # Sidewall shoulders
  for s in (-1, 1):
    add_cyl(f"{prefix}_sw_{s}", (cx, cy + s * width * 0.44, cz), radius * 0.88, width * 0.14, "M_TIRE", axis="Y", segs=28, col=col)
  # 28 heavy rock-lug treads around circumference
  n_lugs = 28
  for i in range(n_lugs):
    ang = 2.0 * math.pi * i / n_lugs
    lx = cx + math.cos(ang) * (radius * 0.965)
    lz = cz + math.sin(ang) * (radius * 0.965)
    for half in (-1, 1):
      add_box(
          f"{prefix}_lug_{i}_{half}",
          (lx, cy + half * width * 0.24, lz),
          (0.24, width * 0.42, 0.11),
          "M_TIRE",
          rot=(half * 0.18, -ang + math.pi / 2, 0.0),
          bevel=0.015,
          col=col,
      )
  # Wheel rim & dusty ochre hub
  rim_r = radius * 0.52
  add_cyl(f"{prefix}_rim", (cx, cy, cz), rim_r, width * 0.88, "M_DUST_STEEL", axis="Y", segs=28, col=col)
  add_cyl(f"{prefix}_rim_lip", (cx, cy + (width * 0.43 if cy > 0 else -width * 0.43), cz), rim_r * 0.92, 0.12, "M_GREEN_BODY", axis="Y", segs=28, col=col)
  hub_side = 1.0 if cy > 0 else -1.0
  # Planetary / electric wheel motor hub
  add_cyl(f"{prefix}_hub", (cx, cy + hub_side * width * 0.42, cz), rim_r * 0.56, 0.28, "M_DUST_STEEL", axis="Y", segs=20, col=col)
  n_bolts = 14 if is_rear else 12
  for b in range(n_bolts):
    ang = 2.0 * math.pi * b / n_bolts
    bx = cx + math.cos(ang) * (rim_r * 0.42)
    bz = cz + math.sin(ang) * (rim_r * 0.42)
    if is_rear:
      # Radial cooling fins on rear electric wheel motor hub
      add_box(f"{prefix}_fin_{b}", (bx, cy + hub_side * width * 0.52, bz), (0.28, 0.08, 0.06), "M_DARK_STEEL", rot=(0, -ang, 0), bevel=0.008, col=col)
    else:
      add_cyl(f"{prefix}_bolt_{b}", (bx, cy + hub_side * width * 0.54, bz), 0.045, 0.08, "M_DARK_STEEL", axis="Y", segs=8, col=col)


# ---------------------------------------------------------------------------
# Main Truck Geometry Construction (15.6 m L x 8.4 m W x 7.4 m H)
# Coordinate frame: +X = Forward, +Y = Left, +Z = Up, ground at Z = 0
# ---------------------------------------------------------------------------
def build_haul_truck_101() -> dict[str, bpy.types.Collection]:
  clear_scene()
  col_chassis = bpy.data.collections.new("chassis")
  col_bed = bpy.data.collections.new("dump_bed")
  col_wheels = bpy.data.collections.new("wheels")
  for c in (col_chassis, col_bed, col_wheels):
    bpy.context.scene.collection.children.link(c)

  # --- 1. Six Giant 53/80R63 Tires (R = 1.88 m, W = 1.22 m) ---
  R_TIRE = 1.88
  W_TIRE = 1.22
  X_FRONT = 3.25
  X_REAR = -3.35
  # Front single tires
  build_giant_tire("tire_fl", (X_FRONT, 3.05, R_TIRE), R_TIRE, W_TIRE, False, col_wheels)
  build_giant_tire("tire_fr", (X_FRONT, -3.05, R_TIRE), R_TIRE, W_TIRE, False, col_wheels)
  # Rear dual tires (4 tires!)
  build_giant_tire("tire_rlo", (X_REAR, 3.45, R_TIRE), R_TIRE, W_TIRE, True, col_wheels)
  build_giant_tire("tire_rli", (X_REAR, 2.02, R_TIRE), R_TIRE, W_TIRE, True, col_wheels)
  build_giant_tire("tire_rri", (X_REAR, -2.02, R_TIRE), R_TIRE, W_TIRE, True, col_wheels)
  build_giant_tire("tire_rro", (X_REAR, -3.45, R_TIRE), R_TIRE, W_TIRE, True, col_wheels)

  # --- 2. Heavy Box-Section Chassis Frame, Axles & Rear Differential ---
  for sy in (-1.10, 1.10):
    add_box(f"frame_rail_{sy}", (0.3, sy, 2.35), (10.6, 0.45, 0.72), "M_DARK_STEEL", bevel=0.03, col=col_chassis)
  # Rear axle housing + central electric drive cooling box (matching rear photo!)
  add_cyl("rear_axle_tube", (X_REAR, 0.0, R_TIRE), 0.78, 3.3, "M_DUST_STEEL", axis="Y", segs=20, col=col_chassis)
  add_box("rear_diff_box", (X_REAR - 0.55, 0.0, R_TIRE + 0.15), (1.35, 1.85, 1.75), "M_DUST_STEEL", bevel=0.05, col=col_chassis)
  add_box("rear_diff_louver", (X_REAR - 1.24, 0.0, R_TIRE - 0.25), (0.08, 0.65, 0.65), "M_DARK_STEEL", bevel=0.01, col=col_chassis)
  # Rear taillights bar on differential housing
  add_box("rear_light_bar", (X_REAR - 1.24, 0.0, R_TIRE + 0.42), (0.10, 1.30, 0.22), "M_RED_ACCENT", bevel=0.015, col=col_chassis)
  # Twin rear suspension struts
  for sy in (-1.15, 1.15):
    add_cyl(f"rear_strut_{sy}", (X_REAR - 0.35, sy, 2.55), 0.22, 1.75, "M_DUST_STEEL", axis="Z", segs=16, col=col_chassis)
    add_cyl(f"rear_strut_rod_{sy}", (X_REAR - 0.35, sy, 1.85), 0.14, 0.85, "M_CHROME", axis="Z", segs=14, col=col_chassis)
  # Front axle + suspension struts
  add_box("front_axle_beam", (X_FRONT, 0.0, R_TIRE), (0.85, 4.6, 0.75), "M_DARK_STEEL", bevel=0.04, col=col_chassis)
  for sy in (-2.05, 2.05):
    add_cyl(f"front_strut_{sy}", (X_FRONT, sy, 2.75), 0.24, 1.65, "M_DUST_STEEL", axis="Z", segs=16, col=col_chassis)

  # Giant Cylindrical Fuel Tank (right side) & Hydraulic Oil Tank (left side) between axles!
  add_cyl("fuel_tank_r", (-0.15, -2.35, 2.05), 1.02, 2.55, "M_DUST_STEEL", axis="Y", segs=24, bevel=0.05, col=col_chassis)
  add_cyl("hyd_tank_l", (-0.15, 2.35, 2.15), 0.78, 2.10, "M_DARK_STEEL", axis="Y", segs=20, bevel=0.04, col=col_chassis)
  # Twin multistage hydraulic hoist cylinders under dump bed
  for sy in (-1.35, 1.35):
    add_tube(f"hoist_cyl_{sy}", (0.15, sy, 2.15), (-0.75, sy, 3.85), 0.18, "M_DARK_STEEL", segs=14, col=col_chassis)
    add_tube(f"hoist_rod_{sy}", (-0.55, sy, 3.45), (-0.95, sy, 4.25), 0.12, "M_CHROME", segs=12, col=col_chassis)

  # --- 3. Front Bumper, Radiator Grille, Upper Deck, Cab & Retarding Grid Box ---
  # Front bumper platform (x = 5.55..6.85)
  add_box("front_bumper", (6.15, 0.0, 1.72), (1.35, 6.20, 0.36), "M_GREEN_BODY", bevel=0.03, col=col_chassis)
  # Main engine hood & massive front radiator grille housing
  add_box("engine_bay", (4.55, 0.0, 3.10), (2.95, 3.30, 2.45), "M_GREEN_BODY", bevel=0.05, col=col_chassis)
  add_box("radiator_grille", (6.05, 0.0, 3.15), (0.14, 2.45, 2.25), "M_DARK_STEEL", bevel=0.02, col=col_chassis)
  for gz in range(8):
    add_box(f"grille_bar_{gz}", (6.13, 0.0, 2.20 + gz * 0.27), (0.06, 2.42, 0.05), "M_DUST_STEEL", bevel=0.005, col=col_chassis)
  # Upper service deck spanning full width (z = 4.38)
  add_box("upper_deck", (4.40, 0.0, 4.38), (3.40, 6.50, 0.22), "M_GREEN_BODY", bevel=0.03, col=col_chassis)
  # Front wheel fenders & mud flaps
  for sy in (-3.05, 3.05):
    add_box(f"front_fender_{sy}", (3.45, sy, 4.18), (3.60, 1.35, 0.16), "M_DARK_STEEL", bevel=0.02, col=col_chassis)
    add_box(f"front_mudflap_{sy}", (5.15, sy, 2.95), (0.12, 1.28, 1.65), "M_DUST_STEEL", bevel=0.015, col=col_chassis)

  # Dual Cylindrical Air Cleaners on front-right deck corner (exact match to photo!)
  for idx, yoff in enumerate((-2.35, -3.05)):
    add_cyl(f"air_cleaner_{idx}", (5.35, yoff, 3.72), 0.34, 0.95, "M_DUST_STEEL", axis="X", segs=18, col=col_chassis)
  # Twin Red Fire Suppression Bottles on front-left bumper (exact match to photo!)
  for idx, yoff in enumerate((2.15, 2.75)):
    add_cyl(f"fire_bottle_{idx}", (6.45, yoff, 2.42), 0.24, 1.05, "M_RED_ACCENT", axis="Z", segs=16, col=col_chassis)
    add_cyl(f"fire_cap_{idx}", (6.45, yoff, 2.98), 0.10, 0.12, "M_CHROME", axis="Z", segs=12, col=col_chassis)

  # Operator Cab on UPPER LEFT (y = +1.75) + Interior Seat & Console + Tinted Glass
  add_box("cab_shell", (4.45, 1.75, 5.28), (2.25, 2.05, 1.62), "M_GREEN_BODY", bevel=0.04, col=col_chassis)
  add_box("cab_roof", (4.45, 1.75, 6.12), (2.38, 2.18, 0.14), "M_GREEN_BODY", bevel=0.03, col=col_chassis)
  add_box("cab_windshield", (5.58, 1.75, 5.42), (0.08, 1.78, 0.96), "M_GLASS", bevel=0.01, col=col_chassis)
  add_box("cab_side_win_l", (4.55, 2.78, 5.42), (1.75, 0.08, 0.94), "M_GLASS", bevel=0.01, col=col_chassis)
  add_box("cab_side_win_r", (4.55, 0.72, 5.42), (1.45, 0.08, 0.94), "M_GLASS", bevel=0.01, col=col_chassis)
  # Electric Retarding Grid Box on UPPER RIGHT (y = -1.95, matching photos!)
  add_box("grid_box", (4.15, -1.95, 5.15), (2.65, 2.15, 1.38), "M_GREEN_BODY", bevel=0.04, col=col_chassis)
  add_cyl("grid_blower", (4.15, -3.04, 5.20), 0.48, 0.14, "M_DARK_STEEL", axis="Y", segs=20, col=col_chassis)
  # Exhaust pipes exiting behind right wheel
  for ez in (3.85, 4.18):
    add_cyl(f"exhaust_{ez}", (2.15, -2.55, ez), 0.16, 0.85, "M_DARK_STEEL", axis="X", segs=14, col=col_chassis)

  # --- 4. Diagonal Front Access Staircase + Right Ladder + Tubular Safety Handrails ---
  # Diagonal stairs from lower-center-right bumper up to upper-left deck
  p_bot = Vector((6.65, 1.05, 1.85))
  p_top = Vector((6.20, 2.95, 4.42))
  for off in (-0.35, 0.35):
    add_tube(f"stair_rail_{off}", p_bot + Vector((0, off, 0)), p_top + Vector((0, off, 0)), 0.045, "M_GREEN_BODY", col=col_chassis)
    add_tube(f"stair_hand_{off}", p_bot + Vector((0, off, 0.95)), p_top + Vector((0, off, 0.95)), 0.032, "M_GREEN_BODY", col=col_chassis)
  for s in range(9):
    t = (s + 0.5) / 9.0
    sp = p_bot.lerp(p_top, t)
    add_box(f"stair_step_{s}", sp, (0.28, 0.72, 0.05), "M_DUST_STEEL", bevel=0.008, col=col_chassis)
  # Steep right-front ladder + dangling flexible steps (signature detail from photo!)
  for ly in (-1.55, -2.15):
    add_tube(f"rlad_{ly}", (6.50, ly, 1.80), (5.95, ly, 4.45), 0.04, "M_GREEN_BODY", col=col_chassis)
  for s in range(9):
    t = (s + 0.5) / 9.0
    p = Vector((6.50, -1.85, 1.80)).lerp(Vector((5.95, -1.85, 4.45)), t)
    add_box(f"rlad_step_{s}", p, (0.16, 0.62, 0.04), "M_DUST_STEEL", col=col_chassis)
  # Dangling lower boarding ladder
  for ly in (-1.55, -2.15):
    add_tube(f"bot_lad_{ly}", (6.65, ly, 0.65), (6.55, ly, 1.75), 0.03, "M_DARK_STEEL", col=col_chassis)
  for s in range(3):
    add_box(f"bot_step_{s}", (6.62, -1.85, 0.80 + s * 0.32), (0.14, 0.60, 0.04), "M_DUST_STEEL", col=col_chassis)
  # Upper deck perimeter handrails
  rail_pts = [
      (6.05, -3.20, 5.45), (6.05, -1.10, 5.45), (6.05, 0.70, 5.45), (6.05, 3.20, 5.45),
      (3.00, 3.20, 5.45), (3.00, -3.20, 5.45),
  ]
  for i in range(3):
    add_tube(f"top_rail_{i}", rail_pts[i], rail_pts[i + 1], 0.032, "M_GREEN_BODY", col=col_chassis)
  add_tube("side_rail_l", (6.05, 3.20, 5.45), (3.00, 3.20, 5.45), 0.032, "M_GREEN_BODY", col=col_chassis)
  add_tube("side_rail_r", (6.05, -3.20, 5.45), (3.00, -3.20, 5.45), 0.032, "M_GREEN_BODY", col=col_chassis)
  for px, py in ((6.05, -3.20), (6.05, -1.10), (6.05, 0.70), (6.05, 3.20), (4.50, -3.20), (3.00, -3.20), (3.00, 3.20)):
    add_tube(f"post_{px}_{py}", (px, py, 4.45), (px, py, 5.45), 0.03, "M_GREEN_BODY", col=col_chassis)

  # Fleet Number "#101" Decals (Front stair rail, upper deck front-right, right side)
  add_box("decal_101_front", (6.62, 1.55, 2.75), (0.06, 0.78, 0.52), "M_DECAL_101", bevel=0.005, col=col_chassis)
  add_box("decal_101_top", (6.10, -2.05, 5.65), (0.06, 0.85, 0.54), "M_DECAL_101", bevel=0.005, col=col_chassis)
  add_box("decal_101_side_r", (4.55, -3.26, 5.45), (0.85, 0.06, 0.54), "M_DECAL_101", bevel=0.005, col=col_chassis)

  # --- 5. Massive Ribbed Mining Dump Bed + Overhanging Canopy (col_bed) ---
  # Floor plate (sloped slightly upward toward rear ducktail)
  floor_poly = [(-7.85, 4.85), (-5.20, 4.15), (2.40, 3.75), (2.40, 4.05), (-5.15, 4.45), (-7.85, 5.15)]
  add_extruded_poly("bed_floor", floor_poly, 0.0, 7.60, "M_GREEN_BODY", bevel=0.04, col=col_bed)
  # Front headboard + giant overhanging canopy over cab & deck!
  canopy_poly = [
      (2.10, 3.80), (2.50, 3.80), (3.15, 6.25), (6.35, 6.35), (6.20, 6.95),
      (5.65, 7.35), (5.35, 7.35), (5.35, 6.80), (2.85, 6.80), (2.10, 5.80),
  ]
  add_extruded_poly("bed_canopy", canopy_poly, 0.0, 7.60, "M_GREEN_BODY", bevel=0.04, col=col_bed)
  # Canopy underside structural ribs
  for ry in (-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0):
    add_box(f"canopy_rib_{ry}", (4.45, ry, 6.32), (3.10, 0.14, 0.24), "M_DARK_STEEL", bevel=0.015, col=col_bed)
  # Left & right tapered side walls + 4 external heavy steel stiffener ribs per side!
  wall_poly = [(-7.40, 5.05), (-6.30, 6.15), (2.55, 6.35), (2.55, 3.85), (-5.20, 4.25), (-7.40, 4.85)]
  for sy in (-3.68, 3.68):
    add_extruded_poly(f"bed_wall_{sy}", wall_poly, sy, 0.28, "M_GREEN_BODY", bevel=0.03, col=col_bed)
    # Top rail bolster
    add_box(f"bed_toprail_{sy}", (-2.0, sy, 6.25), (8.90, 0.42, 0.34), "M_GREEN_BODY", rot=(0, -0.02, 0), bevel=0.03, col=col_bed)
    # 4 vertical box ribs per side (signature mining bed structure)
    for rx in (-4.8, -2.4, 0.0, 2.1):
      add_box(f"bed_vrib_{sy}_{rx}", (rx, sy + (0.18 if sy > 0 else -0.18), 5.15), (0.38, 0.32, 2.10), "M_GREEN_BODY", bevel=0.025, col=col_bed)
    # Rear rock-ejector / side mud-guard flare
    add_box(f"bed_flare_{sy}", (-3.20, sy + (0.28 if sy > 0 else -0.28), 4.05), (5.40, 0.65, 0.14), "M_DUST_STEEL", rot=(0.25 if sy > 0 else -0.25, -0.08, 0), bevel=0.02, col=col_bed)
  # Underside longitudinal bed beams & rear hinge brackets
  for sy in (-1.35, 1.35):
    add_box(f"bed_subbeam_{sy}", (-2.6, sy, 3.82), (9.2, 0.36, 0.44), "M_DUST_STEEL", rot=(0, -0.06, 0), bevel=0.02, col=col_bed)
    add_box(f"bed_hinge_{sy}", (-4.85, sy, 3.55), (0.55, 0.34, 0.72), "M_DUST_STEEL", bevel=0.02, col=col_bed)

  return {"chassis": col_chassis, "dump_bed": col_bed, "wheels": col_wheels}


# ---------------------------------------------------------------------------
# Procedural Shaders (Olive Green + Desert Dust + Cycles AO) & Cycles Baking
# ---------------------------------------------------------------------------
def create_decal_101_png() -> pathlib.Path:
  import numpy as np
  out = BAKE_DIR / "decal_101.png"
  h, w = 256, 384
  arr = np.zeros((h, w, 4), dtype=np.float32)
  arr[:, :, :] = [0.14, 0.17, 0.13, 1.0]
  # White border
  arr[:12, :, :3] = 0.85; arr[-12:, :, :3] = 0.85
  arr[:, :12, :3] = 0.85; arr[:, -12:, :3] = 0.85
  # Crisp block "101" digits (y from bottom in Blender image buffer)
  arr[44:212, 68:96, :3] = 0.92          # Left '1'
  arr[44:212, 146:174, :3] = 0.92        # '0' left bar
  arr[44:212, 210:238, :3] = 0.92        # '0' right bar
  arr[44:72, 146:238, :3] = 0.92         # '0' bottom bar
  arr[184:212, 146:238, :3] = 0.92       # '0' top bar
  arr[44:212, 288:316, :3] = 0.92        # Right '1'
  img = bpy.data.images.new("decal_101_gen", width=w, height=h, alpha=True)
  img.pixels.foreach_set(arr.ravel())
  img.filepath_raw = str(out)
  img.file_format = "PNG"
  img.save()
  return out


def setup_procedural_materials() -> None:
  decal_path = create_decal_101_png()

  def build_weathered_mat(name: str, base_rgb, dust_rgb, metallic: float, rough_base: float, dust_amt: float, ao_dist: float):
    mat = bpy.data.materials[name]
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Metallic"].default_value = metallic
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    # Object coordinates + noise for paint wear & dust patches
    tc = nt.nodes.new("ShaderNodeTexCoord")
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 3.5
    noise.inputs["Detail"].default_value = 6.0
    noise.inputs["Roughness"].default_value = 0.65
    nt.links.new(tc.outputs["Object"], noise.inputs["Vector"])

    # Z-up facing mask for desert sand dust settling on top & lower surfaces
    geom = nt.nodes.new("ShaderNodeNewGeometry")
    sep_n = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(geom.outputs["Normal"], sep_n.inputs["Vector"])
    dust_ramp = nt.nodes.new("ShaderNodeMapRange")
    dust_ramp.inputs["From Min"].default_value = 0.25
    dust_ramp.inputs["From Max"].default_value = 0.95
    dust_ramp.inputs["To Min"].default_value = dust_amt * 0.35
    dust_ramp.inputs["To Max"].default_value = dust_amt
    nt.links.new(sep_n.outputs["Z"], dust_ramp.inputs["Value"])

    # Blend base paint with dust
    mix_dust = nt.nodes.new("ShaderNodeMix")
    mix_dust.data_type = "RGBA"
    mix_dust.inputs[6].default_value = (*base_rgb, 1.0)
    mix_dust.inputs[7].default_value = (*dust_rgb, 1.0)
    nt.links.new(dust_ramp.outputs["Result"], mix_dust.inputs[0])

    # Cycles Ambient Occlusion crevice grime!
    ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
    ao.samples = 4
    ao.inputs["Distance"].default_value = ao_dist
    nt.links.new(mix_dust.outputs[2], ao.inputs["Color"])

    ao_mix = nt.nodes.new("ShaderNodeMix")
    ao_mix.data_type = "RGBA"
    ao_mix.blend_type = "MULTIPLY"
    ao_mix.inputs[0].default_value = 0.72
    nt.links.new(mix_dust.outputs[2], ao_mix.inputs[6])
    nt.links.new(ao.outputs["AO"], ao_mix.inputs[7])
    nt.links.new(ao_mix.outputs[2], bsdf.inputs["Base Color"])

    # Roughness variation
    rmap = nt.nodes.new("ShaderNodeMapRange")
    rmap.inputs["To Min"].default_value = max(0.08, rough_base - 0.14)
    rmap.inputs["To Max"].default_value = min(0.98, rough_base + 0.14)
    nt.links.new(noise.outputs["Fac"], rmap.inputs["Value"])
    nt.links.new(rmap.outputs["Result"], bsdf.inputs["Roughness"])

    # Subtle steel micro-bump
    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.14
    bump.inputs["Distance"].default_value = 0.02
    nt.links.new(noise.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

  # Match exact olive-green & desert-ochre-dusted palette from the 4 real photos!
  build_weathered_mat("M_GREEN_BODY", (0.20, 0.29, 0.13), (0.44, 0.37, 0.25), 0.18, 0.62, 0.52, 1.4)
  build_weathered_mat("M_DUST_STEEL", (0.34, 0.29, 0.21), (0.48, 0.41, 0.29), 0.25, 0.76, 0.65, 1.2)
  build_weathered_mat("M_DARK_STEEL", (0.09, 0.09, 0.08), (0.32, 0.27, 0.19), 0.35, 0.68, 0.42, 1.2)
  build_weathered_mat("M_TIRE", (0.09, 0.085, 0.08), (0.36, 0.31, 0.22), 0.02, 0.88, 0.48, 1.0)
  build_weathered_mat("M_RED_ACCENT", (0.58, 0.07, 0.06), (0.42, 0.34, 0.24), 0.25, 0.44, 0.22, 0.8)
  build_weathered_mat("M_CHROME", (0.78, 0.80, 0.82), (0.52, 0.46, 0.36), 0.92, 0.16, 0.10, 0.6)

  # Glass material
  mat_g = bpy.data.materials["M_GLASS"]
  nt = mat_g.node_tree
  nt.nodes.clear()
  out = nt.nodes.new("ShaderNodeOutputMaterial")
  bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
  bsdf.inputs["Base Color"].default_value = (0.06, 0.10, 0.11, 1.0)
  bsdf.inputs["Roughness"].default_value = 0.08
  bsdf.inputs["Metallic"].default_value = 0.15
  bsdf.inputs["Alpha"].default_value = 0.55
  nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

  # Decal 101 material
  mat_d = bpy.data.materials["M_DECAL_101"]
  nt = mat_d.node_tree
  nt.nodes.clear()
  out = nt.nodes.new("ShaderNodeOutputMaterial")
  bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
  tex = nt.nodes.new("ShaderNodeTexImage")
  tex.image = bpy.data.images.load(str(decal_path))
  nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
  bsdf.inputs["Roughness"].default_value = 0.55
  nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])


def join_and_bake_groups(collections: dict[str, bpy.types.Collection]) -> dict[str, bpy.types.Object]:
  """Join parts per rigid body & bake 1024x1024 Cycles PBR maps (Diffuse+AO, Roughness, Normal)."""
  scene = bpy.context.scene
  scene.render.engine = "CYCLES"
  scene.cycles.device = "CPU"
  scene.cycles.samples = 4
  scene.cycles.use_denoising = False

  # Add world light so DIFFUSE Color bake is clean
  world = bpy.data.worlds.new("BakeWorld")
  scene.world = world
  world.use_nodes = True

  baked_objs: dict[str, bpy.types.Object] = {}
  for gname, col in collections.items():
    objs = [o for o in col.objects if o.type == "MESH"]
    bpy.ops.object.select_all(action="DESELECT")
    for o in objs:
      o.select_set(True)
    bpy.context.view_layer.objects.active = objs[0]
    bpy.ops.object.join()
    obj = bpy.context.view_layer.objects.active
    obj.name = f"truck101_{gname}"

    # Smart UV Project cleanly for baking
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.smart_project(angle_limit=math.radians(66), island_margin=0.012)
    bpy.ops.object.mode_set(mode="OBJECT")

    # Bake 3 PBR channels (BaseColor+AO, Roughness, Normal) @ 1024x1024
    res = 1024
    imgs = {}
    for ch, btype, cspace in (("basecolor", "DIFFUSE", "sRGB"), ("roughness", "ROUGHNESS", "Non-Color"), ("normal", "NORMAL", "Non-Color")):
      img = bpy.data.images.new(f"{gname}_{ch}", width=res, height=res, alpha=False)
      img.colorspace_settings.name = cspace
      imgs[ch] = img
      # Attach active image node to every material on this object
      for mslot in obj.material_slots:
        if not mslot.material:
          continue
        nt = mslot.material.node_tree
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
      out_png = BAKE_DIR / f"{gname}_{ch}.png"
      img.filepath_raw = str(out_png)
      img.file_format = "PNG"
      img.save()

    # Replace multi-material slots with ONE clean baked Principled PBR material!
    bmat = bpy.data.materials.new(f"Baked_{gname}")
    bmat.use_nodes = True
    nt = bmat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Metallic"].default_value = 0.22 if gname != "wheels" else 0.08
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
    print(f"[truck101] Baked {gname}: {len(obj.data.polygons)} polys")

  return baked_objs


def export_glb_and_mujoco(baked_objs: dict[str, bpy.types.Object]) -> None:
  # 1. Export combined Cycles-baked GLB for 3D Gallery (Z-up -> glTF Y-up automatic!)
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
  print(f"[truck101] Exported GLB -> {GLB_OUT} ({GLB_OUT.stat().st_size / 1024:.1f} KB)")

  # 2. Export per-body OBJ meshes (Z-up, MuJoCo native!) + 256x256 PBR PNGs for MuJoCo
  for gname, obj in baked_objs.items():
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    obj_path = MESH_DIR / f"{gname}_vis.obj"
    bpy.ops.wm.obj_export(
        filepath=str(obj_path),
        export_selected_objects=True,
        forward_axis="Y",
        up_axis="Z",
        export_materials=False,
        export_uv=True,
        export_normals=True,
        export_triangulated_mesh=True,
    )
    for ch in ("basecolor", "roughness"):
      src = BAKE_DIR / f"{gname}_{ch}.png"
      img = bpy.data.images.load(str(src))
      img.scale(256, 256)
      img.filepath_raw = str(TEX_DIR / f"{gname}_{ch}.png")
      img.file_format = "PNG"
      img.save()

  # 3. Write pure SimReady MuJoCo MJCF (no floor/lights/option/freejoint)
  xml = """<mujoco model="haul_truck_101">
  <compiler angle="radian" meshdir="meshes" texturedir="textures" autolimits="true"/>
  <default>
    <default class="haul_truck_101">
      <joint damping="80" armature="15.0"/>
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
              friction="1.05 0.03 0.01" solref="0.02 1" solimp="0.9 0.95 0.002"
              rgba="0.90 0.80 0.15 0.45"/>
      </default>
    </default>
  </default>
  <asset>
    <texture name="chassis_col" type="2d" file="chassis_basecolor.png" colorspace="sRGB"/>
    <texture name="chassis_rgh" type="2d" file="chassis_roughness.png" colorspace="linear"/>
    <texture name="bed_col" type="2d" file="dump_bed_basecolor.png" colorspace="sRGB"/>
    <texture name="bed_rgh" type="2d" file="dump_bed_roughness.png" colorspace="linear"/>
    <texture name="wheels_col" type="2d" file="wheels_basecolor.png" colorspace="sRGB"/>
    <texture name="wheels_rgh" type="2d" file="wheels_roughness.png" colorspace="linear"/>

    <material name="truck_chassis_mat" rgba="1 1 1 1" metallic="0.22" roughness="1.0">
      <layer texture="chassis_col" role="rgb"/>
      <layer texture="chassis_rgh" role="roughness"/>
    </material>
    <material name="truck_bed_mat" rgba="1 1 1 1" metallic="0.22" roughness="1.0">
      <layer texture="bed_col" role="rgb"/>
      <layer texture="bed_rgh" role="roughness"/>
    </material>
    <material name="truck_wheels_mat" rgba="1 1 1 1" metallic="0.08" roughness="1.0">
      <layer texture="wheels_col" role="rgb"/>
      <layer texture="wheels_rgh" role="roughness"/>
    </material>

    <mesh name="chassis_vis" file="chassis_vis.obj" inertia="shell"/>
    <mesh name="dump_bed_vis" file="dump_bed_vis.obj" inertia="shell"/>
    <mesh name="wheels_vis" file="wheels_vis.obj" inertia="shell"/>
  </asset>
  <worldbody>
    <body name="haul_truck_101" childclass="haul_truck_101">
      <geom name="chassis_visual" class="visual" mesh="chassis_vis" material="truck_chassis_mat"/>
      <geom name="wheels_visual" class="visual" mesh="wheels_vis" material="truck_wheels_mat"/>

      <!-- Main Chassis Colliders (~135,000 kg) -->
      <geom name="frame_col" class="collision" type="box" pos="1.2 0 2.65" size="5.2 2.2 1.15" mass="95000"/>
      <geom name="deck_col" class="collision" type="box" pos="4.5 0 4.85" size="1.7 3.2 1.10" mass="40000"/>

      <!-- Autonomous Driving Sensors & Cameras -->
      <site name="imu_site" group="4" type="box" pos="1.0 0 2.6" size="0.15 0.15 0.1"/>
      <camera name="cab_driver" pos="5.75 1.75 5.45" xyaxes="0 -1 0 0.16 0 0.987" fovy="72"/>
      <camera name="roof_lidar" pos="5.20 0.0 6.35" xyaxes="0 -1 0 0.14 0 0.990" fovy="74"/>
      <camera name="rear_rgb" pos="-7.95 0.0 4.60" xyaxes="0 1 0 -0.25 0 0.968" fovy="72"/>

      <!-- 4 Driven Wheel Rollers (Front Steerable Pair + Rear Dual Electric Motor Pairs) -->
      <body name="wheel_fl" pos="3.25 3.05 1.88">
        <joint name="steer_fl" type="hinge" axis="0 0 1" range="-0.55 0.55" damping="80000" armature="2000"/>
        <joint name="spin_fl" type="hinge" axis="0 1 0" damping="120" armature="80"/>
        <geom name="tire_fl_col" class="tire_col" euler="1.5707963 0 0" size="1.88 0.61" mass="7500"/>
      </body>
      <body name="wheel_fr" pos="3.25 -3.05 1.88">
        <joint name="steer_fr" type="hinge" axis="0 0 1" range="-0.55 0.55" damping="80000" armature="2000"/>
        <joint name="spin_fr" type="hinge" axis="0 1 0" damping="120" armature="80"/>
        <geom name="tire_fr_col" class="tire_col" euler="1.5707963 0 0" size="1.88 0.61" mass="7500"/>
      </body>
      <body name="wheel_rl" pos="-3.35 2.74 1.88">
        <joint name="spin_rl" type="hinge" axis="0 1 0" damping="180" armature="140"/>
        <geom name="tire_rl_col" class="tire_col" euler="1.5707963 0 0" size="1.88 1.25" mass="15000"/>
      </body>
      <body name="wheel_rr" pos="-3.35 -2.74 1.88">
        <joint name="spin_rr" type="hinge" axis="0 1 0" damping="180" armature="140"/>
        <geom name="tire_rr_col" class="tire_col" euler="1.5707963 0 0" size="1.88 1.25" mass="15000"/>
      </body>

      <!-- Articulated Hydraulic Dump Bed (pivots at rear hinge x=-4.85, z=3.55; +q raises bed!) -->
      <body name="dump_bed" pos="0 0 0">
        <joint name="bed_hoist" type="hinge" pos="-4.85 0 3.55" axis="0 -1 0"
               range="0.0 0.82" damping="180000" armature="4000"/>
        <geom name="bed_visual" class="visual" mesh="dump_bed_vis" material="truck_bed_mat"/>
        <geom name="bed_floor_col" class="collision" type="box" pos="-2.4 0 4.55" size="5.1 3.7 0.55" mass="30000"/>
      </body>
    </body>
  </worldbody>
  <contact>
    <exclude name="ex_fl" body1="haul_truck_101" body2="wheel_fl"/>
    <exclude name="ex_fr" body1="haul_truck_101" body2="wheel_fr"/>
    <exclude name="ex_rl" body1="haul_truck_101" body2="wheel_rl"/>
    <exclude name="ex_rr" body1="haul_truck_101" body2="wheel_rr"/>
    <exclude name="ex_bed" body1="haul_truck_101" body2="dump_bed"/>
  </contact>
  <actuator>
    <velocity name="drive_rl" joint="spin_rl" kv="95000" forcerange="-450000 450000" ctrlrange="-8 8"/>
    <velocity name="drive_rr" joint="spin_rr" kv="95000" forcerange="-450000 450000" ctrlrange="-8 8"/>
    <position name="steer_l" joint="steer_fl" kp="2200000" kv="220000" forcerange="-900000 900000" ctrlrange="-0.55 0.55"/>
    <position name="steer_r" joint="steer_fr" kp="2200000" kv="220000" forcerange="-900000 900000" ctrlrange="-0.55 0.55"/>
    <position name="hoist_act" joint="bed_hoist" kp="9500000" kv="950000" forcerange="-5000000 5000000" ctrlrange="0.0 0.82"/>
  </actuator>
</mujoco>
"""
  (ASSET_DIR / "model.xml").write_text(xml, encoding="utf-8")
  print(f"[truck101] Wrote SimReady MJCF -> {ASSET_DIR / 'model.xml'}")


def main() -> None:
  t0 = time.time()
  cols = build_haul_truck_101()
  setup_procedural_materials()
  baked = join_and_bake_groups(cols)
  export_glb_and_mujoco(baked)
  print(f"[truck101] ALL DONE in {time.time() - t0:.1f}s")


if __name__ == "__main__":
  main()
