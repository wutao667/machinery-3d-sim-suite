"""High-Craft Studio Builder + Cycles PBR Baker + Visual QA for 300-Ton Mining Haul Truck (#101)."""

from __future__ import annotations

import math
import pathlib
import sys
import time

import bpy
from mathutils import Vector
import numpy as np

ASSET_DIR = pathlib.Path(__file__).resolve().parent
REPO_ROOT = ASSET_DIR.parent.parent
sys.path.insert(0, str(ASSET_DIR.parent))

import _blender_pbr_kit as kit  # noqa: E402

GLB_OUT = REPO_ROOT / "docs" / "models" / "haul_truck_101.glb"
PREVIEW_OUT = ASSET_DIR / "preview.png"
MESH_DIR = ASSET_DIR / "meshes"
TEX_DIR = ASSET_DIR / "textures"
BAKE_DIR = ASSET_DIR / "baked_pbr"
for d in (MESH_DIR, TEX_DIR, BAKE_DIR):
  d.mkdir(parents=True, exist_ok=True)


def create_decal_101_mat() -> None:
  out = BAKE_DIR / "decal_101.png"
  h, w = 256, 384
  arr = np.zeros((h, w, 4), dtype=np.float32)
  arr[:, :, :] = [0.13, 0.16, 0.12, 1.0]
  arr[:12, :, :3] = 0.88; arr[-12:, :, :3] = 0.88
  arr[:, :12, :3] = 0.88; arr[:, -12:, :3] = 0.88
  arr[44:212, 68:96, :3] = 0.94
  arr[44:212, 146:174, :3] = 0.94; arr[44:212, 210:238, :3] = 0.94
  arr[44:72, 146:238, :3] = 0.94; arr[184:212, 146:238, :3] = 0.94
  arr[44:212, 288:316, :3] = 0.94
  img = bpy.data.images.new("decal_101_gen", width=w, height=h, alpha=True)
  img.pixels.foreach_set(arr.ravel())
  img.filepath_raw = str(out)
  img.file_format = "PNG"
  img.save()

  m = kit.get_mat("M_DECAL_101")
  nt = m.node_tree; nt.nodes.clear()
  mout = nt.nodes.new("ShaderNodeOutputMaterial")
  bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
  tex = nt.nodes.new("ShaderNodeTexImage")
  tex.image = bpy.data.images.load(str(out))
  nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
  bsdf.inputs["Roughness"].default_value = 0.45
  nt.links.new(bsdf.outputs["BSDF"], mout.inputs["Surface"])


def build_giant_tire(prefix: str, center, radius: float, width: float, is_rear: bool, col):
  cx, cy, cz = center
  kit.add_cyl(f"{prefix}_carc", (cx, cy, cz), radius * 0.96, width * 0.96, "M_TIRE", axis="Y", segs=36, bevel=0.10, col=col)
  for s in (-1, 1):
    kit.add_cyl(f"{prefix}_sw_{s}", (cx, cy + s * width * 0.44, cz), radius * 0.87, width * 0.14, "M_TIRE", axis="Y", segs=32, col=col)
  for i in range(28):
    ang = 2.0 * math.pi * i / 28.0
    lx = cx + math.cos(ang) * (radius * 0.965)
    lz = cz + math.sin(ang) * (radius * 0.965)
    for half in (-1, 1):
      kit.add_box(
          f"{prefix}_lug_{i}_{half}",
          (lx, cy + half * width * 0.24, lz),
          (0.24, width * 0.42, 0.10),
          "M_TIRE",
          rot=(half * 0.18, -ang + math.pi / 2, 0.0),
          bevel=0.015,
          col=col,
      )
  rim_r = radius * 0.52
  kit.add_cyl(f"{prefix}_rim", (cx, cy, cz), rim_r, width * 0.90, "M_DUST_STEEL", axis="Y", segs=32, col=col)
  hs = 1.0 if cy > 0 else -1.0
  kit.add_cyl(f"{prefix}_lip", (cx, cy + hs * width * 0.44, cz), rim_r * 0.92, 0.10, "M_GREEN_BODY", axis="Y", segs=32, col=col)
  kit.add_cyl(f"{prefix}_hub", (cx, cy + hs * width * 0.42, cz), rim_r * 0.54, 0.28, "M_DUST_STEEL", axis="Y", segs=24, col=col)
  n_b = 14 if is_rear else 12
  for b in range(n_b):
    ang = 2.0 * math.pi * b / n_b
    bx = cx + math.cos(ang) * (rim_r * 0.40)
    bz = cz + math.sin(ang) * (rim_r * 0.40)
    if is_rear:
      kit.add_box(f"{prefix}_fin_{b}", (bx, cy + hs * width * 0.53, bz), (0.28, 0.08, 0.055), "M_DARK_STEEL", rot=(0, -ang, 0), bevel=0.008, col=col)
    else:
      kit.add_cyl(f"{prefix}_bolt_{b}", (bx, cy + hs * width * 0.55, bz), 0.045, 0.08, "M_DARK_STEEL", axis="Y", segs=10, col=col)


def build_haul_truck_101() -> dict[str, bpy.types.Collection]:
  kit.clear_scene()
  col_chassis = bpy.data.collections.new("chassis")
  col_bed = bpy.data.collections.new("dump_bed")
  col_wheels = bpy.data.collections.new("wheels")
  for c in (col_chassis, col_bed, col_wheels):
    bpy.context.scene.collection.children.link(c)

  # --- 1. Six Giant 53/80R63 Tires ---
  R_T, W_T = 1.88, 1.22
  X_F, X_R = 3.25, -3.35
  build_giant_tire("t_fl", (X_F, 3.05, R_T), R_T, W_T, False, col_wheels)
  build_giant_tire("t_fr", (X_F, -3.05, R_T), R_T, W_T, False, col_wheels)
  build_giant_tire("t_rlo", (X_R, 3.45, R_T), R_T, W_T, True, col_wheels)
  build_giant_tire("t_rli", (X_R, 2.02, R_T), R_T, W_T, True, col_wheels)
  build_giant_tire("t_rri", (X_R, -2.02, R_T), R_T, W_T, True, col_wheels)
  build_giant_tire("t_rro", (X_R, -3.45, R_T), R_T, W_T, True, col_wheels)

  # --- 2. Chassis Frame, Axles, Suspension Struts, Fuel/Hyd Tanks, Hoist Cylinders ---
  for sy in (-1.10, 1.10):
    kit.add_box(f"frame_rail_{sy}", (0.3, sy, 2.35), (10.6, 0.45, 0.72), "M_DARK_STEEL", bevel=0.03, col=col_chassis)
  kit.add_cyl("rear_axle", (X_R, 0.0, R_T), 0.78, 3.30, "M_DUST_STEEL", axis="Y", segs=24, col=col_chassis)
  kit.add_box("rear_diff", (X_R - 0.55, 0.0, R_T + 0.15), (1.35, 1.85, 1.75), "M_DUST_STEEL", bevel=0.05, col=col_chassis)
  kit.add_box("rear_louver", (X_R - 1.24, 0.0, R_T - 0.25), (0.08, 0.65, 0.65), "M_DARK_STEEL", col=col_chassis)
  kit.add_box("rear_lights", (X_R - 1.24, 0.0, R_T + 0.42), (0.10, 1.30, 0.20), "M_RED_ACCENT", bevel=0.015, col=col_chassis)
  for sy in (-1.15, 1.15):
    kit.add_cyl(f"r_strut_{sy}", (X_R - 0.35, sy, 2.55), 0.22, 1.75, "M_DUST_STEEL", axis="Z", segs=18, col=col_chassis)
    kit.add_cyl(f"r_rod_{sy}", (X_R - 0.35, sy, 1.85), 0.14, 0.85, "M_CHROME", axis="Z", segs=16, col=col_chassis)
  kit.add_box("front_axle", (X_F, 0.0, R_T), (0.85, 4.60, 0.75), "M_DARK_STEEL", bevel=0.04, col=col_chassis)
  for sy in (-2.05, 2.05):
    kit.add_cyl(f"f_strut_{sy}", (X_F, sy, 2.75), 0.24, 1.65, "M_DUST_STEEL", axis="Z", segs=18, col=col_chassis)
    kit.add_cyl(f"f_rod_{sy}", (X_F, sy, 2.05), 0.15, 0.75, "M_CHROME", axis="Z", segs=16, col=col_chassis)

  # Cylindrical Fuel Tank (right) & Hydraulic Tank (left) + Hoist Cylinders
  kit.add_cyl("fuel_tank_r", (-0.15, -2.35, 2.05), 1.02, 2.55, "M_DUST_STEEL", axis="Y", segs=28, bevel=0.06, col=col_chassis)
  kit.add_cyl("hyd_tank_l", (-0.15, 2.35, 2.15), 0.78, 2.10, "M_DARK_STEEL", axis="Y", segs=24, bevel=0.05, col=col_chassis)
  for sy in (-1.35, 1.35):
    kit.add_tube(f"hoist_cyl_{sy}", (0.15, sy, 2.15), (-0.65, sy, 3.65), 0.18, "M_DARK_STEEL", segs=16, col=col_chassis)
    kit.add_tube(f"hoist_rod_{sy}", (-0.55, sy, 3.45), (-0.95, sy, 4.25), 0.12, "M_CHROME", segs=16, col=col_chassis)

  # --- 3. Front Bumper, Radiator Grille (10 horizontal bars), Upper Deck, Cab & Retarding Grid ---
  kit.add_box("front_bumper", (6.15, 0.0, 1.72), (1.35, 6.20, 0.36), "M_GREEN_BODY", bevel=0.03, col=col_chassis)
  for sy in (-2.45, -1.95, 1.95, 2.45):
    kit.add_box(f"bumper_hl_{sy}", (6.84, sy, 1.72), (0.06, 0.26, 0.18), "M_HEADLIGHT", bevel=0.01, col=col_chassis)
  kit.add_box("engine_bay", (4.55, 0.0, 3.10), (2.95, 3.30, 2.45), "M_GREEN_BODY", bevel=0.05, col=col_chassis)
  kit.add_box("rad_grille_bg", (6.04, 0.0, 3.15), (0.10, 2.50, 2.25), "M_DARK_STEEL", bevel=0.02, col=col_chassis)
  for gz in range(10):
    kit.add_box(f"grille_bar_{gz}", (6.11, 0.0, 2.12 + gz * 0.23), (0.05, 2.46, 0.045), "M_DUST_STEEL", bevel=0.005, col=col_chassis)
  kit.add_box("upper_deck", (4.40, 0.0, 4.38), (3.40, 6.50, 0.22), "M_GREEN_BODY", bevel=0.03, col=col_chassis)
  for sy in (-3.05, 3.05):
    kit.add_box(f"f_fender_{sy}", (3.45, sy, 4.18), (3.60, 1.35, 0.16), "M_DARK_STEEL", bevel=0.02, col=col_chassis)
    kit.add_box(f"f_mudflap_{sy}", (5.15, sy, 2.95), (0.12, 1.28, 1.65), "M_DUST_STEEL", bevel=0.015, col=col_chassis)

  # Dual Air Cleaners (front-right) + Twin Glossy Red Fire Bottles (front-left)
  for idx, yoff in enumerate((-2.35, -3.05)):
    kit.add_cyl(f"air_cln_{idx}", (5.35, yoff, 3.72), 0.34, 0.95, "M_DUST_STEEL", axis="X", segs=22, bevel=0.03, col=col_chassis)
  for idx, yoff in enumerate((2.15, 2.75)):
    kit.add_cyl(f"fire_bot_{idx}", (6.45, yoff, 2.42), 0.24, 1.05, "M_RED_ACCENT", axis="Z", segs=20, bevel=0.03, col=col_chassis)
    kit.add_cyl(f"fire_cap_{idx}", (6.45, yoff, 2.98), 0.10, 0.14, "M_CHROME", axis="Z", segs=14, col=col_chassis)

  # Operator Cab on UPPER LEFT (y=+1.75) with REAL Translucent Glass + Visible Interior!
  kit.add_box("cab_floor", (4.45, 1.75, 4.55), (2.20, 2.02, 0.16), "M_DARK_STEEL", bevel=0.02, col=col_chassis)
  kit.add_box("cab_back", (3.40, 1.75, 5.32), (0.14, 2.02, 1.56), "M_GREEN_BODY", bevel=0.03, col=col_chassis)
  kit.add_box("cab_roof", (4.45, 1.75, 6.12), (2.36, 2.16, 0.14), "M_GREEN_BODY", bevel=0.03, col=col_chassis)
  kit.add_box("cab_front_apron", (5.52, 1.75, 4.85), (0.10, 1.98, 0.56), "M_GREEN_BODY", bevel=0.02, col=col_chassis)
  for px in (3.42, 5.50):
    for py in (0.78, 2.72):
      kit.add_tube(f"cab_post_{px}_{py}", (px, py, 4.55), (px, py, 6.10), 0.05, "M_GREEN_BODY", col=col_chassis)
  kit.add_box("cab_win_f", (5.54, 1.75, 5.56), (0.04, 1.84, 0.96), "M_GLASS", col=col_chassis)
  kit.add_box("cab_win_l", (4.46, 2.74, 5.45), (1.92, 0.04, 1.12), "M_GLASS", col=col_chassis)
  kit.add_box("cab_win_r", (4.46, 0.76, 5.45), (1.92, 0.04, 1.12), "M_GLASS", col=col_chassis)
  kit.add_cab_interior("truck_cab", (4.35, 1.75, 4.92), facing_x=1.0, col=col_chassis)

  # Electric Retarding Grid Box (upper right) + Blower Fan + Exhaust Pipes
  kit.add_box("grid_box", (4.15, -1.95, 5.15), (2.65, 2.15, 1.38), "M_GREEN_BODY", bevel=0.04, col=col_chassis)
  kit.add_cyl("grid_blower", (4.15, -3.04, 5.20), 0.48, 0.16, "M_DARK_STEEL", axis="Y", segs=24, col=col_chassis)
  for ez in (3.85, 4.18):
    kit.add_cyl(f"exh_{ez}", (2.15, -2.55, ez), 0.16, 0.85, "M_DARK_STEEL", axis="X", segs=16, col=col_chassis)

  # Diagonal Front Staircase + Right Boarding Ladder + Tubular Handrails
  p_bot, p_top = Vector((6.65, 1.05, 1.85)), Vector((6.20, 2.95, 4.42))
  for off in (-0.35, 0.35):
    kit.add_tube(f"st_r_{off}", p_bot + Vector((0, off, 0)), p_top + Vector((0, off, 0)), 0.045, "M_GREEN_BODY", col=col_chassis)
    kit.add_tube(f"st_h_{off}", p_bot + Vector((0, off, 0.95)), p_top + Vector((0, off, 0.95)), 0.032, "M_GREEN_BODY", col=col_chassis)
  for s in range(9):
    kit.add_box(f"st_step_{s}", p_bot.lerp(p_top, (s + 0.5) / 9.0), (0.28, 0.72, 0.05), "M_DUST_STEEL", bevel=0.008, col=col_chassis)
  for ly in (-1.55, -2.15):
    kit.add_tube(f"rlad_{ly}", (6.50, ly, 1.80), (5.95, ly, 4.45), 0.04, "M_GREEN_BODY", col=col_chassis)
    kit.add_tube(f"blad_{ly}", (6.65, ly, 0.65), (6.55, ly, 1.75), 0.03, "M_DARK_STEEL", col=col_chassis)
  for s in range(9):
    kit.add_box(f"rl_st_{s}", Vector((6.50, -1.85, 1.80)).lerp(Vector((5.95, -1.85, 4.45)), (s + 0.5) / 9.0), (0.16, 0.62, 0.04), "M_DUST_STEEL", col=col_chassis)
  for s in range(3):
    kit.add_box(f"bl_st_{s}", (6.62, -1.85, 0.80 + s * 0.32), (0.14, 0.60, 0.04), "M_DUST_STEEL", col=col_chassis)
  rail_pts = [(6.05, -3.20, 5.45), (6.05, -1.10, 5.45), (6.05, 0.70, 5.45), (6.05, 3.20, 5.45)]
  for i in range(3):
    kit.add_tube(f"tr_{i}", rail_pts[i], rail_pts[i + 1], 0.032, "M_GREEN_BODY", col=col_chassis)
  kit.add_tube("sr_l", (6.05, 3.20, 5.45), (3.00, 3.20, 5.45), 0.032, "M_GREEN_BODY", col=col_chassis)
  kit.add_tube("sr_r", (6.05, -3.20, 5.45), (3.00, -3.20, 5.45), 0.032, "M_GREEN_BODY", col=col_chassis)
  for px, py in ((6.05, -3.20), (6.05, -1.10), (6.05, 0.70), (6.05, 3.20), (4.50, -3.20), (3.00, -3.20), (3.00, 3.20)):
    kit.add_tube(f"rp_{px}_{py}", (px, py, 4.45), (px, py, 5.45), 0.03, "M_GREEN_BODY", col=col_chassis)

  # Crisp un-blurred "101" fleet decals!
  kit.add_decal_plate("decal_101_f", (6.64, 1.55, 2.75), (0.04, 0.78, 0.52), "M_DECAL_101", col=col_chassis)
  kit.add_decal_plate("decal_101_t", (6.10, -2.05, 5.65), (0.04, 0.85, 0.54), "M_DECAL_101", col=col_chassis)
  kit.add_decal_plate("decal_101_s", (4.55, -3.26, 5.45), (0.85, 0.04, 0.54), "M_DECAL_101", col=col_chassis)

  # --- 4. Massive Ribbed Hollow Mining Dump Bed + Overhanging Canopy ---
  floor_poly = [(-7.85, 4.85), (-5.20, 4.15), (2.40, 3.75), (2.40, 4.05), (-5.15, 4.45), (-7.85, 5.15)]
  kit.add_extruded_poly("bed_floor", floor_poly, 0.0, 7.60, "M_GREEN_BODY", bevel=0.04, col=col_bed)
  canopy_poly = [
      (2.10, 3.80), (2.50, 3.80), (3.15, 6.25), (6.35, 6.35), (6.20, 6.95),
      (5.65, 7.35), (5.35, 7.35), (5.35, 6.80), (2.85, 6.80), (2.10, 5.80),
  ]
  kit.add_extruded_poly("bed_canopy", canopy_poly, 0.0, 7.60, "M_GREEN_BODY", bevel=0.04, col=col_bed)
  for ry in (-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0):
    kit.add_box(f"can_rib_{ry}", (4.45, ry, 6.32), (3.10, 0.14, 0.24), "M_DARK_STEEL", bevel=0.015, col=col_bed)
  wall_poly = [(-7.40, 5.05), (-6.30, 6.15), (2.55, 6.35), (2.55, 3.85), (-5.20, 4.25), (-7.40, 4.85)]
  for sy in (-3.68, 3.68):
    kit.add_extruded_poly(f"bed_wall_{sy}", wall_poly, sy, 0.28, "M_GREEN_BODY", bevel=0.03, col=col_bed)
    kit.add_box(f"bed_tr_{sy}", (-2.0, sy, 6.25), (8.90, 0.42, 0.34), "M_GREEN_BODY", rot=(0, -0.02, 0), bevel=0.03, col=col_bed)
    for rx in (-4.8, -2.4, 0.0, 2.1):
      kit.add_box(f"bed_vr_{sy}_{rx}", (rx, sy + (0.18 if sy > 0 else -0.18), 5.15), (0.38, 0.32, 2.10), "M_GREEN_BODY", bevel=0.025, col=col_bed)
    kit.add_box(f"bed_fl_{sy}", (-3.20, sy + (0.28 if sy > 0 else -0.28), 4.05), (5.40, 0.65, 0.14), "M_DUST_STEEL", rot=(0.25 if sy > 0 else -0.25, -0.08, 0), bevel=0.02, col=col_bed)
  for sy in (-1.35, 1.35):
    kit.add_box(f"bed_sb_{sy}", (-2.6, sy, 3.82), (9.2, 0.36, 0.44), "M_DUST_STEEL", rot=(0, -0.06, 0), bevel=0.02, col=col_bed)
    kit.add_box(f"bed_hg_{sy}", (-4.85, sy, 3.55), (0.55, 0.34, 0.72), "M_DUST_STEEL", bevel=0.02, col=col_bed)

  return {"chassis": col_chassis, "dump_bed": col_bed, "wheels": col_wheels}


def main() -> None:
  t0 = time.time()
  cols = build_haul_truck_101()
  kit.setup_native_detail_materials()
  create_decal_101_mat()
  kit.build_weathered_pbr_mat("M_GREEN_BODY", (0.20, 0.30, 0.13), (0.45, 0.38, 0.25), 0.18, 0.58, 0.52, 1.4, mode="z_dust")
  kit.build_weathered_pbr_mat("M_DUST_STEEL", (0.34, 0.29, 0.21), (0.49, 0.42, 0.29), 0.26, 0.74, 0.64, 1.2, mode="z_dust")
  kit.build_weathered_pbr_mat("M_DARK_STEEL", (0.09, 0.09, 0.085), (0.32, 0.27, 0.19), 0.36, 0.66, 0.42, 1.2, mode="z_dust")
  kit.build_weathered_pbr_mat("M_TIRE", (0.085, 0.085, 0.08), (0.37, 0.32, 0.23), 0.02, 0.88, 0.48, 1.0, mode="z_dust")

  export_objs = []
  export_objs += kit.bake_body_preserving_native_mats(cols["chassis"], "chassis", BAKE_DIR, TEX_DIR, MESH_DIR, bake_metallic=0.22)
  export_objs += kit.bake_body_preserving_native_mats(cols["dump_bed"], "dump_bed", BAKE_DIR, TEX_DIR, MESH_DIR, bake_metallic=0.22)
  export_objs += kit.bake_body_preserving_native_mats(cols["wheels"], "wheels", BAKE_DIR, TEX_DIR, MESH_DIR, bake_metallic=0.06)

  kit.export_glb_and_render_preview(export_objs, GLB_OUT, PREVIEW_OUT, cam_dist=19.5, target_z=3.4)
  print(f"[truck101] HIGH-CRAFT DONE in {time.time() - t0:.1f}s")


if __name__ == "__main__":
  main()
