"""High-Craft Studio Builder + Cycles PBR Baker + Visual QA for SANY STC250T5 Mobile Truck Crane."""

from __future__ import annotations

import math
import pathlib
import sys
import time

import bpy
from mathutils import Vector

ASSET_DIR = pathlib.Path(__file__).resolve().parent
REPO_ROOT = ASSET_DIR.parent.parent
sys.path.insert(0, str(ASSET_DIR.parent))

import _blender_pbr_kit as kit  # noqa: E402

GLB_OUT = REPO_ROOT / "docs" / "models" / "sany_stc250.glb"
PREVIEW_OUT = ASSET_DIR / "preview.png"
MESH_DIR = ASSET_DIR / "meshes"
TEX_DIR = ASSET_DIR / "textures"
BAKE_DIR = ASSET_DIR / "baked_pbr"
for d in (MESH_DIR, TEX_DIR, BAKE_DIR):
  d.mkdir(parents=True, exist_ok=True)


def build_truck_wheel(prefix, center, radius, width, col):
  cx, cy, cz = center
  kit.add_cyl(f"{prefix}_tire", (cx, cy, cz), radius, width, "M_TIRE", axis="Y", segs=32, bevel=0.04, col=col)
  kit.add_cyl(f"{prefix}_rim", (cx, cy, cz), radius * 0.56, width * 0.96, "M_SILVER_RIM", axis="Y", segs=26, col=col)
  hs = 1.0 if cy > 0 else -1.0
  kit.add_cyl(f"{prefix}_hub", (cx, cy + hs * width * 0.44, cz), radius * 0.28, 0.14, "M_SLATE_GREY", axis="Y", segs=18, col=col)
  for b in range(10):
    ang = 2.0 * math.pi * b / 10.0
    kit.add_cyl(f"{prefix}_lug_{b}", (cx + math.cos(ang) * 0.19, cy + hs * (width * 0.48), cz + math.sin(ang) * 0.19), 0.018, 0.04, "M_DARK_STEEL", axis="Y", segs=8, col=col)


def build_stc250() -> dict[str, bpy.types.Collection]:
  kit.clear_scene()
  col_carrier = bpy.data.collections.new("carrier")
  col_turret = bpy.data.collections.new("turret")
  col_boom = bpy.data.collections.new("boom_and_jib")
  for c in (col_carrier, col_turret, col_boom):
    bpy.context.scene.collection.children.link(c)

  # --- 1. 3-Axle Heavy Carrier Chassis + Outriggers + Rear Spare Tire ---
  R_W = 0.55
  build_truck_wheel("w_fl", (3.20, 1.12, R_W), R_W, 0.34, col_carrier)
  build_truck_wheel("w_fr", (3.20, -1.12, R_W), R_W, 0.34, col_carrier)
  for ax, rx in (("m", -1.65), ("r", -3.05)):
    for sy in (0.86, 1.18, -0.86, -1.18):
      build_truck_wheel(f"w_{ax}_{sy}", (rx, sy, R_W), R_W, 0.30, col_carrier)

  # Vertically-mounted spare tire on rear tailgate
  kit.add_cyl("spare_tire", (-5.28, 0.0, 1.18), 0.54, 0.34, "M_TIRE", axis="X", segs=30, bevel=0.04, col=col_carrier)
  kit.add_cyl("spare_rim", (-5.33, 0.0, 1.18), 0.30, 0.30, "M_SILVER_RIM", axis="X", segs=24, col=col_carrier)

  # Slate-grey carrier deck, side toolboxes, 4 outrigger jack boxes + hazard stripes
  kit.add_box("carrier_deck", (-0.65, 0.0, 1.38), (8.90, 2.52, 0.24), "M_SLATE_GREY", bevel=0.025, col=col_carrier)
  kit.add_box("carrier_frame", (-0.65, 0.0, 0.92), (8.60, 1.10, 0.65), "M_DARK_STEEL", bevel=0.02, col=col_carrier)
  for sy in (-1.12, 1.12):
    kit.add_box(f"cab_box_{sy}", (-0.15, sy, 0.96), (1.45, 0.30, 0.78), "M_SLATE_GREY", bevel=0.02, col=col_carrier)
    kit.add_box(f"deck_stripe_{sy}", (-0.65, sy * 1.13, 1.44), (8.80, 0.02, 0.06), "M_RED_ACCENT", col=col_carrier)
  for ox in (0.85, -4.85):
    kit.add_box(f"outr_box_{ox}", (ox, 0.0, 1.05), (0.58, 2.54, 0.68), "M_SLATE_GREY", bevel=0.02, col=col_carrier)
    for sy in (-1.18, 1.18):
      kit.add_cyl(f"outr_leg_{ox}_{sy}", (ox, sy, 0.72), 0.11, 0.65, "M_SLATE_GREY", axis="Z", segs=16, col=col_carrier)
      kit.add_cyl(f"outr_rod_{ox}_{sy}", (ox, sy, 0.48), 0.075, 0.24, "M_CHROME", axis="Z", segs=14, col=col_carrier)
      kit.add_cyl(f"outr_pad_{ox}_{sy}", (ox, sy, 0.36), 0.24, 0.05, "M_DARK_STEEL", axis="Z", segs=18, col=col_carrier)
  kit.add_box("rear_bumper", (-5.12, 0.0, 1.05), (0.18, 2.52, 0.62), "M_SLATE_GREY", bevel=0.02, col=col_carrier)
  for sy in (-0.95, 0.95):
    kit.add_box(f"taillight_{sy}", (-5.22, sy, 0.88), (0.04, 0.38, 0.14), "M_RED_ACCENT", col=col_carrier)

  # Sleek Low-Profile Full-Width Yellow SANY Carrier Cab with REAL Translucent Glass + Interior + LEDs!
  kit.add_box("cab_lower", (4.75, 0.0, 1.18), (1.98, 2.48, 0.66), "M_SANY_YELLOW", bevel=0.04, col=col_carrier)
  kit.add_box("cab_back", (3.82, 0.0, 1.92), (0.14, 2.46, 1.08), "M_SANY_YELLOW", bevel=0.03, col=col_carrier)
  kit.add_box("cab_roof", (4.65, 0.0, 2.46), (1.76, 2.46, 0.12), "M_SANY_YELLOW", bevel=0.03, col=col_carrier)
  for px in (3.84, 5.52):
    for py in (-1.20, 1.20):
      kit.add_tube(f"c_pil_{px}_{py}", (px, py, 1.48), (px - (0.14 if px > 5 else 0.0), py, 2.46), 0.045, "M_DARK_STEEL", col=col_carrier)
  kit.add_box("cab_front_mask", (5.75, 0.0, 1.24), (0.06, 1.48, 0.56), "M_DARK_STEEL", bevel=0.015, col=col_carrier)
  for sy in (-0.96, 0.96):
    kit.add_box(f"cab_hl_{sy}", (5.76, sy, 0.98), (0.05, 0.34, 0.14), "M_HEADLIGHT", bevel=0.01, col=col_carrier)
  kit.add_box("cab_wf", (5.52, 0.0, 1.98), (0.04, 2.30, 0.82), "M_GLASS", rot=(0, -0.14, 0), col=col_carrier)
  for sy in (-1.22, 1.22):
    kit.add_box(f"cab_ws_{sy}", (4.68, sy, 1.96), (1.42, 0.04, 0.82), "M_GLASS", col=col_carrier)
    kit.add_box(f"cab_mir_{sy}", (5.45, sy * 1.14, 1.98), (0.12, 0.10, 0.40), "M_DARK_STEEL", bevel=0.01, col=col_carrier)
  kit.add_cab_interior("crane_carrier_cab", (4.55, 0.55, 1.52), facing_x=1.0, col=col_carrier)
  kit.add_box("front_bumper", (5.72, 0.0, 0.72), (0.28, 2.48, 0.22), "M_SLATE_GREY", bevel=0.02, col=col_carrier)
  kit.add_box("engine_cover", (2.65, 0.0, 1.72), (2.05, 2.38, 0.56), "M_SANY_YELLOW", bevel=0.03, col=col_carrier)
  for sy in (-1.20, 1.20):
    kit.add_box(f"eng_red_{sy}", (2.65, sy, 1.74), (1.48, 0.03, 0.36), "M_RED_ACCENT", col=col_carrier)

  # --- 2. 360° Slewing Turret, Translucent Upper Crane Cab & Counterweight ---
  kit.add_cyl("slew_ring", (-2.20, 0.0, 1.58), 0.78, 0.24, "M_DARK_STEEL", axis="Z", segs=32, col=col_turret)
  kit.add_box("turret_base", (-2.75, 0.0, 1.98), (3.10, 1.85, 0.58), "M_SANY_YELLOW", bevel=0.04, col=col_turret)
  for sy in (-0.42, 0.42):
    kit.add_box(f"t_ped_{sy}", (-3.25, sy, 2.55), (1.85, 0.22, 0.92), "M_SANY_YELLOW", rot=(0, -0.32, 0), bevel=0.03, col=col_turret)
  # Upper Crane Operator Cab (left side) with translucent front glass
  kit.add_box("ucab_body", (-1.62, 0.96, 2.42), (1.52, 0.84, 1.18), "M_SLATE_GREY", bevel=0.03, col=col_turret)
  kit.add_box("ucab_win", (-0.84, 0.96, 2.52), (0.04, 0.72, 0.86), "M_GLASS", rot=(0, -0.15, 0), col=col_turret)
  # Counterweight + Red Rescue Banner + Winch Housing
  kit.add_box("cw_slab", (-4.85, 0.0, 2.32), (1.15, 2.48, 0.82), "M_SANY_YELLOW", bevel=0.04, col=col_turret)
  kit.add_box("cw_red", (-5.44, 0.0, 2.32), (0.04, 2.38, 0.62), "M_RED_ACCENT", col=col_turret)
  kit.add_box("winch_box", (-4.35, 0.0, 2.95), (1.45, 0.92, 0.56), "M_SANY_YELLOW", bevel=0.03, col=col_turret)
  kit.add_box("cooler", (-3.15, -0.95, 2.25), (0.68, 0.42, 0.62), "M_SANY_YELLOW", bevel=0.02, col=col_turret)

  # --- 3. Nested 5-Section Crimson Red Telescopic Main Boom + Lattice Fly Jib + Hook Block ---
  kit.add_tube("luff_cyl", (-1.85, 0.0, 1.98), (1.25, 0.0, 2.42), 0.14, "M_SLATE_GREY", segs=18, col=col_boom)
  kit.add_tube("luff_rod", (1.20, 0.0, 2.42), (2.35, 0.0, 2.58), 0.095, "M_CHROME", segs=16, col=col_boom)
  # Stepped nested telescopic boom sections for authentic crane look!
  kit.add_box("boom_sec1", (0.85, 0.0, 2.94), (8.60, 0.70, 0.80), "M_RESCUE_RED", rot=(0, -0.025, 0), bevel=0.05, col=col_boom)
  kit.add_box("boom_sec2", (5.55, 0.0, 3.05), (1.20, 0.62, 0.72), "M_RESCUE_RED", rot=(0, -0.025, 0), bevel=0.04, col=col_boom)
  kit.add_box("boom_head", (6.55, 0.0, 3.08), (1.05, 0.74, 0.86), "M_RESCUE_RED", bevel=0.04, col=col_boom)
  # Boom head pulley sheaves!
  kit.add_cyl("head_sheave", (6.82, 0.0, 2.86), 0.24, 0.34, "M_DARK_STEEL", axis="Y", segs=22, col=col_boom)
  # Side-stowed Red Lattice Fly Jib
  jy0, jy1 = -0.46, -1.06
  jz0, jz1 = 2.74, 3.24
  for jy in (jy0, jy1):
    for jz in (jz0, jz1):
      kit.add_tube(f"jib_c_{jy}_{jz}", (-0.85, jy, jz), (6.45, jy, jz + 0.14), 0.03, "M_RESCUE_RED", segs=10, col=col_boom)
  for k in range(10):
    x0, x1 = -0.75 + k * 0.72, -0.03 + k * 0.72
    zo = k * 0.014
    kit.add_tube(f"jd_r_{k}", (x0, jy1, jz0 + zo), (x1, jy1, jz1 + zo), 0.02, "M_RESCUE_RED", segs=8, col=col_boom)
    kit.add_tube(f"jd_t_{k}", (x0, jy0, jz1 + zo), (x1, jy1, jz1 + zo), 0.02, "M_RESCUE_RED", segs=8, col=col_boom)
    kit.add_tube(f"jd_v_{k}", (x0, jy1, jz0 + zo), (x0, jy1, jz1 + zo), 0.02, "M_RESCUE_RED", segs=8, col=col_boom)

  # Heavy Striped Crane Hook Block hanging from boom head sheaves!
  for wy in (-0.12, 0.0, 0.12):
    kit.add_tube(f"wire_{wy}", (6.72, wy, 2.82), (6.72, wy, 1.55), 0.016, "M_DARK_STEEL", segs=8, col=col_boom)
  kit.add_box("hook_blk", (6.72, 0.0, 1.32), (0.56, 0.34, 0.64), "M_DARK_STEEL", bevel=0.04, col=col_boom)
  kit.add_box("hook_str", (6.72, 0.0, 1.32), (0.58, 0.36, 0.16), "M_SANY_YELLOW", bevel=0.01, col=col_boom)
  kit.add_cyl("hook_shk", (6.72, 0.0, 0.90), 0.065, 0.24, "M_DARK_STEEL", axis="Z", segs=14, col=col_boom)
  kit.add_box("hook_crv", (6.72, 0.0, 0.72), (0.28, 0.11, 0.22), "M_DARK_STEEL", bevel=0.03, col=col_boom)

  return {"carrier": col_carrier, "turret": col_turret, "boom_and_jib": col_boom}


def main() -> None:
  t0 = time.time()
  cols = build_stc250()
  kit.setup_native_detail_materials()
  kit.build_weathered_pbr_mat("M_SANY_YELLOW", (0.76, 0.54, 0.12), (0.34, 0.30, 0.24), 0.20, 0.36, 0.16, 0.85, mode="low_mud")
  kit.build_weathered_pbr_mat("M_RESCUE_RED", (0.68, 0.07, 0.09), (0.28, 0.14, 0.12), 0.22, 0.34, 0.12, 0.85, mode="low_mud")
  kit.build_weathered_pbr_mat("M_SLATE_GREY", (0.20, 0.22, 0.25), (0.26, 0.25, 0.23), 0.30, 0.50, 0.22, 0.85, mode="low_mud")
  kit.build_weathered_pbr_mat("M_DARK_STEEL", (0.09, 0.09, 0.10), (0.20, 0.20, 0.19), 0.36, 0.58, 0.22, 0.80, mode="low_mud")
  kit.build_weathered_pbr_mat("M_TIRE", (0.08, 0.08, 0.085), (0.22, 0.21, 0.19), 0.02, 0.85, 0.30, 0.70, mode="low_mud")
  kit.build_weathered_pbr_mat("M_SILVER_RIM", (0.68, 0.70, 0.74), (0.38, 0.38, 0.36), 0.78, 0.28, 0.14, 0.60, mode="low_mud")

  export_objs = []
  export_objs += kit.bake_body_preserving_native_mats(cols["carrier"], "carrier", BAKE_DIR, TEX_DIR, MESH_DIR, bake_metallic=0.24)
  export_objs += kit.bake_body_preserving_native_mats(cols["turret"], "turret", BAKE_DIR, TEX_DIR, MESH_DIR, bake_metallic=0.22)
  export_objs += kit.bake_body_preserving_native_mats(cols["boom_and_jib"], "boom_and_jib", BAKE_DIR, TEX_DIR, MESH_DIR, bake_metallic=0.24)

  kit.export_glb_and_render_preview(export_objs, GLB_OUT, PREVIEW_OUT, cam_dist=15.0, target_z=1.9)
  print(f"[stc250] HIGH-CRAFT DONE in {time.time() - t0:.1f}s")


if __name__ == "__main__":
  main()
