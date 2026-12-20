"""High-Craft Studio Builder + Cycles PBR Baker + Visual QA for Sunward SWE215ERC Excavator."""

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

GLB_OUT = REPO_ROOT / "docs" / "models" / "sunward_swe215erc.glb"
PREVIEW_OUT = ASSET_DIR / "preview.png"
MESH_DIR = ASSET_DIR / "meshes"
TEX_DIR = ASSET_DIR / "textures"
BAKE_DIR = ASSET_DIR / "baked_pbr"
for d in (MESH_DIR, TEX_DIR, BAKE_DIR):
  d.mkdir(parents=True, exist_ok=True)


def build_track_side(prefix: str, sy: float, col):
  # Heavy box track frame + stepped guard + 7 bottom rollers + 2 top carrier rollers
  kit.add_box(f"{prefix}_beam", (0.0, sy, 0.44), (3.62, 0.42, 0.36), "M_MUD_TRACK", bevel=0.03, col=col)
  kit.add_box(f"{prefix}_guard", (0.0, sy + (0.22 if sy > 0 else -0.22), 0.36), (3.10, 0.08, 0.22), "M_DARK_STEEL", bevel=0.015, col=col)
  kit.add_cyl(f"{prefix}_sprocket", (-1.82, sy, 0.44), 0.41, 0.50, "M_MUD_TRACK", axis="Y", segs=28, bevel=0.02, col=col)
  kit.add_cyl(f"{prefix}_sp_hub", (-1.82, sy + (0.26 if sy > 0 else -0.26), 0.44), 0.24, 0.14, "M_DARK_STEEL", axis="Y", segs=20, col=col)
  kit.add_cyl(f"{prefix}_idler", (1.82, sy, 0.44), 0.39, 0.50, "M_MUD_TRACK", axis="Y", segs=28, bevel=0.02, col=col)
  for i in range(7):
    rx = -1.35 + i * 0.45
    kit.add_cyl(f"{prefix}_broll_{i}", (rx, sy, 0.17), 0.11, 0.48, "M_DARK_STEEL", axis="Y", segs=14, col=col)
  for rx in (-0.75, 0.75):
    kit.add_cyl(f"{prefix}_troll_{rx}", (rx, sy, 0.73), 0.09, 0.46, "M_DARK_STEEL", axis="Y", segs=14, col=col)
  # Continuous track chain + 20 top/bottom grouser shoes + curved wrap-around end shoes
  kit.add_box(f"{prefix}_belt_b", (0.0, sy, 0.055), (3.66, 0.58, 0.09), "M_DARK_STEEL", bevel=0.01, col=col)
  kit.add_box(f"{prefix}_belt_t", (0.0, sy, 0.845), (3.66, 0.58, 0.08), "M_DARK_STEEL", bevel=0.01, col=col)
  for i in range(20):
    gx = -1.76 + i * (3.52 / 19.0)
    kit.add_box(f"{prefix}_sb_{i}", (gx, sy, 0.018), (0.12, 0.62, 0.036), "M_MUD_TRACK", bevel=0.005, col=col)
    kit.add_box(f"{prefix}_st_{i}", (gx, sy, 0.895), (0.12, 0.62, 0.036), "M_MUD_TRACK", bevel=0.005, col=col)
  for sx in (-1.82, 1.82):
    for k in range(7):
      ang = -math.pi * 0.48 + k * (math.pi * 0.96 / 6.0)
      cx = sx + (1.0 if sx > 0 else -1.0) * math.cos(ang) * 0.43
      cz = 0.44 + math.sin(ang) * 0.43
      kit.add_box(f"{prefix}_es_{sx}_{k}", (cx, sy, cz), (0.11, 0.60, 0.045), "M_MUD_TRACK", rot=(0, -ang + math.pi / 2, 0), bevel=0.005, col=col)


def build_swe215() -> dict[str, bpy.types.Collection]:
  kit.clear_scene()
  col_under = bpy.data.collections.new("undercarriage")
  col_house = bpy.data.collections.new("upper_house")
  col_boom = bpy.data.collections.new("boom")
  col_stick = bpy.data.collections.new("stick")
  col_bucket = bpy.data.collections.new("bucket")
  for c in (col_under, col_house, col_boom, col_stick, col_bucket):
    bpy.context.scene.collection.children.link(c)

  # --- 1. Undercarriage ---
  build_track_side("trk_l", 1.18, col_under)
  build_track_side("trk_r", -1.18, col_under)
  kit.add_box("x_carbody", (0.0, 0.0, 0.56), (1.72, 2.08, 0.34), "M_DARK_STEEL", bevel=0.03, col=col_under)
  for sx in (-0.85, 0.85):
    for sy in (-0.75, 0.75):
      kit.add_tube(f"xleg_{sx}_{sy}", (0.0, 0.0, 0.56), (sx, sy * 1.45, 0.48), 0.14, "M_DARK_STEEL", segs=12, col=col_under)
  kit.add_cyl("slew_ring", (0.0, 0.0, 0.88), 0.72, 0.30, "M_DARK_STEEL", axis="Z", segs=32, bevel=0.02, col=col_under)

  # --- 2. 360° Upper House + Transparent Cab with Interior + Rescue Details ---
  kit.add_box("house_base", (-0.38, 0.0, 1.24), (3.42, 2.66, 0.40), "M_RESCUE_ORANGE", bevel=0.05, col=col_house)
  # Right side engine hood & hydraulic pump bay with dark louvers
  kit.add_box("engine_hood_r", (-0.75, -0.42, 1.82), (2.52, 1.72, 0.88), "M_RESCUE_ORANGE", bevel=0.07, col=col_house)
  kit.add_box("hood_top_deck", (-0.78, -0.22, 2.34), (1.88, 1.24, 0.22), "M_RESCUE_ORANGE", bevel=0.06, col=col_house)
  for lz in range(4):
    kit.add_box(f"hood_louver_{lz}", (-0.85, -1.29, 1.60 + lz * 0.14), (0.85, 0.03, 0.05), "M_DARK_STEEL", col=col_house)
  # Smooth curved rear counterweight + curved rescue banner flush on counterweight
  kit.add_cyl("cw_round", (-1.82, 0.0, 1.66), 1.33, 1.02, "M_RESCUE_ORANGE", axis="Z", segs=36, bevel=0.08, col=col_house)
  kit.add_cyl("cw_banner", (-1.83, 0.0, 1.66), 1.338, 0.64, "M_RED_ACCENT", axis="Z", segs=36, col=col_house)
  # Exhaust pipe, air pre-cleaner, safety handrails on top of hood, remote-control GNSS sensors
  kit.add_cyl("exhaust", (-1.38, -0.35, 2.75), 0.075, 0.68, "M_DARK_STEEL", axis="Z", segs=16, col=col_house)
  kit.add_tube("hood_rail_1", (0.25, -1.18, 2.48), (-1.45, -1.18, 2.48), 0.025, "M_DARK_STEEL", col=col_house)
  for rx in (0.25, -0.60, -1.45):
    kit.add_tube(f"hood_rpost_{rx}", (rx, -1.18, 2.15), (rx, -1.18, 2.48), 0.025, "M_DARK_STEEL", col=col_house)
  kit.add_box("rear_sensor", (-2.05, 0.0, 2.50), (0.26, 0.34, 0.26), "M_RESCUE_ORANGE", bevel=0.02, col=col_house)
  for sy in (-0.82, 0.72):
    kit.add_cyl(f"gnss_{sy}", (-1.95, sy, 2.60), 0.075, 0.22, "M_DARK_STEEL", axis="Z", segs=14, col=col_house)

  # Left-Side Operator Cab: 4 slim ROPS pillars + REAL transparent glass + VISIBLE interior seat/console!
  kit.add_box("cab_floor", (0.42, 0.76, 1.48), (1.68, 1.00, 0.14), "M_DARK_STEEL", bevel=0.02, col=col_house)
  kit.add_box("cab_rear_wall", (-0.38, 0.76, 2.22), (0.12, 1.00, 1.48), "M_RESCUE_ORANGE", bevel=0.03, col=col_house)
  kit.add_box("cab_roof", (0.42, 0.76, 2.98), (1.76, 1.04, 0.12), "M_RESCUE_ORANGE", bevel=0.03, col=col_house)
  for px in (-0.36, 1.22):
    for py in (0.28, 1.24):
      kit.add_tube(f"cab_pil_{px}_{py}", (px, py, 1.50), (px, py, 2.96), 0.042, "M_RESCUE_ORANGE", col=col_house)
  # Lower front apron + multi-bar rock guard mesh
  kit.add_box("cab_front_apron", (1.24, 0.76, 1.72), (0.06, 0.94, 0.44), "M_RESCUE_ORANGE", bevel=0.015, col=col_house)
  for gy in range(6):
    kit.add_tube(f"guard_v_{gy}", (1.30, 0.34 + gy * 0.165, 1.54), (1.30, 0.34 + gy * 0.165, 1.94), 0.012, "M_DARK_STEEL", col=col_house)
  for gz in range(4):
    kit.add_tube(f"guard_h_{gz}", (1.30, 0.32, 1.56 + gz * 0.12), (1.30, 1.20, 1.56 + gz * 0.12), 0.012, "M_DARK_STEEL", col=col_house)
  # Translucent glass panes (kept native M_GLASS!)
  kit.add_box("cab_win_f", (1.24, 0.76, 2.44), (0.03, 0.88, 0.96), "M_GLASS", col=col_house)
  kit.add_box("cab_win_l", (0.44, 1.25, 2.24), (1.46, 0.03, 1.26), "M_GLASS", col=col_house)
  kit.add_box("cab_win_r", (0.44, 0.27, 2.24), (1.46, 0.03, 1.26), "M_GLASS", col=col_house)
  # Visible operator seat & controls inside cab!
  kit.add_cab_interior("exc_cab", (0.28, 0.76, 1.72), facing_x=1.0, col=col_house)
  # Roof LED worklights, remote sensor dome, beacon & side mirrors
  for sy in (0.48, 1.04):
    kit.add_box(f"cab_led_{sy}", (1.28, sy, 3.04), (0.08, 0.14, 0.08), "M_HEADLIGHT", bevel=0.01, col=col_house)
  kit.add_box("cab_roof_sensor", (0.72, 0.76, 3.16), (0.32, 0.28, 0.24), "M_RESCUE_ORANGE", bevel=0.02, col=col_house)
  kit.add_cyl("cab_beacon", (0.25, 0.76, 3.12), 0.065, 0.16, "M_RED_ACCENT", axis="Z", segs=14, col=col_house)
  kit.add_box("cab_mirror_l", (1.26, 1.38, 2.52), (0.10, 0.12, 0.30), "M_DARK_STEEL", bevel=0.01, col=col_house)

  # --- 3. 100% Mechanically Connected Boom -> Dipper Stick -> H-Link -> Curved Bucket! ---
  Y_ARM = -0.10
  P_FOOT = Vector((0.35, Y_ARM, 1.58))
  P_STICK = Vector((4.88, Y_ARM, 4.38))
  P_BKT = Vector((4.95, Y_ARM, 1.42))

  # Curved gooseneck main boom (exact coordinates connecting P_FOOT -> P_STICK)
  boom_poly = [
      (0.15, 1.36), (0.68, 1.36), (2.75, 3.85), (4.92, 4.16),
      (5.05, 4.55), (2.55, 4.62), (0.05, 1.85),
  ]
  kit.add_extruded_poly("main_boom", boom_poly, Y_ARM, 0.42, "M_RESCUE_ORANGE", bevel=0.03, col=col_boom)
  # Solid clevis pivot bosses at boom foot & boom-to-stick joint
  kit.add_cyl("pin_boom_foot", P_FOOT, 0.14, 0.56, "M_DARK_STEEL", axis="Y", segs=20, col=col_boom)
  kit.add_cyl("pin_boom_stick", P_STICK, 0.14, 0.56, "M_DARK_STEEL", axis="Y", segs=20, col=col_boom)

  # Twin Boom Lift Cylinders (with mirror M_CHROME rods cleanly pinned into boom side lugs!)
  for sy in (Y_ARM - 0.28, Y_ARM + 0.28):
    kit.add_tube(f"boom_cyl_{sy}", (0.85, sy, 1.38), (1.72, sy, 2.52), 0.09, "M_RESCUE_ORANGE", segs=16, col=col_boom)
    kit.add_tube(f"boom_rod_{sy}", (1.66, sy, 2.45), (2.22, sy, 3.22), 0.055, "M_CHROME", segs=16, col=col_boom)
    kit.add_cyl(f"boom_cpin_{sy}", (2.22, sy, 3.22), 0.09, 0.14, "M_DARK_STEEL", axis="Y", segs=16, col=col_boom)

  # Stick Cylinder along top spine of boom
  kit.add_tube("stick_cyl", (2.15, Y_ARM, 4.42), (3.85, Y_ARM, 4.76), 0.095, "M_RESCUE_ORANGE", segs=16, col=col_boom)
  kit.add_tube("stick_rod", (3.80, Y_ARM, 4.75), (5.05, Y_ARM, 4.98), 0.058, "M_CHROME", segs=16, col=col_boom)
  # Hydraulic hoses along boom spine
  for hy in (-0.12, 0.12):
    kit.add_tube(f"hose_{hy}", (0.75, Y_ARM + hy, 2.28), (2.52, Y_ARM + hy, 4.70), 0.028, "M_DARK_STEEL", segs=10, col=col_boom)

  # Dipper Stick (cleanly spans P_STICK=(4.88,4.38) down to P_BKT=(4.95,1.42)!)
  stick_poly = [(4.66, 4.35), (5.05, 5.04), (5.34, 4.42), (5.16, 1.36), (4.76, 1.36)]
  kit.add_extruded_poly("dipper_stick", stick_poly, Y_ARM, 0.32, "M_RESCUE_ORANGE", bevel=0.025, col=col_stick)
  kit.add_cyl("pin_stick_top", (5.05, Y_ARM, 4.98), 0.10, 0.44, "M_DARK_STEEL", axis="Y", segs=16, col=col_stick)
  kit.add_cyl("pin_stick_bkt", P_BKT, 0.11, 0.56, "M_DARK_STEEL", axis="Y", segs=18, col=col_stick)

  # Bucket Curl Cylinder + Rocker Link + Dogbone H-Link (100% physically joined!)
  kit.add_tube("bkt_cyl", (5.26, Y_ARM, 4.32), (5.28, Y_ARM, 2.68), 0.085, "M_RESCUE_ORANGE", segs=16, col=col_stick)
  kit.add_tube("bkt_rod", (5.28, Y_ARM, 2.74), (5.34, Y_ARM, 1.92), 0.052, "M_CHROME", segs=16, col=col_stick)
  # Rocker guide links (from stick back to bucket cylinder tip)
  for sy in (Y_ARM - 0.19, Y_ARM + 0.19):
    kit.add_tube(f"rocker_{sy}", (4.96, sy, 2.02), (5.34, sy, 1.92), 0.045, "M_DARK_STEEL", segs=12, col=col_stick)
    # H-Link connecting cylinder tip directly to bucket upper ear!
    kit.add_tube(f"hlink_{sy}", (5.34, sy, 1.92), (5.42, sy, 1.38), 0.05, "M_BUCKET_STEEL", segs=12, col=col_bucket)
  kit.add_cyl("pin_rocker", (5.34, Y_ARM, 1.92), 0.08, 0.50, "M_DARK_STEEL", axis="Y", segs=16, col=col_stick)
  kit.add_cyl("pin_bkt_ear2", (5.42, Y_ARM, 1.38), 0.09, 0.54, "M_DARK_STEEL", axis="Y", segs=18, col=col_bucket)

  # --- 4. WATERTIGHT Curved 1.1 m^3 Rock Bucket Welded Solidly onto P_BKT & Ear2! ---
  W_BKT = 1.14
  # Dual heavy mounting ears welded directly onto top of bucket shell around P_BKT (4.95, 1.42) & (5.42, 1.38)!
  ear_poly = [(4.78, 1.18), (5.58, 1.15), (5.56, 1.54), (4.82, 1.58)]
  for sy in (Y_ARM - 0.22, Y_ARM + 0.22):
    kit.add_extruded_poly(f"bkt_ear_{sy}", ear_poly, sy, 0.075, "M_BUCKET_STEEL", bevel=0.012, col=col_bucket)
  # Heavy top hanger box beam uniting the ears and bucket top
  kit.add_box("bkt_hanger_beam", (5.18, Y_ARM, 1.20), (0.86, W_BKT, 0.16), "M_BUCKET_STEEL", bevel=0.015, col=col_bucket)

  # Continuous watertight curved bucket back + bottom shell (from top beam down around curve to front cutting lip!)
  shell_curve = [
      (5.52, 1.24), (5.78, 1.04), (5.88, 0.72), (5.80, 0.36),
      (5.54, 0.14), (5.12, 0.10), (4.58, 0.12),
  ]
  kit.add_curved_shell("bkt_shell", shell_curve, 0.09, Y_ARM, W_BKT, "M_BUCKET_STEEL", col=col_bucket)

  # Closed left & right bucket side cheeks matching the exact shell curve!
  cheek_poly = shell_curve + [(4.66, 0.58), (4.84, 1.20)]
  for sy in (Y_ARM - W_BKT * 0.5, Y_ARM + W_BKT * 0.5):
    kit.add_extruded_poly(f"bkt_cheek_{sy}", cheek_poly, sy, 0.08, "M_BUCKET_STEEL", bevel=0.012, col=col_bucket)

  # 5 Horizontal External Wear Ribs across the curved back (signature detail from photo!)
  rib_pts = [(5.82, 1.00, 0.32), (5.92, 0.78, 0.12), (5.90, 0.56, -0.10), (5.80, 0.34, -0.32), (5.58, 0.16, -0.65)]
  for idx, (rx, rz, rrot) in enumerate(rib_pts):
    kit.add_box(f"bkt_rib_{idx}", (rx, Y_ARM, rz), (0.08, W_BKT + 0.04, 0.07), "M_DARK_STEEL", rot=(0, rrot, 0), bevel=0.01, col=col_bucket)

  # Heavy Cutting Lip + 5 Forged Rock Teeth
  kit.add_box("bkt_lip", (4.56, Y_ARM, 0.12), (0.18, W_BKT + 0.04, 0.08), "M_DARK_STEEL", bevel=0.01, col=col_bucket)
  for t in range(5):
    ty = Y_ARM - 0.44 + t * 0.22
    kit.add_box(f"bkt_tooth_{t}", (4.36, ty, 0.11), (0.28, 0.085, 0.09), "M_DARK_STEEL", rot=(0, 0.12, 0), bevel=0.012, col=col_bucket)

  return {
      "undercarriage": col_under,
      "upper_house": col_house,
      "boom": col_boom,
      "stick": col_stick,
      "bucket": col_bucket,
  }


def main() -> None:
  t0 = time.time()
  cols = build_swe215()
  kit.setup_native_detail_materials()
  kit.build_weathered_pbr_mat("M_RESCUE_ORANGE", (0.74, 0.18, 0.10), (0.25, 0.22, 0.19), 0.20, 0.46, 0.52, 0.95, mode="low_mud")
  kit.build_weathered_pbr_mat("M_MUD_TRACK", (0.15, 0.14, 0.13), (0.29, 0.27, 0.23), 0.30, 0.84, 0.68, 0.85, mode="low_mud")
  kit.build_weathered_pbr_mat("M_BUCKET_STEEL", (0.24, 0.24, 0.23), (0.34, 0.31, 0.27), 0.55, 0.58, 0.48, 0.85, mode="low_mud")
  kit.build_weathered_pbr_mat("M_DARK_STEEL", (0.09, 0.09, 0.095), (0.24, 0.22, 0.20), 0.38, 0.64, 0.40, 0.85, mode="low_mud")

  export_objs = []
  export_objs += kit.bake_body_preserving_native_mats(cols["undercarriage"], "undercarriage", BAKE_DIR, TEX_DIR, MESH_DIR, bake_metallic=0.30, res=512)
  export_objs += kit.bake_body_preserving_native_mats(cols["upper_house"], "upper_house", BAKE_DIR, TEX_DIR, MESH_DIR, bake_metallic=0.20, res=512)
  export_objs += kit.bake_body_preserving_native_mats(cols["boom"], "boom", BAKE_DIR, TEX_DIR, MESH_DIR, bake_metallic=0.26, res=512)
  export_objs += kit.bake_body_preserving_native_mats(cols["stick"], "stick", BAKE_DIR, TEX_DIR, MESH_DIR, bake_metallic=0.26, res=512)
  export_objs += kit.bake_body_preserving_native_mats(cols["bucket"], "bucket", BAKE_DIR, TEX_DIR, MESH_DIR, bake_metallic=0.45, res=512)

  kit.export_glb_and_render_preview(export_objs, GLB_OUT, PREVIEW_OUT, cam_dist=14.8, target_z=2.1)
  print(f"[swe215] HIGH-CRAFT DONE in {time.time() - t0:.1f}s")


if __name__ == "__main__":
  main()
