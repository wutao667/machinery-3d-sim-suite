"""High-Craft Studio Builder + Cycles PBR Baker + Visual QA for Komatsu WA380 (FEL 021) Wheel Loader."""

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

GLB_OUT = REPO_ROOT / "docs" / "models" / "komatsu_wa380.glb"
PREVIEW_OUT = ASSET_DIR / "preview.png"
MESH_DIR = ASSET_DIR / "meshes"
TEX_DIR = ASSET_DIR / "textures"
BAKE_DIR = ASSET_DIR / "baked_pbr"
for d in (MESH_DIR, TEX_DIR, BAKE_DIR):
  d.mkdir(parents=True, exist_ok=True)


def create_decal_021_mat() -> None:
  out = BAKE_DIR / "decal_021.png"
  h, w = 256, 320
  arr = np.zeros((h, w, 4), dtype=np.float32)
  arr[:, :, :] = [0.84, 0.78, 0.12, 1.0]
  arr[:10, :, :3] = 0.08; arr[-10:, :, :3] = 0.08
  arr[:, :10, :3] = 0.08; arr[:, -10:, :3] = 0.08
  arr[40:180, 32:52, :3] = 0.08; arr[40:180, 86:106, :3] = 0.08
  arr[40:60, 32:106, :3] = 0.08; arr[160:180, 32:106, :3] = 0.08
  arr[40:60, 126:200, :3] = 0.08; arr[100:120, 126:200, :3] = 0.08; arr[160:180, 126:200, :3] = 0.08
  arr[40:120, 126:146, :3] = 0.08; arr[100:180, 180:200, :3] = 0.08
  arr[40:180, 244:266, :3] = 0.08
  img = bpy.data.images.new("decal_021_gen", width=w, height=h, alpha=True)
  img.pixels.foreach_set(arr.ravel())
  img.filepath_raw = str(out)
  img.file_format = "PNG"
  img.save()

  m = kit.get_mat("M_DECAL_021")
  nt = m.node_tree; nt.nodes.clear()
  mout = nt.nodes.new("ShaderNodeOutputMaterial")
  bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
  tex = nt.nodes.new("ShaderNodeTexImage")
  tex.image = bpy.data.images.load(str(out))
  nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
  bsdf.inputs["Roughness"].default_value = 0.45
  nt.links.new(bsdf.outputs["BSDF"], mout.inputs["Surface"])


def build_loader_tire(prefix, center, radius, width, col):
  cx, cy, cz = center
  kit.add_cyl(f"{prefix}_carc", (cx, cy, cz), radius * 0.96, width * 0.94, "M_TIRE", axis="Y", segs=32, bevel=0.06, col=col)
  for i in range(24):
    ang = 2.0 * math.pi * i / 24.0
    lx = cx + math.cos(ang) * (radius * 0.96)
    lz = cz + math.sin(ang) * (radius * 0.96)
    for half in (-1, 1):
      kit.add_box(
          f"{prefix}_lug_{i}_{half}",
          (lx, cy + half * width * 0.24, lz),
          (0.13, width * 0.44, 0.075),
          "M_TIRE",
          rot=(half * 0.20, -ang + math.pi / 2, 0.0),
          bevel=0.01,
          col=col,
      )
  kit.add_cyl(f"{prefix}_rim", (cx, cy, cz), radius * 0.50, width * 0.88, "M_KOMATSU_YELLOW", axis="Y", segs=28, col=col)
  hs = 1.0 if cy > 0 else -1.0
  kit.add_cyl(f"{prefix}_hub", (cx, cy + hs * width * 0.42, cz), radius * 0.27, 0.18, "M_DUST_YELLOW", axis="Y", segs=20, col=col)
  for b in range(10):
    ang = 2.0 * math.pi * b / 10.0
    kit.add_cyl(f"{prefix}_b_{b}", (cx + math.cos(ang) * 0.16, cy + hs * (width * 0.48), cz + math.sin(ang) * 0.16), 0.022, 0.04, "M_DARK_STEEL", axis="Y", segs=8, col=col)


def build_wa380() -> dict[str, bpy.types.Collection]:
  kit.clear_scene()
  col_chassis = bpy.data.collections.new("chassis")
  col_boom = bpy.data.collections.new("boom_linkage")
  col_bucket = bpy.data.collections.new("bucket")
  for c in (col_chassis, col_boom, col_bucket):
    bpy.context.scene.collection.children.link(c)

  # --- 1. Four 23.5-25 Mining Tires ---
  R_T, W_T = 0.80, 0.60
  build_loader_tire("t_fl", (1.65, 1.12, R_T), R_T, W_T, col_chassis)
  build_loader_tire("t_fr", (1.65, -1.12, R_T), R_T, W_T, col_chassis)
  build_loader_tire("t_rl", (-1.65, 1.12, R_T), R_T, W_T, col_chassis)
  build_loader_tire("t_rr", (-1.65, -1.12, R_T), R_T, W_T, col_chassis)

  # --- 2. Articulated Front & Rear Chassis + Sloped Hood + Louver Grille ---
  kit.add_box("front_frame", (1.25, 0.0, 0.92), (1.75, 1.18, 0.64), "M_DARK_STEEL", bevel=0.03, col=col_chassis)
  kit.add_box("front_tower", (1.35, 0.0, 1.65), (0.85, 1.10, 0.95), "M_KOMATSU_YELLOW", bevel=0.03, col=col_chassis)
  for sy in (-1.08, 1.08):
    kit.add_box(f"f_fend_{sy}", (1.30, sy, 1.68), (1.45, 0.62, 0.12), "M_KOMATSU_YELLOW", rot=(0, 0.16, 0), bevel=0.02, col=col_chassis)
    kit.add_tube(f"hl_stk_{sy}", (1.25, sy * 0.72, 1.85), (1.65, sy * 1.10, 2.18), 0.038, "M_KOMATSU_YELLOW", col=col_chassis)
    kit.add_box(f"hl_box_{sy}", (1.68, sy * 1.12, 2.22), (0.18, 0.34, 0.22), "M_KOMATSU_YELLOW", bevel=0.02, col=col_chassis)
    kit.add_box(f"hl_led_{sy}", (1.78, sy * 1.12, 2.22), (0.03, 0.24, 0.14), "M_HEADLIGHT", col=col_chassis)

  kit.add_box("rear_frame", (-1.60, 0.0, 0.96), (2.55, 1.38, 0.68), "M_DARK_STEEL", bevel=0.03, col=col_chassis)
  kit.add_box("counterweight", (-3.15, 0.0, 1.05), (0.82, 2.45, 0.68), "M_DUST_STEEL", bevel=0.06, col=col_chassis)
  hood_poly = [(-3.05, 1.25), (-0.75, 1.25), (-0.75, 2.38), (-2.72, 2.26), (-3.05, 1.85)]
  kit.add_extruded_poly("engine_hood", hood_poly, 0.0, 1.62, "M_KOMATSU_YELLOW", bevel=0.05, col=col_chassis)
  for sy in (-0.82, 0.82):
    kit.add_box(f"h_str_{sy}", (-1.85, sy, 2.02), (1.75, 0.03, 0.28), "M_DARK_STEEL", col=col_chassis)
    kit.add_box(f"h_vnt_{sy}", (-2.55, sy, 1.68), (0.62, 0.03, 0.72), "M_DARK_STEEL", col=col_chassis)
  kit.add_box("rear_grille", (-3.06, 0.0, 1.68), (0.06, 1.32, 0.82), "M_DARK_STEEL", col=col_chassis)
  kit.add_cyl("air_pre", (-1.45, 0.0, 2.58), 0.18, 0.44, "M_DARK_STEEL", axis="Z", segs=18, col=col_chassis)
  kit.add_cyl("exhaust", (-1.92, 0.0, 2.68), 0.09, 0.68, "M_DARK_STEEL", axis="Z", segs=16, col=col_chassis)

  # --- 3. Translucent Panoramic ROPS Cab with Interior + Dual Red Fire Bottles + Crisp "021" ---
  kit.add_box("cab_deck", (-0.15, 0.0, 1.65), (1.65, 1.82, 0.24), "M_KOMATSU_YELLOW", bevel=0.03, col=col_chassis)
  for px in (-0.78, 0.45):
    for py in (-0.72, 0.72):
      kit.add_tube(f"cpil_{px}_{py}", (px, py, 1.75), (px - (0.14 if px > 0 else 0.0), py * 0.94, 3.28), 0.048, "M_DARK_STEEL", col=col_chassis)
  kit.add_box("cab_roof", (-0.22, 0.0, 3.32), (1.35, 1.48, 0.14), "M_KOMATSU_YELLOW", bevel=0.03, col=col_chassis)
  kit.add_box("cab_wf", (0.40, 0.0, 2.55), (0.04, 1.28, 1.32), "M_GLASS", rot=(0, -0.15, 0), col=col_chassis)
  kit.add_box("cab_wr", (-0.80, 0.0, 2.55), (0.04, 1.28, 1.22), "M_GLASS", col=col_chassis)
  for sy in (-0.70, 0.70):
    kit.add_box(f"cab_ws_{sy}", (-0.18, sy, 2.55), (1.18, 0.04, 1.25), "M_GLASS", col=col_chassis)
    kit.add_box(f"cab_mir_{sy}", (0.42, sy * 1.35, 2.82), (0.10, 0.12, 0.34), "M_DARK_STEEL", bevel=0.01, col=col_chassis)
    kit.add_box(f"step_b_{sy}", (-0.35, sy * 1.32, 1.15), (0.58, 0.24, 0.85), "M_DARK_STEEL", bevel=0.015, col=col_chassis)
    kit.add_decal_plate(f"d021_{sy}", (0.12, sy * 1.25, 1.98), (0.46, 0.03, 0.38), "M_DECAL_021", col=col_chassis)
    kit.add_cyl(f"fire_{sy}", (-0.98, sy * 1.18, 2.22), 0.16, 0.72, "M_RED_ACCENT", axis="Z", segs=18, bevel=0.02, col=col_chassis)
    kit.add_cyl(f"fcap_{sy}", (-0.98, sy * 1.18, 2.60), 0.07, 0.09, "M_CHROME", axis="Z", segs=12, col=col_chassis)
    kit.add_tube(f"crail_{sy}", (-1.18, sy * 1.18, 1.72), (-1.18, sy * 1.18, 2.88), 0.028, "M_DARK_STEEL", col=col_chassis)
  kit.add_cab_interior("wa_cab", (-0.28, 0.0, 1.92), facing_x=1.0, col=col_chassis)

  # --- 4. Z-Bar Loader Lift Boom + Mirror Chrome Cylinders + Bellcrank ---
  arm_poly = [(1.15, 2.15), (1.55, 2.28), (3.48, 0.65), (3.32, 0.38), (1.35, 1.85)]
  for sy in (-0.56, 0.56):
    kit.add_extruded_poly(f"boom_arm_{sy}", arm_poly, sy, 0.16, "M_KOMATSU_YELLOW", bevel=0.02, col=col_boom)
    kit.add_tube(f"lcyl_{sy}", (1.15, sy, 1.18), (2.15, sy, 1.46), 0.09, "M_KOMATSU_YELLOW", segs=16, col=col_boom)
    kit.add_tube(f"lrod_{sy}", (2.10, sy, 1.44), (2.68, sy, 1.56), 0.055, "M_CHROME", segs=16, col=col_boom)
    kit.add_cyl(f"bpin_{sy}", (3.40, sy, 0.52), 0.09, 0.24, "M_DARK_STEEL", axis="Y", segs=16, col=col_boom)
  kit.add_cyl("boom_xbar", (2.35, 0.0, 1.42), 0.18, 1.16, "M_KOMATSU_YELLOW", axis="Y", segs=22, col=col_boom)
  kit.add_box("bellcrank", (2.55, 0.0, 1.72), (0.26, 0.24, 1.12), "M_KOMATSU_YELLOW", rot=(0, 0.22, 0), bevel=0.02, col=col_boom)
  kit.add_tube("tcyl", (1.15, 0.0, 2.18), (2.10, 0.0, 2.22), 0.10, "M_KOMATSU_YELLOW", segs=16, col=col_boom)
  kit.add_tube("trod", (2.05, 0.0, 2.22), (2.68, 0.0, 2.24), 0.06, "M_CHROME", segs=16, col=col_boom)
  kit.add_tube("tlink", (2.42, 0.0, 1.24), (3.42, 0.0, 1.18), 0.075, "M_KOMATSU_YELLOW", segs=12, col=col_boom)

  # --- 5. WATERTIGHT Curved 3.3 m^3 Hollow Bucket with Bolted Cutting Edge & Side Wear Strips ---
  W_BKT = 2.96
  bkt_curve = [(3.62, 1.48), (3.32, 1.12), (3.24, 0.58), (3.42, 0.16), (3.95, 0.07), (4.68, 0.06)]
  kit.add_curved_shell("bkt_shell", bkt_curve, 0.09, 0.0, W_BKT, "M_BUCKET_STEEL", col=col_bucket)
  cheek_poly = bkt_curve + [(4.66, 0.22), (3.95, 1.48)]
  for sy in (-W_BKT * 0.5, W_BKT * 0.5):
    kit.add_extruded_poly(f"bkt_chk_{sy}", cheek_poly, sy, 0.09, "M_BUCKET_STEEL", bevel=0.015, col=col_bucket)
    kit.add_box(f"bkt_wst_{sy}", (4.30, sy, 0.78), (0.20, 0.11, 1.40), "M_WEAR_EDGE", rot=(0, -0.45, 0), bevel=0.01, col=col_bucket)
  kit.add_box("bkt_spill", (3.66, 0.0, 1.52), (0.52, W_BKT, 0.10), "M_DARK_STEEL", rot=(0, 0.15, 0), bevel=0.01, col=col_bucket)
  kit.add_box("bkt_edge", (4.70, 0.0, 0.05), (0.22, W_BKT + 0.06, 0.06), "M_WEAR_EDGE", bevel=0.01, col=col_bucket)
  for bx in range(9):
    by = -1.28 + bx * 0.32
    kit.add_cyl(f"edge_b_{bx}", (4.58, by, 0.10), 0.025, 0.04, "M_DARK_STEEL", axis="Z", segs=8, col=col_bucket)

  return {"chassis": col_chassis, "boom_linkage": col_boom, "bucket": col_bucket}


def main() -> None:
  t0 = time.time()
  cols = build_wa380()
  kit.setup_native_detail_materials()
  create_decal_021_mat()
  kit.build_weathered_pbr_mat("M_KOMATSU_YELLOW", (0.68, 0.48, 0.10), (0.54, 0.45, 0.30), 0.18, 0.54, 0.44, 0.95, mode="z_dust")
  kit.build_weathered_pbr_mat("M_DUST_YELLOW", (0.55, 0.42, 0.18), (0.52, 0.44, 0.30), 0.20, 0.70, 0.58, 0.95, mode="z_dust")
  kit.build_weathered_pbr_mat("M_DUST_STEEL", (0.30, 0.28, 0.24), (0.48, 0.42, 0.31), 0.32, 0.74, 0.55, 0.90, mode="z_dust")
  kit.build_weathered_pbr_mat("M_BUCKET_STEEL", (0.24, 0.21, 0.18), (0.46, 0.39, 0.28), 0.52, 0.58, 0.48, 0.90, mode="z_dust")
  kit.build_weathered_pbr_mat("M_WEAR_EDGE", (0.64, 0.62, 0.58), (0.52, 0.46, 0.36), 0.68, 0.42, 0.22, 0.70, mode="z_dust")
  kit.build_weathered_pbr_mat("M_DARK_STEEL", (0.09, 0.09, 0.09), (0.32, 0.28, 0.21), 0.34, 0.64, 0.38, 0.90, mode="z_dust")
  kit.build_weathered_pbr_mat("M_TIRE", (0.085, 0.085, 0.08), (0.38, 0.33, 0.24), 0.02, 0.88, 0.48, 0.80, mode="z_dust")

  export_objs = []
  export_objs += kit.bake_body_preserving_native_mats(cols["chassis"], "chassis", BAKE_DIR, TEX_DIR, MESH_DIR, bake_metallic=0.20)
  export_objs += kit.bake_body_preserving_native_mats(cols["boom_linkage"], "boom_linkage", BAKE_DIR, TEX_DIR, MESH_DIR, bake_metallic=0.22)
  export_objs += kit.bake_body_preserving_native_mats(cols["bucket"], "bucket", BAKE_DIR, TEX_DIR, MESH_DIR, bake_metallic=0.45)

  kit.export_glb_and_render_preview(export_objs, GLB_OUT, PREVIEW_OUT, cam_dist=11.0, target_z=1.6)
  print(f"[wa380] HIGH-CRAFT DONE in {time.time() - t0:.1f}s")


if __name__ == "__main__":
  main()
