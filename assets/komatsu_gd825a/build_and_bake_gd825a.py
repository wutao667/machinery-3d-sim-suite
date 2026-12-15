"""High-Craft Studio Builder + Cycles PBR Baker + Visual QA for Komatsu GD825A (#03) Motor Grader."""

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

GLB_OUT = REPO_ROOT / "docs" / "models" / "komatsu_gd825a.glb"
PREVIEW_OUT = ASSET_DIR / "preview.png"
MESH_DIR = ASSET_DIR / "meshes"
TEX_DIR = ASSET_DIR / "textures"
BAKE_DIR = ASSET_DIR / "baked_pbr"
for d in (MESH_DIR, TEX_DIR, BAKE_DIR):
  d.mkdir(parents=True, exist_ok=True)


def create_decal_03_mat() -> None:
  out = BAKE_DIR / "decal_03.png"
  h, w = 256, 256
  arr = np.zeros((h, w, 4), dtype=np.float32)
  arr[:, :, :] = [0.78, 0.74, 0.14, 1.0]
  arr[:10, :, :3] = 0.08; arr[-10:, :, :3] = 0.08
  arr[:, :10, :3] = 0.08; arr[:, -10:, :3] = 0.08
  arr[48:208, 34:56, :3] = 0.08; arr[48:208, 92:114, :3] = 0.08
  arr[48:70, 34:114, :3] = 0.08; arr[186:208, 34:114, :3] = 0.08
  arr[48:208, 198:220, :3] = 0.08; arr[48:70, 142:220, :3] = 0.08
  arr[118:138, 152:220, :3] = 0.08; arr[186:208, 142:220, :3] = 0.08
  img = bpy.data.images.new("decal_03_gen", width=w, height=h, alpha=True)
  img.pixels.foreach_set(arr.ravel())
  img.filepath_raw = str(out)
  img.file_format = "PNG"
  img.save()

  m = kit.get_mat("M_DECAL_03")
  nt = m.node_tree; nt.nodes.clear()
  mout = nt.nodes.new("ShaderNodeOutputMaterial")
  bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
  tex = nt.nodes.new("ShaderNodeTexImage")
  tex.image = bpy.data.images.load(str(out))
  nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
  bsdf.inputs["Roughness"].default_value = 0.45
  nt.links.new(bsdf.outputs["BSDF"], mout.inputs["Surface"])


def build_grader_tire(prefix, center, radius, width, col):
  cx, cy, cz = center
  kit.add_cyl(f"{prefix}_carc", (cx, cy, cz), radius * 0.96, width * 0.94, "M_TIRE", axis="Y", segs=32, bevel=0.06, col=col)
  for i in range(22):
    ang = 2.0 * math.pi * i / 22.0
    lx = cx + math.cos(ang) * (radius * 0.96)
    lz = cz + math.sin(ang) * (radius * 0.96)
    kit.add_box(f"{prefix}_lug_{i}", (lx, cy, lz), (0.12, width * 0.96, 0.075), "M_TIRE", rot=(0, -ang + math.pi / 2, 0.14 if i % 2 == 0 else -0.14), bevel=0.01, col=col)
  kit.add_cyl(f"{prefix}_rim", (cx, cy, cz), radius * 0.50, width * 0.88, "M_KOMATSU_YELLOW", axis="Y", segs=28, col=col)
  hs = 1.0 if cy > 0 else -1.0
  kit.add_cyl(f"{prefix}_hub", (cx, cy + hs * width * 0.42, cz), radius * 0.27, 0.18, "M_DUST_YELLOW", axis="Y", segs=20, col=col)
  for b in range(8):
    ang = 2.0 * math.pi * b / 8.0
    kit.add_cyl(f"{prefix}_b_{b}", (cx + math.cos(ang) * 0.16, cy + hs * (width * 0.48), cz + math.sin(ang) * 0.16), 0.025, 0.05, "M_DARK_STEEL", axis="Y", segs=8, col=col)


def build_gd825a() -> dict[str, bpy.types.Collection]:
  kit.clear_scene()
  col_chassis = bpy.data.collections.new("chassis")
  col_blade = bpy.data.collections.new("blade_assembly")
  col_ripper = bpy.data.collections.new("rear_ripper")
  for c in (col_chassis, col_blade, col_ripper):
    bpy.context.scene.collection.children.link(c)

  # --- 1. Six Heavy 23.5-25 Grader Tires + Tandem Bogies + Front Axle ---
  R_T, W_T = 0.81, 0.60
  build_grader_tire("t_fl", (3.95, 1.32, R_T), R_T, W_T, col_chassis)
  build_grader_tire("t_fr", (3.95, -1.32, R_T), R_T, W_T, col_chassis)
  build_grader_tire("t_ml", (-1.75, 1.35, R_T), R_T, W_T, col_chassis)
  build_grader_tire("t_mr", (-1.75, -1.35, R_T), R_T, W_T, col_chassis)
  build_grader_tire("t_rl", (-3.45, 1.35, R_T), R_T, W_T, col_chassis)
  build_grader_tire("t_rr", (-3.45, -1.35, R_T), R_T, W_T, col_chassis)

  for sy in (-1.05, 1.05):
    kit.add_box(f"tandem_{sy}", (-2.60, sy, 0.84), (2.25, 0.42, 0.60), "M_DUST_YELLOW", bevel=0.03, col=col_chassis)
  kit.add_box("front_axle", (3.95, 0.0, 0.72), (0.34, 2.25, 0.28), "M_DUST_YELLOW", bevel=0.025, col=col_chassis)
  kit.add_tube("front_tierod", (3.72, -1.05, 0.68), (3.72, 1.05, 0.68), 0.04, "M_DARK_STEEL", col=col_chassis)
  kit.add_tube("front_lean_rod", (3.95, -0.95, 1.08), (3.95, 0.95, 1.08), 0.038, "M_DARK_STEEL", col=col_chassis)

  # --- 2. Curved Box-Section Gooseneck Front Spine + Red Front Fire Tank ---
  kit.add_box("nose_block", (4.15, 0.0, 1.24), (0.85, 0.50, 0.90), "M_KOMATSU_YELLOW", bevel=0.03, col=col_chassis)
  spine_poly = [(4.00, 1.48), (4.00, 1.94), (0.72, 2.02), (-0.52, 1.46), (-0.52, 1.05), (0.62, 1.56)]
  kit.add_extruded_poly("gooseneck_spine", spine_poly, 0.0, 0.44, "M_KOMATSU_YELLOW", bevel=0.03, col=col_chassis)
  # Signature Red Vertical Fire Tank on nose + headlights + crisp #03 decals
  kit.add_cyl("front_fire", (4.68, 0.0, 1.22), 0.22, 0.96, "M_RED_ACCENT", axis="Z", segs=22, bevel=0.03, col=col_chassis)
  kit.add_cyl("front_fire_cap", (4.68, 0.0, 1.72), 0.09, 0.12, "M_CHROME", axis="Z", segs=14, col=col_chassis)
  kit.add_box("front_fire_br", (4.58, 0.0, 1.22), (0.14, 0.50, 0.84), "M_DARK_STEEL", bevel=0.01, col=col_chassis)
  for sy in (-0.52, 0.52):
    kit.add_box(f"hl_box_{sy}", (3.45, sy, 1.76), (0.16, 0.22, 0.16), "M_DARK_STEEL", bevel=0.01, col=col_chassis)
    kit.add_box(f"hl_lens_{sy}", (3.54, sy, 1.76), (0.03, 0.16, 0.12), "M_HEADLIGHT", col=col_chassis)
  for sy in (-0.27, 0.27):
    kit.add_decal_plate(f"d03_nose_{sy}", (4.20, sy, 1.40), (0.34, 0.03, 0.34), "M_DECAL_03", col=col_chassis)

  # --- 3. Translucent ROPS Cab with Interior + Rear Engine Hood + Louver Grille ---
  kit.add_box("cab_floor", (-0.35, 0.0, 1.55), (1.72, 1.52, 0.22), "M_DARK_STEEL", bevel=0.02, col=col_chassis)
  for px in (-1.05, 0.40):
    for py in (-0.68, 0.68):
      kit.add_tube(f"cab_pil_{px}_{py}", (px, py, 1.62), (px - 0.06, py * 0.92, 3.25), 0.048, "M_DARK_STEEL", col=col_chassis)
  kit.add_box("cab_roof", (-0.38, 0.0, 3.30), (1.78, 1.52, 0.14), "M_KOMATSU_YELLOW", bevel=0.03, col=col_chassis)
  kit.add_box("cab_ac", (-0.82, 0.0, 3.54), (0.56, 0.54, 0.32), "M_KOMATSU_YELLOW", bevel=0.02, col=col_chassis)
  # Translucent Glass Panes + Visible Interior Seat & Steering Wheel!
  kit.add_box("cab_wf", (0.36, 0.0, 2.52), (0.04, 1.24, 1.28), "M_GLASS", rot=(0, -0.06, 0), col=col_chassis)
  kit.add_box("cab_wr", (-1.08, 0.0, 2.52), (0.04, 1.24, 1.15), "M_GLASS", col=col_chassis)
  for sy in (-0.66, 0.66):
    kit.add_box(f"cab_ws_{sy}", (-0.36, sy, 2.52), (1.30, 0.04, 1.22), "M_GLASS", col=col_chassis)
    kit.add_box(f"cab_mir_{sy}", (0.38, sy * 1.32, 2.58), (0.10, 0.12, 0.32), "M_DARK_STEEL", bevel=0.01, col=col_chassis)
    kit.add_cyl(f"cab_fire_{sy}", (-1.22, sy * 1.38, 2.48), 0.12, 0.60, "M_RED_ACCENT", axis="Z", segs=16, col=col_chassis)
  kit.add_cab_interior("gd_cab", (-0.42, 0.0, 1.88), facing_x=1.0, col=col_chassis)

  # Rear Engine Hood + Louver Grille + Exhaust + Air Cleaner + Crisp #03 Badges
  kit.add_box("engine_hood", (-2.75, 0.0, 1.88), (2.95, 1.54, 1.46), "M_KOMATSU_YELLOW", bevel=0.05, col=col_chassis)
  kit.add_box("rear_grille", (-4.24, 0.0, 1.92), (0.06, 1.22, 1.28), "M_DARK_STEEL", col=col_chassis)
  for gz in range(8):
    kit.add_box(f"rg_bar_{gz}", (-4.28, 0.0, 1.40 + gz * 0.15), (0.03, 1.18, 0.035), "M_DUST_YELLOW", col=col_chassis)
  kit.add_decal_plate("rear_d03", (-4.31, 0.0, 1.95), (0.03, 0.72, 0.56), "M_DECAL_03", col=col_chassis)
  for sy in (-0.79, 0.79):
    kit.add_decal_plate(f"hood_d03_{sy}", (-2.85, sy, 2.15), (0.42, 0.03, 0.42), "M_DECAL_03", col=col_chassis)
  kit.add_cyl("air_pre", (-1.85, 0.0, 2.82), 0.23, 0.44, "M_DARK_STEEL", axis="Z", segs=18, col=col_chassis)
  kit.add_cyl("exhaust", (-2.65, 0.0, 3.15), 0.105, 1.15, "M_DARK_STEEL", axis="Z", segs=16, col=col_chassis)

  # Saddle Arch + Twin Vertical Lift Cylinders (with mirror chrome rods!)
  kit.add_box("saddle", (1.35, 0.0, 2.02), (0.46, 1.66, 0.24), "M_KOMATSU_YELLOW", bevel=0.025, col=col_chassis)
  for sy in (-0.76, 0.76):
    kit.add_tube(f"lcyl_{sy}", (1.35, sy, 2.72), (1.22, sy, 1.45), 0.085, "M_KOMATSU_YELLOW", segs=16, col=col_chassis)
    kit.add_tube(f"lrod_{sy}", (1.24, sy, 1.52), (1.14, sy, 0.82), 0.05, "M_CHROME", segs=16, col=col_chassis)

  # --- 4. Drawbar, Circle Turntable Gearbox & Curved Parabolic 4.9 m Moldboard Blade ---
  for sy in (-0.75, 0.75):
    kit.add_tube(f"drawbar_{sy}", (3.85, 0.0, 0.92), (1.25, sy, 0.82), 0.085, "M_DUST_YELLOW", segs=12, col=col_blade)
  kit.add_cyl("circle_ring", (1.25, 0.0, 0.78), 0.92, 0.18, "M_DARK_STEEL", axis="Z", segs=32, bevel=0.02, col=col_blade)
  kit.add_cyl("circle_motor", (1.82, 0.0, 1.02), 0.18, 0.36, "M_DARK_STEEL", axis="Z", segs=16, col=col_blade)
  # Curved parabolic moldboard rotated 24 deg around Z!
  mb_curve = [(0.12, 0.76), (0.02, 0.56), (0.00, 0.36), (0.06, 0.18), (0.14, 0.06)]
  mb = kit.add_curved_shell("moldboard_curved", mb_curve, 0.08, 0.0, 4.90, "M_BLADE_STEEL", col=col_blade)
  mb.location = Vector((1.25, 0.0, 0.0))
  mb.rotation_euler = (0.0, 0.0, math.radians(24.0))
  # Slide rail behind blade
  kit.add_box("mb_rail", (1.12, 0.0, 0.52), (0.20, 4.35, 0.16), "M_DUST_YELLOW", rot=(0, 0, math.radians(24.0)), bevel=0.02, col=col_blade)

  # --- 5. Heavy Rear 3-Shank Parallelogram Ripper ---
  kit.add_box("rip_beam", (-5.55, 0.0, 0.85), (0.48, 2.75, 0.42), "M_DUST_YELLOW", bevel=0.03, col=col_ripper)
  for sy in (-0.75, 0.75):
    kit.add_tube(f"rlt_{sy}", (-4.20, sy, 1.32), (-5.45, sy, 1.05), 0.085, "M_DUST_YELLOW", segs=12, col=col_ripper)
    kit.add_tube(f"rlb_{sy}", (-4.20, sy, 0.78), (-5.45, sy, 0.78), 0.095, "M_DUST_YELLOW", segs=12, col=col_ripper)
  kit.add_tube("rip_cyl", (-4.25, 0.0, 1.62), (-4.95, 0.0, 1.28), 0.11, "M_KOMATSU_YELLOW", segs=16, col=col_ripper)
  kit.add_tube("rip_rod", (-4.90, 0.0, 1.30), (-5.42, 0.0, 1.05), 0.065, "M_CHROME", segs=14, col=col_ripper)
  for idx, sy in enumerate((-1.15, -0.58, 0.0, 0.58, 1.15)):
    kit.add_box(f"rip_pk_{idx}", (-5.78, sy, 0.85), (0.34, 0.24, 0.48), "M_DUST_YELLOW", bevel=0.02, col=col_ripper)
    if idx in (0, 2, 4):
      kit.add_box(f"rip_sh_{idx}", (-5.82, sy, 0.38), (0.22, 0.10, 0.72), "M_BLADE_STEEL", rot=(0, 0.15, 0), bevel=0.015, col=col_ripper)
      kit.add_box(f"rip_th_{idx}", (-5.70, sy, 0.08), (0.28, 0.12, 0.14), "M_DARK_STEEL", bevel=0.01, col=col_ripper)

  return {"chassis": col_chassis, "blade_assembly": col_blade, "rear_ripper": col_ripper}


def main() -> None:
  t0 = time.time()
  cols = build_gd825a()
  kit.setup_native_detail_materials()
  create_decal_03_mat()
  kit.build_weathered_pbr_mat("M_KOMATSU_YELLOW", (0.68, 0.48, 0.10), (0.54, 0.45, 0.30), 0.18, 0.54, 0.45, 1.0, mode="z_dust")
  kit.build_weathered_pbr_mat("M_DUST_YELLOW", (0.54, 0.42, 0.19), (0.52, 0.44, 0.31), 0.20, 0.70, 0.62, 1.0, mode="z_dust")
  kit.build_weathered_pbr_mat("M_BLADE_STEEL", (0.26, 0.24, 0.20), (0.48, 0.41, 0.30), 0.52, 0.54, 0.45, 0.9, mode="z_dust")
  kit.build_weathered_pbr_mat("M_DARK_STEEL", (0.09, 0.09, 0.09), (0.34, 0.29, 0.21), 0.34, 0.64, 0.38, 0.9, mode="z_dust")
  kit.build_weathered_pbr_mat("M_TIRE", (0.085, 0.085, 0.08), (0.38, 0.33, 0.24), 0.02, 0.88, 0.48, 0.8, mode="z_dust")

  export_objs = []
  export_objs += kit.bake_body_preserving_native_mats(cols["chassis"], "chassis", BAKE_DIR, TEX_DIR, MESH_DIR, bake_metallic=0.20)
  export_objs += kit.bake_body_preserving_native_mats(cols["blade_assembly"], "blade_assembly", BAKE_DIR, TEX_DIR, MESH_DIR, bake_metallic=0.35)
  export_objs += kit.bake_body_preserving_native_mats(cols["rear_ripper"], "rear_ripper", BAKE_DIR, TEX_DIR, MESH_DIR, bake_metallic=0.25)

  kit.export_glb_and_render_preview(export_objs, GLB_OUT, PREVIEW_OUT, cam_dist=13.5, target_z=1.7)
  print(f"[gd825a] HIGH-CRAFT DONE in {time.time() - t0:.1f}s")


if __name__ == "__main__":
  main()
