"""High-Craft Studio Builder + Cycles PBR Baker + Multi-Angle Visual QA for Doosan DX60E-9C Excavator.

Faithfully modeled from 18 multi-angle reference photographs of the Doosan DX60E-9C (6t class):
  - Compact mud-weathered steel undercarriage + front hydraulic backfill dozer blade
  - Rounded Doosan burnt-orange upper house with dark charcoal skirt & scuffed rear counterweight
  - Real translucent panoramic ROPS cab with visible grey bucket seat, joysticks & travel levers
  - Single central front boom lift cylinder (with guard plate) + gooseneck DOOSAN boom
  - 100% mechanically connected stick, 4-bar linkage, cast-steel hydraulic quick-coupler &
    watertight narrow 3-tooth trenching bucket with rear lifting hook
  - Crisp native-resolution decals: DOOSAN (boom), DX60E-9C (lower skirt), rear safety banner & #13 plate
"""

from __future__ import annotations

import math
import pathlib
import sys
import time

import bpy
from mathutils import Euler, Vector
import numpy as np

ASSET_DIR = pathlib.Path(__file__).resolve().parent
REPO_ROOT = ASSET_DIR.parent.parent
sys.path.insert(0, str(ASSET_DIR.parent))

import _blender_pbr_kit as kit  # noqa: E402

GLB_OUT = REPO_ROOT / "docs" / "models" / "doosan_dx60e.glb"
PREVIEW_OUT = ASSET_DIR / "preview.png"
PREVIEW_REAR_OUT = ASSET_DIR / "preview_rear.png"
MESH_DIR = ASSET_DIR / "meshes"
TEX_DIR = ASSET_DIR / "textures"
BAKE_DIR = ASSET_DIR / "baked_pbr"
for d in (MESH_DIR, TEX_DIR, BAKE_DIR):
  d.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Crisp Procedural Bitmap Font & Decal Material Generator (zero PIL needed!)
# ---------------------------------------------------------------------------
FONT_5X7 = {
    "D": ["11110", "10001", "10001", "10001", "10001", "10001", "11110"],
    "O": ["01110", "10001", "10001", "10001", "10001", "10001", "01110"],
    "S": ["01111", "10000", "10000", "01110", "00001", "00001", "11110"],
    "A": ["01110", "10001", "10001", "11111", "10001", "10001", "10001"],
    "N": ["10001", "11001", "10101", "10011", "10001", "10001", "10001"],
    "X": ["10001", "10001", "01010", "00100", "01010", "10001", "10001"],
    "6": ["01110", "10000", "10000", "11110", "10001", "10001", "01110"],
    "0": ["01110", "10011", "10101", "10101", "11001", "10001", "01110"],
    "E": ["11111", "10000", "10000", "11110", "10000", "10000", "11111"],
    "-": ["00000", "00000", "00000", "11111", "00000", "00000", "00000"],
    "9": ["01110", "10001", "10001", "01111", "00001", "00001", "01110"],
    "C": ["01110", "10001", "10000", "10000", "10000", "10001", "01110"],
    "1": ["00100", "01100", "00100", "00100", "00100", "00100", "01110"],
    "3": ["11110", "00001", "00001", "01110", "00001", "00001", "11110"],
    "!": ["00100", "00100", "00100", "00100", "00100", "00000", "00100"],
    " ": ["00000", "00000", "00000", "00000", "00000", "00000", "00000"],
}


def _draw_text(arr: np.ndarray, text: str, x0: int, y0: int, scale: int, color: tuple, bold: int = 1):
  H, W, _ = arr.shape
  cx = x0
  for ch in text:
    glyph = FONT_5X7.get(ch, FONT_5X7[" "])
    for gy, row in enumerate(glyph):
      for gx, bit in enumerate(row):
        if bit == "1":
          px0 = cx + gx * scale
          py0 = y0 + gy * scale
          px1 = min(W, px0 + scale + bold)
          py1 = min(H, py0 + scale + bold)
          if px0 >= 0 and py0 >= 0:
            arr[py0:py1, px0:px1, 0] = color[0]
            arr[py0:py1, px0:px1, 1] = color[1]
            arr[py0:py1, px0:px1, 2] = color[2]
    cx += (6 * scale)


def _array_to_decal_mat(mat_name: str, arr_topdown: np.ndarray, rough: float = 0.35) -> bpy.types.Material:
  H, W, _ = arr_topdown.shape
  # Flip vertically because Blender image pixels start from bottom-left
  rgba = np.ones((H, W, 4), dtype=np.float32)
  rgba[:, :, :3] = arr_topdown[::-1, :, :3]
  img = bpy.data.images.new(f"img_{mat_name}", width=W, height=H, alpha=True)
  img.colorspace_settings.name = "sRGB"
  img.pixels.foreach_set(rgba.ravel())
  img.pack()

  mat = kit.get_mat(mat_name)
  nt = mat.node_tree
  nt.nodes.clear()
  out = nt.nodes.new("ShaderNodeOutputMaterial")
  bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
  bsdf.inputs["Roughness"].default_value = rough
  bsdf.inputs["Metallic"].default_value = 0.08
  tex = nt.nodes.new("ShaderNodeTexImage")
  tex.image = img
  nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
  nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
  return mat


def create_doosan_decals() -> None:
  # 1. Boom DOOSAN plate (dark charcoal trapezoid backing + bold white DOOSAN)
  W, H = 512, 128
  arr = np.full((H, W, 3), (0.10, 0.11, 0.13), dtype=np.float32)
  arr[4:H - 4, 4:W - 4] = (0.14, 0.15, 0.17)
  _draw_text(arr, "DOOSAN", x0=56, y0=28, scale=11, color=(0.95, 0.96, 0.98), bold=2)
  _array_to_decal_mat("M_DECAL_DOOSAN", arr, rough=0.38)

  # 2. Lower Skirt DX60E-9C badge (dark grey skirt + bold white DX60E-9C with orange X accent)
  W, H = 512, 128
  arr = np.full((H, W, 3), (0.15, 0.16, 0.18), dtype=np.float32)
  _draw_text(arr, "DX60E-9C", x0=30, y0=32, scale=9, color=(0.94, 0.95, 0.97), bold=2)
  # Signature Doosan orange accent stripe inside the X
  arr[54:74, 88:132] = (0.92, 0.38, 0.08)
  _array_to_decal_mat("M_DECAL_DX60", arr, rough=0.40)

  # 3. Rear counterweight warning banner (orange-red left danger block + white right warning zone)
  W, H = 512, 192
  arr = np.full((H, W, 3), (0.93, 0.93, 0.91), dtype=np.float32)
  # Left orange/red danger zone
  arr[10:H - 10, 10:190] = (0.86, 0.24, 0.08)
  # Yellow caution triangle inside left zone
  for r in range(56):
    hw = int(r * 0.65)
    cy = 48 + r
    arr[cy, max(18, 72 - hw):min(180, 72 + hw + 1)] = (0.98, 0.80, 0.08)
  _draw_text(arr, "!", x0=64, y0=64, scale=4, color=(0.12, 0.12, 0.12), bold=1)
  # Crisp red Chinese-style warning text bars on white side
  arr[52:74, 212:482] = (0.78, 0.16, 0.10)
  arr[92:112, 212:468] = (0.78, 0.16, 0.10)
  arr[138:152, 260:478] = (0.18, 0.42, 0.72)
  # Border frame
  arr[0:6, :] = (0.82, 0.34, 0.10)
  arr[H - 6:H, :] = (0.82, 0.34, 0.10)
  _array_to_decal_mat("M_DECAL_WARN_REAR", arr, rough=0.32)

  # 4. Blue Fleet Plate (#13)
  W, H = 256, 160
  arr = np.full((H, W, 3), (0.12, 0.42, 0.78), dtype=np.float32)
  arr[8:H - 8, 8:W - 8] = (0.18, 0.56, 0.88)
  arr[14:H - 14, 14:W - 14] = (0.14, 0.48, 0.82)
  _draw_text(arr, "13", x0=68, y0=42, scale=11, color=(0.96, 0.97, 0.99), bold=2)
  _array_to_decal_mat("M_DECAL_BLUE_13", arr, rough=0.35)


def add_curved_decal_arc(name, cx, cy, z_center, radius, height, ang_start, ang_end, mat_name, segs=14, col=None):
  """Curved cylindrical decal sheet that hugs a rounded counterweight with 0..1 UVs and zero floating corners."""
  import bmesh
  mesh = bpy.data.meshes.new(name)
  bm = bmesh.new()
  uv_layer = bm.loops.layers.uv.new("UVMap")
  z0 = z_center - height * 0.5
  z1 = z_center + height * 0.5
  v_bot = []
  v_top = []
  for i in range(segs + 1):
    t = i / segs
    ang = ang_start + (ang_end - ang_start) * t
    px = cx + math.cos(ang) * radius
    py = cy + math.sin(ang) * radius
    v_bot.append(bm.verts.new((px, py, z0)))
    v_top.append(bm.verts.new((px, py, z1)))
  for i in range(segs):
    f = bm.faces.new([v_bot[i], v_bot[i + 1], v_top[i + 1], v_top[i]])
    u0 = i / segs
    u1 = (i + 1) / segs
    f.loops[0][uv_layer].uv = (u0, 0.0)
    f.loops[1][uv_layer].uv = (u1, 0.0)
    f.loops[2][uv_layer].uv = (u1, 1.0)
    f.loops[3][uv_layer].uv = (u0, 1.0)
  bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
  bm.to_mesh(mesh)
  bm.free()
  mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
  obj = bpy.data.objects.new(name, mesh)
  obj.data.materials.append(kit.get_mat(mat_name))
  (col or bpy.context.scene.collection).objects.link(obj)
  return obj


def add_oriented_decal(name, center, size, rot, mat_name, col=None):
  obj = kit.add_decal_plate(name, center, size, mat_name, col=col)
  obj.rotation_euler = Euler(rot, "XYZ")
  return obj


def build_track_side(prefix: str, sy: float, col):
  # Compact 6t excavator undercarriage: length ~2.48 m, shoe width 0.40 m, height 0.58 m
  kit.add_box(f"{prefix}_beam", (0.0, sy, 0.29), (2.00, 0.28, 0.24), "M_MUD_TRACK", bevel=0.025, col=col)
  out_s = 1.0 if sy > 0 else -1.0
  # Side track guard + stepped foot cutout detail
  kit.add_box(f"{prefix}_guard", (0.0, sy + out_s * 0.15, 0.25), (1.72, 0.05, 0.15), "M_DARK_STEEL", bevel=0.012, col=col)
  # Rear drive sprocket + final drive planetary hub
  kit.add_cyl(f"{prefix}_sprocket", (-1.00, sy, 0.29), 0.265, 0.34, "M_MUD_TRACK", axis="Y", segs=28, bevel=0.018, col=col)
  kit.add_cyl(f"{prefix}_sp_hub", (-1.00, sy + out_s * 0.19, 0.29), 0.145, 0.09, "M_CW_SCUFFED", axis="Y", segs=22, bevel=0.01, col=col)
  # Front idler wheel
  kit.add_cyl(f"{prefix}_idler", (1.00, sy, 0.29), 0.255, 0.34, "M_MUD_TRACK", axis="Y", segs=28, bevel=0.018, col=col)
  kit.add_cyl(f"{prefix}_idler_hub", (1.00, sy + out_s * 0.18, 0.29), 0.10, 0.06, "M_DARK_STEEL", axis="Y", segs=16, col=col)
  # 5 bottom rollers + 1 top carrier roller
  for i in range(5):
    rx = -0.68 + i * 0.34
    kit.add_cyl(f"{prefix}_broll_{i}", (rx, sy, 0.11), 0.075, 0.33, "M_DARK_STEEL", axis="Y", segs=16, col=col)
  kit.add_cyl(f"{prefix}_troll", (0.0, sy, 0.49), 0.068, 0.31, "M_DARK_STEEL", axis="Y", segs=16, col=col)
  # Continuous track chain + 18 grouser shoes top & bottom + wrap-around end shoes
  kit.add_box(f"{prefix}_belt_b", (0.0, sy, 0.042), (2.04, 0.38, 0.065), "M_DARK_STEEL", bevel=0.008, col=col)
  kit.add_box(f"{prefix}_belt_t", (0.0, sy, 0.548), (2.04, 0.38, 0.060), "M_DARK_STEEL", bevel=0.008, col=col)
  for i in range(18):
    gx = -0.96 + i * (1.92 / 17.0)
    kit.add_box(f"{prefix}_sb_{i}", (gx, sy, 0.014), (0.088, 0.41, 0.028), "M_MUD_TRACK", bevel=0.004, col=col)
    kit.add_box(f"{prefix}_st_{i}", (gx, sy, 0.578), (0.088, 0.41, 0.028), "M_MUD_TRACK", bevel=0.004, col=col)
  for sx in (-1.00, 1.00):
    for k in range(7):
      ang = -math.pi * 0.48 + k * (math.pi * 0.96 / 6.0)
      cx = sx + (1.0 if sx > 0 else -1.0) * math.cos(ang) * 0.285
      cz = 0.29 + math.sin(ang) * 0.285
      kit.add_box(
          f"{prefix}_es_{sx}_{k}",
          (cx, sy, cz),
          (0.082, 0.40, 0.032),
          "M_MUD_TRACK",
          rot=(0, -ang + math.pi / 2, 0),
          bevel=0.004,
          col=col,
      )


def build_doosan_dx60e() -> dict[str, bpy.types.Collection]:
  kit.clear_scene()
  col_under = bpy.data.collections.new("undercarriage")
  col_house = bpy.data.collections.new("upper_house")
  col_boom = bpy.data.collections.new("boom")
  col_stick = bpy.data.collections.new("stick")
  col_bucket = bpy.data.collections.new("bucket")
  for c in (col_under, col_house, col_boom, col_stick, col_bucket):
    bpy.context.scene.collection.children.link(c)

  # =========================================================================
  # 1. UNDERCARRIAGE + FRONT HYDRAULIC BACKFILL DOZER BLADE
  # =========================================================================
  build_track_side("trk_l", 0.76, col_under)
  build_track_side("trk_r", -0.76, col_under)
  # X-frame carbody & slew ring
  kit.add_box("x_carbody", (0.0, 0.0, 0.36), (1.10, 1.22, 0.22), "M_DARK_STEEL", bevel=0.025, col=col_under)
  for sx in (-0.54, 0.54):
    for sy in (-0.48, 0.48):
      kit.add_tube(f"xleg_{sx}_{sy}", (0.0, 0.0, 0.36), (sx, sy * 1.48, 0.31), 0.095, "M_DARK_STEEL", segs=12, col=col_under)
  kit.add_cyl("slew_ring", (0.0, 0.0, 0.56), 0.46, 0.20, "M_DARK_STEEL", axis="Z", segs=32, bevel=0.015, col=col_under)

  # Front Backfill Dozer Blade (signature DX60E-9C detail!)
  for sy in (-0.36, 0.36):
    # Push arm beams connecting carbody front clevis to blade rear
    kit.add_tube(f"blade_arm_{sy}", (0.48, sy, 0.30), (1.46, sy, 0.21), 0.055, "M_MUD_TRACK", segs=12, col=col_under)
    kit.add_cyl(f"blade_pin_{sy}", (0.48, sy, 0.30), 0.06, 0.14, "M_DARK_STEEL", axis="Y", segs=14, col=col_under)
  # Heavy cross-tube behind blade
  kit.add_cyl("blade_cross_tube", (1.36, 0.0, 0.22), 0.075, 0.82, "M_MUD_TRACK", axis="Y", segs=18, col=col_under)
  # Central blade lift hydraulic cylinder with mirror-chrome rod!
  kit.add_tube("blade_cyl", (0.56, 0.0, 0.40), (1.06, 0.0, 0.30), 0.052, "M_DARK_STEEL", segs=16, col=col_under)
  kit.add_tube("blade_rod", (1.02, 0.0, 0.31), (1.38, 0.0, 0.24), 0.032, "M_CHROME", segs=16, col=col_under)
  kit.add_cyl("blade_cpin", (1.38, 0.0, 0.24), 0.05, 0.14, "M_DARK_STEEL", axis="Y", segs=14, col=col_under)
  # Watertight curved steel backfill moldboard (width 1.92 m)
  blade_curve = [(1.66, 0.04), (1.56, 0.12), (1.52, 0.24), (1.55, 0.35), (1.60, 0.41)]
  kit.add_curved_shell("dozer_moldboard", blade_curve, 0.045, 0.0, 1.92, "M_BUCKET_STEEL", col=col_under)
  # Top lip reinforcement & bottom cutting edge + end gussets
  kit.add_box("dozer_cut_edge", (1.67, 0.0, 0.035), (0.08, 1.94, 0.035), "M_CW_SCUFFED", bevel=0.006, col=col_under)
  for sy in (-0.95, 0.95):
    kit.add_box(f"dozer_end_{sy}", (1.58, sy, 0.22), (0.18, 0.035, 0.36), "M_BUCKET_STEEL", bevel=0.008, col=col_under)

  # =========================================================================
  # 2. 360° UPPER HOUSE + ROUNDED COUNTERWEIGHT + PANORAMIC GLASS CAB
  # =========================================================================
  # Dark charcoal lower skirt frame + rounded scuffed cast-iron rear counterweight bumper
  kit.add_box("house_skirt", (-0.06, 0.0, 0.795), (1.72, 1.84, 0.27), "M_DARK_SKIRT", bevel=0.04, col=col_house)
  kit.add_cyl("cw_bumper", (-0.56, 0.0, 0.81), 0.935, 0.30, "M_CW_SCUFFED", axis="Z", segs=40, bevel=0.045, col=col_house)
  # Rear bumper flush-mounted red reflectors (exact radius 0.936 on bumper arc!)
  for side_s in (-1.0, 1.0):
    ang = math.pi + side_s * math.radians(31)
    rx = -0.56 + math.cos(ang) * 0.934
    ry = math.sin(ang) * 0.934
    r_obj = kit.add_cyl(f"cw_refl_{side_s}", (rx, ry, 0.78), 0.032, 0.025, "M_RED_ACCENT", axis="X", segs=16, col=col_house)
    r_obj.rotation_euler = Euler((0, math.pi / 2, ang), "XYZ")
  # Crisp DX60E-9C model decals on BOTH sides of dark skirt!
  add_oriented_decal("decal_dx60_r", (-0.18, -0.928, 0.81), (0.64, 0.012, 0.16), (0, 0, 0), "M_DECAL_DX60", col=col_house)
  add_oriented_decal("decal_dx60_l", (-0.18, 0.928, 0.81), (0.64, 0.012, 0.16), (0, 0, math.pi), "M_DECAL_DX60", col=col_house)

  # Doosan Burnt-Orange upper counterweight & right engine/hydraulic hood (stepped Z to eliminate coplanar Z-fighting!)
  kit.add_cyl("cw_orange_upper", (-0.56, 0.0, 1.30), 0.92, 0.68, "M_DOOSAN_ORANGE", axis="Z", segs=40, bevel=0.065, col=col_house)
  kit.add_box("engine_hood_r", (0.04, -0.34, 1.275), (1.30, 1.14, 0.65), "M_DOOSAN_ORANGE", bevel=0.065, col=col_house)
  # Tapered front-right hood nose
  kit.add_box("hood_front_r", (0.58, -0.44, 1.23), (0.42, 0.92, 0.54), "M_DOOSAN_ORANGE", bevel=0.055, col=col_house)
  # Front-right blue #13 plate + black recessed latch handle
  add_oriented_decal("decal_blue_13", (0.798, -0.46, 1.24), (0.012, 0.26, 0.16), (0, 0, 0), "M_DECAL_BLUE_13", col=col_house)
  kit.add_box("hood_front_handle", (0.795, -0.46, 1.40), (0.03, 0.14, 0.045), "M_DARK_STEEL", bevel=0.008, col=col_house)

  # Signature Rear-Right & Rear-Left Louvered Radiator Grilles (tightly recessed on counterweight arc!)
  for side_s in (-1.0, 1.0):
    for lz in range(6):
      ang = side_s * math.radians(46)
      cx = -0.56 - math.cos(ang) * 0.905
      cy = side_s * math.sin(abs(ang)) * 0.905
      kit.add_box(
          f"rear_louver_{side_s}_{lz}",
          (cx, cy, 1.07 + lz * 0.070),
          (0.045, 0.40, 0.034),
          "M_DARK_STEEL",
          rot=(0, 0, -ang),
          bevel=0.005,
          col=col_house,
      )
  # Right side diagonal ventilation louvers + black chevron accent panel
  for lz in range(6):
    kit.add_box(f"side_louver_{lz}", (-0.54, -0.916, 1.04 + lz * 0.068), (0.24, 0.022, 0.032), "M_DARK_STEEL", rot=(0, 0.22, 0), col=col_house)
  kit.add_box("side_accent_blk", (0.14, -0.915, 1.06), (0.56, 0.022, 0.20), "M_DARK_SKIRT", bevel=0.01, col=col_house)

  # Curved Rear Counterweight Safety Warning Banner (hugs counterweight arc seamlessly!)
  add_curved_decal_arc(
      "decal_warn_rear",
      cx=-0.56,
      cy=0.0,
      z_center=1.28,
      radius=0.928,
      height=0.26,
      ang_start=math.pi + math.radians(22),
      ang_end=math.pi - math.radians(22),
      mat_name="M_DECAL_WARN_REAR",
      segs=16,
      col=col_house,
  )
  # Rear inspection handle & exhaust tailpipe + air pre-cleaner cap
  kit.add_box("rear_latch", (-1.482, 0.0, 1.05), (0.03, 0.14, 0.07), "M_DARK_STEEL", bevel=0.008, col=col_house)
  kit.add_tube("exhaust_pipe", (-0.82, 0.26, 1.56), (-0.98, 0.26, 1.80), 0.042, "M_DARK_STEEL", segs=16, col=col_house)
  kit.add_cyl("air_cleaner_cap", (0.06, -0.32, 1.72), 0.075, 0.18, "M_DARK_STEEL", axis="Z", segs=18, bevel=0.015, col=col_house)

  # --- Left-Side Panoramic Dark-Charcoal ROPS Cab with REAL Translucent Glass + Visible Interior ---
  CY = 0.36
  kit.add_box("cab_floor", (0.18, CY, 0.98), (1.36, 0.94, 0.10), "M_DARK_SKIRT", bevel=0.02, col=col_house)
  kit.add_box("cab_roof", (0.16, CY, 2.46), (1.38, 0.96, 0.11), "M_DARK_SKIRT", bevel=0.045, col=col_house)
  # 4 sturdy curved-style ROPS pillars + mid-front crossbar
  for px in (-0.48, 0.82):
    for py in (CY - 0.44, CY + 0.44):
      kit.add_tube(f"cab_pil_{px}_{py}", (px, py, 1.00), (px, py, 2.44), 0.044, "M_DARK_SKIRT", segs=14, col=col_house)
  # Horizontal window rails (top, mid-front, lower rear sill)
  kit.add_tube("cab_front_midbar", (0.83, CY - 0.44, 1.48), (0.83, CY + 0.44, 1.48), 0.026, "M_DARK_SKIRT", col=col_house)
  kit.add_box("cab_rear_sill", (-0.48, CY, 1.32), (0.08, 0.92, 0.60), "M_DOOSAN_ORANGE", bevel=0.02, col=col_house)
  kit.add_box("cab_door_lower", (0.18, CY + 0.45, 1.24), (1.24, 0.06, 0.46), "M_DARK_SKIRT", bevel=0.015, col=col_house)
  kit.add_tube("cab_door_mullion", (0.14, CY + 0.45, 1.02), (0.14, CY + 0.45, 2.42), 0.026, "M_DARK_SKIRT", col=col_house)

  # REAL Translucent Glass Panes (kept native M_GLASS!)
  kit.add_box("cab_win_f_top", (0.82, CY, 1.96), (0.025, 0.82, 0.88), "M_GLASS", col=col_house)
  kit.add_box("cab_win_f_bot", (0.82, CY, 1.24), (0.025, 0.82, 0.42), "M_GLASS", col=col_house)
  kit.add_box("cab_win_l", (0.18, CY + 0.45, 1.94), (1.20, 0.025, 0.94), "M_GLASS", col=col_house)
  kit.add_box("cab_win_r", (0.18, CY - 0.45, 1.88), (1.20, 0.025, 1.06), "M_GLASS", col=col_house)
  kit.add_box("cab_win_rear", (-0.48, CY, 2.02), (0.025, 0.82, 0.78), "M_GLASS", col=col_house)

  # Visible Cab Interior (grey high-back seat, twin joysticks, front travel levers!)
  kit.add_box("seat_base", (0.02, CY, 1.24), (0.44, 0.44, 0.12), "M_CW_SCUFFED", bevel=0.02, col=col_house)
  kit.add_box("seat_back", (-0.18, CY, 1.56), (0.11, 0.42, 0.56), "M_CW_SCUFFED", rot=(0, -0.14, 0), bevel=0.02, col=col_house)
  kit.add_box("seat_head", (-0.23, CY, 1.88), (0.09, 0.24, 0.16), "M_CW_SCUFFED", bevel=0.02, col=col_house)
  for jy in (CY - 0.26, CY + 0.26):
    kit.add_box(f"armrest_{jy}", (0.12, jy, 1.38), (0.36, 0.10, 0.12), "M_DARK_STEEL", bevel=0.015, col=col_house)
    kit.add_tube(f"joystick_{jy}", (0.24, jy, 1.42), (0.28, jy, 1.66), 0.018, "M_DARK_STEEL", col=col_house)
  for ly in (CY - 0.10, CY + 0.10):
    kit.add_tube(f"travel_lever_{ly}", (0.58, ly, 1.04), (0.50, ly, 1.54), 0.015, "M_DARK_STEEL", col=col_house)

  # Cab Exterior Accessories: Top-left LED work light, front wiper, right rearview mirror on stalk
  kit.add_box("cab_led_fl", (0.86, CY + 0.36, 2.48), (0.09, 0.11, 0.09), "M_HEADLIGHT", bevel=0.012, col=col_house)
  kit.add_tube("cab_wiper", (0.85, CY - 0.26, 2.34), (0.85, CY + 0.10, 1.84), 0.010, "M_DARK_STEEL", col=col_house)
  kit.add_tube("mirror_stalk", (0.28, CY - 0.46, 1.72), (0.26, CY - 0.56, 2.02), 0.012, "M_DARK_STEEL", col=col_house)
  kit.add_box("mirror_head", (0.26, CY - 0.58, 2.08), (0.07, 0.14, 0.24), "M_DARK_SKIRT", bevel=0.012, col=col_house)

  # Boom Swing Post / Clevis Bracket mounted to front frame
  Y_ARM = -0.14
  kit.add_box("boom_bracket_base", (0.86, Y_ARM, 1.02), (0.42, 0.44, 0.38), "M_DARK_STEEL", bevel=0.025, col=col_house)
  for sy in (Y_ARM - 0.18, Y_ARM + 0.18):
    kit.add_box(f"boom_ear_{sy}", (0.96, sy, 1.18), (0.34, 0.06, 0.32), "M_DARK_STEEL", bevel=0.015, col=col_house)

  # =========================================================================
  # 3. GOOSENECK DOOSAN BOOM -> STICK -> QUICK-COUPLER -> 3-TOOTH NARROW BUCKET
  # =========================================================================
  P_FOOT = Vector((0.96, Y_ARM, 1.22))
  P_STICK = Vector((3.42, Y_ARM, 3.62))
  P_QC_F = Vector((2.38, Y_ARM, 1.56))  # Stick tip pin
  P_QC_R = Vector((2.66, Y_ARM, 1.48))  # Quick-coupler rear linkage pin
  P_RK = Vector((2.94, Y_ARM, 1.94))    # Bucket cylinder rod tip / rocker pin

  # Curved gooseneck main boom (exact coordinates connecting P_FOOT -> P_STICK)
  boom_poly = [
      (0.84, 1.10), (1.16, 1.12), (1.92, 2.52), (3.44, 3.44),
      (3.52, 3.74), (1.72, 3.04), (1.42, 2.74), (0.78, 1.38),
  ]
  kit.add_extruded_poly("main_boom", boom_poly, Y_ARM, 0.26, "M_DOOSAN_ORANGE", bevel=0.022, col=col_boom)
  kit.add_cyl("pin_boom_foot", P_FOOT, 0.095, 0.44, "M_DARK_STEEL", axis="Y", segs=20, col=col_boom)
  kit.add_cyl("pin_boom_stick", P_STICK, 0.095, 0.42, "M_DARK_STEEL", axis="Y", segs=20, col=col_boom)

  # Crisp DOOSAN decals on BOTH flanks of the upper boom!
  boom_ang = -math.atan2(3.58 - 2.86, 3.40 - 1.75)  # aligned cleanly with upper boom slope
  add_oriented_decal("decal_doosan_r", (2.56, Y_ARM - 0.138, 3.24), (0.86, 0.012, 0.18), (0, boom_ang, 0), "M_DECAL_DOOSAN", col=col_boom)
  add_oriented_decal("decal_doosan_l", (2.56, Y_ARM + 0.138, 3.24), (0.86, 0.012, 0.18), (0, -boom_ang, math.pi), "M_DECAL_DOOSAN", col=col_boom)

  # Signature Single Central Front Boom Lift Cylinder + Protective Front Guard (prominent & clean!)
  kit.add_tube("boom_cyl_barrel", (1.16, Y_ARM, 0.96), (1.54, Y_ARM, 1.76), 0.068, "M_DARK_STEEL", segs=18, col=col_boom)
  kit.add_box("boom_cyl_guard", (1.42, Y_ARM, 1.38), (0.04, 0.18, 0.84), "M_DARK_STEEL", rot=(0, -0.43, 0), bevel=0.008, col=col_boom)
  kit.add_tube("boom_cyl_rod", (1.52, Y_ARM, 1.72), (1.84, Y_ARM, 2.40), 0.042, "M_CHROME", segs=16, col=col_boom)
  kit.add_cyl("boom_cyl_pin_bot", (1.16, Y_ARM, 0.96), 0.06, 0.28, "M_DARK_STEEL", axis="Y", segs=16, col=col_boom)
  kit.add_cyl("boom_cyl_pin_top", (1.84, Y_ARM, 2.40), 0.065, 0.30, "M_DARK_STEEL", axis="Y", segs=16, col=col_boom)

  # Top-Mounted Stick Cylinder (barrel + mirror-chrome piston rod)
  kit.add_tube("stick_cyl_barrel", (1.72, Y_ARM, 3.04), (2.66, Y_ARM, 3.52), 0.064, "M_DARK_STEEL", segs=18, col=col_boom)
  kit.add_tube("stick_cyl_rod", (2.62, Y_ARM, 3.50), (3.54, Y_ARM, 3.96), 0.038, "M_CHROME", segs=16, col=col_boom)
  kit.add_cyl("stick_cyl_pin_a", (1.72, Y_ARM, 3.04), 0.06, 0.26, "M_DARK_STEEL", axis="Y", segs=16, col=col_boom)
  kit.add_cyl("stick_cyl_pin_b", (3.54, Y_ARM, 3.96), 0.065, 0.30, "M_DARK_STEEL", axis="Y", segs=16, col=col_boom)
  # Hydraulic hardlines & flexible hoses along boom spine
  for hy in (-0.09, 0.09):
    kit.add_tube(f"boom_hose_a_{hy}", (0.98, Y_ARM + hy, 1.48), (1.68, Y_ARM + hy, 2.98), 0.018, "M_DARK_STEEL", segs=10, col=col_boom)
    kit.add_tube(f"boom_hose_b_{hy}", (1.68, Y_ARM + hy, 2.98), (3.32, Y_ARM + hy, 3.70), 0.018, "M_DARK_STEEL", segs=10, col=col_boom)

  # Dipper Stick (spans P_STICK=(3.42, 3.62) & top lug (3.54, 3.96) cleanly down to P_QC_F=(2.38, 1.56)!)
  stick_poly = [
      (3.26, 3.56), (3.54, 4.02), (3.70, 3.72),
      (2.50, 1.50), (2.26, 1.58),
  ]
  kit.add_extruded_poly("dipper_stick", stick_poly, Y_ARM, 0.21, "M_DOOSAN_ORANGE", bevel=0.018, col=col_stick)
  kit.add_cyl("pin_stick_tip", P_QC_F, 0.075, 0.36, "M_DARK_STEEL", axis="Y", segs=18, col=col_stick)

  # Bucket Curl Cylinder (mounted on front spine of stick) + 4-Bar Linkage (100% solid!)
  kit.add_tube("bkt_cyl_barrel", (3.52, Y_ARM, 3.44), (3.12, Y_ARM, 2.48), 0.058, "M_DARK_STEEL", segs=16, col=col_stick)
  kit.add_tube("bkt_cyl_rod", (3.14, Y_ARM, 2.52), P_RK, 0.036, "M_CHROME", segs=16, col=col_stick)
  kit.add_cyl("pin_bkt_cyl_base", (3.52, Y_ARM, 3.44), 0.055, 0.26, "M_DARK_STEEL", axis="Y", segs=14, col=col_stick)
  for sy in (Y_ARM - 0.13, Y_ARM + 0.13):
    # Rocker guide links from stick side boss to cylinder tip P_RK
    kit.add_tube(f"rocker_{sy}", (2.66, sy, 2.12), (P_RK.x, sy, P_RK.z), 0.036, "M_BUCKET_STEEL", segs=12, col=col_stick)
    # Dogbone H-link from P_RK directly to quick-coupler rear pin P_QC_R!
    kit.add_tube(f"hlink_{sy}", (P_RK.x, sy, P_RK.z), (P_QC_R.x, sy, P_QC_R.z), 0.042, "M_BUCKET_STEEL", segs=12, col=col_bucket)
  kit.add_cyl("pin_rocker_stick", (2.66, Y_ARM, 2.12), 0.055, 0.34, "M_DARK_STEEL", axis="Y", segs=16, col=col_stick)
  kit.add_cyl("pin_rocker_tip", P_RK, 0.062, 0.36, "M_DARK_STEEL", axis="Y", segs=16, col=col_stick)
  kit.add_cyl("pin_qc_rear", P_QC_R, 0.068, 0.36, "M_DARK_STEEL", axis="Y", segs=18, col=col_bucket)

  # --- Heavy Cast-Steel Hydraulic Quick-Coupler (快换接头, matches 15a4 / 659a / 793c!) ---
  P_BKT_A = Vector((2.26, Y_ARM, 1.14))  # Bucket front pin
  P_BKT_B = Vector((2.54, Y_ARM, 1.10))  # Bucket rear pin
  qc_poly = [
      (2.28, 1.62), (2.74, 1.54), (2.66, 1.04), (2.18, 1.08),
  ]
  for sy in (Y_ARM - 0.11, Y_ARM + 0.11):
    kit.add_extruded_poly(f"qc_cheek_{sy}", qc_poly, sy, 0.065, "M_BUCKET_STEEL", bevel=0.012, col=col_bucket)
  # Solid quick-coupler center housing + rear safety hook + bottom dual bucket pins
  kit.add_box("qc_core", (2.46, Y_ARM, 1.34), (0.34, 0.18, 0.34), "M_BUCKET_STEEL", rot=(0, 0.20, 0), bevel=0.018, col=col_bucket)
  kit.add_cyl("pin_bkt_a", P_BKT_A, 0.068, 0.36, "M_DARK_STEEL", axis="Y", segs=18, col=col_bucket)
  kit.add_cyl("pin_bkt_b", P_BKT_B, 0.068, 0.36, "M_DARK_STEEL", axis="Y", segs=18, col=col_bucket)
  # Auxiliary hydraulic hoses curving from stick down to quick-coupler
  kit.add_tube("qc_aux_hose_1", (2.76, Y_ARM + 0.14, 2.38), (2.46, Y_ARM + 0.16, 1.52), 0.016, "M_DARK_STEEL", segs=10, col=col_stick)

  # --- Watertight Narrow 3-Tooth Trenching Bucket (100% Welded to P_BKT_A & P_BKT_B!) ---
  BKT_W = 0.44  # Authentic narrow trenching bucket width
  # Heavy twin mounting ears welded directly onto top of bucket shell & wrapping P_BKT_A/B
  ear_poly = [(2.16, 1.20), (2.64, 1.16), (2.62, 0.86), (2.10, 0.90)]
  for sy in (Y_ARM - 0.135, Y_ARM + 0.135):
    kit.add_extruded_poly(f"bkt_ear_{sy}", ear_poly, sy, 0.055, "M_BUCKET_STEEL", bevel=0.01, col=col_bucket)
  # Continuous watertight curved bucket back/floor shell (opening faces forward-down toward blade)
  bkt_curve = [
      (2.14, 1.00), (2.56, 0.96), (2.68, 0.72), (2.64, 0.44),
      (2.44, 0.24), (2.16, 0.22), (1.92, 0.34),
  ]
  kit.add_curved_shell("bucket_shell", bkt_curve, 0.055, Y_ARM, BKT_W, "M_BUCKET_STEEL", col=col_bucket)
  # Watertight thick side cheek walls + beveled side cutters
  side_poly = [
      (2.14, 1.00), (2.56, 0.96), (2.68, 0.72), (2.64, 0.44),
      (2.44, 0.24), (2.16, 0.22), (1.92, 0.34), (2.06, 0.66),
  ]
  for sy in (Y_ARM - BKT_W * 0.5 + 0.025, Y_ARM + BKT_W * 0.5 - 0.025):
    kit.add_extruded_poly(f"bkt_side_{sy}", side_poly, sy, 0.048, "M_BUCKET_STEEL", bevel=0.008, col=col_bucket)
  # Heavy cutting lip + 3 forged digging teeth (exact 3-tooth narrow bucket from photo 15a4!)
  kit.add_box("bkt_lip", (1.92, Y_ARM, 0.34), (0.14, BKT_W + 0.02, 0.055), "M_CW_SCUFFED", rot=(0, -0.45, 0), bevel=0.008, col=col_bucket)
  for ty in (-0.15, 0.0, 0.15):
    kit.add_box(f"bkt_tooth_{ty}", (1.79, Y_ARM + ty, 0.40), (0.20, 0.068, 0.052), "M_CW_SCUFFED", rot=(0, -0.45, 0), bevel=0.012, col=col_bucket)
  # Forged rear lifting eye hook on back spine of bucket (from photo 793c!)
  kit.add_box("bkt_lift_hook", (2.71, Y_ARM, 0.64), (0.11, 0.045, 0.14), "M_DARK_STEEL", bevel=0.012, col=col_bucket)

  return {
      "undercarriage": col_under,
      "upper_house": col_house,
      "boom": col_boom,
      "stick": col_stick,
      "bucket": col_bucket,
  }


def setup_materials() -> None:
  kit.setup_native_detail_materials()
  create_doosan_decals()
  # Authentic Doosan Burnt Orange (#E66B20 -> linear ~ 0.78, 0.16, 0.025) with realistic urban grime/wear
  kit.build_weathered_pbr_mat(
      "M_DOOSAN_ORANGE",
      (0.76, 0.155, 0.022),
      (0.28, 0.25, 0.22),
      metallic=0.16,
      rough_base=0.40,
      dust_amt=0.22,
      ao_dist=0.55,
      mode="low_mud",
      noise_scale=5.2,
      bump_strength=0.10,
  )
  # Dark charcoal cab ROPS & lower skirt
  kit.build_weathered_pbr_mat(
      "M_DARK_SKIRT",
      (0.11, 0.12, 0.14),
      (0.26, 0.24, 0.22),
      metallic=0.35,
      rough_base=0.46,
      dust_amt=0.26,
      ao_dist=0.45,
      mode="low_mud",
      noise_scale=6.0,
      bump_strength=0.10,
  )
  # Heavily scuffed/weathered rear counterweight bumper & worn bucket teeth
  kit.build_weathered_pbr_mat(
      "M_CW_SCUFFED",
      (0.26, 0.25, 0.24),
      (0.42, 0.36, 0.29),
      metallic=0.58,
      rough_base=0.50,
      dust_amt=0.42,
      ao_dist=0.40,
      mode="z_dust",
      noise_scale=7.5,
      bump_strength=0.18,
  )
  # Dark structural steel (boom cylinders, rollers, pins, hoses)
  kit.build_weathered_pbr_mat(
      "M_DARK_STEEL",
      (0.08, 0.085, 0.095),
      (0.24, 0.22, 0.19),
      metallic=0.52,
      rough_base=0.48,
      dust_amt=0.24,
      ao_dist=0.45,
      mode="low_mud",
      noise_scale=5.5,
      bump_strength=0.12,
  )
  # Mud-caked tracks & blade arms
  kit.build_weathered_pbr_mat(
      "M_MUD_TRACK",
      (0.16, 0.14, 0.12),
      (0.32, 0.28, 0.23),
      metallic=0.32,
      rough_base=0.72,
      dust_amt=0.55,
      ao_dist=0.38,
      mode="low_mud",
      noise_scale=7.0,
      bump_strength=0.22,
  )
  # Greasy mud-coated quick-coupler & narrow trenching bucket
  kit.build_weathered_pbr_mat(
      "M_BUCKET_STEEL",
      (0.14, 0.14, 0.14),
      (0.34, 0.32, 0.29),
      metallic=0.48,
      rough_base=0.58,
      dust_amt=0.48,
      ao_dist=0.38,
      mode="low_mud",
      noise_scale=8.5,
      bump_strength=0.22,
  )


def render_rear_qa(preview_out: pathlib.Path, cam_dist: float, target_z: float) -> None:
  scene = bpy.context.scene
  cam_obj = scene.camera
  # Rear-left 3/4 view to inspect counterweight, warning banner, louvers, cab rear & tracks
  cam_pos = Vector((-cam_dist * 0.72, cam_dist * 0.68, target_z + cam_dist * 0.26))
  cam_obj.location = cam_pos
  cam_obj.rotation_euler = (Vector((0.1, 0.0, target_z)) - cam_pos).to_track_quat("-Z", "Y").to_euler()
  scene.render.filepath = str(preview_out)
  bpy.ops.render.render(write_still=True)
  print(f"[kit] Rendered Rear QA preview -> {preview_out}")


def main() -> None:
  t0 = time.time()
  cols = build_doosan_dx60e()
  setup_materials()
  all_export = []
  for bname, col in cols.items():
    all_export.extend(
        kit.bake_body_preserving_native_mats(col, bname, BAKE_DIR, TEX_DIR, MESH_DIR, bake_metallic=0.22, res=512)
    )
  kit.export_glb_and_render_preview(all_export, GLB_OUT, PREVIEW_OUT, cam_dist=8.6, target_z=1.75)
  render_rear_qa(PREVIEW_REAR_OUT, cam_dist=7.6, target_z=1.50)
  print(f"[DONE] Doosan DX60E-9C High-Craft finished in {time.time() - t0:.1f}s!")


if __name__ == "__main__":
  main()
