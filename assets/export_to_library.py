"""Export MuJoCo SimReady machinery models into the unified 3D Machinery Library (.glb + catalog.json).

Reads each model's compiled MuJoCo `model.xml`, evaluates exact assembled world transforms
via `mj_forward`, attaches full PBR textures & materials, converts from MuJoCo (+Z up)
to glTF (+Y up), and writes standalone `.glb` files + `catalog.json` for the 3D gallery.
"""

from __future__ import annotations

import json
import math
import pathlib
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from PIL import Image
import trimesh
from trimesh.visual.material import PBRMaterial
from trimesh.visual.texture import TextureVisuals

SCRATCH_DIR = pathlib.Path(r"C:\Users\twu\.gemini\antigravity\scratch")
LIB_DIR = SCRATCH_DIR / "machinery_library"
MODELS_DIR = LIB_DIR / "models"

# Registry of created models (add new models here and re-run to publish to gallery!)
MODEL_REGISTRY = [
    {
        "id": "sany_sw956e",
        "name": "SANY SW956E",
        "subtitle": "纯电动轮式装载机",
        "brand": "三一重工 SANY",
        "category": "装载机",
        "xml_path": str(SCRATCH_DIR / "sany_sw956e_sim" / "sany_sw956e" / "model.xml"),
        "project_dir": str(SCRATCH_DIR / "sany_sw956e_sim"),
        "specs": {
            "整机重量": "19.0 t",
            "额定载重": "5.8 t",
            "标准斗容": "3.5 m³",
            "外形尺寸": "8.76 × 3.10 × 3.54 m",
            "转向方式": "中央铰接折腰 (±38°)",
            "驱动方式": "四轮独立电驱 (4WD)",
        },
        "tags": ["纯电动", "轮式装载机", "铰接转向", "7自由度", "含沙土仿真"],
        "camera_distance": 11.0,
        "camera_yaw_deg": 38.0,
        "camera_pitch_deg": 18.0,
        "created_at": "2026-12-12",
    },
    {
        "id": "komatsu_d475a",
        "name": "KOMATSU D475A (#10)",
        "subtitle": "矿用超大型履带推土机",
        "brand": "小松 KOMATSU",
        "category": "推土机",
        "xml_path": str(SCRATCH_DIR / "komatsu_d475a_sim" / "komatsu_d475a" / "model.xml"),
        "project_dir": str(SCRATCH_DIR / "komatsu_d475a_sim"),
        "specs": {
            "整机重量": "115.3 t",
            "推土铲宽": "6.20 m (半U型)",
            "铲斗容积": "27.2 m³",
            "外形尺寸": "11.6 × 6.20 × 4.65 m",
            "底盘形式": "低驱动重型履带 (差速转向)",
            "后工作装置": "巨型单齿松土器",
        },
        "tags": ["矿用重型", "履带推土机", "原地中心掉头", "11自由度", "单齿松土器"],
        "camera_distance": 14.5,
        "camera_yaw_deg": 42.0,
        "camera_pitch_deg": 18.0,
        "created_at": "2026-12-15",
    },
]


def _parse_xml_assets(xml_path: pathlib.Path) -> tuple[dict[str, pathlib.Path], dict[str, dict]]:
  """Parses mesh file paths & material texture/PBR attributes from MuJoCo model.xml."""
  tree = ET.parse(xml_path)
  root = tree.getroot()
  comp = root.find("compiler")
  meshdir = xml_path.parent / (comp.attrib.get("meshdir", "") if comp is not None else "")
  texdir = xml_path.parent / (comp.attrib.get("texturedir", "") if comp is not None else "")

  textures: dict[str, pathlib.Path] = {}
  meshes: dict[str, pathlib.Path] = {}
  materials: dict[str, dict] = {}

  asset = root.find("asset")
  if asset is not None:
    for tex in asset.findall("texture"):
      tname = tex.attrib.get("name")
      tfile = tex.attrib.get("file")
      if tname and tfile:
        textures[tname] = texdir / tfile
    for m in asset.findall("mesh"):
      mname = m.attrib.get("name")
      mfile = m.attrib.get("file")
      if mname and mfile:
        meshes[mname] = meshdir / mfile
    for mat in asset.findall("material"):
      mname = mat.attrib.get("name")
      if not mname:
        continue
      rgba = [float(x) for x in mat.attrib.get("rgba", "1 1 1 1").split()]
      metallic = float(mat.attrib.get("metallic", "0.0"))
      roughness = float(mat.attrib.get("roughness", "0.5"))
      rgb_tex = None
      rough_tex = None
      metal_tex = None
      for layer in mat.findall("layer"):
        role = layer.attrib.get("role", "")
        tref = layer.attrib.get("texture", "")
        if role == "rgb" and tref in textures:
          rgb_tex = textures[tref]
        elif role == "roughness" and tref in textures:
          rough_tex = textures[tref]
        elif role == "metallic" and tref in textures:
          metal_tex = textures[tref]
      materials[mname] = {
          "rgba": rgba,
          "metallic": metallic,
          "roughness": roughness,
          "rgb_tex": rgb_tex,
          "rough_tex": rough_tex,
          "metal_tex": metal_tex,
      }
  return meshes, materials


def export_mjcf_to_glb(xml_path: pathlib.Path, out_glb: pathlib.Path) -> dict:
  """Exports all visual meshes (`group == 2`) of a MuJoCo asset into one textured .glb."""
  mesh_files, mat_defs = _parse_xml_assets(xml_path)
  model = mujoco.MjModel.from_xml_path(str(xml_path))
  data = mujoco.MjData(model)
  mujoco.mj_forward(model, data)

  # MuJoCo (+Z up, +X front, +Y left) -> glTF (+Y up, +Z right/front)
  rot_z_to_y = trimesh.transformations.rotation_matrix(-math.pi / 2.0, [1, 0, 0])

  scene = trimesh.Scene()
  total_tris = 0
  mesh_count = 0

  for g in range(model.ngeom):
    if int(model.geom_group[g]) != 2:
      continue
    if int(model.geom_type[g]) != int(mujoco.mjtGeom.mjGEOM_MESH):
      continue
    mid = int(model.geom_dataid[g])
    mname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_MESH, mid)
    if not mname or mname not in mesh_files:
      continue
    obj_path = mesh_files[mname]
    if not obj_path.exists():
      continue

    loaded = trimesh.load(str(obj_path), force="mesh", process=False)
    if not isinstance(loaded, trimesh.Trimesh):
      continue

    # Apply owning BODY's exact world transform (raw .obj vertices are in body-local coords;
    # data.geom_xpos/xmat include MuJoCo's internal mesh-inertia centering & principal-axis rotation!)
    bid = int(model.geom_bodyid[g])
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = data.xmat[bid].reshape(3, 3)
    T[:3, 3] = data.xpos[bid]
    loaded.apply_transform(rot_z_to_y @ T)

    # Attach PBR material & basecolor texture
    mat_id = int(model.geom_matid[g])
    mat_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_MATERIAL, mat_id) if mat_id >= 0 else None
    mdef = mat_defs.get(mat_name or "", {})

    rgba = mdef.get("rgba", [0.8, 0.8, 0.8, 1.0])
    rough = float(mdef.get("roughness", 0.5))
    metal = float(mdef.get("metallic", 0.1))

    # If MuJoCo roughness/metallic was set to 1.0 to multiply a texture, read mean scalar for clean glTF PBR
    if mdef.get("rough_tex") and mdef["rough_tex"].exists():
      rough = float(np.mean(np.array(Image.open(mdef["rough_tex"]).convert("L"))) / 255.0)
    if mdef.get("metal_tex") and mdef["metal_tex"].exists():
      metal = float(np.mean(np.array(Image.open(mdef["metal_tex"]).convert("L"))) / 255.0)

    rgb_img = None
    if mdef.get("rgb_tex") and mdef["rgb_tex"].exists():
      rgb_img = Image.open(mdef["rgb_tex"]).convert("RGBA")

    pbr = PBRMaterial(
        name=mat_name or f"mat_{g}",
        baseColorFactor=[int(c * 255) for c in rgba] if rgb_img is None else [255, 255, 255, int(rgba[3] * 255)],
        baseColorTexture=rgb_img,
        metallicFactor=float(np.clip(metal, 0.0, 0.85)),
        roughnessFactor=float(np.clip(rough, 0.08, 0.98)),
        alphaMode="BLEND" if rgba[3] < 0.99 else "OPAQUE",
        doubleSided=True,
    )

    uv = getattr(loaded.visual, "uv", None)
    if uv is not None and len(uv) == len(loaded.vertices):
      loaded.visual = TextureVisuals(uv=uv, material=pbr)
    else:
      loaded.visual = TextureVisuals(material=pbr)

    gname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or f"geom_{g}"
    scene.add_geometry(loaded, node_name=gname, geom_name=gname)
    total_tris += len(loaded.faces)
    mesh_count += 1

  # Recenter horizontally (X, Z in glTF) and keep resting base at Y = 0
  bounds = scene.bounds
  if bounds is not None:
    cx = 0.5 * (bounds[0][0] + bounds[1][0])
    cz = 0.5 * (bounds[0][2] + bounds[1][2])
    min_y = bounds[0][1]
    shift = trimesh.transformations.translation_matrix([-cx, -min_y, -cz])
    scene.apply_transform(shift)

  out_glb.parent.mkdir(parents=True, exist_ok=True)
  out_glb.write_bytes(scene.export(file_type="glb"))
  return {
      "meshes": mesh_count,
      "triangles": total_tris,
      "size_kb": round(out_glb.stat().st_size / 1024.0, 1),
  }


def main() -> None:
  MODELS_DIR.mkdir(parents=True, exist_ok=True)
  catalog = []
  for entry in MODEL_REGISTRY:
    xml_p = pathlib.Path(entry["xml_path"])
    if not xml_p.exists():
      print(f"[SKIP] Missing XML: {xml_p}")
      continue
    glb_rel = f"models/{entry['id']}.glb"
    glb_abs = LIB_DIR / glb_rel
    stats = export_mjcf_to_glb(xml_p, glb_abs)
    item = dict(entry)
    item["glb"] = glb_rel
    item["stats"] = stats
    catalog.append(item)
    print(f"[OK] Exported {entry['id']} -> {glb_rel} ({stats['meshes']} parts, {stats['triangles']} tris, {stats['size_kb']} KB)")

  cat_path = LIB_DIR / "catalog.json"
  cat_path.write_text(json.dumps({"models": catalog}, ensure_ascii=False, indent=2), encoding="utf-8")
  print(f"Catalog updated: {cat_path} ({len(catalog)} models)")


if __name__ == "__main__":
  main()
