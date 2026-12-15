"""Real Blender Cycles PBR Baker (AO Crevice Grime + World-Z Dust + Normal Map + Roughness)
for Komatsu D475A (#10).

Loads `komatsu_d475a_highdetail.blend`, merges the 4 primary structural material groups
(`Komatsu_Yellow`, `Blade_Weathered_Steel`, `Track_Dusty_Steel`, `Dark_Charcoal_Steel`),
Smart-UV-packs each group cleanly, builds realistic Cycles weathering shaders (Ambient
Occlusion crevice dirt + height-based quarry dust + multi-scale paint/steel mottling +
procedural micro-bump normal maps), bakes 1024x1024 BaseColor / Roughness / Normal PNGs
on CPU, wires them cleanly into glTF-compliant Principled BSDF, and exports the upgraded
`komatsu_d475a.glb` directly to the 3D Machinery Gallery.
"""

from __future__ import annotations

import math
import pathlib
import time

import bpy

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
IN_BLEND = SCRIPT_DIR / "komatsu_d475a_highdetail.blend"
BAKE_DIR = SCRIPT_DIR / "baked_pbr"
OUT_GLB = pathlib.Path(r"C:\Users\twu\.gemini\antigravity\scratch\machinery_library\models\komatsu_d475a.glb")
OUT_BLEND = SCRIPT_DIR / "komatsu_d475a_baked.blend"

BAKE_RES = 1024
BAKE_SAMPLES = 4


def _setup_cycles_cpu() -> None:
  scene = bpy.context.scene
  scene.render.engine = "CYCLES"
  scene.cycles.device = "CPU"
  scene.cycles.samples = BAKE_SAMPLES
  scene.cycles.use_adaptive_sampling = True
  scene.cycles.use_denoising = False
  scene.render.bake.margin = 6
  scene.render.bake.use_selected_to_active = False


def _join_objects_by_material(mat_name: str, merged_name: str) -> bpy.types.Object | None:
  objs = [
      o for o in bpy.data.objects
      if o.type == "MESH" and o.data.materials and o.data.materials[0] and o.data.materials[0].name == mat_name
  ]
  if not objs:
    return None
  bpy.ops.object.select_all(action="DESELECT")
  for o in objs:
    o.select_set(True)
  bpy.context.view_layer.objects.active = objs[0]
  if len(objs) > 1:
    bpy.ops.object.join()
  merged = bpy.context.view_layer.objects.active
  merged.name = merged_name
  # Apply transforms so World-Z and normals are exact in object space
  bpy.ops.object.transform_apply(location=False, rotation=True, scale=True)
  return merged


def _smart_uv_unwrap(obj: bpy.types.Object) -> None:
  bpy.ops.object.select_all(action="DESELECT")
  obj.select_set(True)
  bpy.context.view_layer.objects.active = obj
  if not obj.data.uv_layers:
    obj.data.uv_layers.new(name="UVMap")
  bpy.ops.object.mode_set(mode="EDIT")
  bpy.ops.mesh.select_all(action="SELECT")
  bpy.ops.uv.smart_project(angle_limit=math.radians(66.0), island_margin=0.008)
  bpy.ops.object.mode_set(mode="OBJECT")


def _build_weathered_shader(
    mat: bpy.types.Material,
    base_rgb: tuple[float, float, float],
    grime_rgb: tuple[float, float, float],
    dust_rgb: tuple[float, float, float],
    dust_max_z: float,
    dust_strength: float,
    metallic_val: float,
    rough_base: float,
    rough_dust: float,
    bump_scale: float,
    bump_strength: float,
    ao_dist: float,
) -> tuple[bpy.types.NodeTree, bpy.types.Node]:
  """Creates a rich Cycles procedural weathering shader (AO grime + Z-dust + noise + bump)."""
  mat.use_nodes = True
  nt = mat.node_tree
  nt.nodes.clear()

  out = nt.nodes.new("ShaderNodeOutputMaterial")
  bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
  nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

  geom = nt.nodes.new("ShaderNodeNewGeometry")
  sep_xyz = nt.nodes.new("ShaderNodeSeparateXYZ")
  nt.links.new(geom.outputs["Position"], sep_xyz.inputs["Vector"])

  # Multi-scale 3D noise for paint wear, oil streaks, and dust mottling
  noise_big = nt.nodes.new("ShaderNodeTexNoise")
  noise_big.inputs["Scale"].default_value = 2.6
  noise_big.inputs["Detail"].default_value = 6.0
  noise_big.inputs["Roughness"].default_value = 0.65
  nt.links.new(geom.outputs["Position"], noise_big.inputs["Vector"])

  noise_fine = nt.nodes.new("ShaderNodeTexNoise")
  noise_fine.inputs["Scale"].default_value = bump_scale
  noise_fine.inputs["Detail"].default_value = 8.0
  noise_fine.inputs["Roughness"].default_value = 0.72
  nt.links.new(geom.outputs["Position"], noise_fine.inputs["Vector"])

  # Subtle mottling on base color (base_rgb slightly darker/lighter patches)
  mix_mottle = nt.nodes.new("ShaderNodeMix")
  mix_mottle.data_type = "RGBA"
  mix_mottle.inputs["A"].default_value = (*[c * 0.80 for c in base_rgb], 1.0)
  mix_mottle.inputs["B"].default_value = (*[min(1.0, c * 1.08) for c in base_rgb], 1.0)
  nt.links.new(noise_big.outputs["Fac"], mix_mottle.inputs["Factor"])

  # Ambient Occlusion node for deep dark crevice shadows & oily corners!
  ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
  ao.samples = 4
  ao.inputs["Distance"].default_value = ao_dist

  # Contrast ramp on AO so crevices get genuinely dark & crisp
  ao_ramp = nt.nodes.new("ShaderNodeValToRGB")
  ao_ramp.color_ramp.elements[0].position = 0.18
  ao_ramp.color_ramp.elements[0].color = (0.0, 0.0, 0.0, 1.0)
  ao_ramp.color_ramp.elements[1].position = 0.88
  ao_ramp.color_ramp.elements[1].color = (1.0, 1.0, 1.0, 1.0)
  nt.links.new(ao.outputs["AO"], ao_ramp.inputs["Fac"])

  mix_ao = nt.nodes.new("ShaderNodeMix")
  mix_ao.data_type = "RGBA"
  mix_ao.inputs["A"].default_value = (*grime_rgb, 1.0)
  nt.links.new(ao_ramp.outputs["Color"], mix_ao.inputs["Factor"])
  nt.links.new(mix_mottle.outputs["Result"], mix_ao.inputs["B"])

  # World-Z Quarry Dust Gradient (heavier sand dust near ground z=0..dust_max_z)
  z_map = nt.nodes.new("ShaderNodeMapRange")
  z_map.clamp = True
  z_map.inputs["From Min"].default_value = 0.05
  z_map.inputs["From Max"].default_value = dust_max_z
  z_map.inputs["To Min"].default_value = dust_strength
  z_map.inputs["To Max"].default_value = 0.0
  nt.links.new(sep_xyz.outputs["Z"], z_map.inputs["Value"])

  dust_mod = nt.nodes.new("ShaderNodeMath")
  dust_mod.operation = "MULTIPLY"
  nt.links.new(z_map.outputs["Result"], dust_mod.inputs[0])
  nt.links.new(noise_big.outputs["Fac"], dust_mod.inputs[1])

  mix_dust = nt.nodes.new("ShaderNodeMix")
  mix_dust.data_type = "RGBA"
  mix_dust.inputs["B"].default_value = (*dust_rgb, 1.0)
  nt.links.new(dust_mod.outputs["Value"], mix_dust.inputs["Factor"])
  nt.links.new(mix_ao.outputs["Result"], mix_dust.inputs["A"])

  # Wire Base Color
  nt.links.new(mix_dust.outputs["Result"], bsdf.inputs["Base Color"])

  # Roughness: glossier on clean steel/paint, matte where dusty/grimy!
  mix_rough = nt.nodes.new("ShaderNodeMapRange")
  mix_rough.clamp = True
  mix_rough.inputs["From Min"].default_value = 0.0
  mix_rough.inputs["From Max"].default_value = 1.0
  mix_rough.inputs["To Min"].default_value = rough_base
  mix_rough.inputs["To Max"].default_value = rough_dust
  # Combine dust + (1 - AO) so crevices and dusty areas are rougher
  inv_ao = nt.nodes.new("ShaderNodeMath")
  inv_ao.operation = "SUBTRACT"
  inv_ao.inputs[0].default_value = 1.0
  nt.links.new(ao_ramp.outputs["Color"], inv_ao.inputs[1])

  rough_driver = nt.nodes.new("ShaderNodeMath")
  rough_driver.operation = "MAXIMUM"
  nt.links.new(dust_mod.outputs["Value"], rough_driver.inputs[0])
  nt.links.new(inv_ao.outputs["Value"], rough_driver.inputs[1])
  nt.links.new(rough_driver.outputs["Value"], mix_rough.inputs["Value"])
  nt.links.new(mix_rough.outputs["Result"], bsdf.inputs["Roughness"])

  bsdf.inputs["Metallic"].default_value = metallic_val

  # Procedural Micro-Bump Normal Map (welded steel grain / paint orange peel / scratches)
  bump = nt.nodes.new("ShaderNodeBump")
  bump.inputs["Strength"].default_value = bump_strength
  bump.inputs["Distance"].default_value = 0.015
  nt.links.new(noise_fine.outputs["Fac"], bump.inputs["Height"])
  nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

  return nt, bsdf


def _bake_group(obj: bpy.types.Object, key: str, metallic_val: float) -> None:
  """Bakes BaseColor (DIFFUSE color only), Roughness, and Tangent Normal PNGs and re-wires mat."""
  BAKE_DIR.mkdir(parents=True, exist_ok=True)
  mat = obj.data.materials[0]
  nt = mat.node_tree

  bpy.ops.object.select_all(action="DESELECT")
  obj.select_set(True)
  bpy.context.view_layer.objects.active = obj

  def bake_pass(pass_type: str, suffix: str, is_data: bool) -> pathlib.Path:
    img_name = f"{key}_{suffix}"
    img = bpy.data.images.new(img_name, width=BAKE_RES, height=BAKE_RES, alpha=False)
    img.colorspace_settings.name = "Non-Color" if is_data else "sRGB"

    tex_node = nt.nodes.new("ShaderNodeTexImage")
    tex_node.image = img
    nt.nodes.active = tex_node

    if pass_type == "DIFFUSE":
      bpy.context.scene.render.bake.use_pass_direct = False
      bpy.context.scene.render.bake.use_pass_indirect = False
      bpy.context.scene.render.bake.use_pass_color = True
      bpy.ops.object.bake(type="DIFFUSE")
    elif pass_type == "ROUGHNESS":
      bpy.ops.object.bake(type="ROUGHNESS")
    elif pass_type == "NORMAL":
      bpy.context.scene.render.bake.normal_space = "TANGENT"
      bpy.ops.object.bake(type="NORMAL")

    out_png = BAKE_DIR / f"{img_name}.png"
    img.filepath_raw = str(out_png)
    img.file_format = "PNG"
    img.save()
    nt.nodes.remove(tex_node)
    return out_png

  t0 = time.perf_counter()
  # Temporarily set metallic=0 when baking DIFFUSE color so Cycles doesn't output black for metals!
  bsdf = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
  orig_metal = bsdf.inputs["Metallic"].default_value
  bsdf.inputs["Metallic"].default_value = 0.0
  col_png = bake_pass("DIFFUSE", "basecolor", is_data=False)
  bsdf.inputs["Metallic"].default_value = orig_metal

  rough_png = bake_pass("ROUGHNESS", "roughness", is_data=True)
  norm_png = bake_pass("NORMAL", "normal", is_data=True)
  print(f"[BAKED] {key} (3 maps @ {BAKE_RES}px) in {time.perf_counter() - t0:.1f}s")

  # Rebuild clean glTF-native Principled BSDF wired to the 3 baked textures!
  nt.nodes.clear()
  out = nt.nodes.new("ShaderNodeOutputMaterial")
  new_bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
  new_bsdf.inputs["Metallic"].default_value = metallic_val
  nt.links.new(new_bsdf.outputs["BSDF"], out.inputs["Surface"])

  t_col = nt.nodes.new("ShaderNodeTexImage")
  t_col.image = bpy.data.images.load(str(col_png), check_existing=True)
  t_col.image.colorspace_settings.name = "sRGB"
  nt.links.new(t_col.outputs["Color"], new_bsdf.inputs["Base Color"])

  t_rgh = nt.nodes.new("ShaderNodeTexImage")
  t_rgh.image = bpy.data.images.load(str(rough_png), check_existing=True)
  t_rgh.image.colorspace_settings.name = "Non-Color"
  nt.links.new(t_rgh.outputs["Color"], new_bsdf.inputs["Roughness"])

  t_nrm = nt.nodes.new("ShaderNodeTexImage")
  t_nrm.image = bpy.data.images.load(str(norm_png), check_existing=True)
  t_nrm.image.colorspace_settings.name = "Non-Color"
  nrm_map = nt.nodes.new("ShaderNodeNormalMap")
  nrm_map.inputs["Strength"].default_value = 0.9
  nt.links.new(t_nrm.outputs["Color"], nrm_map.inputs["Color"])
  nt.links.new(nrm_map.outputs["Normal"], new_bsdf.inputs["Normal"])


def main() -> None:
  bpy.ops.wm.open_mainfile(filepath=str(IN_BLEND))
  _setup_cycles_cpu()

  # Material baking configurations calibrated directly to the 8 real field photos!
  # Linear RGB values (remember sRGB 0.78 -> linear ~0.57; deep mining ochre ~ linear 0.42, 0.22, 0.025)
  bake_specs = [
      (
          "Komatsu_Yellow", "D475A_Yellow_Merged", "yellow",
          (0.46, 0.25, 0.03),   # Deep authentic Komatsu mining ochre-yellow (not neon lemon!)
          (0.06, 0.04, 0.015),  # Deep dark oily crevice AO grime
          (0.32, 0.24, 0.14),   # Quarry sand dust near lower chassis
          1.85, 0.55, 0.16, 0.36, 0.85, 38.0, 0.22, 0.90,
      ),
      (
          "Blade_Weathered_Steel", "D475A_Blade_Merged", "blade",
          (0.11, 0.085, 0.065), # Weathered rusty-dusty heavy steel
          (0.025, 0.02, 0.015), # Deep shadow between wear ribs & push arms
          (0.34, 0.26, 0.16),   # Heavy desert sand coating on lower blade & arms
          1.45, 0.72, 0.52, 0.48, 0.90, 26.0, 0.42, 0.80,
      ),
      (
          "Track_Dusty_Steel", "D475A_Track_Merged", "track",
          (0.08, 0.065, 0.05),  # Heavy iron undercarriage
          (0.018, 0.015, 0.012),# Deep dark undercarriage cavity shadows!
          (0.36, 0.28, 0.18),   # Packed desert sand on track frame & rollers
          1.15, 0.82, 0.45, 0.58, 0.92, 32.0, 0.48, 0.75,
      ),
      (
          "Dark_Charcoal_Steel", "D475A_Dark_Merged", "dark",
          (0.045, 0.048, 0.052),# Satin charcoal engine hood & exhaust stacks
          (0.010, 0.010, 0.012),# Deep grille louver & stack crevices
          (0.24, 0.19, 0.13),   # Light dust around lower vents
          2.60, 0.22, 0.38, 0.40, 0.78, 45.0, 0.25, 0.65,
      ),
  ]

  for (
      mat_name, merged_name, key,
      base_rgb, grime_rgb, dust_rgb,
      dust_z, dust_str, metal, r_base, r_dust, b_scale, b_str, ao_d,
  ) in bake_specs:
    merged = _join_objects_by_material(mat_name, merged_name)
    if merged is None:
      print(f"[SKIP] No objects for {mat_name}")
      continue
    _smart_uv_unwrap(merged)
    _build_weathered_shader(
        merged.data.materials[0],
        base_rgb=base_rgb, grime_rgb=grime_rgb, dust_rgb=dust_rgb,
        dust_max_z=dust_z, dust_strength=dust_str, metallic_val=metal,
        rough_base=r_base, rough_dust=r_dust, bump_scale=b_scale,
        bump_strength=b_str, ao_dist=ao_d,
    )
    _bake_group(merged, key, metallic_val=metal)

  # Save baked .blend & export final GLB directly to gallery
  bpy.ops.wm.save_as_mainfile(filepath=str(OUT_BLEND))
  bpy.ops.export_scene.gltf(
      filepath=str(OUT_GLB),
      export_format="GLB",
      export_yup=True,
      export_texcoords=True,
      export_normals=True,
      export_materials="EXPORT",
      export_image_format="JPEG",
      export_image_quality=88,
  )
  print(f"DONE! Exported Cycles-baked PBR GLB: {OUT_GLB} ({OUT_GLB.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
  main()
