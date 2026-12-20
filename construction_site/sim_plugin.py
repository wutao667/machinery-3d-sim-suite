"""Unified Multi-Machine Construction Site MuJoCo Studio SimPlugin.

Dynamically loads any combination of machinery from the 3D Machinery Gallery (`catalog.json`)
via `fleet.json` / REST API (port 8082), hot-reloading the MuJoCo scene in-place whenever
machines are entered, added, or removed from either the Gallery or the Site UI.
"""

from __future__ import annotations

import dataclasses
import math
import pathlib

import messages as user_messages
import mujoco
from mujoco.studio import messages
from mujoco.studio import plugin
import numpy as np
import site_streamer

SITE_DIR = pathlib.Path(__file__).resolve().parent
REPO_ROOT = SITE_DIR.parent
TERRAIN_DIR = SITE_DIR / "terrain_assets"
WHEEL_RADIUS_LOADER = 0.81
ROLLER_RADIUS_DOZER = 0.36
MAX_BUCKET_M3 = 3.50

SAND_PILE_XY = (13.6, 5.5)    # 3.35 m tall conical fine-grain sand stockpile (front-left)
GRAVEL_PILE_XY = (13.6, -5.5) # 2.65 m tall conical crushed-gravel stockpile (front-right)
DUMP_BAY_XY = (-19.5, 0.0)    # 3-sided concrete unloading bay behind machines


class SoilStockpile:
  """Lightweight AGX-style 2D continuum heightfield with repose-angle avalanche slumping."""

  def __init__(
      self,
      name: str,
      center_xy: tuple[float, float],
      grid_n: int,
      spacing: float,
      peak_h: float,
      radius: float,
      density_kg_m3: float,
      repose_deg: float,
      seed: int,
  ) -> None:
    self.name = name
    self.cx, self.cy = center_xy
    self.n = grid_n
    self.dx = spacing
    self.peak_h = peak_h
    self.radius = radius
    self.density = density_kg_m3
    self.max_dh = spacing * math.tan(math.radians(repose_deg))
    self.seed = seed

    half = (grid_n - 1) * spacing / 2.0
    xs = np.linspace(self.cx - half, self.cx + half, grid_n)
    ys = np.linspace(self.cy - half, self.cy + half, grid_n)
    self.xx, self.yy = np.meshgrid(xs, ys, indexing="ij")
    self.h = np.zeros((grid_n, grid_n), dtype=np.float64)
    self.qpos_adrs = np.full((grid_n, grid_n), -1, dtype=np.int32)
    self.reset()

  def reset(self) -> None:
    rng = np.random.default_rng(self.seed)
    dx = self.xx - self.cx
    dy = self.yy - self.cy
    r = np.hypot(dx, dy)
    ang = np.arctan2(dy, dx)
    wobble = 1.0 + 0.05 * np.sin(3.0 * ang + self.seed) + 0.03 * np.cos(5.0 * ang)
    frac = np.clip(r / (self.radius * wobble), 0.0, 1.0)
    h = np.where(
        frac < 0.18,
        self.peak_h * (1.0 - 0.08 * (frac / 0.18) ** 2),
        self.peak_h * 0.92 * np.maximum(0.0, (1.0 - (frac - 0.18) / 0.82)) ** 1.08,
    )
    h += rng.uniform(-0.025, 0.025, size=h.shape) * (1.0 - frac)
    self.h = np.where(r <= self.radius * wobble, np.maximum(0.0, h), 0.0)

  def excavate(
      self,
      cut_center_xy: tuple[float, float],
      cut_z: float,
      cut_radius: float,
      max_vol_m3: float,
      dt: float,
  ) -> tuple[float, float]:
    if max_vol_m3 <= 1e-5:
      return 0.0, 0.0
    ex, ey = cut_center_xy
    dist = np.hypot(self.xx - ex, self.yy - ey)
    mask = (dist <= cut_radius) & (self.h > cut_z + 0.04)
    if not np.any(mask):
      return 0.0, 0.0
    excess = np.where(mask, self.h - cut_z, 0.0)
    dh = np.minimum(excess, excess * min(1.0, 2.2 * dt))
    cell_area = self.dx * self.dx
    raw_vol = float(np.sum(dh) * cell_area)
    if raw_vol <= 1e-6:
      return 0.0, 0.0
    scale = min(1.0, max_vol_m3 / raw_vol)
    dh *= scale
    self.h = np.maximum(0.0, self.h - dh)
    vol_out = raw_vol * scale
    avg_depth = float(np.mean(excess[mask]))
    self._relax_repose(iterations=2)
    return vol_out, avg_depth

  def _relax_repose(self, iterations: int = 2) -> None:
    for _ in range(iterations):
      h = self.h
      for axis in (0, 1):
        diff = np.diff(h, axis=axis)
        over_pos = np.maximum(0.0, diff - self.max_dh) * 0.22
        over_neg = np.maximum(0.0, -diff - self.max_dh) * 0.22
        flow = over_pos - over_neg
        if axis == 0:
          h[:-1, :] += flow
          h[1:, :] -= flow
        else:
          h[:, :-1] += flow
          h[:, 1:] -= flow
      self.h = np.maximum(0.0, h)

  def sync_to_data(self, data: mujoco.MjData) -> None:
    for i in range(self.n):
      for j in range(self.n):
        adr = int(self.qpos_adrs[i, j])
        if adr >= 0:
          z = float(self.h[i, j])
          data.qpos[adr] = z if z > 0.03 else -0.65


def _quat_from_yaw(yaw_deg: float) -> list[float]:
  half = 0.5 * math.radians(yaw_deg)
  return [math.cos(half), 0.0, 0.0, math.sin(half)]


def _quat_to_yaw(quat: np.ndarray) -> float:
  w, x, y, z = quat
  return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


@dataclasses.dataclass
class MachineControlState:
  """Independent per-machine control, autonomous state machine & bucket payload."""

  mode: str = "manual"
  speed_mps: float = 0.0
  steer_or_turn: float = 0.0
  aux1_deg: float = 4.0
  aux2_deg: float = 0.0
  exc_slew_deg: float = 0.0
  exc_boom_deg: float = 0.0
  exc_stick_deg: float = 0.0
  exc_bucket_deg: float = 0.0
  scoop_stage: int = 0
  stage_start_time: float = -1.0
  phase_text: str = "Manual"
  bucket_material: str = "empty"
  bucket_volume_m3: float = 0.0
  kb_active: bool = False


class SimPlugin(plugin.SimPlugin):
  """Multi-machine construction site simulation & independent per-machine controller."""

  spec: mujoco.MjSpec | None = None
  loaded_fleet_version: int = -1
  last_active_index: int = -1
  last_reset_seq: int = 0
  reset_requested: bool = False
  fleet_machines: list[dict] = []
  machine_states: dict[str, MachineControlState] = {}
  root_bids: dict[str, int] = {}
  total_masses: dict[str, float] = {}

  # Lightweight AGX Continuum Sand & Gravel State (shared world terrain + dump mounds)
  sand_pile: SoilStockpile | None = None
  gravel_pile: SoilStockpile | None = None
  # Stationary ground-locked dump mounds (3 sand + 3 gravel: once placed on ground, XY NEVER moves!)
  dump_sand_mounds: list[dict] = []
  dump_gravel_mounds: list[dict] = []
  bucket_sand_qadr: int = -1
  bucket_gravel_qadr: int = -1
  exc_lg_sand_qadr: int = -1
  exc_lg_gravel_qadr: int = -1
  exc_sm_sand_qadr: int = -1
  exc_sm_gravel_qadr: int = -1
  pour_sand_qadr: int = -1
  pour_gravel_qadr: int = -1
  dump_sand_qadrs: list[int] = []
  dump_gravel_qadrs: list[int] = []
  soil_dof_indices: list[int] = []

  def _get_state(self, m: dict) -> MachineControlState:
    iid = m["instance_id"]
    st = self.machine_states.get(iid)
    if st is None:
      st = MachineControlState(
          aux1_deg=6.0 if m["model_id"] == "komatsu_d475a" else 5.0,
          aux2_deg=-12.0 if m["model_id"] == "komatsu_d475a" else 10.0,
      )
      self.machine_states[iid] = st
    return st

  def _init_piles(self) -> None:
    self.sand_pile = SoilStockpile(
        name="sand",
        center_xy=SAND_PILE_XY,
        grid_n=9,
        spacing=0.95,
        peak_h=3.35,
        radius=4.35,
        density_kg_m3=1650.0,
        repose_deg=36.0,
        seed=11,
    )
    self.gravel_pile = SoilStockpile(
        name="gravel",
        center_xy=GRAVEL_PILE_XY,
        grid_n=7,
        spacing=1.00,
        peak_h=2.65,
        radius=3.55,
        density_kg_m3=2100.0,
        repose_deg=39.0,
        seed=23,
    )
    self.dump_sand_mounds = [{"vol": 0.0, "xy": None} for _ in range(3)]
    self.dump_gravel_mounds = [{"vol": 0.0, "xy": None} for _ in range(3)]

  def _add_pile_visual_grid(self, world: mujoco.MjsBody, pile: SoilStockpile, mat_name: str) -> None:
    for i in range(pile.n):
      for j in range(pile.n):
        px = float(pile.xx[i, j])
        py = float(pile.yy[i, j])
        if math.hypot(px - pile.cx, py - pile.cy) > pile.radius + 0.55:
          continue
        b = world.add_body(
            name=f"{pile.name}_cell_{i}_{j}",
            pos=[px, py, 0.0],
            mass=1.0,
            inertia=[0.1, 0.1, 0.1],
        )
        b.add_joint(
            name=f"{pile.name}_cell_{i}_{j}_z",
            type=mujoco.mjtJoint.mjJNT_SLIDE,
            axis=[0.0, 0.0, 1.0],
        )
        b.add_geom(
            name=f"{pile.name}_cell_{i}_{j}_vis",
            type=mujoco.mjtGeom.mjGEOM_MESH,
            meshname="terrain_patch_vis",
            group=2,
            contype=0,
            conaffinity=0,
            density=0.0,
            mass=0.0,
            material=mat_name,
        )

  def _add_kinematic_visual_body(
      self, world: mujoco.MjsBody, name: str, meshname: str, mat_name: str
  ) -> None:
    b = world.add_body(
        name=name,
        pos=[0.0, 0.0, -10.0],
        mass=1.0,
        inertia=[0.1, 0.1, 0.1],
    )
    b.add_freejoint(name=f"{name}_free")
    b.add_geom(
        name=f"{name}_vis",
        type=mujoco.mjtGeom.mjGEOM_MESH,
        meshname=meshname,
        group=2,
        contype=0,
        conaffinity=0,
        density=0.0,
        mass=0.0,
        material=mat_name,
    )

  def _catalog_map(self) -> dict[str, dict]:
    return {m["id"]: m for m in site_streamer.load_catalog().get("models", [])}

  def build_spec(self) -> mujoco.MjSpec:
    streamer = site_streamer.get_streamer()
    fleet = streamer.fleet.get_state()
    self.loaded_fleet_version = fleet["version"]
    self.fleet_machines = list(fleet["machines"])
    self.last_active_index = fleet["active_index"]
    cat_map = self._catalog_map()

    spec = mujoco.MjSpec()
    spec.modelname = "unified_construction_site"
    spec.option.timestep = 0.004
    spec.option.iterations = 30
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST

    spec.visual.headlight.diffuse = [0.72, 0.70, 0.67]
    spec.visual.headlight.ambient = [0.38, 0.36, 0.34]
    spec.visual.headlight.specular = [0.16, 0.16, 0.16]
    spec.visual.rgba.haze = [0.72, 0.70, 0.66, 1.0]
    spec.visual.global_.azimuth = 138
    spec.visual.global_.elevation = -20

    spec.add_texture(
        type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
        rgb1=[0.74, 0.77, 0.80],
        rgb2=[0.52, 0.50, 0.46],
        width=512,
        height=3072,
    )
    spec.add_texture(
        name="site_sand_grid",
        type=mujoco.mjtTexture.mjTEXTURE_2D,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
        mark=mujoco.mjtMark.mjMARK_EDGE,
        rgb1=[0.66, 0.58, 0.45],
        rgb2=[0.62, 0.54, 0.42],
        markrgb=[0.56, 0.49, 0.38],
        width=512,
        height=512,
    )
    ground_mat = spec.add_material(
        name="site_ground_mat", texrepeat=[0.18, 0.18], texuniform=True, reflectance=0.02
    )
    ground_mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "site_sand_grid"

    # Matte fine-grain Sand & Crushed-Granite PBR materials + continuum meshes
    self._init_piles()
    assert self.sand_pile is not None and self.gravel_pile is not None
    for key in ("sand", "gravel"):
      spec.add_texture(
          name=f"{key}_basecolor",
          type=mujoco.mjtTexture.mjTEXTURE_2D,
          file=str(TERRAIN_DIR / f"{key}_basecolor.png"),
          colorspace=mujoco.mjtColorSpace.mjCOLORSPACE_SRGB,
      )
      spec.add_texture(
          name=f"{key}_roughness",
          type=mujoco.mjtTexture.mjTEXTURE_2D,
          file=str(TERRAIN_DIR / f"{key}_roughness.png"),
          colorspace=mujoco.mjtColorSpace.mjCOLORSPACE_LINEAR,
      )
      mat = spec.add_material(
          name=f"{key}_mat", rgba=[1, 1, 1, 1], metallic=0.0, roughness=1.0, specular=0.0
      )
      mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = f"{key}_basecolor"
      mat.textures[mujoco.mjtTextureRole.mjTEXROLE_ROUGHNESS] = f"{key}_roughness"

    for mesh_name in (
        "terrain_patch_vis",
        "bucket_fill_vis",
        "exc_fill_large_vis",
        "exc_fill_small_vis",
        "pour_stream_vis",
        "dump_mound_vis",
    ):
      spec.add_mesh(
          name=mesh_name,
          file=str(TERRAIN_DIR / f"{mesh_name}.obj"),
          inertia=mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL,
      )

    world = spec.worldbody
    world.add_light(pos=[28, -22, 38], dir=[-0.4, 0.3, -1.0], type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL)
    world.add_light(pos=[-28, 24, 30], dir=[0.4, -0.4, -1.0], diffuse=[0.42, 0.40, 0.38], type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL)
    world.add_geom(
        name="site_floor",
        type=mujoco.mjtGeom.mjGEOM_PLANE,
        size=[150, 150, 0.1],
        material="site_ground_mat",
        friction=[0.95, 0.02, 0.01],
        condim=4,
    )

    # Perimeter safety cones (work zone: x in [-22, 30], y in [-18, 18])
    for xm in (-22, -11, 0, 11, 22, 30):
      for ym in (-18.0, 18.0):
        world.add_geom(
            name=f"cone_{xm}_{int(ym)}",
            type=mujoco.mjtGeom.mjGEOM_CYLINDER,
            pos=[float(xm), ym, 0.65],
            size=[0.22, 0.65, 0.0],
            rgba=[0.94, 0.42, 0.08, 1.0],
        )

    # Rear dump bay structure (at x = -20, y = 0)
    world.add_geom(
        name="dump_wall_back",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[-22.5, 0.0, 1.6],
        size=[0.4, 4.5, 1.6],
        rgba=[0.42, 0.44, 0.48, 1.0],
    )
    for side, sy in (("L", 4.3), ("R", -4.3)):
      world.add_geom(
          name=f"dump_wall_{side}",
          type=mujoco.mjtGeom.mjGEOM_BOX,
          pos=[-19.8, sy, 1.2],
          size=[2.7, 0.35, 1.2],
          rgba=[0.46, 0.48, 0.52, 1.0],
      )

    # Lightweight AGX-Style Deformable Continuum Sand & Gravel Conical Stockpiles
    self._add_pile_visual_grid(world, self.sand_pile, "sand_mat")
    self._add_pile_visual_grid(world, self.gravel_pile, "gravel_mat")

    # Compacted deep inner cores (group 3) so machines carve the slope without driving clean through
    sx, sy = SAND_PILE_XY
    world.add_geom(
        name="sand_core_col",
        type=mujoco.mjtGeom.mjGEOM_ELLIPSOID,
        pos=[sx + 1.4, sy, 0.2],
        size=[2.1, 2.5, 2.2],
        group=3,
        rgba=[0.76, 0.64, 0.44, 0.35],
    )
    gx, gy = GRAVEL_PILE_XY
    world.add_geom(
        name="gravel_core_col",
        type=mujoco.mjtGeom.mjGEOM_ELLIPSOID,
        pos=[gx + 1.2, gy, 0.2],
        size=[1.7, 2.0, 1.8],
        group=3,
        rgba=[0.45, 0.47, 0.49, 0.35],
    )

    # Dynamic kinematic visual bodies: Heaped bucket fill (loader + excavator), falling pour curtain, growing dump mounds
    self._add_kinematic_visual_body(world, "bucket_sand_fill", "bucket_fill_vis", "sand_mat")
    self._add_kinematic_visual_body(world, "bucket_gravel_fill", "bucket_fill_vis", "gravel_mat")
    self._add_kinematic_visual_body(world, "exc_lg_sand_fill", "exc_fill_large_vis", "sand_mat")
    self._add_kinematic_visual_body(world, "exc_lg_gravel_fill", "exc_fill_large_vis", "gravel_mat")
    self._add_kinematic_visual_body(world, "exc_sm_sand_fill", "exc_fill_small_vis", "sand_mat")
    self._add_kinematic_visual_body(world, "exc_sm_gravel_fill", "exc_fill_small_vis", "gravel_mat")
    self._add_kinematic_visual_body(world, "pour_sand_stream", "pour_stream_vis", "sand_mat")
    self._add_kinematic_visual_body(world, "pour_gravel_stream", "pour_stream_vis", "gravel_mat")
    for i in range(3):
      self._add_kinematic_visual_body(world, f"dump_sand_mound_{i}", "dump_mound_vis", "sand_mat")
      self._add_kinematic_visual_body(world, f"dump_gravel_mound_{i}", "dump_mound_vis", "gravel_mat")

    # Dynamically attach every machine in the active fleet!
    for m in self.fleet_machines:
      meta = cat_map.get(m["model_id"])
      if not meta:
        continue
      xml_path = pathlib.Path(meta["xml_path"])
      if not xml_path.is_absolute():
        xml_path = REPO_ROOT / xml_path
      if not xml_path.exists():
        continue
      inst_id = m["instance_id"]
      asset_spec = mujoco.MjSpec.from_file(str(xml_path))
      root_body = asset_spec.worldbody.first_body()
      if root_body is not None:
        root_body.add_freejoint(name="free")
      pos = m.get("pos", [0.0, 0.0, 0.04])
      yaw_deg = float(m.get("yaw_deg", 0.0))
      frame = world.add_frame(pos=pos, quat=_quat_from_yaw(yaw_deg))
      spec.attach(asset_spec, frame=frame, prefix=f"{inst_id}_")

    return spec

  def _sync_active_camera(self, model: mujoco.MjModel, qpos: np.ndarray, full_reset: bool = False) -> None:
    streamer = site_streamer.get_streamer()
    fleet = streamer.fleet.get_state()
    machines = fleet["machines"]
    idx = max(0, min(fleet["active_index"], len(machines) - 1)) if machines else 0
    if machines:
      m = machines[idx]
      prefix = f"{m['instance_id']}_"
      label = f"#{idx + 1} {m['name']}"
    else:
      prefix = "m1_"
      label = "SITE"
    if full_reset:
      streamer.set_model(model, qpos, prefix, label)
    else:
      streamer.set_active_camera_prefix(prefix, label)

  @messages.handler
  def on_load_model(self, event: messages.LoadModelEvent) -> bool:
    if event.path:
      return False
    self.spec = self.build_spec()
    self.handle.set_model(self.spec)
    return True

  @messages.handler
  def on_post_model(self, event: messages.PostModelEvent) -> None:
    model = event.model
    data = event.data
    if self.reset_requested:
      self.reset_requested = False
      if self.sand_pile is not None:
        self.sand_pile.reset()
      if self.gravel_pile is not None:
        self.gravel_pile.reset()
      for st in self.machine_states.values():
        st.bucket_material = "empty"
        st.bucket_volume_m3 = 0.0
      self.dump_sand_mounds = [{"vol": 0.0, "xy": None} for _ in range(3)]
      self.dump_gravel_mounds = [{"vol": 0.0, "xy": None} for _ in range(3)]
      mujoco.mj_resetData(model, data)

    # Cache soil joint qpos addresses and exact DOF indices (for multi-machine-safe qvel zeroing)
    def _jnt_qadr(name: str) -> int:
      jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
      return int(model.jnt_qposadr[jid]) if jid >= 0 else -1

    self.bucket_sand_qadr = _jnt_qadr("bucket_sand_fill_free")
    self.bucket_gravel_qadr = _jnt_qadr("bucket_gravel_fill_free")
    self.exc_lg_sand_qadr = _jnt_qadr("exc_lg_sand_fill_free")
    self.exc_lg_gravel_qadr = _jnt_qadr("exc_lg_gravel_fill_free")
    self.exc_sm_sand_qadr = _jnt_qadr("exc_sm_sand_fill_free")
    self.exc_sm_gravel_qadr = _jnt_qadr("exc_sm_gravel_fill_free")
    self.pour_sand_qadr = _jnt_qadr("pour_sand_stream_free")
    self.pour_gravel_qadr = _jnt_qadr("pour_gravel_stream_free")
    self.dump_sand_qadrs = [_jnt_qadr(f"dump_sand_mound_{i}_free") for i in range(3)]
    self.dump_gravel_qadrs = [_jnt_qadr(f"dump_gravel_mound_{i}_free") for i in range(3)]

    soil_dofs: list[int] = []
    for pile in (self.sand_pile, self.gravel_pile):
      if pile is None:
        continue
      for i in range(pile.n):
        for j in range(pile.n):
          jname = f"{pile.name}_cell_{i}_{j}_z"
          jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname)
          if jid >= 0:
            pile.qpos_adrs[i, j] = int(model.jnt_qposadr[jid])
            soil_dofs.append(int(model.jnt_dofadr[jid]))
          else:
            pile.qpos_adrs[i, j] = -1
    for jname in (
        "bucket_sand_fill_free",
        "bucket_gravel_fill_free",
        "exc_lg_sand_fill_free",
        "exc_lg_gravel_fill_free",
        "exc_sm_sand_fill_free",
        "exc_sm_gravel_fill_free",
        "pour_sand_stream_free",
        "pour_gravel_stream_free",
        "dump_sand_mound_0_free",
        "dump_sand_mound_1_free",
        "dump_sand_mound_2_free",
        "dump_gravel_mound_0_free",
        "dump_gravel_mound_1_free",
        "dump_gravel_mound_2_free",
    ):
      jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname)
      if jid >= 0:
        d0 = int(model.jnt_dofadr[jid])
        soil_dofs.extend(range(d0, d0 + 6))
    self.soil_dof_indices = soil_dofs

    if self.sand_pile is not None:
      self.sand_pile.sync_to_data(data)
    if self.gravel_pile is not None:
      self.gravel_pile.sync_to_data(data)
    mujoco.mj_forward(model, data)

    self.root_bids = {}
    self.total_masses = {}
    for m in self.fleet_machines:
      inst_id = m["instance_id"]
      prefix = f"{inst_id}_"
      # Locate root body for this instance
      bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{prefix}{m['model_id']}")
      if bid < 0:
        for b in range(1, model.nbody):
          bname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b) or ""
          if bname.startswith(prefix):
            bid = b
            break
      self.root_bids[inst_id] = bid
      self.total_masses[inst_id] = float(model.body_subtreemass[bid]) if bid >= 0 else 0.0

    self._sync_active_camera(model, data.qpos, full_reset=True)

  @messages.handler
  def on_hot_reload(self, event: messages.HotReloadEvent) -> None:
    if self in event.plugins:
      self.handle.reload()

  @messages.handler
  def on_command(self, snapshot: user_messages.SiteCommand) -> None:
    if not self.fleet_machines:
      return
    idx = max(0, min(self.last_active_index, len(self.fleet_machines) - 1))
    st = self._get_state(self.fleet_machines[idx])
    if snapshot.mode != st.mode:
      st.mode = snapshot.mode
      st.scoop_stage = 0
      st.stage_start_time = -1.0
      if st.mode == "manual":
        st.phase_text = "Manual"
      elif st.mode == "patrol":
        st.phase_text = "Auto: Site Patrol"
    st.speed_mps = snapshot.speed_mps
    st.steer_or_turn = snapshot.steer_or_turn
    st.aux1_deg = snapshot.aux1_deg
    st.aux2_deg = snapshot.aux2_deg
    st.exc_slew_deg = snapshot.exc_slew_deg
    st.exc_boom_deg = snapshot.exc_boom_deg
    st.exc_stick_deg = snapshot.exc_stick_deg
    st.exc_bucket_deg = snapshot.exc_bucket_deg

  @messages.handler
  def on_reset(self, event: user_messages.ResetEvent) -> None:
    del event
    self.machine_states = {}
    self.reset_requested = True
    self.handle.reload()

  @messages.handler
  def on_select_machine(self, event: user_messages.SelectMachineEvent) -> None:
    site_streamer.get_streamer().fleet.select_machine(event.index)

  def _set_act(self, model: mujoco.MjModel, data: mujoco.MjData, name: str, val: float) -> None:
    aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
    if aid >= 0:
      lo, hi = model.actuator_ctrlrange[aid]
      if hi > lo:
        val = max(float(lo), min(float(hi), val))
      data.ctrl[aid] = val

  def _drive_machine(
      self,
      model: mujoco.MjModel,
      data: mujoco.MjData,
      m: dict,
      st: MachineControlState,
      speed_mps: float,
      steer_or_turn: float,
      aux1_deg: float,
      aux2_deg: float,
  ) -> None:
    prefix = f"{m['instance_id']}_"
    mid = m["model_id"]
    if mid == "komatsu_d475a":
      v_lin = max(-3.5, min(3.5, speed_mps))
      v_diff = max(-1.0, min(1.0, steer_or_turn)) * 2.2
      w_l = (v_lin - v_diff) / ROLLER_RADIUS_DOZER
      w_r = (v_lin + v_diff) / ROLLER_RADIUS_DOZER
      for i in range(4):
        self._set_act(model, data, f"{prefix}drive_left_{i}", w_l)
        self._set_act(model, data, f"{prefix}drive_right_{i}", w_r)
      self._set_act(model, data, f"{prefix}blade_lift_act", math.radians(aux1_deg))
      self._set_act(model, data, f"{prefix}blade_tilt_act", 0.0)
      self._set_act(model, data, f"{prefix}ripper_lift_act", math.radians(aux2_deg))
    elif mid == "haul_truck_101":
      omega = max(-6.0, min(6.0, speed_mps / 1.88))
      self._set_act(model, data, f"{prefix}drive_rl", omega)
      self._set_act(model, data, f"{prefix}drive_rr", omega)
      self._set_act(model, data, f"{prefix}steer_l", steer_or_turn * 0.52)
      self._set_act(model, data, f"{prefix}steer_r", steer_or_turn * 0.52)
      self._set_act(model, data, f"{prefix}hoist_act", max(0.0, math.radians(aux1_deg)))
    elif mid == "komatsu_gd825a":
      omega = max(-12.0, min(12.0, speed_mps / 0.81))
      for wn in ("drive_ml", "drive_mr", "drive_rl", "drive_rr"):
        self._set_act(model, data, f"{prefix}{wn}", omega)
      self._set_act(model, data, f"{prefix}steer_l", steer_or_turn * 0.60)
      self._set_act(model, data, f"{prefix}steer_r", steer_or_turn * 0.60)
      self._set_act(model, data, f"{prefix}blade_act", aux1_deg * 0.01)
      self._set_act(model, data, f"{prefix}ripper_act", math.radians(aux2_deg))
    elif mid in ("sunward_swe215erc", "doosan_dx60e"):
      v_lin = max(-2.5, min(2.5, speed_mps))
      v_diff = max(-1.0, min(1.0, steer_or_turn)) * 1.6
      r_trk = 0.26 if mid == "doosan_dx60e" else 0.34
      w_l = (v_lin - v_diff) / r_trk
      w_r = (v_lin + v_diff) / r_trk
      for i in range(3):
        self._set_act(model, data, f"{prefix}drive_l{i}", w_l)
        self._set_act(model, data, f"{prefix}drive_r{i}", w_r)
      self._set_act(model, data, f"{prefix}slew_act", math.radians(st.exc_slew_deg))
      self._set_act(model, data, f"{prefix}boom_act", math.radians(st.exc_boom_deg))
      self._set_act(model, data, f"{prefix}stick_act", math.radians(st.exc_stick_deg))
      self._set_act(model, data, f"{prefix}bucket_act", math.radians(st.exc_bucket_deg))
    elif mid == "sany_stc250":
      omega = max(-14.0, min(14.0, speed_mps / 0.55))
      for wn in ("drive_ml", "drive_mr", "drive_rl", "drive_rr"):
        self._set_act(model, data, f"{prefix}{wn}", omega)
      self._set_act(model, data, f"{prefix}steer_l", steer_or_turn * 0.55)
      self._set_act(model, data, f"{prefix}steer_r", steer_or_turn * 0.55)
      self._set_act(model, data, f"{prefix}luff_act", max(0.0, math.radians(aux1_deg * 1.5)))
      self._set_act(model, data, f"{prefix}slew_act", math.radians(aux2_deg * 2.5))
    else:
      # SANY SW956E or generic articulated wheel loader
      omega = max(-12.0, min(12.0, speed_mps / WHEEL_RADIUS_LOADER))
      for wname in ("drive_rear_left", "drive_rear_right", "drive_front_left", "drive_front_right"):
        self._set_act(model, data, f"{prefix}{wname}", omega)
      self._set_act(model, data, f"{prefix}steer_actuator", steer_or_turn * 0.62)
      self._set_act(model, data, f"{prefix}boom_actuator", math.radians(aux1_deg))
      self._set_act(model, data, f"{prefix}bucket_actuator", math.radians(aux2_deg))

  @messages.handler
  def on_pre_step(self, event: messages.PreStepEvent) -> None:
    model = event.model
    data = event.data
    dt = float(model.opt.timestep)
    streamer = site_streamer.get_streamer()
    fleet = streamer.fleet.get_state()

    # Hot-reload scene immediately if Gallery or Site UI added/removed/entered a machine!
    if fleet["version"] != self.loaded_fleet_version:
      self.reset_requested = True
      self.handle.reload()
      return

    active_idx = max(0, min(fleet["active_index"], len(self.fleet_machines) - 1)) if self.fleet_machines else 0
    if active_idx != self.last_active_index:
      # Park the previously selected machine ONLY if it was in manual mode; leave autonomous machines running!
      if 0 <= self.last_active_index < len(self.fleet_machines):
        prev_st = self._get_state(self.fleet_machines[self.last_active_index])
        if prev_st.mode == "manual":
          prev_st.speed_mps = 0.0
          prev_st.steer_or_turn = 0.0
          prev_st.kb_active = False
      self.last_active_index = active_idx
      self._sync_active_camera(model, data.qpos, full_reset=False)

    # Keyboard control applies ONLY to the currently selected machine!
    keys = streamer.get_keys()
    if keys["reset_seq"] != self.last_reset_seq:
      self.last_reset_seq = keys["reset_seq"]
      self.on_reset(user_messages.ResetEvent())
      return

    if self.fleet_machines:
      active_m = self.fleet_machines[active_idx]
      act_st = self._get_state(active_m)
      if keys["stop"]:
        act_st.mode = "manual"
        act_st.speed_mps = 0.0
        act_st.steer_or_turn = 0.0
        act_st.phase_text = "Manual"

      is_exc_now = active_m["model_id"] in ("sunward_swe215erc", "doosan_dx60e")
      if is_exc_now:
        kb_exc_arm = keys["w"] or keys["s"] or keys["a"] or keys["d"] or keys["up"] or keys["down"] or keys["left"] or keys["right"]
        kb_exc_trk = keys["t"] or keys["g"] or keys["f"] or keys["h"] or keys["q"] or keys["e"]
        if kb_exc_arm or kb_exc_trk:
          act_st.mode = "manual"
          act_st.kb_active = True
          if keys["w"]:
            act_st.exc_stick_deg = min(58.0, act_st.exc_stick_deg + 42.0 * dt)
          elif keys["s"]:
            act_st.exc_stick_deg = max(-48.0, act_st.exc_stick_deg - 42.0 * dt)
          if keys["a"]:
            act_st.exc_slew_deg = min(360.0, act_st.exc_slew_deg + 55.0 * dt)
          elif keys["d"]:
            act_st.exc_slew_deg = max(-360.0, act_st.exc_slew_deg - 55.0 * dt)
          if keys["up"]:
            act_st.exc_boom_deg = max(-30.0, act_st.exc_boom_deg - 32.0 * dt)
          elif keys["down"]:
            act_st.exc_boom_deg = min(36.0, act_st.exc_boom_deg + 32.0 * dt)
          if keys["left"]:
            act_st.exc_bucket_deg = max(-68.0, act_st.exc_bucket_deg - 55.0 * dt)
          elif keys["right"]:
            act_st.exc_bucket_deg = min(62.0, act_st.exc_bucket_deg + 55.0 * dt)
          act_st.speed_mps = 2.0 if keys["t"] else (-1.8 if keys["g"] else 0.0)
          act_st.steer_or_turn = 0.85 if (keys["f"] or keys["q"]) else (-0.85 if (keys["h"] or keys["e"]) else 0.0)
        elif act_st.kb_active and act_st.mode == "manual":
          act_st.speed_mps = 0.0
          act_st.steer_or_turn = 0.0
          act_st.kb_active = False
      else:
        kb_drive = keys["w"] or keys["s"] or keys["a"] or keys["d"]
        kb_aux = keys["up"] or keys["down"] or keys["left"] or keys["right"]
        if kb_drive or kb_aux:
          act_st.mode = "manual"
          act_st.kb_active = True
          act_st.speed_mps = 3.2 if keys["w"] else (-2.6 if keys["s"] else 0.0)
          act_st.steer_or_turn = 0.75 if keys["a"] else (-0.75 if keys["d"] else 0.0)
          if keys["up"]:
            act_st.aux1_deg = min(45.0, act_st.aux1_deg + 24.0 * dt)
          elif keys["down"]:
            act_st.aux1_deg = max(-15.0, act_st.aux1_deg - 24.0 * dt)
          if keys["left"]:
            act_st.aux2_deg = min(35.0, act_st.aux2_deg + 30.0 * dt)
          elif keys["right"]:
            act_st.aux2_deg = max(-45.0, act_st.aux2_deg - 30.0 * dt)
        elif act_st.kb_active and act_st.mode == "manual":
          act_st.speed_mps = 0.0
          act_st.steer_or_turn = 0.0
          act_st.kb_active = False

    # Step EVERY machine independently: autonomous machines keep working even when not selected!
    for idx, m in enumerate(self.fleet_machines):
      st = self._get_state(m)
      if st.mode == "patrol":
        st.phase_text = "Auto: Site Patrol"
        spd = 2.4
        trn = 0.35 * math.sin(float(data.time) * 0.45 + idx * 1.1)
        a1, a2 = st.aux1_deg, st.aux2_deg
      elif st.mode in ("scoop_sand", "scoop_gravel") and m["model_id"] in ("sany_sw956e", "komatsu_wa380"):
        spd, trn, a1, a2 = self._compute_loader_auto_scoop(model, data, m, st)
      elif st.mode in ("exc_dig_sand", "exc_dig_gravel") and m["model_id"] in ("sunward_swe215erc", "doosan_dx60e"):
        spd, trn = self._compute_excavator_auto_dig(model, data, m, st, dt)
        a1, a2 = st.aux1_deg, st.aux2_deg
      else:
        st.phase_text = "Manual"
        if idx == active_idx:
          spd, trn, a1, a2 = st.speed_mps, st.steer_or_turn, st.aux1_deg, st.aux2_deg
        else:
          spd, trn, a1, a2 = 0.0, 0.0, st.aux1_deg, st.aux2_deg
      self._drive_machine(model, data, m, st, spd, trn, a1, a2)

    # Update Lightweight AGX Continuum Sand & Gravel Physics & Visuals for ALL machines simultaneously
    self._update_continuum_soil(model, data, dt, active_idx)

  def _steer_toward(
      self,
      pos: np.ndarray,
      yaw: float,
      target_xy: tuple[float, float],
      reverse: bool = False,
  ) -> float:
    dx = target_xy[0] - float(pos[0])
    dy = target_xy[1] - float(pos[1])
    desired = math.atan2(-dy, -dx) if reverse else math.atan2(dy, dx)
    err = math.atan2(math.sin(desired - yaw), math.cos(desired - yaw))
    steer_deg = math.degrees(err) * (-1.35 if reverse else 1.35)
    return float(np.clip(steer_deg / 36.0, -0.95, 0.95))

  def _compute_loader_auto_scoop(
      self, model: mujoco.MjModel, data: mujoco.MjData, m: dict, st: MachineControlState
  ) -> tuple[float, float, float, float]:
    """7-stage autonomous loader cycle: Dig -> Fill -> U-turn -> Haul -> Dump Bay -> Return."""
    t = float(data.time)
    prefix = f"{m['instance_id']}_"
    root_bid = self.root_bids.get(m["instance_id"], -1)
    front_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{prefix}front_chassis")
    edge_sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f"{prefix}bucket_edge_site")
    bkt_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{prefix}bucket")

    pos = data.xpos[root_bid] if root_bid >= 0 else np.zeros(3)
    yaw = _quat_to_yaw(data.xquat[root_bid]) if root_bid >= 0 else 0.0
    front_yaw = _quat_to_yaw(data.xquat[front_bid]) if front_bid >= 0 else yaw
    if edge_sid >= 0:
      edge_pos = data.site_xpos[edge_sid]
    elif bkt_bid >= 0:
      edge_pos = data.xpos[bkt_bid]
    else:
      edge_pos = pos

    pile_xy = SAND_PILE_XY if st.mode == "scoop_sand" else GRAVEL_PILE_XY
    spawn_xy = (float(m.get("pos", [0.0, 0.0, 0.0])[0]), float(m.get("pos", [0.0, 0.0, 0.0])[1]))
    if st.stage_start_time < 0.0:
      st.stage_start_time = t
    dt_stage = t - st.stage_start_time

    if st.scoop_stage == 0:
      st.phase_text = "1/7 Driving into stockpile"
      target = (pile_xy[0] - 1.4, pile_xy[1])
      dist_pile = math.hypot(target[0] - float(edge_pos[0]), target[1] - float(edge_pos[1]))
      v_cmd = 2.8
      trn = self._steer_toward(edge_pos, front_yaw, target)
      boom_deg, bucket_deg = -1.5, -2.0
      if st.bucket_volume_m3 >= 2.6 or dist_pile < 0.95 or dt_stage > 8.5:
        st.scoop_stage = 1
        st.stage_start_time = t
    elif st.scoop_stage == 1:
      st.phase_text = "2/7 Filling & curling bucket"
      v_cmd, trn = 1.5, 0.0
      boom_deg, bucket_deg = 12.0, 34.0
      if st.bucket_volume_m3 >= 3.25 or dt_stage >= 2.2:
        st.scoop_stage = 2
        st.stage_start_time = t
    elif st.scoop_stage == 2:
      st.phase_text = "3/7 Lifting & turning around"
      v_cmd = -2.8
      trn = 0.95 if pile_xy[1] > 0 else -0.95
      boom_deg, bucket_deg = 24.0, 34.0
      if abs(math.degrees(front_yaw)) > 115.0 or dt_stage >= 5.5:
        st.scoop_stage = 3
        st.stage_start_time = t
    elif st.scoop_stage == 3:
      st.phase_text = "4/7 Carrying load to rear bay"
      dist_dump = math.hypot(DUMP_BAY_XY[0] - float(edge_pos[0]), DUMP_BAY_XY[1] - float(edge_pos[1]))
      v_cmd = 3.0
      trn = self._steer_toward(edge_pos, front_yaw, DUMP_BAY_XY)
      boom_deg, bucket_deg = 32.0, 32.0
      if dist_dump < 2.2 or float(edge_pos[0]) <= DUMP_BAY_XY[0] + 1.4 or dt_stage > 16.0:
        st.scoop_stage = 4
        st.stage_start_time = t
    elif st.scoop_stage == 4:
      st.phase_text = "5/7 Dumping into bay"
      v_cmd, trn = 0.0, 0.0
      boom_deg, bucket_deg = 36.0, -52.0
      if (st.bucket_volume_m3 <= 0.02 and dt_stage >= 1.5) or dt_stage >= 4.0:
        st.scoop_stage = 5
        st.stage_start_time = t
    elif st.scoop_stage == 5:
      st.phase_text = "6/7 Backing out & U-turn"
      v_cmd, trn = -2.6, 0.95
      boom_deg, bucket_deg = 18.0, 18.0
      if abs(math.degrees(front_yaw)) < 65.0 or dt_stage >= 8.5:
        st.scoop_stage = 6
        st.stage_start_time = t
    elif st.scoop_stage == 6:
      st.phase_text = "7/7 Returning to start pose"
      dist_origin = math.hypot(spawn_xy[0] - float(pos[0]), spawn_xy[1] - float(pos[1]))
      boom_deg, bucket_deg = 12.0, 14.0
      if dist_origin < 1.3 or dt_stage >= 12.0:
        st.scoop_stage = 7
        st.stage_start_time = t
        v_cmd, trn = 0.0, 0.0
      else:
        to_ox, to_oy = spawn_xy[0] - float(pos[0]), spawn_xy[1] - float(pos[1])
        fwd_dot = to_ox * math.cos(front_yaw) + to_oy * math.sin(front_yaw)
        if fwd_dot >= 0.0:
          v_cmd = min(2.4, max(0.8, dist_origin * 0.6))
          trn = self._steer_toward(pos, front_yaw, spawn_xy, reverse=False)
        else:
          v_cmd = -min(2.2, max(0.8, dist_origin * 0.6))
          trn = self._steer_toward(pos, front_yaw, spawn_xy, reverse=True)
    else:
      st.phase_text = "Cycle complete (At Origin)"
      v_cmd, trn, boom_deg, bucket_deg = 0.0, 0.0, 8.0, 12.0

    return v_cmd, trn, boom_deg, bucket_deg

  def _ramp(self, cur: float, target: float, rate_deg_s: float, dt: float) -> float:
    diff = target - cur
    step = rate_deg_s * dt
    if abs(diff) <= step:
      return target
    return cur + math.copysign(step, diff)

  def _compute_excavator_auto_dig(
      self, model: mujoco.MjModel, data: mujoco.MjData, m: dict, st: MachineControlState, dt: float
  ) -> tuple[float, float]:
    """6-stage autonomous excavator cycle: Track Approach -> Reach -> Dig -> Lift & Swing -> Dump -> Return."""
    t = float(data.time)
    mid = m["model_id"]
    root_bid = self.root_bids.get(m["instance_id"], -1)
    pos = data.xpos[root_bid] if root_bid >= 0 else np.zeros(3)
    base_yaw = _quat_to_yaw(data.xquat[root_bid]) if root_bid >= 0 else 0.0

    pile_xy = SAND_PILE_XY if st.mode == "exc_dig_sand" else GRAVEL_PILE_XY
    max_cap = 1.10 if mid == "sunward_swe215erc" else 0.25
    dig_standoff = 5.6 if mid == "sunward_swe215erc" else 3.8
    dx = pile_xy[0] - float(pos[0])
    dy = pile_xy[1] - float(pos[1])
    dist_pile = math.hypot(dx, dy)
    ang_to_pile = math.atan2(dy, dx)
    rel_slew_deg = math.degrees(math.atan2(math.sin(ang_to_pile - base_yaw), math.cos(ang_to_pile - base_yaw)))
    dump_slew_deg = rel_slew_deg + (85.0 if pile_xy[1] > 0 else -85.0)

    if st.stage_start_time < 0.0:
      st.stage_start_time = t
    dt_stage = t - st.stage_start_time

    spd, trn = 0.0, 0.0

    if st.scoop_stage == 0:
      st.phase_text = "1/6 Tracking to stockpile"
      st.exc_slew_deg = self._ramp(st.exc_slew_deg, 0.0, 50.0, dt)
      st.exc_boom_deg = self._ramp(st.exc_boom_deg, 14.0, 28.0, dt)
      st.exc_stick_deg = self._ramp(st.exc_stick_deg, 0.0, 35.0, dt)
      st.exc_bucket_deg = self._ramp(st.exc_bucket_deg, -15.0, 45.0, dt)
      if dist_pile <= dig_standoff or dt_stage > 14.0:
        st.scoop_stage = 1
        st.stage_start_time = t
      else:
        err_yaw = math.atan2(math.sin(ang_to_pile - base_yaw), math.cos(ang_to_pile - base_yaw))
        if abs(math.degrees(err_yaw)) > 16.0:
          spd = 0.2
          trn = 0.75 if err_yaw > 0 else -0.75
        else:
          spd = min(1.8, max(0.6, (dist_pile - dig_standoff) * 0.6))
          trn = float(np.clip(err_yaw * 1.4, -0.5, 0.5))
    elif st.scoop_stage == 1:
      st.phase_text = "2/6 Reaching & lowering into pile"
      st.exc_slew_deg = self._ramp(st.exc_slew_deg, rel_slew_deg, 55.0, dt)
      st.exc_stick_deg = self._ramp(st.exc_stick_deg, 38.0, 42.0, dt)
      st.exc_bucket_deg = self._ramp(st.exc_bucket_deg, 10.0, 50.0, dt)
      st.exc_boom_deg = self._ramp(st.exc_boom_deg, -24.0, 30.0, dt)
      if (abs(st.exc_boom_deg - (-24.0)) < 2.0 and abs(st.exc_slew_deg - rel_slew_deg) < 4.0) or dt_stage > 3.2:
        st.scoop_stage = 2
        st.stage_start_time = t
    elif st.scoop_stage == 2:
      st.phase_text = "3/6 Compound dig & curling bucket"
      st.exc_slew_deg = self._ramp(st.exc_slew_deg, rel_slew_deg, 40.0, dt)
      st.exc_stick_deg = self._ramp(st.exc_stick_deg, -28.0, 36.0, dt)
      st.exc_bucket_deg = self._ramp(st.exc_bucket_deg, -56.0, 52.0, dt)
      st.exc_boom_deg = self._ramp(st.exc_boom_deg, -4.0, 14.0, dt)
      if st.bucket_volume_m3 >= max_cap * 0.85 or dt_stage > 2.8:
        st.scoop_stage = 3
        st.stage_start_time = t
    elif st.scoop_stage == 3:
      st.phase_text = "4/6 Lifting & swinging to dump"
      st.exc_boom_deg = self._ramp(st.exc_boom_deg, 28.0, 34.0, dt)
      st.exc_bucket_deg = self._ramp(st.exc_bucket_deg, -56.0, 40.0, dt)
      if st.exc_boom_deg > 10.0:
        st.exc_slew_deg = self._ramp(st.exc_slew_deg, dump_slew_deg, 55.0, dt)
      if (abs(st.exc_slew_deg - dump_slew_deg) < 3.0 and st.exc_boom_deg > 22.0) or dt_stage > 4.2:
        st.scoop_stage = 4
        st.stage_start_time = t
    elif st.scoop_stage == 4:
      st.phase_text = "5/6 Opening bucket & dumping"
      st.exc_slew_deg = self._ramp(st.exc_slew_deg, dump_slew_deg, 40.0, dt)
      st.exc_boom_deg = self._ramp(st.exc_boom_deg, 18.0, 22.0, dt)
      st.exc_stick_deg = self._ramp(st.exc_stick_deg, 26.0, 42.0, dt)
      st.exc_bucket_deg = self._ramp(st.exc_bucket_deg, 54.0, 68.0, dt)
      if (st.bucket_volume_m3 <= 0.01 and dt_stage > 1.4) or dt_stage > 3.2:
        st.scoop_stage = 5
        st.stage_start_time = t
    else:
      st.phase_text = "6/6 Swinging back for next scoop"
      st.exc_boom_deg = self._ramp(st.exc_boom_deg, 16.0, 30.0, dt)
      st.exc_stick_deg = self._ramp(st.exc_stick_deg, 20.0, 40.0, dt)
      st.exc_bucket_deg = self._ramp(st.exc_bucket_deg, 5.0, 50.0, dt)
      st.exc_slew_deg = self._ramp(st.exc_slew_deg, rel_slew_deg, 55.0, dt)
      if abs(st.exc_slew_deg - rel_slew_deg) < 3.5 or dt_stage > 3.6:
        st.scoop_stage = 1
        st.stage_start_time = t

    return spd, trn

  def _set_free_pose(
      self,
      data: mujoco.MjData,
      qadr: int,
      pos: tuple[float, float, float],
      quat: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0),
  ) -> None:
    if qadr < 0:
      return
    data.qpos[qadr : qadr + 3] = pos
    data.qpos[qadr + 3 : qadr + 7] = quat

  def _update_continuum_soil(
      self, model: mujoco.MjModel, data: mujoco.MjData, dt: float, active_idx: int
  ) -> None:
    """Simultaneous multi-machine continuum sand & gravel excavation, carrying & dumping."""
    del active_idx
    hidden = (0.0, 0.0, -10.0)
    # Hide all kinematic bucket-fill & pour bodies before placing active ones for this step
    for qadr in (
        self.bucket_sand_qadr,
        self.bucket_gravel_qadr,
        self.exc_lg_sand_qadr,
        self.exc_lg_gravel_qadr,
        self.exc_sm_sand_qadr,
        self.exc_sm_gravel_qadr,
        self.pour_sand_qadr,
        self.pour_gravel_qadr,
    ):
      self._set_free_pose(data, qadr, hidden)

    for m in self.fleet_machines:
      st = self._get_state(m)
      prefix = f"{m['instance_id']}_"
      mid = m["model_id"]
      is_loader = mid in ("sany_sw956e", "komatsu_wa380")
      is_exc = mid in ("sunward_swe215erc", "doosan_dx60e")
      tool_bid = -1
      edge_sid = -1
      if is_loader or is_exc:
        tool_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{prefix}bucket")
        edge_sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f"{prefix}bucket_edge_site")
      elif mid == "komatsu_d475a":
        tool_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{prefix}blade")
      elif mid == "komatsu_gd825a":
        tool_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{prefix}blade_assembly")

      if tool_bid < 0:
        continue

      data.xfrc_applied[tool_bid, :] = 0.0
      b_pos = data.xpos[tool_bid].copy()
      b_rot = data.xmat[tool_bid].reshape(3, 3).copy()
      b_quat = data.xquat[tool_bid].copy()
      if edge_sid >= 0:
        edge_pos = data.site_xpos[edge_sid].copy()
      elif mid == "komatsu_wa380":
        edge_pos = b_pos + b_rot @ np.array([4.62, 0.0, 0.16])
      elif is_exc:
        off = np.array([4.45, -0.10, 0.12]) if mid == "sunward_swe215erc" else np.array([1.82, -0.14, 0.36])
        edge_pos = b_pos + b_rot @ off
      else:
        edge_pos = b_pos

      cut_xy = (float(edge_pos[0]), float(edge_pos[1]))
      cut_z = float(edge_pos[2])
      cut_r = 1.65 if mid == "komatsu_d475a" else (1.55 if is_loader else 1.15)
      bucket_pitch_deg = math.degrees(math.asin(float(np.clip(b_rot[2, 0], -1.0, 1.0))))
      is_pouring = False

      if is_loader or is_exc:
        max_cap = MAX_BUCKET_M3 if is_loader else (1.10 if mid == "sunward_swe215erc" else 0.25)
        can_dig = (bucket_pitch_deg > -14.0) if is_loader else (st.exc_bucket_deg < 22.0)
        want_dump = (bucket_pitch_deg < -16.0) if is_loader else (st.exc_bucket_deg >= 24.0)
        if can_dig and st.bucket_volume_m3 < max_cap:
          spare = max_cap - st.bucket_volume_m3
          for pile in (self.sand_pile, self.gravel_pile):
            if pile is None or st.bucket_material not in ("empty", pile.name):
              continue
            dv, depth = pile.excavate(cut_xy, cut_z, cut_r, spare, dt)
            if dv > 1e-6:
              st.bucket_material = pile.name
              st.bucket_volume_m3 = min(max_cap, st.bucket_volume_m3 + dv)
              v_b = data.cvel[tool_bid, 3:6]
              f_resist = -18000.0 * min(1.5, depth) * v_b
              data.xfrc_applied[tool_bid, 0:3] += np.clip(f_resist, -45000.0, 45000.0)
              break
        if want_dump and st.bucket_volume_m3 > 0.005:
          is_pouring = True
          pour_rate = (1.65 * min(1.5, (-bucket_pitch_deg - 12.0) / 30.0)) if is_loader else (max_cap * 0.95)
          dv_pour = min(st.bucket_volume_m3, pour_rate * dt)
          st.bucket_volume_m3 = max(0.0, st.bucket_volume_m3 - dv_pour)
          if st.bucket_material == "sand":
            self._deposit_dump_mound(self.dump_sand_mounds, float(edge_pos[0]), float(edge_pos[1]), dv_pour)
          elif st.bucket_material == "gravel":
            self._deposit_dump_mound(self.dump_gravel_mounds, float(edge_pos[0]), float(edge_pos[1]), dv_pour)
          if st.bucket_volume_m3 <= 0.005:
            st.bucket_volume_m3 = 0.0
            st.bucket_material = "empty"
        density = 2100.0 if st.bucket_material == "gravel" else 1650.0
        payload_kg = st.bucket_volume_m3 * density
        if payload_kg > 1.0:
          data.xfrc_applied[tool_bid, 2] -= payload_kg * 9.81

        # Render this machine's proportional bucket fill dome
        fill_frac = float(np.clip(st.bucket_volume_m3 / max(0.1, max_cap), 0.0, 1.0))
        if fill_frac >= 0.03 and st.bucket_material in ("sand", "gravel"):
          if is_loader:
            z_shift = -0.52 + 0.57 * (fill_frac ** 0.72)
            fill_local = np.array([3.98, 0.0, 0.66 + z_shift]) if mid == "komatsu_wa380" else np.array([0.0, 0.0, z_shift])
            target_qadr = self.bucket_sand_qadr if st.bucket_material == "sand" else self.bucket_gravel_qadr
          elif mid == "sunward_swe215erc":
            z_shift = -0.20 + 0.34 * (fill_frac ** 0.72)
            fill_local = np.array([5.26, -0.10, 0.56 + z_shift])
            target_qadr = self.exc_lg_sand_qadr if st.bucket_material == "sand" else self.exc_lg_gravel_qadr
          else:
            z_shift = -0.14 + 0.24 * (fill_frac ** 0.72)
            fill_local = np.array([2.30, -0.14, 0.52 + z_shift])
            target_qadr = self.exc_sm_sand_qadr if st.bucket_material == "sand" else self.exc_sm_gravel_qadr
          fill_world_pos = b_pos + b_rot @ fill_local
          pose = (float(fill_world_pos[0]), float(fill_world_pos[1]), float(fill_world_pos[2]))
          q = (float(b_quat[0]), float(b_quat[1]), float(b_quat[2]), float(b_quat[3]))
          self._set_free_pose(data, target_qadr, pose, q)

        if is_pouring and st.bucket_material in ("sand", "gravel"):
          yaw = math.atan2(float(b_rot[1, 0]), float(b_rot[0, 0]))
          q_yaw = (math.cos(yaw / 2.0), 0.0, 0.0, math.sin(yaw / 2.0))
          pour_pos = (float(edge_pos[0]), float(edge_pos[1]), float(edge_pos[2]))
          pq = self.pour_sand_qadr if st.bucket_material == "sand" else self.pour_gravel_qadr
          self._set_free_pose(data, pq, pour_pos, q_yaw)
      else:
        for pile in (self.sand_pile, self.gravel_pile):
          if pile is None:
            continue
          dv, depth = pile.excavate(cut_xy, max(0.05, cut_z - 0.15), cut_r, 4.0 * dt, dt)
          if dv > 1e-6:
            v_b = data.cvel[tool_bid, 3:6]
            f_resist = -22000.0 * min(1.8, depth) * v_b
            data.xfrc_applied[tool_bid, 0:3] += np.clip(f_resist, -65000.0, 65000.0)

    # Sync heightfield cells + growing dump mounds
    if self.sand_pile is not None:
      self.sand_pile.sync_to_data(data)
    if self.gravel_pile is not None:
      self.gravel_pile.sync_to_data(data)

    for mound, qadr in zip(self.dump_sand_mounds, self.dump_sand_qadrs):
      if mound["vol"] > 0.03 and mound["xy"] is not None:
        frac = min(1.0, (mound["vol"] / 3.5) ** 0.45)
        self._set_free_pose(data, qadr, (mound["xy"][0], mound["xy"][1], -1.55 + 1.55 * frac))
      else:
        self._set_free_pose(data, qadr, hidden)

    for mound, qadr in zip(self.dump_gravel_mounds, self.dump_gravel_qadrs):
      if mound["vol"] > 0.03 and mound["xy"] is not None:
        frac = min(1.0, (mound["vol"] / 3.5) ** 0.45)
        self._set_free_pose(data, qadr, (mound["xy"][0], mound["xy"][1], -1.55 + 1.55 * frac))
      else:
        self._set_free_pose(data, qadr, hidden)

    # Zero ONLY kinematic soil DOF velocities so gravity never moves terrain cells
    if self.soil_dof_indices:
      data.qvel[self.soil_dof_indices] = 0.0

  def _deposit_dump_mound(self, mounds: list[dict], px: float, py: float, dv: float) -> None:
    """Deposit dumped soil into a ground-locked stationary mound (never dragged by moving machines!)."""
    # 1. If an existing stationary mound is within 3.2 m, grow it in place without moving its XY
    for m in mounds:
      if m["xy"] is not None and math.hypot(m["xy"][0] - px, m["xy"][1] - py) <= 3.2:
        m["vol"] += dv
        return
    # 2. Otherwise claim the next unused mound slot and lock its XY permanently to the ground!
    for m in mounds:
      if m["xy"] is None:
        m["xy"] = (px, py)
        m["vol"] = dv
        return
    # 3. If all 3 slots are occupied, add to the nearest stationary mound (still never moving its XY!)
    nearest = min(mounds, key=lambda m: math.hypot(m["xy"][0] - px, m["xy"][1] - py))
    nearest["vol"] += dv

  @messages.handler
  def on_post_step(self, event: messages.PostStepEvent) -> None:
    data = event.data
    streamer = site_streamer.get_streamer()
    streamer.update_qpos(data.qpos)

    if int(data.time * 1000) % 100 >= 5:
      return

    active_idx = max(0, min(self.last_active_index, len(self.fleet_machines) - 1)) if self.fleet_machines else 0
    if not self.fleet_machines:
      return
    m = self.fleet_machines[active_idx]
    st = self._get_state(m)
    bid = self.root_bids.get(m["instance_id"], -1)
    if bid >= 0:
      pos = data.xpos[bid]
      yaw_deg = math.degrees(_quat_to_yaw(data.xquat[bid]))
      vel = data.cvel[bid][3:6]
      spd = float(np.linalg.norm(vel[:2]))
      mass = self.total_masses.get(m["instance_id"], 0.0)
    else:
      pos = [0.0, 0.0, 0.0]
      yaw_deg = 0.0
      spd = 0.0
      mass = 0.0

    self.handle.send_to_viewer(
        user_messages.SiteTelemetry(
            sim_time=float(data.time),
            fleet_count=len(self.fleet_machines),
            active_index=active_idx,
            active_name=m["name"],
            active_model_id=m["model_id"],
            active_category=m["category"],
            pos_x=float(pos[0]),
            pos_y=float(pos[1]),
            pos_z=float(pos[2]),
            speed_mps=spd,
            yaw_deg=yaw_deg,
            total_mass_kg=mass,
            active_mode=st.mode,
            phase_text=st.phase_text,
            bucket_vol_m3=st.bucket_volume_m3,
            bucket_material=st.bucket_material,
        )
    )
