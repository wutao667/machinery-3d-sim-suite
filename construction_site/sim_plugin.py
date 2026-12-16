"""Unified Multi-Machine Construction Site MuJoCo Studio SimPlugin.

Dynamically loads any combination of machinery from the 3D Machinery Gallery (`catalog.json`)
via `fleet.json` / REST API (port 8082), hot-reloading the MuJoCo scene in-place whenever
machines are entered, added, or removed from either the Gallery or the Site UI.
"""

from __future__ import annotations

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
WHEEL_RADIUS_LOADER = 0.81
ROLLER_RADIUS_DOZER = 0.36


def _quat_from_yaw(yaw_deg: float) -> list[float]:
  half = 0.5 * math.radians(yaw_deg)
  return [math.cos(half), 0.0, 0.0, math.sin(half)]


def _quat_to_yaw(quat: np.ndarray) -> float:
  w, x, y, z = quat
  return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


class SimPlugin(plugin.SimPlugin):
  """Multi-machine construction site simulation & unified vehicle controller."""

  mode: str = "manual"
  speed_mps: float = 0.0
  steer_or_turn: float = 0.0
  aux1_deg: float = 4.0
  aux2_deg: float = 0.0

  spec: mujoco.MjSpec | None = None
  loaded_fleet_version: int = -1
  last_active_index: int = -1
  last_reset_seq: int = 0
  reset_requested: bool = False
  kb_active: bool = False
  fleet_machines: list[dict] = []
  root_bids: dict[str, int] = {}
  total_masses: dict[str, float] = {}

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

    # Pushable rock / earth boulders ahead (x = 13..18 m)
    rng = np.random.default_rng(2026)
    for idx in range(16):
      bx = 14.0 + float(rng.uniform(-2.0, 4.0))
      by = float(rng.uniform(-7.5, 7.5))
      r = float(rng.uniform(0.32, 0.54))
      b = world.add_body(name=f"boulder_{idx:02d}", pos=[bx, by, r + 0.05])
      b.add_freejoint(name=f"boulder_{idx:02d}_jnt")
      b.add_geom(
          name=f"boulder_{idx:02d}_geom",
          type=mujoco.mjtGeom.mjGEOM_BOX if idx % 2 == 0 else mujoco.mjtGeom.mjGEOM_ELLIPSOID,
          size=[r, r * 0.85, r * 0.72],
          density=1800.0,
          friction=[0.88, 0.04, 0.02],
          condim=4,
          rgba=[0.58 + float(rng.uniform(-0.07, 0.07)), 0.50, 0.39, 1.0],
      )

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
      mujoco.mj_resetData(model, data)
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
    self.mode = snapshot.mode
    self.speed_mps = snapshot.speed_mps
    self.steer_or_turn = snapshot.steer_or_turn
    self.aux1_deg = snapshot.aux1_deg
    self.aux2_deg = snapshot.aux2_deg

  @messages.handler
  def on_reset(self, event: user_messages.ResetEvent) -> None:
    del event
    self.mode = "manual"
    self.speed_mps = 0.0
    self.steer_or_turn = 0.0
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
      self._set_act(model, data, f"{prefix}boom_act", math.radians(aux1_deg))
      self._set_act(model, data, f"{prefix}slew_act", math.radians(aux2_deg * 2.5))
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
      self.speed_mps = 0.0
      self.steer_or_turn = 0.0
      self.reset_requested = True
      self.handle.reload()
      return

    active_idx = max(0, min(fleet["active_index"], len(self.fleet_machines) - 1)) if self.fleet_machines else 0
    if active_idx != self.last_active_index:
      self.last_active_index = active_idx
      self.speed_mps = 0.0
      self.steer_or_turn = 0.0
      self._sync_active_camera(model, data.qpos, full_reset=False)

    # Keyboard control for the active machine
    keys = streamer.get_keys()
    if keys["reset_seq"] != self.last_reset_seq:
      self.last_reset_seq = keys["reset_seq"]
      self.on_reset(user_messages.ResetEvent())
      return

    if keys["stop"]:
      self.mode = "manual"
      self.speed_mps = 0.0
      self.steer_or_turn = 0.0

    kb_drive = keys["w"] or keys["s"] or keys["a"] or keys["d"]
    kb_aux = keys["up"] or keys["down"] or keys["left"] or keys["right"]
    if kb_drive or kb_aux:
      self.mode = "manual"
      self.kb_active = True
      self.speed_mps = 3.2 if keys["w"] else (-2.6 if keys["s"] else 0.0)
      self.steer_or_turn = 0.75 if keys["a"] else (-0.75 if keys["d"] else 0.0)
      if keys["up"]:
        self.aux1_deg = min(45.0, self.aux1_deg + 24.0 * dt)
      elif keys["down"]:
        self.aux1_deg = max(-15.0, self.aux1_deg - 24.0 * dt)
      if keys["left"]:
        self.aux2_deg = min(35.0, self.aux2_deg + 30.0 * dt)
      elif keys["right"]:
        self.aux2_deg = max(-45.0, self.aux2_deg - 30.0 * dt)
    elif self.kb_active and self.mode == "manual":
      self.speed_mps = 0.0
      self.steer_or_turn = 0.0
      self.kb_active = False

    # Drive active machine; park all other deployed machines cleanly
    for idx, m in enumerate(self.fleet_machines):
      if idx == active_idx:
        spd = self.speed_mps
        trn = self.steer_or_turn
        if self.mode == "patrol":
          spd = 2.4
          trn = 0.35 * math.sin(float(data.time) * 0.45)
        self._drive_machine(model, data, m, spd, trn, self.aux1_deg, self.aux2_deg)
      else:
        default_aux1 = 6.0 if m["model_id"] == "komatsu_d475a" else 5.0
        default_aux2 = -12.0 if m["model_id"] == "komatsu_d475a" else 10.0
        self._drive_machine(model, data, m, 0.0, 0.0, default_aux1, default_aux2)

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
        )
    )
