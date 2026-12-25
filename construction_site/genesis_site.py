"""Genesis GPU Multi-Machine Construction Site Simulation Engine + Dual HTTP Servers.

Drop-in replacement for the MuJoCo Studio construction site with real GPU-accelerated
MPM (Material Point Method) granular Sand & Gravel stockpiles and two-way rigid coupling.

Ports (100% compatible with `docs/serve_gallery.py` on port 8090):
  - Port 8081 (SITE_UI_PORT):  Interactive Web UI (`genesis_web_ui.html`), `/main.mjpg`,
                                `/api/telemetry`, `/api/command`, `/api/camera`
  - Port 8082 (SITE_API_PORT): Fleet Bridge & Sensor REST API (`/api/catalog`, `/api/fleet/*`,
                                `/keys`, `/stream.mjpg`, `/radar.mjpg`)

Usage:
  python construction_site/genesis_site.py
  python construction_site/genesis_site.py --gui --grid-density 12 --particle-size 0.075
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from functools import lru_cache
import http.server
import io
import json
import math
import os
import pathlib
import socketserver
import threading
import time
import urllib.parse

import numpy as np
from numba.core.runtime import nrt
from PIL import Image, ImageDraw
import torch
import trimesh
import genesis as gs

import genesis_fleet as gf
from genesis_compat import (build_small_scene, cache_gl_capabilities, optimize_particle_upload,
                            release_scene_views, render_compat, retain_rebuild_cache, solver_compat,
                            track_scene_arrays, use_host_camera_poses)

SITE_DIR = pathlib.Path(__file__).resolve().parent
UI_HTML_PATH = SITE_DIR / "genesis_web_ui.html"
SAND_MOUND_OBJ = gf.GENESIS_CACHE_DIR / "site_sand_mound.obj"
GRAVEL_MOUND_OBJ = gf.GENESIS_CACHE_DIR / "site_gravel_mound.obj"

UI_PORT = int(os.environ.get("SITE_UI_PORT", "8081"))
API_PORT = int(os.environ.get("SITE_API_PORT", "8082"))
BIND_HOST = os.environ.get("SITE_HOST", "127.0.0.1")

SAND_PILE_XY = (9.5, 3.8)
GRAVEL_PILE_XY = (9.5, -3.8)
DUMP_BAY_XY = (-14.5, 0.0)
MAIN_POSE = dict(pos=(-5.0, -13.0, 7.5), lookat=(3.5, 0.5, 1.0), up=(0.0, 0.0, 1.0))
CAB_POSE = dict(pos=(0.0, 0.0, 3.0), lookat=(8.0, 0.0, 1.5), up=(0.0, 0.0, 1.0))
LIDAR_POSE = dict(pos=(0.0, 0.0, 3.5), lookat=(8.0, 0.0, 1.5), up=(0.0, 0.0, 1.0))
SOIL_MODES = ("full", "fast", "interactive", "off")
PILE_CHOICES = ("both", "sand", "gravel")
WHEEL_RADIUS_LOADER = 0.81
ROLLER_RADIUS_DOZER = 0.36


def site_settings(soil: str, *, grid_density=None, particle_size=None, substeps=None):
  """Shared defaults for the CLI and benchmark. Explicit CLI options win."""
  interactive = soil == "interactive"
  return dict(
      soil=soil,
      grid_density=grid_density if grid_density is not None else (6.5 if interactive else 7.5),
      particle_size=particle_size if particle_size is not None else (0.185 if interactive else 0.165),
      substeps=substeps if substeps is not None else (5 if interactive else 7),
  )


def _depth_colormap(dist_norm: np.ndarray) -> np.ndarray:
  t = np.clip(dist_norm, 0.0, 1.0)
  r_out = np.clip(1.5 - np.abs(4.0 * (1.0 - t) - 3.0), 0.0, 1.0)
  g_out = np.clip(1.5 - np.abs(4.0 * (1.0 - t) - 2.0), 0.0, 1.0)
  b_out = np.clip(1.5 - np.abs(4.0 * (1.0 - t) - 1.0), 0.0, 1.0)
  return (np.stack([r_out, g_out, b_out], axis=-1) * 255.0).astype(np.uint8)


def _render_radar_frame(
    depth_m: np.ndarray,
    view: str = "dual",
    fovy_deg: float = 68.0,
    cam_pitch_rad: float = 0.16,
    cam_height_m: float = 3.4,
) -> bytes:
  """Convert metric depth buffer from Genesis roof camera into LiDAR Range Scan + BEV Radar."""
  img_w, img_h = 384, 240
  if depth_m.shape[0] > 140:
    depth = depth_m[::2, ::2].astype(np.float32)
  else:
    depth = depth_m.astype(np.float32)
  h, w = depth.shape
  max_range = 28.0

  fy = (h / 2.0) / max(1e-4, math.tan(math.radians(fovy_deg) / 2.0))
  fx = fy
  cx, cy = (w - 1) / 2.0, (h - 1) / 2.0

  uu, vv = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
  z_cam = depth
  valid = np.isfinite(z_cam) & (z_cam > 0.6) & (z_cam < max_range)

  x_c = (uu - cx) * z_cam / fx
  y_c = (vv - cy) * z_cam / fy

  cp, sp = math.cos(cam_pitch_rad), math.sin(cam_pitch_rad)
  x_fwd = z_cam * cp - y_c * sp
  z_rel = -z_cam * sp - y_c * cp
  z_world = cam_height_m + z_rel
  y_left = -x_c

  obs_mask = valid & (x_fwd > 2.2) & (x_fwd < max_range) & (z_world > 0.25) & (z_world < 6.0)
  min_dist = float(np.min(x_fwd[obs_mask])) if np.any(obs_mask) else max_range

  def make_range_panel(pw: int, ph: int) -> Image.Image:
    canvas = np.full((h, w, 3), (8, 14, 22), dtype=np.uint8)
    beam_mask = np.zeros((h, w), dtype=bool)
    beam_mask[::3, :] = True
    pts = valid & beam_mask
    colors = _depth_colormap(z_cam / max_range)
    ground_pts = pts & (z_world <= 0.25)
    obs_pts = pts & (z_world > 0.25)
    canvas[ground_pts] = (colors[ground_pts].astype(np.float32) * 0.36).astype(np.uint8)
    canvas[obs_pts] = colors[obs_pts]
    im = Image.fromarray(canvas).resize((pw, ph), Image.Resampling.NEAREST)
    dr = ImageDraw.Draw(im)
    dr.line([(0, ph // 2), (pw, ph // 2)], fill=(30, 70, 95), width=1)
    dr.line([(pw // 2, 0), (pw // 2, ph)], fill=(30, 70, 95), width=1)
    dr.text((6, 4), "LIDAR RANGE SCAN", fill=(110, 220, 255))
    return im

  def make_bev_panel(pw: int, ph: int) -> Image.Image:
    im = Image.new("RGB", (pw, ph), (6, 13, 20))
    dr = ImageDraw.Draw(im)
    ox = pw // 2
    oy = ph - 16
    scale_x = (ph - 26) / max_range
    scale_y = (pw * 0.48) / 14.0

    for rm in (5, 10, 15, 20, 25):
      rx = int(rm * scale_y)
      ry = int(rm * scale_x)
      dr.arc([ox - rx, oy - ry, ox + rx, oy + ry], start=195, end=345, fill=(22, 62, 78), width=1)
      dr.text((ox + 3, oy - ry - 11), f"{rm}m", fill=(55, 125, 145))

    for ang_deg in (-35, 0, 35):
      rad = math.radians(ang_deg)
      ex = ox + int(max_range * math.sin(rad) * scale_y)
      ey = oy - int(max_range * math.cos(rad) * scale_x)
      dr.line([(ox, oy), (ex, ey)], fill=(20, 58, 72), width=1)

    arr = np.array(im)
    if np.any(obs_mask):
      xf = x_fwd[obs_mask]
      yl = y_left[obs_mask]
      px = np.round(ox - yl * scale_y).astype(np.int32)
      py = np.round(oy - xf * scale_x).astype(np.int32)
      in_b = (px >= 1) & (px < pw - 1) & (py >= 1) & (py < ph - 1)
      px, py, xf = px[in_b], py[in_b], xf[in_b]
      cols = _depth_colormap(xf / max_range)
      arr[py, px] = cols
      arr[py, px + 1] = cols
      arr[py - 1, px] = cols

    im = Image.fromarray(arr)
    dr = ImageDraw.Draw(im)
    dr.rectangle([ox - 5, oy - 6, ox + 5, oy + 6], fill=(59, 130, 246), outline=(220, 240, 255))
    dr.text((6, 4), f"BEV | MIN {min_dist:4.1f}m", fill=(90, 255, 170))
    return im

  if view == "bev":
    out = make_bev_panel(img_w, img_h)
  elif view == "range":
    out = make_range_panel(img_w, img_h)
  else:
    left = make_range_panel(img_w // 2, img_h)
    right = make_bev_panel(img_w - img_w // 2, img_h)
    out = Image.new("RGB", (img_w, img_h))
    out.paste(left, (0, 0))
    out.paste(right, (img_w // 2, 0))
    ImageDraw.Draw(out).line([(img_w // 2, 0), (img_w // 2, img_h)], fill=(45, 95, 120), width=1)

  buf = io.BytesIO()
  out.save(buf, format="JPEG", quality=82)
  return buf.getvalue()


def _vehicle_snapshot(entity):
  # Single-world base link. Collect all three values before synchronizing
  # CUDA with the host, preserving the authored link frame of each getter.
  pos = entity.get_pos().detach().reshape(3)
  quat = entity.get_quat().detach().reshape(4)
  vel = entity.get_vel().detach().reshape(3)
  state = torch.cat((pos, quat, vel)).cpu().numpy().astype(np.float64)
  return state[:3], state[3:7], math.hypot(state[7], state[8])


def _copy_frame(pixels: np.ndarray) -> np.ndarray:
  # Genesis exposes vertically flipped RGBA buffers as RGB views. Copying
  # each channel avoids NumPy's per-pixel three-byte block copies.
  if (pixels.ndim == 3 and pixels.shape[2] == 3 and pixels.dtype == np.uint8
      and pixels.strides[1:] == (4, 1)):
    frame = np.empty(pixels.shape, dtype=pixels.dtype)
    for c in range(3):
      frame[..., c] = pixels[..., c]
    return frame
  return pixels.copy()


def _jpeg_source(pixels: np.ndarray) -> np.ndarray | Image.Image:
  # Genesis 1.7 allocates a fresh Numba RGBA array per offscreen read.
  # Pillow retains the allocation and reads the rows bottom-up, ignoring alpha.
  # Never retain a view onto a reusable renderer buffer.
  if (gs.__version__ == "1.7.0" and pixels.ndim == 3 and pixels.shape[2] == 3
      and pixels.dtype == np.uint8 and isinstance(pixels.base, getattr(nrt, "MemInfo", ()))):
    h, w = pixels.shape[:2]
    owner = pixels.base
    if (h and w and pixels.strides == (-4*w, 4, 1) and owner.parent is None
        and owner.refcount == 1 and memoryview(owner).nbytes == 4*w*h
        and pixels.ctypes.data == owner.data + (h-1)*4*w):
      return Image.frombuffer("RGBX", (w, h), owner, "raw", "RGBX", 0, -1)
  return _copy_frame(pixels)


def _encode_jpeg(rgb: np.ndarray | Image.Image, overlay_text: str = "", quality: int = 80) -> bytes:
  im = rgb if isinstance(rgb, Image.Image) else Image.fromarray(np.ascontiguousarray(rgb))
  if overlay_text:
    dr = ImageDraw.Draw(im)
    dr.rectangle([0, 0, im.width, 20], fill=(10, 15, 24))
    dr.text((6, 4), overlay_text, fill=(220, 235, 250))
  buf = io.BytesIO()
  im.save(buf, format="JPEG", quality=quality)
  return buf.getvalue()


def _placeholder_jpeg(w: int, h: int, text: str) -> bytes:
  im = Image.new("RGB", (w, h), (12, 18, 28))
  dr = ImageDraw.Draw(im)
  dr.text((16, h // 2 - 8), text, fill=(148, 163, 184))
  buf = io.BytesIO()
  im.save(buf, format="JPEG", quality=75)
  return buf.getvalue()


@lru_cache(maxsize=2)
def _stockpile_obj(radius, height):
  mesh = trimesh.creation.cone(radius=radius, height=height, sections=36)
  return mesh.export(file_type="obj").encode("utf-8")


def _ensure_stockpile_meshes() -> tuple[pathlib.Path, pathlib.Path]:
  gf.GENESIS_CACHE_DIR.mkdir(parents=True, exist_ok=True)
  # Keep timestamps stable so repeated imports can reuse the same mesh.
  for path, radius, height in ((SAND_MOUND_OBJ, 3.50, 3.60), (GRAVEL_MOUND_OBJ, 2.95, 2.90)):
    data = _stockpile_obj(radius, height)
    if not path.is_file() or path.read_bytes() != data:
      path.write_bytes(data)
  return SAND_MOUND_OBJ, GRAVEL_MOUND_OBJ


def _quat_to_rotmat(q_wxyz: np.ndarray) -> np.ndarray:
  w, x, y, z = float(q_wxyz[0]), float(q_wxyz[1]), float(q_wxyz[2]), float(q_wxyz[3])
  return np.array([
      [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
      [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
      [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
  ], dtype=np.float64)


class GenesisSiteEngine:
  """Main Genesis multi-machine MPM construction site runtime."""

  def __init__(
      self,
      show_gui: bool = False,
      grid_density: float = 12.0,
      particle_size: float = 0.075,
      substeps: int = 12,
      soil: str = "full",
      active_pile: str = "both",
      monolithic: bool = False,
      step_graphs: bool = True,
      idle_timeout: float = 0,
  ) -> None:
    if not math.isfinite(idle_timeout) or idle_timeout < 0 or (show_gui and idle_timeout):
      raise ValueError("Idle timeout must be finite, nonnegative and zero with the native GUI")
    self.idle_timeout = idle_timeout
    self._activity = threading.Condition()
    self._clients = 0
    self._idle_since = None
    if soil not in SOIL_MODES:
      raise ValueError(f"Unsupported soil mode: {soil}")
    self.soil = soil
    if active_pile not in PILE_CHOICES or (soil == "off" and active_pile != "both"):
      raise ValueError("A single active pile requires soil")
    self.active_pile = active_pile
    self.monolithic = monolithic
    self.step_graphs = step_graphs and soil == "interactive"
    self.main_resolution = (800, 450) if soil == "interactive" else (960, 540)
    self._main_pose = None
    self.show_gui = show_gui
    self.grid_density = grid_density
    self.particle_size = particle_size
    self.substeps = substeps

    self.fleet = gf.FleetManager()
    self._state_lock = threading.Lock()
    self.paused = False
    self.reset_requested = False
    self.rebuilding = True
    self.status_message = "Initializing Genesis GPU Engine..."

    # Interactive main camera orbit state
    self.cam_azimuth_deg = -140.0
    self.cam_elevation_deg = 28.0
    self.cam_distance = 22.0
    self.cam_lookat = [3.5, 1.5, 1.0]
    self.cam_follow = False

    # Active PiP camera/radar selection
    self.cab_cam_mode = "cab"
    self.radar_view_mode = "dual"

    # Per-machine control states (keyed by instance_id)
    self.machine_states: dict[str, gf.MachineControlState] = {}

    # Live keyboard state (updated from POST /keys on port 8082)
    self._keys_lock = threading.Lock()
    self._keys: dict[str, object] = {
        "w": False, "s": False, "a": False, "d": False,
        "up": False, "down": False, "left": False, "right": False,
        "t": False, "g": False, "f": False, "h": False, "q": False, "e": False,
        "stop": False, "reset_seq": 0, "ts": 0.0,
    }
    self._last_reset_seq = 0

    # Latest encoded JPEG frames
    self._frame_lock = threading.Lock()
    self._main_ready = threading.Condition(self._frame_lock)
    self._requested_views = set()
    self._encoding = {}
    self._next_frame = {}
    self._frame_period = {"main": 1/40, "cab": 1/10, "radar": 1/8}
    self.main_frames = 0
    self._main_jpg = _placeholder_jpeg(*self.main_resolution, "Initializing Genesis GPU MPM Construction Site...")
    self._cab_jpg = _placeholder_jpeg(384, 240, "Cab Camera Loading...")
    self._radar_jpg = _placeholder_jpeg(384, 240, "Roof LiDAR Loading...")

    # Live telemetry dict
    self._telemetry_lock = threading.Lock()
    self._telemetry: dict = {
        "engine": "Genesis Rigid" if self.soil == "off" else "Genesis GPU MPM",
        "soil": self.soil,
        "active_pile": self.active_pile,
        "sim_time": 0.0,
        "fps": 0.0,
        "paused": False,
        "rebuilding": True,
        "status_message": self.status_message,
        "mpm_particles": 0,
        "fleet_count": 0,
        "active_index": 0,
        "active_name": "",
        "active_model_id": "",
        "active_category": "",
        "pos_x": 0.0, "pos_y": 0.0, "pos_z": 0.0,
        "speed_mps": 0.0, "yaw_deg": 0.0,
        "active_mode": "manual", "phase_text": "Manual",
        "sliders": {
            "speed_mps": 0.0, "steer_or_turn": 0.0,
            "aux1_deg": 4.0, "aux2_deg": 0.0,
            "exc_slew_deg": 0.0, "exc_boom_deg": 0.0,
            "exc_stick_deg": 0.0, "exc_bucket_deg": 0.0,
        },
        "cam_follow": False,
    }

    # Runtime Genesis handles
    self.scene: gs.Scene | None = None
    self._scene_arrays = None
    self.main_cam = None
    self.cab_cam = None
    self.lidar_cam = None
    self.entities: dict[str, object] = {}
    self.asset_metas: dict[str, gf.MachineAssetMeta] = {}
    self.dof_maps: dict[str, dict[str, int]] = {}
    self._last_targets = {}
    self._last_pose = None
    self.loaded_fleet_version = -1
    self.fleet_machines: list[dict] = []
    self.mpm_particles = 0
    self.sim_time = 0.0
    self._stop_event = threading.Event()

  def _get_ctrl_state(self, m: dict) -> gf.MachineControlState:
    iid = m["instance_id"]
    st = self.machine_states.get(iid)
    if st is None:
      st = gf.MachineControlState(
          aux1_deg=6.0 if m["model_id"] == "komatsu_d475a" else 4.0,
          aux2_deg=-10.0 if m["model_id"] == "komatsu_d475a" else 6.0,
      )
      self.machine_states[iid] = st
    return st

  def set_keys(self, data: dict) -> None:
    with self._keys_lock:
      for k in ("w", "s", "a", "d", "up", "down", "left", "right", "t", "g", "f", "h", "q", "e", "stop"):
        if k in data:
          self._keys[k] = bool(data[k])
      if data.get("reset"):
        self._keys["reset_seq"] = int(self._keys["reset_seq"]) + 1
      self._keys["ts"] = time.time()

  def get_keys(self) -> dict:
    with self._keys_lock:
      if time.time() - float(self._keys["ts"]) > 1.5:
        for k in ("w", "s", "a", "d", "up", "down", "left", "right", "t", "g", "f", "h", "q", "e", "stop"):
          self._keys[k] = False
      return dict(self._keys)

  def request_reset(self) -> None:
    with self._state_lock:
      self.reset_requested = True

  def apply_command(self, cmd: dict) -> None:
    if self.soil == "off" and cmd.get("mode") in ("scoop_sand", "scoop_gravel"):
      raise ValueError("Automatic scooping requires active soil")
    if (self.active_pile != "both" and cmd.get("mode") in ("scoop_sand", "scoop_gravel")
        and cmd["mode"] != "scoop_" + self.active_pile):
      raise ValueError("The requested stockpile is static")
    with self._state_lock:
      if "paused" in cmd:
        self.paused = bool(cmd["paused"])
      if cmd.get("reset"):
        self.reset_requested = True
        return
      if not self.fleet_machines:
        return
      fleet = self.fleet.get_state()
      idx = max(0, min(fleet["active_index"], len(self.fleet_machines) - 1))
      st = self._get_ctrl_state(self.fleet_machines[idx])
      if "mode" in cmd and cmd["mode"] != st.mode:
        st.mode = str(cmd["mode"])
        st.scoop_stage = 0
        st.stage_start_time = -1.0
        st.phase_text = "Manual" if st.mode == "manual" else st.mode
      if cmd.get("stop"):
        st.mode = "manual"
        st.speed_mps = 0.0
        st.steer_or_turn = 0.0
        st.phase_text = "Manual"
      for fld in ("speed_mps", "steer_or_turn", "aux1_deg", "aux2_deg",
                  "exc_slew_deg", "exc_boom_deg", "exc_stick_deg", "exc_bucket_deg"):
        if fld in cmd:
          setattr(st, fld, float(cmd[fld]))
      if cmd.get("center_arm"):
        st.exc_slew_deg = 0.0
        st.exc_boom_deg = 0.0
        st.exc_stick_deg = 0.0
        st.exc_bucket_deg = 0.0

  def apply_camera(self, data: dict) -> None:
    with self._state_lock:
      if "d_az" in data:
        self.cam_azimuth_deg = (self.cam_azimuth_deg + float(data["d_az"])) % 360.0
      if "d_el" in data:
        self.cam_elevation_deg = max(5.0, min(82.0, self.cam_elevation_deg + float(data["d_el"])))
      if "d_zoom" in data:
        self.cam_distance = max(4.5, min(55.0, self.cam_distance * (1.0 + float(data["d_zoom"]))))
      if "pan_x" in data or "pan_y" in data:
        az = math.radians(self.cam_azimuth_deg)
        px = float(data.get("pan_x", 0.0)) * self.cam_distance * 0.0025
        py = float(data.get("pan_y", 0.0)) * self.cam_distance * 0.0025
        # Right vector & forward vector in XY plane
        self.cam_lookat[0] += -math.sin(az) * px + math.cos(az) * py
        self.cam_lookat[1] += math.cos(az) * px + math.sin(az) * py
        self.cam_follow = False
      if "follow" in data:
        self.cam_follow = bool(data["follow"])
      preset = data.get("preset")
      if preset == "overview":
        self.cam_azimuth_deg, self.cam_elevation_deg, self.cam_distance = -140.0, 28.0, 22.0
        self.cam_lookat = [3.5, 1.5, 1.0]
        self.cam_follow = False
      elif preset == "stockpile":
        self.cam_azimuth_deg, self.cam_elevation_deg, self.cam_distance = -58.0, 22.0, 11.5
        self.cam_lookat = [6.8, 1.5, 1.0]
        self.cam_follow = False
      elif preset == "top":
        self.cam_azimuth_deg, self.cam_elevation_deg, self.cam_distance = -90.0, 76.0, 26.0
        self.cam_lookat = [2.0, 0.0, 0.5]
        self.cam_follow = False
      elif preset == "follow":
        self.cam_follow = True
        self.cam_distance = 13.5
        self.cam_elevation_deg = 22.0

  def get_telemetry(self) -> dict:
    with self._telemetry_lock:
      return dict(self._telemetry)

  def get_main_jpg(self, previous: bytes | None = None) -> bytes:
    with self._main_ready:
      self._requested_views.add("main")
      if previous is not None:
        # Wake immediately on publication. A timeout keeps the TCP disconnect
        # check alive during a slow rebuild or a stalled renderer.
        self._main_ready.wait_for(lambda: self._main_jpg is not previous, timeout=2.0)
      return self._main_jpg

  def get_cab_jpg(self, cam_mode: str = "cab") -> bytes:
    with self._frame_lock:
      self.cab_cam_mode = cam_mode
      self._requested_views.add("cab")
      return self._cab_jpg

  def get_radar_jpg(self, view_mode: str = "dual") -> bytes:
    with self._frame_lock:
      self.radar_view_mode = view_mode
      self._requested_views.add("radar")
      return self._radar_jpg

  def _destroy_scene(self) -> None:
    # Genesis needs a live GL platform and the simulation thread's CUDA
    # context. Cyclic GC can clear platform weakrefs before Scene.__del__.
    if self.scene is not None:
      self.scene.destroy()
      self.scene = None
      self.main_cam = self.cab_cam = self.lidar_cam = None
      self.entities.clear()
      self._last_pose = None
      release_scene_views(self._scene_arrays)
      self._scene_arrays = None

  def _begin_scene_change(self, message: str) -> None:
    self._last_targets.clear()
    self._last_pose = None
    self._main_pose = None
    self._flush_images()
    self._next_frame.clear()
    with self._state_lock:
      self.rebuilding = True
      self.status_message = message
    with self._telemetry_lock:
      self._telemetry["rebuilding"] = True
      self._telemetry["status_message"] = self.status_message

  def _reset_or_rebuild(self, fleet_version: int) -> None:
    self.machine_states = {}
    if self.scene is not None and fleet_version == self.loaded_fleet_version:
      self._begin_scene_change("Resetting Genesis scene...")
      try:
        self.scene.reset()
        # Genesis carries each camera's computed up vector into set_pose.
        # Restore the original basis before applying the user's current view.
        self.main_cam.set_pose(**MAIN_POSE)
        self.cab_cam.set_pose(**CAB_POSE)
        self.lidar_cam.set_pose(**LIDAR_POSE)
      except Exception as exc:
        print(f"[GenesisSite] Reset failed ({exc}), rebuilding scene", flush=True)
      else:
        self.sim_time = 0.0
        self._scene_ready()
        return
    self._build_scene()

  def _build_scene(self) -> None:
    self._begin_scene_change("Building Genesis GPU MPM Scene...")
    with retain_rebuild_cache(gs.__version__, self.scene is not None):
      self._replace_scene()

  def _replace_scene(self) -> None:
    fleet = self.fleet.get_state()
    self.loaded_fleet_version = fleet["version"]
    self.fleet_machines = list(fleet["machines"])

    if self.scene is not None:
      self._destroy_scene()
      if torch.cuda.is_available():
        torch.cuda.empty_cache()

    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=1.0 / 60.0,
            substeps=self.substeps,
            gravity=(0.0, 0.0, -9.81),
        ),
        mpm_options=gs.options.MPMOptions(
            lower_bound=(-4.0, -8.0, -0.5),
            upper_bound=(14.5, 8.0, 4.8),
            grid_density=self.grid_density,
            particle_size=self.particle_size,
            enable_CPIC=self.soil == "full",
        ),
        viewer_options=gs.options.ViewerOptions(
            res=(1280, 720),
            camera_pos=(-5.0, -13.0, 7.5),
            camera_lookat=(4.0, 0.5, 1.0),
            camera_fov=45,
            refresh_rate=60,
        ),
        vis_options=gs.options.VisOptions(
            background_color=(0.74, 0.80, 0.86),
            ambient_light=(0.35, 0.34, 0.32),
            shadow=True,
        ),
        show_viewer=self.show_gui,
    )

    # Ground plane (high coup_friction=1.0 so MPM stockpiles grip the earth naturally)
    scene.add_entity(
        material=gs.materials.Rigid(
            friction=1.0,
            coup_friction=1.0,
            coup_restitution=0.0,
        ),
        morph=gs.morphs.Plane(),
        surface=gs.surfaces.Rough(color=(0.50, 0.48, 0.44)),
    )

    # These fixed obstacles are outside the MPM bounds (|y| <= 8, x >= -4).
    # Keep their vehicle collisions, but skip per-particle coupling checks.
    for xm in (-16.0, -8.0, 0.0, 8.0, 14.0):
      for ym in (-11.0, 11.0):
        scene.add_entity(
            material=gs.materials.Rigid(needs_coup=False),
            morph=gs.morphs.Cylinder(
                radius=0.22,
                height=1.1,
                pos=(xm, ym, 0.55),
                fixed=True,
            ),
            surface=gs.surfaces.Rough(color=(0.94, 0.42, 0.08)),
        )

    # Rear concrete 3-sided dump bay at DUMP_BAY_XY
    dx, dy = DUMP_BAY_XY
    scene.add_entity(
        material=gs.materials.Rigid(needs_coup=False),
        morph=gs.morphs.Box(size=(0.8, 8.6, 2.8), pos=(dx - 2.6, dy, 1.4), fixed=True),
        surface=gs.surfaces.Rough(color=(0.44, 0.46, 0.50)),
    )
    for sy in (4.1, -4.1):
      scene.add_entity(
          material=gs.materials.Rigid(needs_coup=False),
          morph=gs.morphs.Box(size=(5.0, 0.65, 2.2), pos=(dx, dy + sy, 1.1), fixed=True),
          surface=gs.surfaces.Rough(color=(0.48, 0.50, 0.54)),
      )

    piles = self._add_stockpiles(scene) if self.soil != "off" else ()
    self._finish_scene(scene, piles)

  def _add_stockpiles(self, scene):
    sand_obj, gravel_obj = _ensure_stockpile_meshes()
    piles = []
    for name, mesh, xy, color, properties in (
        ("sand", sand_obj, SAND_PILE_XY, (0.88, 0.72, 0.42),
         dict(E=4.5e5, rho=1650.0, von_mises_yield_stress=38000.0, yield_lower=0.025, yield_higher=0.0045)),
        ("gravel", gravel_obj, GRAVEL_PILE_XY, (0.38, 0.40, 0.44),
         dict(E=5.5e5, rho=2050.0, von_mises_yield_stress=52000.0, yield_lower=0.022, yield_higher=0.0040)),
    ):
      dynamic = self.active_pile in ("both", name)
      morph = gs.morphs.Mesh(file=str(mesh), pos=(*xy, 0.02), fixed=not dynamic)
      if dynamic:
        piles.append(scene.add_entity(
            material=gs.materials.MPM.ElastoPlastic(nu=0.25, use_von_mises=True, **properties),
            morph=morph, surface=gs.surfaces.Rough(color=color, vis_mode="particle")))
      else:
        scene.add_entity(material=gs.materials.Rigid(), morph=morph,
                         surface=gs.surfaces.Rough(color=color))
    return piles

  def _finish_scene(self, scene, piles):
    # Dynamically load every deployed machine in the fleet directly from assets/*/model.xml
    self.entities = {}
    self.asset_metas = {}
    self.dof_maps = {}
    # Reuse metadata within this build only. Reload edited assets next time.
    catalog = {}
    for entry in gf.load_catalog().get("models", []):
      catalog.setdefault(entry.get("id"), entry)
    prepared = {}
    for m in self.fleet_machines:
      model_id = m["model_id"]
      cat_entry = catalog.get(model_id)
      if not cat_entry:
        continue
      if model_id not in prepared:
        prepared[model_id] = gf.prepare_machine_asset(model_id, cat_entry["xml_path"])
      meta = prepared[model_id]
      pos = m.get("pos", [0.0, 0.0, 0.06])
      yaw_deg = float(m.get("yaw_deg", 0.0))
      ent = scene.add_entity(
          material=gs.materials.Rigid(
              coup_friction=1.2,
              coup_restitution=0.0,
              coup_softness=0.002,
          ),
          morph=gs.morphs.MJCF(
              file=str(meta.free_xml_path),
              pos=(float(pos[0]), float(pos[1]), max(0.05, float(pos[2]))),
              euler=(0.0, 0.0, yaw_deg),
          ),
      )
      self.entities[m["instance_id"]] = ent
      self.asset_metas[m["instance_id"]] = meta

    # 3 GPU cameras: Main Interactive Viewport, Cab View, Roof LiDAR Depth
    # Explicit far=200.0 prevents Genesis's default 20m far clipping plane from cutting the ground to black!
    self.main_cam = scene.add_camera(
        res=self.main_resolution,
        **MAIN_POSE,
        fov=45,
        near=0.2,
        far=200.0,
        GUI=False,
    )
    self.cab_cam = scene.add_camera(
        res=(384, 240),
        **CAB_POSE,
        fov=68,
        near=0.15,
        far=150.0,
        GUI=False,
    )
    self.lidar_cam = scene.add_camera(
        res=(384, 240),
        **LIDAR_POSE,
        fov=68,
        near=0.2,
        far=100.0,
        GUI=False,
    )

    scene.options.profiling.show_FPS = False
    with track_scene_arrays(gs.__version__) as arrays:
      if self.monolithic:
        self.monolithic_active = build_small_scene(scene, gs.__version__)
      else:
        scene.build()
        self.monolithic_active = False
    self._scene_arrays = arrays
    self._main_pose = None
    if not self.show_gui:
      cache_gl_capabilities(self.main_cam, gs.__version__)
      use_host_camera_poses(self.main_cam, gs.__version__)
      if piles:
        optimize_particle_upload(self.main_cam, gs.__version__)
    self.scene = scene
    self.mpm_particles = sum(int(p.n_particles) for p in piles)
    self.sim_time = 0.0

    # Resolve actuator DOF indices and configure PD gains for every deployed machine
    for m in self.fleet_machines:
      iid = m["instance_id"]
      ent = self.entities.get(iid)
      meta = self.asset_metas.get(iid)
      if ent is None or meta is None:
        continue
      dmap: dict[str, int] = {}
      kp_dofs, kp_vals, kv_dofs, kv_vals = [], [], [], []
      for aname, ameta in meta.actuators.items():
        try:
          jnt = ent.get_joint(ameta.joint)
          didx = int(jnt.dofs_idx_local[0])
          dmap[aname] = didx
          if ameta.kind == "position":
            kp_dofs.append(didx)
            kp_vals.append(ameta.kp if ameta.kp > 0 else 200000.0)
            kv_dofs.append(didx)
            kv_vals.append(ameta.kv if ameta.kv > 0 else 20000.0)
          else:
            kv_dofs.append(didx)
            kv_vals.append(ameta.kv if ameta.kv > 0 else 8000.0)
        except Exception:
          pass
      if kp_dofs:
        ent.set_dofs_kp(kp_vals, kp_dofs)
      if kv_dofs:
        ent.set_dofs_kv(kv_vals, kv_dofs)
      self.dof_maps[iid] = dmap

    self._scene_ready()

  def _scene_ready(self) -> None:
    with self._state_lock:
      self.rebuilding = False
      self.reset_requested = False
      self.status_message = f"Ready ({len(self.fleet_machines)} machine(s), {self.mpm_particles:,} MPM particles)"
    print(f"[GenesisSite] {self.status_message}", flush=True)

  @staticmethod
  def _ramp(cur: float, tgt: float, rate: float, dt: float) -> float:
    d = tgt - cur
    step = rate * dt
    if abs(d) <= step:
      return tgt
    return cur + (step if d > 0 else -step)

  def _update_auto_loader(
      self,
      m: dict,
      st: gf.MachineControlState,
      pos: np.ndarray,
      yaw: float,
      t: float,
      dt: float,
  ) -> tuple[float, float]:
    target_xy = SAND_PILE_XY if st.mode == "scoop_sand" else GRAVEL_PILE_XY
    if st.stage_start_time < 0.0:
      st.stage_start_time = t
    dt_s = t - st.stage_start_time

    def steer_toward(tx: float, ty: float, reverse: bool = False) -> tuple[float, float]:
      dx, dy = tx - float(pos[0]), ty - float(pos[1])
      dist = math.hypot(dx, dy)
      desired = math.atan2(dy, dx) + (math.pi if reverse else 0.0)
      err = (desired - yaw + math.pi) % (2 * math.pi) - math.pi
      steer = float(np.clip(err * 1.4, -1.0, 1.0)) * (-1.0 if reverse else 1.0)
      return dist, steer

    spd, trn = 0.0, 0.0
    if st.scoop_stage == 0:
      st.phase_text = "Approach Stockpile"
      dist, trn = steer_toward(target_xy[0] - 4.0, target_xy[1])
      st.aux1_deg = self._ramp(st.aux1_deg, -8.0, 28.0, dt)
      st.aux2_deg = self._ramp(st.aux2_deg, 2.0, 35.0, dt)
      spd = 2.2 if dist > 1.2 else 1.0
      if dist < 1.3 or dt_s > 6.0:
        st.scoop_stage, st.stage_start_time = 1, t
    elif st.scoop_stage == 1:
      st.phase_text = "Scoop MPM Material"
      dist, trn = steer_toward(target_xy[0], target_xy[1])
      st.aux1_deg = self._ramp(st.aux1_deg, -8.5, 25.0, dt)
      st.aux2_deg = self._ramp(st.aux2_deg, 3.0 if dt_s < 1.6 else 28.0, 40.0, dt)
      spd = 2.1 if dt_s < 2.2 else 0.5
      if dt_s > 2.8:
        st.scoop_stage, st.stage_start_time = 2, t
    elif st.scoop_stage == 2:
      st.phase_text = "Curl & Lift Load"
      spd = -1.6 if dt_s < 1.8 else 0.0
      trn = 0.0
      st.aux1_deg = self._ramp(st.aux1_deg, 34.0, 30.0, dt)
      st.aux2_deg = self._ramp(st.aux2_deg, 30.0, 35.0, dt)
      if dt_s > 2.4:
        st.scoop_stage, st.stage_start_time = 3, t
    elif st.scoop_stage == 3:
      st.phase_text = "Dump MPM Load"
      spd, trn = 0.0, 0.0
      st.aux1_deg = self._ramp(st.aux1_deg, 32.0, 25.0, dt)
      st.aux2_deg = self._ramp(st.aux2_deg, -46.0, 55.0, dt)
      if dt_s > 3.0:
        st.scoop_stage, st.stage_start_time = 0, t
    return spd, trn

  def _drive_machine(
      self,
      m: dict,
      st: gf.MachineControlState,
      speed_mps: float,
      steer_or_turn: float,
  ) -> None:
    iid = m["instance_id"]
    ent = self.entities.get(iid)
    meta = self.asset_metas.get(iid)
    dmap = self.dof_maps.get(iid)
    if ent is None or meta is None or not dmap:
      return

    vel_dofs, vel_vals = [], []
    pos_dofs, pos_vals = [], []

    def set_act(name: str, val: float) -> None:
      if name not in dmap or name not in meta.actuators:
        return
      am = meta.actuators[name]
      if am.ctrl_hi > am.ctrl_lo:
        val = max(am.ctrl_lo, min(am.ctrl_hi, val))
      if am.kind == "velocity":
        vel_dofs.append(dmap[name])
        vel_vals.append(val)
      else:
        pos_dofs.append(dmap[name])
        pos_vals.append(val)

    mid = m["model_id"]
    if mid == "komatsu_d475a":
      v_lin = max(-3.5, min(3.5, speed_mps))
      v_diff = max(-1.0, min(1.0, steer_or_turn)) * 2.2
      w_l = (v_lin - v_diff) / ROLLER_RADIUS_DOZER
      w_r = (v_lin + v_diff) / ROLLER_RADIUS_DOZER
      for i in range(4):
        set_act(f"drive_left_{i}", w_l)
        set_act(f"drive_right_{i}", w_r)
      set_act("blade_lift_act", math.radians(st.aux1_deg))
      set_act("blade_tilt_act", 0.0)
      set_act("ripper_lift_act", math.radians(st.aux2_deg))
    elif mid == "haul_truck_101":
      omega = max(-6.0, min(6.0, speed_mps / 1.88))
      set_act("drive_rl", omega)
      set_act("drive_rr", omega)
      set_act("steer_l", steer_or_turn * 0.52)
      set_act("steer_r", steer_or_turn * 0.52)
      set_act("hoist_act", max(0.0, math.radians(st.aux1_deg)))
    elif mid == "komatsu_gd825a":
      omega = max(-12.0, min(12.0, speed_mps / 0.81))
      for wn in ("drive_ml", "drive_mr", "drive_rl", "drive_rr"):
        set_act(wn, omega)
      set_act("steer_l", steer_or_turn * 0.60)
      set_act("steer_r", steer_or_turn * 0.60)
      set_act("blade_act", st.aux1_deg * 0.01)
      set_act("ripper_act", math.radians(st.aux2_deg))
    elif mid in ("sunward_swe215erc", "doosan_dx60e"):
      v_lin = max(-2.5, min(2.5, speed_mps))
      v_diff = max(-1.0, min(1.0, steer_or_turn)) * 1.6
      r_trk = 0.26 if mid == "doosan_dx60e" else 0.34
      w_l = (v_lin - v_diff) / r_trk
      w_r = (v_lin + v_diff) / r_trk
      for i in range(3):
        set_act(f"drive_l{i}", w_l)
        set_act(f"drive_r{i}", w_r)
      set_act("slew_act", math.radians(st.exc_slew_deg))
      set_act("boom_act", math.radians(st.exc_boom_deg))
      set_act("stick_act", math.radians(st.exc_stick_deg))
      set_act("bucket_act", math.radians(st.exc_bucket_deg))
    elif mid == "sany_stc250":
      omega = max(-14.0, min(14.0, speed_mps / 0.55))
      for wn in ("drive_ml", "drive_mr", "drive_rl", "drive_rr"):
        set_act(wn, omega)
      set_act("steer_l", steer_or_turn * 0.55)
      set_act("steer_r", steer_or_turn * 0.55)
      set_act("luff_act", max(0.0, math.radians(st.aux1_deg * 1.5)))
      set_act("slew_act", math.radians(st.aux2_deg * 2.5))
    else:
      omega = max(-12.0, min(12.0, speed_mps / WHEEL_RADIUS_LOADER))
      for wn in ("drive_rear_left", "drive_rear_right", "drive_front_left", "drive_front_right"):
        set_act(wn, omega)
      set_act("steer_actuator", steer_or_turn * 0.62)
      set_act("boom_actuator", math.radians(st.aux1_deg))
      set_act("bucket_actuator", math.radians(st.aux2_deg))

    # Genesis retains PD setpoints across steps. Compare the actual clamped
    # commands, independently for each control group. GUI edits may override them.
    for kind, dofs, values in (("velocity", vel_dofs, vel_vals), ("position", pos_dofs, pos_vals)):
      if not dofs:
        continue
      key = (iid, kind)
      target = (tuple(dofs), tuple(values))
      if not self.show_gui and self._last_targets.get(key) == target:
        continue
      if kind == "velocity":
        ent.control_dofs_velocity(values, dofs)
      else:
        ent.control_dofs_position(values, dofs)
      self._last_targets[key] = target

  def _flush_images(self):
    for job in self._encoding.values():
      job.result()
    self._encoding.clear()

  def _publish(self, view, encode, pixels, kwargs):
    jpg = encode(pixels, **kwargs)
    with self._main_ready:
      if view == "main":
        self._main_jpg = jpg
        self.main_frames += 1
        self._main_ready.notify_all()
      elif view == "cab":
        self._cab_jpg = jpg
      else:
        self._radar_jpg = jpg

  def _queue_image(self, channel, encode, pixels, **kwargs):
    frame = _jpeg_source(pixels) if encode is _encode_jpeg and not self.show_gui else _copy_frame(pixels)
    self._encoding[channel] = self._encoder.submit(self._publish, channel, encode, frame, kwargs)

  def _render_main(self, active_m, active_pos):
    with self._state_lock:
      if self.cam_follow and active_m is not None:
        self.cam_lookat = [float(active_pos[0]) + 1.5, float(active_pos[1]), float(active_pos[2]) + 1.4]
      az = math.radians(self.cam_azimuth_deg)
      el = math.radians(self.cam_elevation_deg)
      dist = self.cam_distance
      lx, ly, lz = self.cam_lookat

    cx = lx + dist * math.cos(el) * math.cos(az)
    cy = ly + dist * math.cos(el) * math.sin(az)
    cz = max(0.5, lz + dist * math.sin(el))
    pose = ((cx, cy, cz), (lx, ly, lz))
    if self.show_gui or pose != self._main_pose:
      self.main_cam.set_pose(pos=pose[0], lookat=pose[1])
      self._main_pose = pose

    rgb_main, _, _, _ = self.main_cam.render(rgb=True)
    self._queue_image("main", _encode_jpeg, rgb_main, quality=78)

  def _update_cameras_and_render(self, step_idx: int, active_m: dict | None, active_pos: np.ndarray, active_quat: np.ndarray) -> None:
    if self.main_cam is None:
      return
    # Each MJPEG reader asks for its next frame. Coalesce requests across
    # clients, keeping pending PiP requests until their next eligible step.
    for view, job in list(self._encoding.items()):
      if job.done():
        job.result()
        del self._encoding[view]
    # On Windows GetTickCount64 can quantize a 25 ms frame period to 15.6 ms ticks.
    now = time.perf_counter()
    with self._frame_lock:
      views = {v for v in self._requested_views if v not in self._encoding
               and now >= self._next_frame.get(v, 0)}
      self._requested_views.difference_update(views)
    for v in views:
      period = self._frame_period[v]
      # A slow step can cross two deadlines. Allow a fresh frame on the
      # following step, but never queue missed frames or replay a long gap.
      due = self._next_frame.get(v, now)
      self._next_frame[v] = now + period if now - due >= 2 * period else max(now, due + period)
    if "main" in views:
      self._render_main(active_m, active_pos)
    if active_m is not None and "cab" in views:
      meta = self.asset_metas.get(active_m["instance_id"])
      rot = _quat_to_rotmat(active_quat)
      cams = meta.cameras if meta else {}
      mode = self.cab_cam_mode
      if mode == "rear":
        local_p = cams.get("rear_rgb") or cams.get("rear_ripper_cam") or (-3.5, 0.0, 2.3)
        fwd = np.array([-1.0, 0.0, -0.18])
      elif mode == "front":
        local_p = cams.get("front_rgb") or cams.get("roof_lidar") or (0.4, 0.0, 3.4)
        fwd = np.array([1.0, 0.0, -0.16])
      else:
        local_p = cams.get("cab_driver") or (0.2, 0.0, 2.8)
        fwd = np.array([1.0, 0.0, -0.12])
      cam_world = active_pos + rot @ np.array(local_p, dtype=np.float64)
      look_world = cam_world + rot @ (fwd * 10.0)
      self.cab_cam.set_pose(pos=tuple(cam_world.tolist()), lookat=tuple(look_world.tolist()))
      rgb_cab, _, _, _ = self.cab_cam.render(rgb=True)
      lbl = f"#{self.fleet.get_state()['active_index'] + 1} {active_m['name']} · {mode}"
      self._queue_image("cab", _encode_jpeg, rgb_cab, overlay_text=lbl, quality=78)

    if active_m is not None and "radar" in views:
      meta = self.asset_metas.get(active_m["instance_id"])
      rot = _quat_to_rotmat(active_quat)
      cams = meta.cameras if meta else {}
      lp = cams.get("roof_lidar") or (0.2, 0.0, 3.5)
      l_world = active_pos + rot @ np.array(lp, dtype=np.float64)
      l_look = l_world + rot @ np.array([10.0, 0.0, -1.6])
      self.lidar_cam.set_pose(pos=tuple(l_world.tolist()), lookat=tuple(l_look.tolist()))
      _, depth_m, _, _ = self.lidar_cam.render(rgb=False, depth=True)
      if depth_m is not None:
        self._queue_image(
            "radar", _render_radar_frame,
            depth_m,
            view=self.radar_view_mode,
            cam_height_m=float(l_world[2]),
        )

  def run_forever(self) -> None:
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="site-images") as self._encoder:
      self._run_loop()
      self._flush_images()

  def _run_loop(self) -> None:
    backend = gs.cuda if torch.cuda.is_available() else gs.cpu
    print(f"[GenesisSite] Initializing Genesis on {backend} (PyTorch {torch.__version__})", flush=True)
    gs.init(backend=backend)

    capability = torch.cuda.get_device_capability() if backend == gs.cuda else None
    with render_compat(gs.__version__), solver_compat(
        gs.__version__, capability, step_graphs=self.step_graphs) as graphs_active:
      self.step_graphs_active = graphs_active
      try:
        self._simulate()
      finally:
        self._destroy_scene()

  @contextmanager
  def _client_request(self):
    # Keep the simulation awake for the entire response, including MJPEG streams.
    with self._activity:
      self._clients += 1
      self._activity.notify()
    try:
      yield
    finally:
      with self._activity:
        self._clients -= 1
        if not self._clients:
          self._idle_since = time.monotonic()

  def _wait_if_idle(self):
    with self._activity:
      now = time.monotonic()
      if self._idle_since is None:
        self._idle_since = now
      if self._clients or now - self._idle_since < self.idle_timeout:
        return False
      with self._telemetry_lock:
        self._telemetry.update(idle=True, physics_sps=0, fps=0, main_fps=0, rtf=0)
      # A short request can finish before the simulation thread reacquires
      # the lock. Its completion time also starts a new active interval.
      self._idle_since = None
      while not self._clients and self._idle_since is None and not self._stop_event.is_set():
        self._activity.wait(timeout=0.25)
      return True

  def _simulate(self) -> None:
    self._build_scene()
    with self._activity:
      self._idle_since = None
    dt = 1.0 / 60.0
    step_idx = 0
    window = None
    sps = main_fps = 0.0

    while not self._stop_event.is_set():
      if self.idle_timeout and window is not None and self._wait_if_idle():
        window = None
        continue
      fleet = self.fleet.get_state()
      keys = self.get_keys()
      if keys["reset_seq"] != self._last_reset_seq:
        self._last_reset_seq = int(keys["reset_seq"])
        self.reset_requested = True

      if fleet["version"] != self.loaded_fleet_version or self.reset_requested:
        self._reset_or_rebuild(fleet["version"])
        step_idx = 0
        window = None
        continue

      with self._state_lock:
        is_paused = self.paused
      if window is None or window[3] != is_paused:
        window = (time.perf_counter(), step_idx, self.main_frames, is_paused)
        sps = main_fps = 0.0

      active_idx = max(0, min(fleet["active_index"], len(self.fleet_machines) - 1)) if self.fleet_machines else 0
      active_m = self.fleet_machines[active_idx] if self.fleet_machines else None

      if not is_paused and self.scene is not None:
        # Apply keyboard control to active machine
        if active_m is not None:
          act_st = self._get_ctrl_state(active_m)
          if keys["stop"]:
            act_st.mode = "manual"
            act_st.speed_mps = 0.0
            act_st.steer_or_turn = 0.0
            act_st.phase_text = "Manual"
          is_exc = active_m["model_id"] in ("sunward_swe215erc", "doosan_dx60e")
          if is_exc:
            kb_arm = keys["w"] or keys["s"] or keys["a"] or keys["d"] or keys["up"] or keys["down"] or keys["left"] or keys["right"]
            kb_trk = keys["t"] or keys["g"] or keys["f"] or keys["h"] or keys["q"] or keys["e"]
            if kb_arm or kb_trk:
              act_st.mode = "manual"
              act_st.kb_active = True
              if keys["w"]: act_st.exc_stick_deg = min(58.0, act_st.exc_stick_deg + 42.0 * dt)
              elif keys["s"]: act_st.exc_stick_deg = max(-48.0, act_st.exc_stick_deg - 42.0 * dt)
              if keys["a"]: act_st.exc_slew_deg = min(360.0, act_st.exc_slew_deg + 55.0 * dt)
              elif keys["d"]: act_st.exc_slew_deg = max(-360.0, act_st.exc_slew_deg - 55.0 * dt)
              if keys["up"]: act_st.exc_boom_deg = max(-30.0, act_st.exc_boom_deg - 32.0 * dt)
              elif keys["down"]: act_st.exc_boom_deg = min(36.0, act_st.exc_boom_deg + 32.0 * dt)
              if keys["left"]: act_st.exc_bucket_deg = max(-68.0, act_st.exc_bucket_deg - 55.0 * dt)
              elif keys["right"]: act_st.exc_bucket_deg = min(62.0, act_st.exc_bucket_deg + 55.0 * dt)
              act_st.speed_mps = 1.8 if keys["t"] else (-1.8 if keys["g"] else 0.0)
              act_st.steer_or_turn = 0.85 if (keys["f"] or keys["q"]) else (-0.85 if (keys["h"] or keys["e"]) else 0.0)
            elif act_st.kb_active:
              act_st.kb_active = False
              act_st.speed_mps = 0.0
              act_st.steer_or_turn = 0.0
          else:
            kb_any = keys["w"] or keys["s"] or keys["a"] or keys["d"] or keys["up"] or keys["down"] or keys["left"] or keys["right"]
            if kb_any:
              act_st.mode = "manual"
              act_st.kb_active = True
              act_st.speed_mps = 2.8 if keys["w"] else (-2.6 if keys["s"] else 0.0)
              act_st.steer_or_turn = 0.82 if keys["a"] else (-0.82 if keys["d"] else 0.0)
              if keys["up"]: act_st.aux1_deg = min(45.0, act_st.aux1_deg + 32.0 * dt)
              elif keys["down"]: act_st.aux1_deg = max(-15.0, act_st.aux1_deg - 32.0 * dt)
              if keys["left"]: act_st.aux2_deg = min(35.0, act_st.aux2_deg + 40.0 * dt)
              elif keys["right"]: act_st.aux2_deg = max(-48.0, act_st.aux2_deg - 40.0 * dt)
            elif act_st.kb_active:
              act_st.kb_active = False
              act_st.speed_mps = 0.0
              act_st.steer_or_turn = 0.0

        # Drive every machine in the fleet
        for m in self.fleet_machines:
          st = self._get_ctrl_state(m)
          ent = self.entities.get(m["instance_id"])
          if ent is None:
            continue
          if st.mode == "patrol":
            st.phase_text = "Auto Patrol"
            spd = 2.0
            trn = 0.35 * math.sin(self.sim_time * 0.45)
          elif st.mode in ("scoop_sand", "scoop_gravel"):
            # The last post-step snapshot is the next step's initial pose.
            if not self.show_gui and self._last_pose is not None and self._last_pose[0] is ent:
              _, pos, quat = self._last_pose
            else:
              pos = ent.get_pos().detach().cpu().numpy().reshape(-1)
              quat = ent.get_quat().detach().cpu().numpy().reshape(-1)
            yaw = math.radians(gf.quat_to_yaw_deg(tuple(quat.tolist())))
            spd, trn = self._update_auto_loader(m, st, pos, yaw, self.sim_time, dt)
          else:
            st.phase_text = "Manual"
            spd, trn = st.speed_mps, st.steer_or_turn
          self._drive_machine(m, st, spd, trn)

        try:
          self.scene.step()
        except Exception as exc:
          print(f"[GenesisSite] Physics stability exception ({exc}); auto-recovering scene...", flush=True)
          self.machine_states = {}
          self._build_scene()
          step_idx = 0
          window = None
          continue
        self.sim_time += dt
        step_idx += 1

      # Read active machine pose & render cameras
      active_pos = np.zeros(3, dtype=np.float64)
      active_quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
      active_spd = 0.0
      self._last_pose = None
      if active_m is not None and active_m["instance_id"] in self.entities:
        ent = self.entities[active_m["instance_id"]]
        active_pos, active_quat, active_spd = _vehicle_snapshot(ent)
        self._last_pose = (ent, active_pos, active_quat)

      self._update_cameras_and_render(step_idx, active_m, active_pos, active_quat)

      now = time.perf_counter()
      elapsed = now - window[0]
      if elapsed >= 1.0:
        sps = (step_idx - window[1]) / elapsed
        main_fps = (self.main_frames - window[2]) / elapsed
        window = (now, step_idx, self.main_frames, is_paused)

      act_st = self._get_ctrl_state(active_m) if active_m else gf.MachineControlState()
      with self._telemetry_lock:
        self._telemetry = {
            "engine": "Genesis Rigid" if self.soil == "off" else "Genesis GPU MPM",
            "soil": self.soil,
            "active_pile": self.active_pile,
            "solver_mode": "monolithic" if self.monolithic_active else "default",
            "step_graphs": self.step_graphs_active,
            "substeps": self.substeps,
            "particle_size": self.particle_size,
            "grid_density": self.grid_density,
            "sim_time": round(self.sim_time, 2),
            "fps": round(sps, 1),  # Legacy loop-rate field
            "physics_sps": round(sps, 2),
            "main_fps": round(main_fps, 2),
            "rtf": round(sps * dt, 3),
            "paused": is_paused,
            "idle": False,
            "rebuilding": False,
            "status_message": self.status_message,
            "mpm_particles": self.mpm_particles,
            "fleet_count": len(self.fleet_machines),
            "active_index": active_idx,
            "active_name": active_m["name"] if active_m else "",
            "active_model_id": active_m["model_id"] if active_m else "",
            "active_category": active_m["category"] if active_m else "",
            "pos_x": round(float(active_pos[0]), 2),
            "pos_y": round(float(active_pos[1]), 2),
            "pos_z": round(float(active_pos[2]), 2),
            "speed_mps": round(active_spd, 2),
            "yaw_deg": round(gf.quat_to_yaw_deg(tuple(active_quat.tolist())), 1),
            "active_mode": act_st.mode,
            "phase_text": act_st.phase_text,
            "sliders": {
                "speed_mps": round(act_st.speed_mps, 2),
                "steer_or_turn": round(act_st.steer_or_turn, 2),
                "aux1_deg": round(act_st.aux1_deg, 1),
                "aux2_deg": round(act_st.aux2_deg, 1),
                "exc_slew_deg": round(act_st.exc_slew_deg, 1),
                "exc_boom_deg": round(act_st.exc_boom_deg, 1),
                "exc_stick_deg": round(act_st.exc_stick_deg, 1),
                "exc_bucket_deg": round(act_st.exc_bucket_deg, 1),
            },
            "cam_follow": self.cam_follow,
        }
      if is_paused:
        time.sleep(0.05)


def _start_http_servers(engine: GenesisSiteEngine) -> tuple[socketserver.ThreadingTCPServer, socketserver.ThreadingTCPServer]:
  """Start Port 8081 (Web UI + Main Stream) and Port 8082 (Fleet Bridge + Cab/Radar API)."""

  def wake_on_request(handler):
    return engine._client_request()(handler) if engine.idle_timeout else handler

  class BaseHandler(http.server.BaseHTTPRequestHandler):
    def log_message(self, format, *args) -> None:
      pass

    def _cors(self) -> None:
      self.send_header("Access-Control-Allow-Origin", "*")
      self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
      self.send_header("Access-Control-Allow-Headers", "Content-Type")

    def _send_json(self, obj: dict, code: int = 200) -> None:
      body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
      self.send_response(code)
      self.send_header("Content-Type", "application/json; charset=utf-8")
      self.send_header("Content-Length", str(len(body)))
      self.send_header("Cache-Control", "no-store")
      self._cors()
      self.end_headers()
      self.wfile.write(body)

    def _read_json(self) -> dict:
      length = int(self.headers.get("Content-Length", "0"))
      if length <= 0:
        return {}
      return json.loads(self.rfile.read(length).decode("utf-8"))

    def _stream_mjpeg(self, frame_fn, interval: float | None = None) -> None:
      self.send_response(200)
      self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
      self.send_header("Cache-Control", "no-cache, no-store, must-revalidate")
      self._cors()
      self.end_headers()
      previous = None
      last_sent = 0.0
      try:
        while not engine._stop_event.is_set():
          jpg = frame_fn(previous) if interval is None else frame_fn()
          now = time.monotonic()
          # Each render publishes a new bytes object. Keep a slow heartbeat
          # for disconnected-client detection during long scene rebuilds.
          if interval is not None and jpg is previous and now - last_sent < 2.0:
            time.sleep(interval)
            continue
          previous, last_sent = jpg, now
          self.wfile.write(
              b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
              + str(len(jpg)).encode()
              + b"\r\n\r\n"
              + jpg
              + b"\r\n"
          )
          self.wfile.flush()
          if interval is not None:
            time.sleep(interval)
      except (BrokenPipeError, ConnectionResetError, OSError):
        pass

    def do_OPTIONS(self) -> None:
      self.send_response(204)
      self._cors()
      self.end_headers()

  class UIHandler(BaseHandler):
    @wake_on_request
    def do_GET(self) -> None:
      parsed = urllib.parse.urlparse(self.path)
      if parsed.path in ("/", "/index.html"):
        html = UI_HTML_PATH.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(html)))
        self.send_header("Cache-Control", "no-store")
        self._cors()
        self.end_headers()
        self.wfile.write(html)
        return
      if parsed.path == "/main.mjpg":
        self._stream_mjpeg(engine.get_main_jpg)
        return
      if parsed.path == "/api/telemetry":
        self._send_json(engine.get_telemetry())
        return
      self.send_error(404)

    @wake_on_request
    def do_POST(self) -> None:
      parsed = urllib.parse.urlparse(self.path)
      try:
        data = self._read_json()
        if parsed.path == "/api/command":
          engine.apply_command(data)
          self._send_json({"ok": True})
          return
        if parsed.path == "/api/camera":
          engine.apply_camera(data)
          self._send_json({"ok": True})
          return
      except Exception as exc:
        self._send_json({"ok": False, "error": str(exc)}, code=400)
        return
      self.send_error(404)

  class APIHandler(BaseHandler):
    @wake_on_request
    def do_GET(self) -> None:
      parsed = urllib.parse.urlparse(self.path)
      qs = urllib.parse.parse_qs(parsed.query)
      if parsed.path == "/api/catalog":
        self._send_json(gf.load_catalog())
        return
      if parsed.path == "/api/fleet":
        self._send_json(engine.fleet.get_state())
        return
      if parsed.path == "/api/telemetry":
        self._send_json(engine.get_telemetry())
        return
      if parsed.path == "/keys":
        self._send_json(engine.get_keys())
        return
      if parsed.path == "/stream.mjpg":
        cam = qs.get("cam", ["cab"])[0]
        self._stream_mjpeg(lambda: engine.get_cab_jpg(cam), interval=0.08)
        return
      if parsed.path == "/radar.mjpg":
        view = qs.get("view", ["dual"])[0]
        self._stream_mjpeg(lambda: engine.get_radar_jpg(view), interval=0.10)
        return
      self.send_error(404)

    @wake_on_request
    def do_POST(self) -> None:
      parsed = urllib.parse.urlparse(self.path)
      try:
        data = self._read_json()
        if parsed.path == "/keys":
          engine.set_keys(data)
          self._send_json({"ok": True})
          return
        if parsed.path == "/api/fleet/enter":
          state = engine.fleet.enter_with(str(data.get("model_id", "")))
          self._send_json({"ok": True, "fleet": state})
          return
        if parsed.path == "/api/fleet/add":
          state = engine.fleet.add_machine(str(data.get("model_id", "")))
          self._send_json({"ok": True, "fleet": state})
          return
        if parsed.path == "/api/fleet/remove":
          state = engine.fleet.remove_machine(str(data.get("instance_id", "")))
          self._send_json({"ok": True, "fleet": state})
          return
        if parsed.path == "/api/fleet/select":
          state = engine.fleet.select_machine(int(data.get("index", 0)))
          self._send_json({"ok": True, "fleet": state})
          return
        if parsed.path == "/api/fleet/reset":
          engine.request_reset()
          self._send_json({"ok": True})
          return
      except Exception as exc:
        self._send_json({"ok": False, "error": str(exc)}, code=400)
        return
      self.send_error(404)

  socketserver.TCPServer.allow_reuse_address = True
  ui_srv = socketserver.ThreadingTCPServer((BIND_HOST, UI_PORT), UIHandler)
  api_srv = socketserver.ThreadingTCPServer((BIND_HOST, API_PORT), APIHandler)
  ui_srv.daemon_threads = api_srv.daemon_threads = True
  threading.Thread(target=ui_srv.serve_forever, daemon=True, name="GenesisUIServer").start()
  threading.Thread(target=api_srv.serve_forever, daemon=True, name="GenesisAPIServer").start()
  print(f"[GenesisSite] Web UI:   http://{BIND_HOST}:{UI_PORT}/", flush=True)
  print(f"[GenesisSite] Site API: http://{BIND_HOST}:{API_PORT}/", flush=True)
  return ui_srv, api_srv


def main() -> None:
  parser = argparse.ArgumentParser(description="Genesis GPU MPM Multi-Machine Construction Site")
  parser.add_argument("--gui", action="store_true", help="Also open native Genesis 3D GUI window")
  parser.add_argument("--idle-timeout", type=float, default=0, metavar="SECONDS",
                      help="Suspend simulation after HTTP inactivity, including automatic tasks (0 disables)")
  parser.add_argument("--no-step-graphs", action="store_true", help="Disable extra interactive CUDA graphs")
  parser.add_argument("--monolithic", action="store_true",
                      help="Experimental small-fleet solver (Genesis 1.7.0), changes trajectories")
  parser.add_argument("--active-pile", choices=PILE_CHOICES, default="both",
                      help="Keep the unselected pile as a fixed collision mesh")
  parser.add_argument("--soil", choices=SOIL_MODES, default="full",
                      help="full: CPIC; fast: no CPIC; interactive: lighter MPM and 800x450; off: driving only")
  parser.add_argument("--grid-density", type=float, help="MPM grid density (cells/m)")
  parser.add_argument("--particle-size", type=float, help="MPM particle diameter (m)")
  parser.add_argument("--substeps", type=int, help="Physics substeps per 60Hz frame")
  args = parser.parse_args()
  if not math.isfinite(args.idle_timeout) or args.idle_timeout < 0 or (args.gui and args.idle_timeout):
    parser.error("--idle-timeout requires finite nonnegative seconds and cannot be enabled with --gui")

  engine = GenesisSiteEngine(
      show_gui=args.gui,
      idle_timeout=args.idle_timeout,
      active_pile=args.active_pile,
      monolithic=args.monolithic,
      step_graphs=not args.no_step_graphs,
      **site_settings(args.soil, grid_density=args.grid_density,
                      particle_size=args.particle_size, substeps=args.substeps),
  )
  ui_srv, api_srv = _start_http_servers(engine)
  try:
    engine.run_forever()
  except KeyboardInterrupt:
    pass
  finally:
    engine._stop_event.set()
    ui_srv.shutdown()
    api_srv.shutdown()
    ui_srv.server_close()
    api_srv.server_close()


if __name__ == "__main__":
  main()
