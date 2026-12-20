"""Live Cab/Radar MJPEG streamer + Keyboard receiver + Fleet Bridge REST API (port 8082).

Connects the 3D Machinery Gallery (http://127.0.0.1:8090) and the MuJoCo Construction Site
(http://127.0.0.1:8081) with real-time bi-directional fleet management:
  - GET  /api/catalog      -> Gallery catalog.json
  - GET  /api/fleet        -> Current machines deployed on the construction site
  - POST /api/fleet/enter  -> Enter site with a chosen model_id (replaces site with that machine)
  - POST /api/fleet/add    -> Add a machine from the gallery into an open site slot
  - POST /api/fleet/remove -> Remove a deployed machine by instance_id
  - POST /api/fleet/select -> Switch active driving + camera/radar machine
  - POST /api/fleet/reset  -> Request physics reset
  - GET  /stream.mjpg      -> Active machine's Cab/Front/Rear camera MJPEG stream
  - GET  /radar.mjpg       -> Active machine's Roof Radar/LiDAR BEV+Range MJPEG stream
  - POST /keys             -> Live keyboard driving input from WebViewer HUD
"""

from __future__ import annotations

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

import mujoco
import numpy as np
from PIL import Image, ImageDraw

STREAM_PORT = int(os.environ.get("SITE_API_PORT", "8082"))
STREAM_HOST = os.environ.get("SITE_HOST", "127.0.0.1")
SITE_DIR = pathlib.Path(__file__).resolve().parent
REPO_ROOT = SITE_DIR.parent
CATALOG_PATH = REPO_ROOT / "docs" / "catalog.json"
FLEET_PATH = SITE_DIR / "fleet.json"

# Non-overlapping spawn slots on the construction site proving ground (x, y, yaw_deg)
SPAWN_SLOTS = [
    (0.0, 0.0, 0.0),
    (-1.5, 9.5, -10.0),
    (-1.5, -9.5, 10.0),
    (-12.5, 0.0, 0.0),
    (-12.5, 9.5, -8.0),
    (-12.5, -9.5, 8.0),
    (10.0, 10.5, -25.0),
    (10.0, -10.5, 25.0),
]


def load_catalog() -> dict:
  if CATALOG_PATH.exists():
    return json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
  return {"models": []}


def _find_catalog_entry(model_id: str) -> dict | None:
  for m in load_catalog().get("models", []):
    if m.get("id") == model_id:
      return m
  return None


class FleetManager:
  """Thread-safe persistent fleet state shared between HTTP API and MuJoCo SimPlugin."""

  def __init__(self) -> None:
    self._lock = threading.Lock()
    self._version = 1
    self._next_id = 1
    self._active_index = 0
    self._machines: list[dict] = []
    self._load_or_init()

  def _load_or_init(self) -> None:
    if FLEET_PATH.exists():
      try:
        data = json.loads(FLEET_PATH.read_text(encoding="utf-8"))
        machines = data.get("machines", [])
        if machines:
          self._machines = machines
          self._active_index = max(0, min(int(data.get("active_index", 0)), len(machines) - 1))
          nums = [int(m["instance_id"][1:]) for m in machines if m.get("instance_id", "").startswith("m") and m["instance_id"][1:].isdigit()]
          self._next_id = (max(nums) + 1) if nums else (len(machines) + 1)
          return
      except Exception:
        pass
    # Default initial construction site: Komatsu D475A + SANY SW956E ready to work
    cat = load_catalog().get("models", [])
    default_id = "komatsu_d475a" if any(m["id"] == "komatsu_d475a" for m in cat) else (cat[0]["id"] if cat else "komatsu_d475a")
    meta = _find_catalog_entry(default_id) or {"id": default_id, "name": default_id, "category": "工程机械"}
    self._machines = [{
        "instance_id": "m1",
        "model_id": meta["id"],
        "name": meta.get("name", meta["id"]),
        "category": meta.get("category", "工程机械"),
        "pos": [SPAWN_SLOTS[0][0], SPAWN_SLOTS[0][1], 0.04],
        "yaw_deg": SPAWN_SLOTS[0][2],
    }]
    self._next_id = 2
    self._active_index = 0
    self._save_locked()

  def _save_locked(self) -> None:
    payload = {
        "version": self._version,
        "active_index": self._active_index,
        "machines": self._machines,
    }
    FLEET_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

  def _pick_free_slot_locked(self) -> tuple[float, float, float]:
    used = [(m["pos"][0], m["pos"][1]) for m in self._machines]
    for sx, sy, syaw in SPAWN_SLOTS:
      if all((sx - ux) ** 2 + (sy - uy) ** 2 > 16.0 for ux, uy in used):
        return (sx, sy, syaw)
    idx = len(self._machines)
    return (-10.0 - 4.0 * (idx // 3), (idx % 3 - 1) * 10.0, 0.0)

  def get_state(self) -> dict:
    with self._lock:
      return {
          "version": self._version,
          "active_index": self._active_index,
          "machines": [dict(m) for m in self._machines],
      }

  def enter_with(self, model_id: str) -> dict:
    """Replace site with a single chosen machine at center (called from Gallery '进入工地')."""
    meta = _find_catalog_entry(model_id)
    if meta is None:
      raise ValueError(f"Unknown model_id: {model_id}")
    with self._lock:
      self._machines = [{
          "instance_id": "m1",
          "model_id": meta["id"],
          "name": meta.get("name", meta["id"]),
          "category": meta.get("category", "工程机械"),
          "pos": [0.0, 0.0, 0.04],
          "yaw_deg": 0.0,
      }]
      self._next_id = 2
      self._active_index = 0
      self._version += 1
      self._save_locked()
      return self.get_state_locked()

  def add_machine(self, model_id: str) -> dict:
    """Append a machine from the gallery into the next open slot on the construction site."""
    meta = _find_catalog_entry(model_id)
    if meta is None:
      raise ValueError(f"Unknown model_id: {model_id}")
    with self._lock:
      sx, sy, syaw = self._pick_free_slot_locked()
      inst_id = f"m{self._next_id}"
      self._next_id += 1
      self._machines.append({
          "instance_id": inst_id,
          "model_id": meta["id"],
          "name": meta.get("name", meta["id"]),
          "category": meta.get("category", "工程机械"),
          "pos": [sx, sy, 0.04],
          "yaw_deg": syaw,
      })
      self._active_index = len(self._machines) - 1
      self._version += 1
      self._save_locked()
      return self.get_state_locked()

  def remove_machine(self, instance_id: str) -> dict:
    with self._lock:
      if len(self._machines) <= 1:
        return self.get_state_locked()
      self._machines = [m for m in self._machines if m["instance_id"] != instance_id]
      self._active_index = max(0, min(self._active_index, len(self._machines) - 1))
      self._version += 1
      self._save_locked()
      return self.get_state_locked()

  def select_machine(self, index: int) -> dict:
    with self._lock:
      if self._machines:
        self._active_index = max(0, min(int(index), len(self._machines) - 1))
        self._save_locked()
      return self.get_state_locked()

  def get_state_locked(self) -> dict:
    return {
        "version": self._version,
        "active_index": self._active_index,
        "machines": [dict(m) for m in self._machines],
    }


def _depth_colormap(dist_norm: np.ndarray) -> np.ndarray:
  """Maps normalized distance [0=close, 1=far] to bright radar RGB (red->yellow->green->cyan->blue)."""
  t = np.clip(dist_norm, 0.0, 1.0)
  r_out = np.clip(1.5 - np.abs(4.0 * (1.0 - t) - 3.0), 0.0, 1.0)
  g_out = np.clip(1.5 - np.abs(4.0 * (1.0 - t) - 2.0), 0.0, 1.0)
  b_out = np.clip(1.5 - np.abs(4.0 * (1.0 - t) - 1.0), 0.0, 1.0)
  return (np.stack([r_out, g_out, b_out], axis=-1) * 255.0).astype(np.uint8)


def _render_radar_frame(
    depth_m: np.ndarray,
    view: str = "dual",
    label: str = "ROOF LIDAR",
    fovy_deg: float = 74.0,
    cam_pitch_rad: float = 0.16,
    cam_height_m: float = 3.4,
) -> bytes:
  """Converts real metric depth rays from `roof_lidar` into multi-beam LiDAR Range Scan + BEV Radar."""
  img_w, img_h = 384, 240
  # Downsample to crisp 192x120 LiDAR scan resolution for authentic multi-beam scanlines
  if depth_m.shape[0] > 140:
    depth = depth_m[::2, ::2].astype(np.float32)
  else:
    depth = depth_m.astype(np.float32)
  h, w = depth.shape
  max_range = 28.0

  # Camera intrinsics for exact 3D ray back-projection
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

  # Filter out flat ground (z <= 0.25 m) and self-hood (< 2.2 m) so stockpiles & obstacles pop cleanly!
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


class SiteStreamer:
  """Offscreen camera/radar renderer + Fleet REST API server on port 8082."""

  def __init__(self, port: int = STREAM_PORT) -> None:
    self.port = port
    self.fleet = FleetManager()
    self._lock = threading.Lock()
    self._model: mujoco.MjModel | None = None
    self._data: mujoco.MjData | None = None
    self._renderer: mujoco.Renderer | None = None
    self._renderer_dirty: bool = False
    self._qpos_latest: np.ndarray | None = None
    self._active_prefix: str = "m1_"
    self._active_label: str = "ACTIVE"
    self._frames: dict[str, bytes] = {}
    self._radar_frames: dict[str, bytes] = {}
    self._keys = {
        "w": False, "s": False, "a": False, "d": False,
        "up": False, "down": False, "left": False, "right": False,
        "t": False, "g": False, "f": False, "h": False, "q": False, "e": False,
        "stop": False, "reset_seq": 0,
    }
    self._stop_evt = threading.Event()
    self._started = False

  def start(self) -> None:
    if self._started:
      return
    self._started = True
    threading.Thread(target=self._render_loop, daemon=True, name="site_cam_render").start()
    threading.Thread(target=self._serve_http, daemon=True, name="site_http_api").start()

  def set_model(self, model: mujoco.MjModel, qpos: np.ndarray, active_prefix: str, active_label: str) -> None:
    with self._lock:
      self._model = model
      self._data = mujoco.MjData(model)
      self._qpos_latest = np.array(qpos, copy=True)
      self._active_prefix = active_prefix
      self._active_label = active_label
      self._renderer_dirty = True

  def set_active_camera_prefix(self, active_prefix: str, active_label: str) -> None:
    with self._lock:
      self._active_prefix = active_prefix
      self._active_label = active_label

  def update_qpos(self, qpos: np.ndarray) -> None:
    with self._lock:
      if self._qpos_latest is None or self._qpos_latest.shape != qpos.shape:
        self._qpos_latest = np.array(qpos, copy=True)
      else:
        self._qpos_latest[:] = qpos

  def update_keys(self, payload: dict) -> None:
    with self._lock:
      for k in ("w", "s", "a", "d", "up", "down", "left", "right", "t", "g", "f", "h", "q", "e", "stop"):
        if k in payload:
          val = payload[k]
          self._keys[k] = val in (True, 1, "1", "true", "True")
      if "brake" in payload:
        val = payload["brake"]
        self._keys["stop"] = val in (True, 1, "1", "true", "True")
      if payload.get("reset") in (True, 1, "1", "true", "True"):
        self._keys["reset_seq"] += 1

  def request_reset(self) -> None:
    with self._lock:
      self._keys["reset_seq"] += 1

  def get_keys(self) -> dict:
    with self._lock:
      return dict(self._keys)

  def _resolve_cam(self, model: mujoco.MjModel, prefix: str, requested: str) -> int:
    candidates = [f"{prefix}{requested}"]
    if requested == "front_rgb":
      candidates.extend([f"{prefix}cab_driver", f"{prefix}roof_lidar"])
    elif requested == "rear_rgb":
      candidates.extend([f"{prefix}rear_ripper_cam", f"{prefix}cab_driver"])
    elif requested == "cab_driver":
      candidates.extend([f"{prefix}front_rgb", f"{prefix}roof_lidar"])
    for cname in candidates:
      cid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, cname)
      if cid >= 0:
        return cid
    return 0 if model.ncam > 0 else -1

  def _render_loop(self) -> None:
    while not self._stop_evt.is_set():
      with self._lock:
        model = self._model
        data = self._data
        qpos = None if self._qpos_latest is None else self._qpos_latest.copy()
        prefix = self._active_prefix
        label = self._active_label
        dirty = self._renderer_dirty
        self._renderer_dirty = False

      if dirty and self._renderer is not None:
        try:
          self._renderer.close()
        except Exception:
          pass
        self._renderer = None

      if model is None or data is None or qpos is None or qpos.shape[0] != model.nq:
        time.sleep(0.08)
        continue

      try:
        if self._renderer is None:
          self._renderer = mujoco.Renderer(model, height=240, width=384)
        data.qpos[:] = qpos
        mujoco.mj_forward(model, data)

        # Render RGB cameras
        for cam_key in ("cab_driver", "front_rgb", "rear_rgb"):
          cid = self._resolve_cam(model, prefix, cam_key)
          if cid < 0:
            continue
          self._renderer.disable_depth_rendering()
          self._renderer.update_scene(data, camera=cid)
          rgb = self._renderer.render()
          img = Image.fromarray(rgb)
          d = ImageDraw.Draw(img)
          d.rectangle([0, 0, 210, 18], fill=(10, 16, 28))
          d.text((6, 3), f"{label} · {cam_key}", fill=(186, 230, 253))
          buf = io.BytesIO()
          img.save(buf, format="JPEG", quality=62)
          with self._lock:
            self._frames[cam_key] = buf.getvalue()

        # Render Roof LiDAR / Radar depth with exact 3D camera intrinsics & pitch
        rid = self._resolve_cam(model, prefix, "roof_lidar")
        if rid >= 0:
          self._renderer.enable_depth_rendering()
          self._renderer.update_scene(data, camera=rid)
          depth = self._renderer.render()
          self._renderer.disable_depth_rendering()
          fovy_deg = float(model.cam_fovy[rid])
          cam_h = float(data.cam_xpos[rid][2])
          cam_mat = data.cam_xmat[rid].reshape(3, 3)
          cam_pitch = math.asin(float(np.clip(cam_mat[2, 2], -1.0, 1.0)))
          for vmode in ("dual", "bev", "range"):
            jpg = _render_radar_frame(
                depth,
                vmode,
                label=label,
                fovy_deg=fovy_deg,
                cam_pitch_rad=cam_pitch,
                cam_height_m=cam_h,
            )
            with self._lock:
              self._radar_frames[vmode] = jpg
      except Exception:
        time.sleep(0.15)
        continue

      time.sleep(0.22)  # ~4.5 FPS low-bandwidth PiP friendly for WAN + CPU physics

  def _serve_http(self) -> None:
    streamer = self

    class Handler(http.server.BaseHTTPRequestHandler):
      def log_message(self, format, *args) -> None:
        pass

      def _cors(self) -> None:
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Cache-Control", "no-store")

      def _send_json(self, code: int, obj: dict) -> None:
        raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self._cors()
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

      def _read_json(self) -> dict:
        n = int(self.headers.get("Content-Length", "0"))
        if n <= 0:
          return {}
        return json.loads(self.rfile.read(n).decode("utf-8"))

      def do_OPTIONS(self) -> None:
        self.send_response(204)
        self._cors()
        self.end_headers()

      def do_GET(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        qs = urllib.parse.parse_qs(parsed.query)

        if parsed.path == "/api/catalog":
          self._send_json(200, load_catalog())
          return
        if parsed.path == "/api/fleet":
          self._send_json(200, streamer.fleet.get_state())
          return
        if parsed.path == "/keys":
          flat = {k: v[0] for k, v in qs.items() if v}
          streamer.update_keys(flat)
          self._send_json(200, {"ok": True})
          return
        if parsed.path == "/stream.mjpg":
          cam = qs.get("cam", ["cab_driver"])[0]
          self.send_response(200)
          self._cors()
          self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
          self.end_headers()
          try:
            while True:
              with streamer._lock:
                frame = streamer._frames.get(cam) or streamer._frames.get("cab_driver")
              if frame:
                self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + frame + b"\r\n")
              time.sleep(0.10)
          except Exception:
            return
        if parsed.path == "/radar.mjpg":
          view = qs.get("view", ["dual"])[0]
          self.send_response(200)
          self._cors()
          self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
          self.end_headers()
          try:
            while True:
              with streamer._lock:
                frame = streamer._radar_frames.get(view) or streamer._radar_frames.get("dual")
              if frame:
                self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + frame + b"\r\n")
              time.sleep(0.11)
          except Exception:
            return
        self._send_json(404, {"error": "not found"})

      def do_POST(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        try:
          body = self._read_json()
        except Exception:
          body = {}

        try:
          if parsed.path == "/keys":
            streamer.update_keys(body)
            self._send_json(200, {"ok": True})
            return
          if parsed.path == "/api/fleet/enter":
            state = streamer.fleet.enter_with(str(body.get("model_id", "")))
            self._send_json(200, {"ok": True, "fleet": state})
            return
          if parsed.path == "/api/fleet/add":
            state = streamer.fleet.add_machine(str(body.get("model_id", "")))
            self._send_json(200, {"ok": True, "fleet": state})
            return
          if parsed.path == "/api/fleet/remove":
            state = streamer.fleet.remove_machine(str(body.get("instance_id", "")))
            self._send_json(200, {"ok": True, "fleet": state})
            return
          if parsed.path == "/api/fleet/select":
            state = streamer.fleet.select_machine(int(body.get("index", 0)))
            self._send_json(200, {"ok": True, "fleet": state})
            return
          if parsed.path == "/api/fleet/reset":
            streamer.request_reset()
            self._send_json(200, {"ok": True})
            return
        except Exception as exc:
          self._send_json(400, {"ok": False, "error": str(exc)})
          return
        self._send_json(404, {"error": "not found"})

    class ThreadingHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
      daemon_threads = True
      allow_reuse_address = True

    with ThreadingHTTPServer((STREAM_HOST, self.port), Handler) as httpd:
      httpd.serve_forever()


_STREAMER: SiteStreamer | None = None


def get_streamer() -> SiteStreamer:
  global _STREAMER
  if _STREAMER is None:
    _STREAMER = SiteStreamer()
    _STREAMER.start()
  return _STREAMER
