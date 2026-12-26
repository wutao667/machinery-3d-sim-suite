"""Fleet state management, MJCF asset preparation, and control state for Genesis Construction Site.

Preserves 100% REST API & `fleet.json` compatibility with `docs/index.html` (3D Gallery, port 8090).
"""

from __future__ import annotations

from contextlib import contextmanager
import dataclasses
import os
import tempfile
import json
import math
import pathlib
import threading
import xml.etree.ElementTree as ET

SITE_DIR = pathlib.Path(__file__).resolve().parent
REPO_ROOT = SITE_DIR.parent
CATALOG_PATH = REPO_ROOT / "docs" / "catalog.json"
FLEET_PATH = SITE_DIR / "fleet.json"
GENESIS_CACHE_DIR = SITE_DIR / ".genesis_mjcf_cache"

# Non-overlapping spawn slots on the construction site proving ground (x, y, yaw_deg)
# Placed cleanly in front of the MPM sand/gravel stockpiles at x = 10.5
SPAWN_SLOTS = [
    (0.0, 2.6, -6.0),
    (0.0, -3.2, 6.0),
    (-6.5, 5.5, -10.0),
    (-6.5, -5.5, 10.0),
    (-12.0, 0.0, 0.0),
    (-12.0, 8.5, -8.0),
    (-12.0, -8.5, 8.0),
    (-16.0, 4.0, 0.0),
]


def load_catalog() -> dict:
  if CATALOG_PATH.exists():
    return json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
  return {"models": []}


def find_catalog_entry(model_id: str) -> dict | None:
  for m in load_catalog().get("models", []):
    if m.get("id") == model_id:
      return m
  return None


@dataclasses.dataclass
class ActuatorMeta:
  kind: str  # "velocity" or "position"
  name: str
  joint: str
  kp: float
  kv: float
  ctrl_lo: float
  ctrl_hi: float


@dataclasses.dataclass
class MachineAssetMeta:
  model_id: str
  xml_path: pathlib.Path
  free_xml_path: pathlib.Path
  root_body_name: str
  actuators: dict[str, ActuatorMeta]
  cameras: dict[str, tuple[float, float, float]]  # cam_name -> local pos


def prepare_machine_asset(model_id: str, rel_xml_path: str) -> MachineAssetMeta:
  """Parse a MuJoCo asset XML and emit a Genesis-ready MJCF with freejoint & absolute paths."""
  src_xml = pathlib.Path(rel_xml_path)
  if not src_xml.is_absolute():
    src_xml = (REPO_ROOT / src_xml).resolve()
  asset_dir = src_xml.parent

  raw_xml = src_xml.read_text(encoding="utf-8")
  root = ET.fromstring(raw_xml)
  body = root.find("./worldbody/body")
  root_body_name = body.attrib.get("name", model_id) if body is not None else model_id

  actuators: dict[str, ActuatorMeta] = {}
  for act in root.findall("./actuator/*"):
    name = act.attrib.get("name", "")
    joint = act.attrib.get("joint", "")
    if not name or not joint:
      continue
    kp = float(act.attrib.get("kp", "0") or 0.0)
    kv = float(act.attrib.get("kv", "0") or 0.0)
    cr = act.attrib.get("ctrlrange", "")
    if cr:
      parts = cr.split()
      lo, hi = float(parts[0]), float(parts[1])
    else:
      lo, hi = -1e9, 1e9
    actuators[name] = ActuatorMeta(
        kind=act.tag,
        name=name,
        joint=joint,
        kp=kp,
        kv=kv,
        ctrl_lo=lo,
        ctrl_hi=hi,
    )

  cameras: dict[str, tuple[float, float, float]] = {}
  for cam in root.findall(".//camera"):
    cname = cam.attrib.get("name", "")
    cpos = cam.attrib.get("pos", "")
    if cname and cpos:
      parts = [float(x) for x in cpos.split()[:3]]
      if len(parts) == 3:
        cameras[cname] = (parts[0], parts[1], parts[2])

  # Rewrite compiler meshdir/texturedir to absolute paths and add freejoint
  GENESIS_CACHE_DIR.mkdir(parents=True, exist_ok=True)
  free_xml = GENESIS_CACHE_DIR / f"{model_id}_free.xml"

  meshdir = str((asset_dir / "meshes").resolve()).replace("\\", "/")
  texdir = str((asset_dir / "textures").resolve()).replace("\\", "/")
  raw_xml = raw_xml.replace('meshdir="meshes"', f'meshdir="{meshdir}"')
  raw_xml = raw_xml.replace('texturedir="textures"', f'texturedir="{texdir}"')
  if "<freejoint" not in raw_xml:
    # Insert freejoint inside the first root body tag
    marker = f'<body name="{root_body_name}"'
    idx = raw_xml.find(marker)
    if idx >= 0:
      close_gt = raw_xml.find(">", idx)
      if close_gt >= 0:
        raw_xml = (
            raw_xml[: close_gt + 1]
            + '\n      <freejoint name="root_free"/>'
            + raw_xml[close_gt + 1 :]
        )

  # A fresh timestamp invalidates file-backed mesh caches even when the
  # generated MJCF has not changed. Compare bytes to also repair bad files.
  generated = raw_xml.encode("utf-8")
  if model_id in ("komatsu_wa380", "sany_sw956e"):
    # Thin authored sheets fall between MPM grid nodes. Grow collision
    # proxies away from the cavity, except the floor which must clear ground.
    tree = ET.fromstring(generated)
    # Allow a downward cutting edge with the lift arm raised for unloading.
    tree.find(".//joint[@name='bucket_tilt']").set("range", "-1.45 0.65")
    tree.find(".//position[@name='bucket_actuator']").set("ctrlrange", "-1.45 0.65")
    actuators["bucket_actuator"].ctrl_lo = -1.45
    for plate, axis, sign in (("bottom", 2, 1), ("back", 0, -1),
                              ("left_cheek", 1, 1), ("right_cheek", 1, -1)):
      geom = tree.find(f".//geom[@name='bucket_{plate}_col']")
      if geom is None:
        continue
      size = list(map(float, geom.get("size").split()))
      pos = list(map(float, geom.get("pos").split()))
      half = max(size[axis], .19 if axis == 0 else .16)
      pos[axis] += sign * (half - size[axis])
      size[axis] = half
      if plate == "bottom":
        pos[0] -= .12
        size[0] += .12
      geom.set("size", " ".join(map(str, size)))
      geom.set("pos", " ".join(map(str, pos)))
    generated = ET.tostring(tree, encoding="utf-8")
  if not free_xml.is_file() or free_xml.read_bytes() != generated:
    free_xml.write_bytes(generated)
  return MachineAssetMeta(
      model_id=model_id,
      xml_path=src_xml,
      free_xml_path=free_xml,
      root_body_name=root_body_name,
      actuators=actuators,
      cameras=cameras,
  )


@dataclasses.dataclass
class MachineControlState:
  """Independent per-machine control, autonomous state machine & slider targets."""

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
  kb_active: bool = False


class FleetManager:
  """Thread-safe persistent fleet state shared between HTTP API (8082) and Genesis Engine."""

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
          nums = [
              int(m["instance_id"][1:])
              for m in machines
              if m.get("instance_id", "").startswith("m") and m["instance_id"][1:].isdigit()
          ]
          self._next_id = (max(nums) + 1) if nums else (len(machines) + 1)
          return
        raise ValueError("Expected a non-empty fleet")
      except (ValueError, KeyError, AttributeError, TypeError) as exc:
        raise ValueError(f"Invalid fleet data in {FLEET_PATH}, original preserved") from exc

    cat = load_catalog().get("models", [])
    default_id = "sany_sw956e" if any(m["id"] == "sany_sw956e" for m in cat) else (cat[0]["id"] if cat else "sany_sw956e")
    meta = find_catalog_entry(default_id) or {"id": default_id, "name": default_id, "category": "装载机"}
    self._machines = [{
        "instance_id": "m1",
        "model_id": meta["id"],
        "name": meta.get("name", meta["id"]),
        "category": meta.get("category", "装载机"),
        "pos": [SPAWN_SLOTS[0][0], SPAWN_SLOTS[0][1], 0.06],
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
    # Publish only complete snapshots. Windows requires closing the staged
    # file before replacing a path on the same volume.
    tmp = tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=FLEET_PATH.parent,
                                      prefix=".fleet-", suffix=".tmp", delete=False)
    try:
      with tmp:
        json.dump(payload, tmp, ensure_ascii=False, indent=2, allow_nan=False)
        tmp.flush()
        os.fsync(tmp.fileno())
      os.replace(tmp.name, FLEET_PATH)
    except BaseException:
      pathlib.Path(tmp.name).unlink(missing_ok=True)
      raise

  @contextmanager
  def _edit(self):
    with self._lock:
      # Edits replace or append entries, never mutate existing records.
      before = self._machines.copy(), self._active_index, self._version, self._next_id
      try:
        yield
      except Exception:
        self._machines, self._active_index, self._version, self._next_id = before
        raise

  def _pick_free_slot_locked(self) -> tuple[float, float, float]:
    used = [(m["pos"][0], m["pos"][1]) for m in self._machines]
    for sx, sy, syaw in SPAWN_SLOTS:
      if all((sx - ux) ** 2 + (sy - uy) ** 2 > 14.0 for ux, uy in used):
        return (sx, sy, syaw)
    idx = len(self._machines)
    return (-10.0 - 4.0 * (idx // 3), (idx % 3 - 1) * 8.0, 0.0)

  def get_state_locked(self) -> dict:
    return {
        "version": self._version,
        "active_index": self._active_index,
        "machines": [dict(m) for m in self._machines],
    }

  def get_state(self) -> dict:
    with self._lock:
      return self.get_state_locked()

  def enter_with(self, model_id: str) -> dict:
    meta = find_catalog_entry(model_id)
    if meta is None:
      raise ValueError(f"Unknown model_id: {model_id}")
    with self._edit():
      self._machines = [{
          "instance_id": "m1",
          "model_id": meta["id"],
          "name": meta.get("name", meta["id"]),
          "category": meta.get("category", "工程机械"),
          "pos": [SPAWN_SLOTS[0][0], SPAWN_SLOTS[0][1], 0.06],
          "yaw_deg": SPAWN_SLOTS[0][2],
      }]
      self._next_id = 2
      self._active_index = 0
      self._version += 1
      self._save_locked()
      return self.get_state_locked()

  def add_machine(self, model_id: str) -> dict:
    meta = find_catalog_entry(model_id)
    if meta is None:
      raise ValueError(f"Unknown model_id: {model_id}")
    with self._edit():
      sx, sy, syaw = self._pick_free_slot_locked()
      inst_id = f"m{self._next_id}"
      self._next_id += 1
      self._machines.append({
          "instance_id": inst_id,
          "model_id": meta["id"],
          "name": meta.get("name", meta["id"]),
          "category": meta.get("category", "工程机械"),
          "pos": [sx, sy, 0.06],
          "yaw_deg": syaw,
      })
      self._active_index = len(self._machines) - 1
      self._version += 1
      self._save_locked()
      return self.get_state_locked()

  def remove_machine(self, instance_id: str) -> dict:
    with self._edit():
      if len(self._machines) <= 1:
        return self.get_state_locked()
      self._machines = [m for m in self._machines if m["instance_id"] != instance_id]
      self._active_index = max(0, min(self._active_index, len(self._machines) - 1))
      self._version += 1
      self._save_locked()
      return self.get_state_locked()

  def select_machine(self, index: int) -> dict:
    with self._edit():
      if self._machines:
        self._active_index = max(0, min(int(index), len(self._machines) - 1))
        self._save_locked()
      return self.get_state_locked()


def quat_to_yaw_deg(quat_wxyz: tuple[float, float, float, float]) -> float:
  w, x, y, z = quat_wxyz
  return math.degrees(math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))
