"""Shared Snapshot & Event messages for the Unified Construction Site simulation."""

from __future__ import annotations

import dataclasses
from mujoco.studio import messages


@dataclasses.dataclass(frozen=True)
class SiteCommand(messages.Snapshot):
  """Manual/auto drive command for the currently active machine."""

  mode: str = "manual"
  speed_mps: float = 0.0
  steer_or_turn: float = 0.0
  aux1_deg: float = 0.0  # Boom lift (loader/excavator) or Blade lift (dozer)
  aux2_deg: float = 0.0  # Bucket tilt (loader) or Ripper lift (dozer)
  exc_slew_deg: float = 0.0   # Excavator 360-deg upper house slew
  exc_boom_deg: float = 0.0   # Excavator boom up(+)/down(-)
  exc_stick_deg: float = 0.0  # Excavator stick out(+)/in(-)
  exc_bucket_deg: float = 0.0 # Excavator bucket dump(+)/curl(-)


@dataclasses.dataclass(frozen=True)
class SiteTelemetry(messages.Snapshot):
  """Live telemetry for the active machine & fleet summary."""

  sim_time: float = 0.0
  fleet_count: int = 0
  active_index: int = 0
  active_name: str = ""
  active_model_id: str = ""
  active_category: str = ""
  pos_x: float = 0.0
  pos_y: float = 0.0
  pos_z: float = 0.0
  speed_mps: float = 0.0
  yaw_deg: float = 0.0
  total_mass_kg: float = 0.0
  active_mode: str = "manual"
  phase_text: str = "Manual"
  bucket_vol_m3: float = 0.0
  bucket_material: str = "empty"


@dataclasses.dataclass(frozen=True)
class ResetEvent(messages.Event):
  """Reset all machines on the site to their spawn poses."""


@dataclasses.dataclass(frozen=True)
class SelectMachineEvent(messages.Event):
  """Switch active driving/camera machine by fleet index."""

  index: int = 0
