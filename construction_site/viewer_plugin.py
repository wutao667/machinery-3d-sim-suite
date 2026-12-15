"""Viewer-side Dear ImGui control panel for the Unified Construction Site."""

from __future__ import annotations

import messages as user_messages
from mujoco.studio import messages
from mujoco.studio import plugin
from mujoco.studio.app import plugins as app_plugins

imgui = app_plugins.imgui


class ViewerPlugin(plugin.ViewerPlugin):
  mode: str = "manual"
  speed_mps: float = 0.0
  steer_or_turn: float = 0.0
  aux1_deg: float = 4.0
  aux2_deg: float = 0.0
  telemetry: user_messages.SiteTelemetry = user_messages.SiteTelemetry()

  @messages.handler
  def on_telemetry(self, snapshot: user_messages.SiteTelemetry) -> None:
    self.telemetry = snapshot

  def _send(self) -> None:
    self.viewer.send_to_sim(
        user_messages.SiteCommand(
            mode=self.mode,
            speed_mps=self.speed_mps,
            steer_or_turn=self.steer_or_turn,
            aux1_deg=self.aux1_deg,
            aux2_deg=self.aux2_deg,
        )
    )

  @messages.handler
  def on_build_gui(self, event: messages.BuildGuiEvent) -> None:
    del event
    expanded, _ = imgui.Begin("Construction Site Fleet Control###SiteFleetWin", True)
    try:
      if not expanded:
        return
      t = self.telemetry
      imgui.TextUnformatted(f"Active: #{t.active_index + 1} {t.active_name} ({t.active_category})")
      imgui.TextUnformatted(f"Deployed Fleet: {t.fleet_count} machine(s)")
      imgui.TextUnformatted("Use Top Bar to Add from 3D Gallery or Switch Machine")
      imgui.Separator()

      changed = False
      for key, label in (("manual", "Manual Control"), ("patrol", "Auto: Site Patrol")):
        txt = f"[*] {label}" if self.mode == key else label
        if imgui.Button(txt):
          self.mode = key
          changed = True
      imgui.Separator()

      c1, self.speed_mps = imgui.SliderFloat("Speed (m/s)", self.speed_mps, -3.5, 3.5)
      c2, self.steer_or_turn = imgui.SliderFloat("Steer / Diff Turn", self.steer_or_turn, -1.0, 1.0)
      c3, self.aux1_deg = imgui.SliderFloat("Boom / Blade (deg)", self.aux1_deg, -15.0, 45.0)
      c4, self.aux2_deg = imgui.SliderFloat("Bucket / Ripper (deg)", self.aux2_deg, -45.0, 35.0)
      if c1 or c2 or c3 or c4:
        self.mode = "manual"
        changed = True

      if imgui.Button("Stop"):
        self.mode = "manual"
        self.speed_mps = 0.0
        self.steer_or_turn = 0.0
        changed = True
      imgui.SameLine()
      if imgui.Button("Reset Site"):
        self.mode = "manual"
        self.speed_mps = 0.0
        self.steer_or_turn = 0.0
        self.viewer.send_to_sim(user_messages.ResetEvent())

      if changed:
        self._send()

      imgui.Separator()
      imgui.TextUnformatted(f"Sim Time: {t.sim_time:7.2f} s | Mass: {t.total_mass_kg:.0f} kg")
      imgui.TextUnformatted(f"Pose:     ({t.pos_x:6.2f}, {t.pos_y:6.2f}, {t.pos_z:5.2f}) m")
      imgui.TextUnformatted(f"Speed:    {t.speed_mps:5.2f} m/s | Yaw: {t.yaw_deg:6.1f} deg")
    finally:
      imgui.End()
