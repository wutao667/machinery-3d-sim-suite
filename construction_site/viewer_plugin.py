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
  exc_slew_deg: float = 0.0
  exc_boom_deg: float = 0.0
  exc_stick_deg: float = 0.0
  exc_bucket_deg: float = 0.0
  last_synced_active_index: int = -1
  telemetry: user_messages.SiteTelemetry = user_messages.SiteTelemetry()

  @messages.handler
  def on_telemetry(self, snapshot: user_messages.SiteTelemetry) -> None:
    self.telemetry = snapshot
    # When user switches to a different machine, sync UI mode indicator to THAT machine's own mode!
    if snapshot.active_index != self.last_synced_active_index:
      self.last_synced_active_index = snapshot.active_index
      self.mode = snapshot.active_mode or "manual"
      self.speed_mps = 0.0
      self.steer_or_turn = 0.0
    else:
      self.mode = snapshot.active_mode or self.mode

  def _send(self) -> None:
    self.viewer.send_to_sim(
        user_messages.SiteCommand(
            mode=self.mode,
            speed_mps=self.speed_mps,
            steer_or_turn=self.steer_or_turn,
            aux1_deg=self.aux1_deg,
            aux2_deg=self.aux2_deg,
            exc_slew_deg=self.exc_slew_deg,
            exc_boom_deg=self.exc_boom_deg,
            exc_stick_deg=self.exc_stick_deg,
            exc_bucket_deg=self.exc_bucket_deg,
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
      imgui.TextUnformatted(f"Active: #{t.active_index + 1} {t.active_name}")
      imgui.TextUnformatted(f"Deployed Fleet: {t.fleet_count} machine(s)")
      imgui.Separator()

      changed = False
      is_loader = t.active_model_id in ("sany_sw956e", "komatsu_wa380")
      is_excavator = t.active_model_id in ("sunward_swe215erc", "doosan_dx60e")

      mode_buttons = [
          ("manual", "Manual Control"),
          ("patrol", "Auto: Site Patrol"),
      ]
      if is_loader:
        mode_buttons.extend([
            ("scoop_sand", "Auto: Scoop Sand -> Dump Bay -> Return"),
            ("scoop_gravel", "Auto: Scoop Gravel -> Dump Bay -> Return"),
        ])
      elif is_excavator:
        mode_buttons.extend([
            ("exc_dig_sand", "Auto: Dig Sand -> Swing -> Dump"),
            ("exc_dig_gravel", "Auto: Dig Gravel -> Swing -> Dump"),
        ])
      for key, label in mode_buttons:
        txt = f"[*] {label}" if self.mode == key else label
        if imgui.Button(txt):
          self.mode = key
          changed = True
      imgui.Separator()

      if is_excavator:
        imgui.TextUnformatted("ISO 10968 Excavator Dual-Joystick:")
        imgui.TextUnformatted("L: W/S Stick | A/D Slew   R: Up/Dn Boom | L/R Bucket")
        imgui.TextUnformatted("Tracks: T/G Drive | F/H (or Q/E) Turn")
        c1, self.exc_slew_deg = imgui.SliderFloat("Slew (A/D deg)", self.exc_slew_deg, -360.0, 360.0)
        c2, self.exc_boom_deg = imgui.SliderFloat("Boom (Dn/Up deg)", self.exc_boom_deg, -30.0, 36.0)
        c3, self.exc_stick_deg = imgui.SliderFloat("Stick (S/W deg)", self.exc_stick_deg, -48.0, 58.0)
        c4, self.exc_bucket_deg = imgui.SliderFloat("Bucket (L/R deg)", self.exc_bucket_deg, -68.0, 62.0)
        c5, self.speed_mps = imgui.SliderFloat("Track Speed (T/G)", self.speed_mps, -2.5, 2.5)
        c6, self.steer_or_turn = imgui.SliderFloat("Track Turn (F/H)", self.steer_or_turn, -1.0, 1.0)
        if c1 or c2 or c3 or c4 or c5 or c6:
          self.mode = "manual"
          changed = True
        if imgui.Button("Center Arm"):
          self.exc_slew_deg = 0.0
          self.exc_boom_deg = 0.0
          self.exc_stick_deg = 0.0
          self.exc_bucket_deg = 0.0
          changed = True
        imgui.SameLine()
      else:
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
        self.exc_slew_deg = 0.0
        self.exc_boom_deg = 0.0
        self.exc_stick_deg = 0.0
        self.exc_bucket_deg = 0.0
        self.viewer.send_to_sim(user_messages.ResetEvent())

      if changed:
        self._send()

      imgui.Separator()
      if is_loader or is_excavator:
        imgui.TextUnformatted(f"Phase:    {t.phase_text}")
        imgui.TextUnformatted(f"Bucket:   {t.bucket_vol_m3:4.2f} m3 ({t.bucket_material})")
      imgui.TextUnformatted(f"Sim Time: {t.sim_time:7.2f} s | Mass: {t.total_mass_kg:.0f} kg")
      imgui.TextUnformatted(f"Pose:     ({t.pos_x:6.2f}, {t.pos_y:6.2f}, {t.pos_z:5.2f}) m")
      imgui.TextUnformatted(f"Speed:    {t.speed_mps:5.2f} m/s | Yaw: {t.yaw_deg:6.1f} deg")
    finally:
      imgui.End()
