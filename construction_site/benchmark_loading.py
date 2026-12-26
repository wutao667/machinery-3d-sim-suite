"""GPU loading regression. Track particle identities through lift, carry and discharge."""
import argparse

import numpy as np

from genesis_site import GenesisSiteEngine, HOPPER_X, _quat_to_rotmat, site_settings


class LoadingBenchmark(GenesisSiteEngine):
  def __init__(self, model, settle_steps, monolithic=False):
    super().__init__(monolithic=monolithic, **site_settings("interactive"))
    self.model = model
    self.settle_steps = settle_steps
    self.runs = []
    # Fixed start and a parked second machine, independent of the user's fleet.
    other = "sany_sw956e" if model == "komatsu_wa380" else "komatsu_wa380"
    machines = [dict(category="装载机", instance_id="parked", model_id=other, name=other, pos=[-1.5, 9.5, .04], yaw_deg=-10),
                dict(category="装载机", instance_id="loader", model_id=model, name=model, pos=[0, 0, .04], yaw_deg=0)]
    self.fleet.get_state = lambda: dict(machines=machines, active_index=1, version=1)

  def _scene_ready(self):
    super()._scene_ready()
    self.bucket = self.entities["loader"].get_link("bucket")
    if not self.settle_steps:
      self._start_pass()

  def _start_pass(self):
    self.apply_command({"mode": "scoop_gravel" if self.runs else "scoop_sand"})

  def _update_cameras_and_render(self, i, *args):
    if i == self.settle_steps:
      self._start_pass()
    stage = self.machine_states["loader"].scoop_stage
    if i != 1 and stage != 3 and i % 3:
      return
    from genesis.utils.misc import qd_to_torch
    particles = self.scene.sim.mpm_solver.mpm_state.particles
    pts = qd_to_torch(particles.pos).cpu().numpy().reshape(-1, 3)
    if not np.isfinite(pts).all():
      raise RuntimeError("Non-finite particles")
    if i == 1:
      self.source = pts[:, 1] < 0 if self.runs else pts[:, 1] > 0
      self.lift, self.carry, self.lip = np.zeros((3, len(pts)), bool)
    origin = self.bucket.get_pos().cpu().numpy().reshape(3)
    rot = _quat_to_rotmat(self.bucket.get_quat().cpu().numpy().reshape(4))
    x, y, z = ((pts - origin) @ rot).T
    if self.model == "sany_sw956e":
      x, z = x + 3.3, z + .52
    inside = (x > 3.32) & (x < 4.8) & (abs(y) < 1.43) & (z > .15) & (z < 1.1)
    if stage == 1:
      self.lift |= self.source & inside & (pts[:, 2] > 1.2)
    elif stage == 2:
      self.carry |= self.lift & inside & (pts[:, 0] > HOPPER_X - 2.6) & (pts[:, 2] > 1.)
    elif stage == 3:
      self.lip |= self.carry & (x >= 4.8) & (x < 5.05) & (abs(y) < 1.6) & (z > .15) & (pts[:, 2] > .65)
    if i > self.settle_steps + 1800 or stage == 5:
      raise RuntimeError("Loader blocked or timed out")
    if stage != 4:
      return
    landed = self.carry & (abs(pts[:, 0] - HOPPER_X) < 1.45) & (abs(pts[:, 1]) < 1.65) & (pts[:, 2] < .65)
    print(f"LOAD {self.model} {self.machine_states['loader'].mode} steps={i} lifted={self.lift.sum()} "
          f"carried={self.carry.sum()} landed={landed.sum()} via_lip={(landed & self.lip).sum()}", flush=True)
    self.runs.append(int((landed & self.lip).sum()))
    if len(self.runs) == 2:
      self._stop_event.set()
    else:
      self.request_reset()


if __name__ == "__main__":
  parser = argparse.ArgumentParser()
  parser.add_argument("--model", choices=("komatsu_wa380", "sany_sw956e"), default="komatsu_wa380")
  parser.add_argument("--settle-steps", type=int, default=180)
  parser.add_argument("--monolithic", action="store_true")
  args = parser.parse_args()
  test = LoadingBenchmark(args.model, args.settle_steps, args.monolithic)
  test.run_forever()
  if len(test.runs) != 2 or min(test.runs) < 10:
    raise RuntimeError("Too few tracked particles delivered over the cutting edge")
