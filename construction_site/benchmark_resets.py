"""Compare in-place resets and full rebuilds without modifying the fleet or starting HTTP."""
import argparse
import gc
import hashlib
import statistics
import time
import weakref

import numpy as np
import psutil

from genesis_site import GenesisSiteEngine, site_settings


class ResetBenchmark(GenesisSiteEngine):
  def __init__(self, args):
    super().__init__(**site_settings("interactive"), active_pile=args.active_pile, monolithic=args.monolithic)
    self.args = args
    self.rss = []
    self.delays = []
    self.reference = None
    self.requested_at = None

  def _scene_ready(self):
    super()._scene_ready()
    if hasattr(self, "digests") and self.requested_at is None:
      raise RuntimeError("Unrequested scene rebuild during reset benchmark")
    if self.requested_at is not None:
      self.delays.append(1000 * (time.perf_counter() - self.requested_at))
      self.requested_at = None
    self.apply_command({"mode": "scoop_sand"})
    self.digests = {name: hashlib.sha256() for name in ("qpos", "particles", "jpeg")}

  def _reset_or_rebuild(self, fleet_version):
    previous = weakref.ref(self.scene)
    if self.args.rebuild:
      # Simulate a version change without changing the persistent fleet.
      self.loaded_fleet_version = -1
    super()._reset_or_rebuild(fleet_version)
    if (self.scene is previous()) == self.args.rebuild:
      raise RuntimeError("Unexpected scene reuse or fallback to full rebuild")

  def _update_cameras_and_render(self, step_idx, *args):
    if step_idx not in (1, 10, self.args.steps) and step_idx % 50:
      return
    from genesis.utils.misc import qd_to_torch

    # Fixed camera sampling keeps the sequence of pose updates identical.
    self.get_main_jpg()
    self.get_cab_jpg()
    self.get_radar_jpg()
    self._next_frame.clear()
    super()._update_cameras_and_render(step_idx, *args)
    self._flush_images()
    for entity in self.entities.values():
      self.digests["qpos"].update(entity.get_qpos().detach().cpu().numpy().tobytes())
    particles = self.scene.sim.mpm_solver.mpm_state.particles
    for field in (particles.pos, particles.vel):
      data = qd_to_torch(field).detach().cpu().numpy()
      if not np.isfinite(data).all():
        raise RuntimeError("Non-finite particle state")
      self.digests["particles"].update(data.tobytes())
    for frame in (self._main_jpg, self._cab_jpg, self._radar_jpg):
      self.digests["jpeg"].update(frame)
    if step_idx != self.args.steps:
      return
    current = {key: digest.digest() for key, digest in self.digests.items()}
    if self.reference is None:
      self.reference = current
    changed = [key for key in current if current[key] != self.reference[key]]
    if changed:
      raise RuntimeError(f"Run {len(self.rss)+1} differs from first run in {changed}")
    gc.collect()
    self.rss.append(psutil.Process().memory_info().rss / 2**20)
    print(f"RESET run={len(self.rss)} rss_MiB={self.rss[-1]:.2f}", flush=True)
    if len(self.rss) == self.args.runs:
      print(f"RESET median_ms={statistics.median(self.delays):.2f} delta_MiB={self.rss[-1]-self.rss[0]:.2f}")
      self._stop_event.set()
    else:
      self.requested_at = time.perf_counter()
      self.request_reset()


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--runs", type=int, default=10)
  parser.add_argument("--steps", type=int, default=30)
  parser.add_argument("--active-pile", choices=("sand", "both"), default="sand")
  parser.add_argument("--monolithic", action="store_true")
  parser.add_argument("--rebuild", action="store_true")
  options = parser.parse_args()
  if options.runs < 2 or options.steps < 1:
    parser.error("Use at least two runs and one step")
  ResetBenchmark(options).run_forever()
