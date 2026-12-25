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
    self.references = {}
    self.rss_by_size = {}
    if args.alternate:
      snapshot = self.fleet.get_state()
      if len(snapshot["machines"]) < 2:
        raise ValueError("--alternate requires at least two machines")
      # Keep the active machine fixed and change only the fleet topology.
      def fleet_state():
        machines = snapshot["machines"]
        return dict(snapshot, version=snapshot["version"] + len(self.rss), active_index=0,
                    machines=machines[:-1] if len(self.rss) % 2 else machines)
      self.fleet.get_state = fleet_state
    self.requested_at = None

  def _destroy_scene(self):
    # Inspect the old scene's arrays without extending their lifetime.
    tracked = self._scene_arrays.copy() if self._scene_arrays else None
    super()._destroy_scene()
    if tracked is not None:
      remaining = sum(hasattr(array, "_tc") or hasattr(array, "_np") for array in tracked)
      print(f"RESET destroyed_run={len(self.rss)} cached_views={remaining}", flush=True)
      if remaining:
        raise RuntimeError("Cached array views survived scene destruction")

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
    if (self.scene is previous()) == (self.args.rebuild or self.args.alternate):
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
    size = len(self.fleet_machines)
    if self.args.alternate and self.rss and size == self.last_size:
      raise RuntimeError("Fleet size did not change")
    self.last_size = size
    reference = self.references.setdefault(size, current)
    changed = [key for key in current if current[key] != reference[key]]
    if changed:
      raise RuntimeError(f"Run {len(self.rss)+1} differs from first run with {size} machines in {changed}")
    gc.collect()
    process = psutil.Process()
    memory = process.memory_info()
    self.rss.append(memory.rss / 2**20)
    self.rss_by_size.setdefault(size, []).append(self.rss[-1])
    extra = f" handles={process.num_handles()}" if hasattr(process, "num_handles") else ""
    if hasattr(memory, "private"):
      extra += f" private_MiB={memory.private / 2**20:.2f}"
    print(f"RESET run={len(self.rss)} machines={size} rss_MiB={self.rss[-1]:.2f}{extra}", flush=True)
    if len(self.rss) == self.args.runs:
      print(f"RESET median_ms={statistics.median(self.delays):.2f}")
      for count, samples in self.rss_by_size.items():
        print(f"RESET machines={count} delta_MiB={samples[-1]-samples[0]:.2f}")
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
  changes = parser.add_mutually_exclusive_group()
  changes.add_argument("--rebuild", action="store_true")
  changes.add_argument("--alternate", action="store_true", help="Alternate full fleet and one fewer machine in memory")
  options = parser.parse_args()
  if options.alternate and options.runs < 4:
    parser.error("Use at least four runs to check both fleet sizes twice")
  if options.runs < 2 or options.steps < 1:
    parser.error("Use at least two runs and one step")
  ResetBenchmark(options).run_forever()
