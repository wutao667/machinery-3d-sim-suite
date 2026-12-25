"""Run a finite auto-loader benchmark without opening HTTP ports or changing fleet.json."""
import argparse
import time

from genesis_site import SOIL_MODES, GenesisSiteEngine


class Benchmark(GenesisSiteEngine):
  def __init__(self, steps, soil, mode):
    super().__init__(grid_density=7.5, particle_size=0.165, substeps=7, soil=soil)
    self.mode = mode
    self.camera_seconds = 0.0
    self.steps = steps
    self.started = False

  def _build_scene(self):
    if self.started:
      raise RuntimeError("Scene rebuilt during benchmark")
    super()._build_scene()
    self.started = True
    self.apply_command({"mode": self.mode})

  def _update_cameras_and_render(self, step_idx, *args):
    # Simulate all three subscribers, then disconnect them.
    n = step_idx - 20
    if n <= self.steps:
      self.get_main_jpg()
      self.get_cab_jpg()
      self.get_radar_jpg()
    t = time.perf_counter()
    super()._update_cameras_and_render(step_idx, *args)
    self.camera_seconds += time.perf_counter() - t
    if n in (0, self.steps, 2 * self.steps):
      now = time.perf_counter()
      if n:
        duration = now - self.start
        print(f"BENCH soil={self.soil} mode={self.mode} cameras={n == self.steps} steps={self.steps} "
              f"SPS={self.steps / duration:.2f} RTF={self.steps / (60 * duration):.3f} "
              f"camera_ms={1000 * self.camera_seconds / self.steps:.2f}", flush=True)
      self.start = now
      self.camera_seconds = 0.0
      if n == 2 * self.steps:
        self._stop_event.set()


if __name__ == "__main__":
  parser = argparse.ArgumentParser()
  parser.add_argument("--steps", type=int, default=180)
  parser.add_argument("--soil", choices=SOIL_MODES, default="full")
  parser.add_argument("--mode", choices=("scoop_sand", "patrol"))
  args = parser.parse_args()
  if args.steps < 1:
    parser.error("--steps must be positive")
  if args.soil == "off" and args.mode == "scoop_sand":
    parser.error("scoop_sand requires soil")
  mode = args.mode or ("patrol" if args.soil == "off" else "scoop_sand")
  Benchmark(args.steps, args.soil, mode).run_forever()
