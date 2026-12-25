"""Run a finite auto-loader benchmark without opening HTTP ports or changing fleet.json."""
import argparse
import hashlib
import math
import time

from genesis_site import PILE_CHOICES, SOIL_MODES, GenesisSiteEngine, site_settings


class Benchmark(GenesisSiteEngine):
  def __init__(self, steps, soil, mode, seconds=0, active_pile="both", physics_only=False, sample_state=False,
               monolithic=False):
    super().__init__(active_pile=active_pile, monolithic=monolithic, **site_settings(soil))
    self.mode = mode
    self.camera_seconds = 0.0
    self.side_frames = {"cab": 0, "radar": 0}
    self.steps = steps
    self.physics_only = physics_only
    self.state_digest = hashlib.sha256() if sample_state else None
    self.sample_count = 0
    self.seconds = seconds
    self.process = None
    if seconds:
      try:
        import psutil
      except ImportError:
        pass  # Process memory is an optional diagnostic.
      else:
        self.process = psutil.Process()
    self.started = False

  def _build_scene(self):
    if self.started:
      raise RuntimeError("Scene rebuilt during benchmark")
    super()._build_scene()
    print("BENCH solver_mode=" + ("monolithic" if self.monolithic_active else "default"), flush=True)
    self.started = True
    self.apply_command({"mode": self.mode})

  def _publish(self, view, encode, pixels, kwargs):
    super()._publish(view, encode, pixels, kwargs)
    if view in self.side_frames:
      self.side_frames[view] += 1

  def _side_rates(self, duration):
    # Only called after flushing the encoder at an interval boundary.
    return " ".join(f"{view}_fps={count/duration:.2f}" for view, count in self.side_frames.items())

  def _update_cameras_and_render(self, step_idx, *args):
    # Simulate all three subscribers, then disconnect them.
    n = step_idx - 20
    if self.state_digest is not None and step_idx % 50 == 0:
      for entity in self.entities.values():
        self.state_digest.update(entity.get_qpos().detach().cpu().numpy().tobytes())
        self.sample_count += 1
    if not self.physics_only and (self.seconds or n <= self.steps):
      self.get_main_jpg()
      self.get_cab_jpg()
      self.get_radar_jpg()
    t = time.perf_counter()
    super()._update_cameras_and_render(step_idx, *args)
    self.camera_seconds += time.perf_counter() - t
    if self.seconds and n > 0:
      now = time.perf_counter()
      if not all(math.isfinite(x) for a in args[1:] for x in a):
        raise RuntimeError("Non-finite vehicle pose")
      if now - self.interval_start >= 60 or now - self.start >= self.seconds:
        self._flush_images()
        now = time.perf_counter()
        span = now - self.interval_start
        rss = f"rss_MiB={self.process.memory_info().rss / 2**20:.1f} " if self.process else ""
        print(f"SOAK elapsed={now-self.start:.1f}s SPS={(n-self.last_step)/span:.2f} "
              f"main_fps={(self.main_frames-self.start_frames)/span:.2f} "
              f"{self._side_rates(span)} "
              f"mean_sps={n/(now-self.start):.2f} {rss}phase={self.get_telemetry()['phase_text']}", flush=True)
        self.interval_start, self.last_step, self.start_frames = now, n, self.main_frames
        self.side_frames = dict.fromkeys(self.side_frames, 0)
        if now - self.start >= self.seconds:
          self._stop_event.set()
      return
    if n in (0, self.steps, 2 * self.steps):
      self._flush_images()
      if n == self.steps and not self.physics_only:
        # All simulated readers disconnect together. Drop requests waiting
        # for their next deadline so they cannot leak into the idle interval.
        with self._frame_lock:
          self._requested_views.clear()
      now = time.perf_counter()
      if n:
        duration = now - self.start
        cameras = not self.physics_only and n == self.steps
        print(f"BENCH soil={self.soil} pile={self.active_pile} mode={self.mode} cameras={cameras} steps={self.steps} "
              f"SPS={self.steps / duration:.2f} RTF={self.steps / (60 * duration):.3f} "
              f"main_fps={(self.main_frames-self.start_frames)/duration:.2f} "
              f"{self._side_rates(duration)} "
              f"camera_ms={1000 * self.camera_seconds / self.steps:.2f}", flush=True)
      self.start = now
      self.interval_start, self.last_step = now, 0
      self.start_frames = self.main_frames
      self.side_frames = dict.fromkeys(self.side_frames, 0)
      self.camera_seconds = 0.0
      if n == (self.steps if self.physics_only else 2 * self.steps):
        self._stop_event.set()


if __name__ == "__main__":
  parser = argparse.ArgumentParser()
  parser.add_argument("--steps", type=int, default=180)
  parser.add_argument("--monolithic", action="store_true", help="Test the experimental small-fleet solver")
  parser.add_argument("--seconds", type=int, default=0, help="Run a timed soak test instead of fixed steps")
  parser.add_argument("--physics-only", action="store_true", help="Skip all camera requests, including warmup")
  parser.add_argument("--sample-state", action="store_true", help="Digest all vehicles' qpos every 50 steps")
  parser.add_argument("--soil", choices=SOIL_MODES, default="full")
  parser.add_argument("--active-pile", choices=PILE_CHOICES, default="both")
  parser.add_argument("--mode", choices=("scoop_sand", "scoop_gravel", "patrol"))
  args = parser.parse_args()
  if args.steps < 1 or args.seconds < 0:
    parser.error("--steps must be positive and --seconds nonnegative")
  if args.soil == "off" and (args.mode not in (None, "patrol") or args.active_pile != "both"):
    parser.error("active piles and scooping require soil")
  default = "scoop_gravel" if args.active_pile == "gravel" else "scoop_sand"
  mode = args.mode or ("patrol" if args.soil == "off" else default)
  if args.active_pile != "both" and mode not in ("patrol", default):
    parser.error("cannot scoop the static pile")
  bench = Benchmark(args.steps, args.soil, mode, args.seconds, args.active_pile, args.physics_only, args.sample_state,
                    monolithic=args.monolithic)
  bench.run_forever()
  if bench.state_digest is not None:
    if not bench.sample_count:
      parser.error("no state samples collected; use a longer run")
    print("QPOS_SHA256", bench.state_digest.hexdigest(), "samples", bench.sample_count)
