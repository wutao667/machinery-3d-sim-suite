"""CPU-only checks for the site scheduler and single-pile controls."""
import unittest
from concurrent.futures import Future, ThreadPoolExecutor
from unittest.mock import Mock, patch

import numpy as np

import genesis_site as site


class SitePerformanceTests(unittest.TestCase):
  def engine(self, **options):
    with patch.object(site.gf, "FleetManager"):
      return site.GenesisSiteEngine(**options)

  def test_static_pile_rejected(self):
    for pile, blocked in [("sand", "gravel"), ("gravel", "sand")]:
      engine = self.engine(active_pile=pile)
      self.assertEqual(engine.get_telemetry()["active_pile"], pile)
      with self.assertRaisesRegex(ValueError, "static"):
        engine.apply_command({"mode": "scoop_" + blocked})
    with self.assertRaises(ValueError):
      self.engine(soil="off", active_pile="sand")

  def test_idle_busy_and_not_yet_due_views(self):
    engine = self.engine()
    engine.main_cam = Mock()
    engine._render_main = Mock()
    tick = lambda: engine._update_cameras_and_render(0, None, None, None)
    with patch.object(site.time, "monotonic", return_value=1.0) as clock:
      tick()
      engine._render_main.assert_not_called()
      engine.get_main_jpg()
      engine.get_main_jpg()
      tick()
      engine._render_main.assert_called_once()
      engine.get_main_jpg()
      tick()
      engine._render_main.assert_called_once()
      clock.return_value = 2.0
      busy = Future()
      engine._encoding["main"] = busy
      tick()
      engine._render_main.assert_called_once()
      busy.set_result(None)
      tick()
      self.assertEqual(engine._render_main.call_count, 2)
      self.assertFalse(engine._requested_views)

  def test_worker_owns_image_and_forwards_radar_view(self):
    engine = self.engine()
    source = np.zeros((8, 8), dtype=np.float32)
    task = Future()
    with ThreadPoolExecutor(max_workers=1) as engine._encoder:
      engine._encoder.submit(task.result)
      try:
        engine._queue_image("radar", site._render_radar_frame, source, view="range")
        source.fill(5)
      finally:
        task.set_result(None)
      engine._flush_images()
    expected = site._render_radar_frame(np.zeros_like(source), view="range")
    self.assertEqual(engine.get_radar_jpg("range"), expected)


if __name__ == "__main__":
  unittest.main()
