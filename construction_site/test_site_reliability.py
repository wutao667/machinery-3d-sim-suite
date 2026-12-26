"""Failure injection for persistent fleet edits and service readiness."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import genesis_fleet as gf
import genesis_site as site


class ReliabilityTests(unittest.TestCase):
  def setUp(self):
    folder = tempfile.TemporaryDirectory()
    self.addCleanup(folder.cleanup)
    self.path = Path(folder.name) / "fleet.json"
    self.enterContext(patch.object(gf, "FLEET_PATH", self.path))

  def test_unreadable_fleet_is_preserved(self):
    self.path.write_bytes(b'{"machines":')
    with self.assertRaises(ValueError):
      gf.FleetManager()
    self.assertEqual(self.path.read_bytes(), b'{"machines":')

  def test_write_failure_rolls_back_each_edit(self):
    fleet = gf.FleetManager()
    before = fleet.add_machine("sany_sw956e")
    original = self.path.read_bytes()
    for edit, value in ((fleet.add_machine, "sany_sw956e"), (fleet.select_machine, 0),
                        (fleet.remove_machine, "m1"), (fleet.enter_with, "sany_sw956e")):
      with patch.object(gf.os, "replace", side_effect=PermissionError), self.assertRaises(PermissionError):
        edit(value)
      self.assertEqual(fleet.get_state(), before)
      self.assertEqual(self.path.read_bytes(), original)
      self.assertEqual(list(self.path.parent.iterdir()), [self.path])
    after = fleet.add_machine("sany_sw956e")
    self.assertEqual(after["machines"][-1]["instance_id"], "m3")
    self.assertEqual(gf.FleetManager().get_state()["machines"], after["machines"])

  def test_health_tracks_stall_sleep_and_shutdown(self):
    engine = site.GenesisSiteEngine()
    self.assertFalse(engine.get_health()["ready"])
    engine._telemetry["rebuilding"] = False
    self.assertTrue(engine.get_health()["ready"])
    engine._heartbeat -= 31
    self.assertFalse(engine.get_health()["ready"])
    engine._telemetry["idle"] = True
    self.assertTrue(engine.get_health()["ready"])
    engine._stop_event.set()
    self.assertFalse(engine.get_health()["ready"])
