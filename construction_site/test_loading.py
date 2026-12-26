"""CPU checks for the loading controller and generated bucket geometry."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from xml.etree import ElementTree as ET

import genesis_site as site


class LoadingTests(unittest.TestCase):
  def test_bucket_floor_and_limits(self):
    with tempfile.TemporaryDirectory() as folder, patch.object(site.gf, "GENESIS_CACHE_DIR", Path(folder)):
      for model in ("sany_sw956e", "komatsu_wa380"):
        meta = site.gf.prepare_machine_asset(model, f"assets/{model}/model.xml")
        xml = ET.parse(meta.free_xml_path)
        def floor(tree):
          box = tree.find(".//geom[@name='bucket_bottom_col']")
          half = float(box.get("size").split()[2])
          return float(box.get("pos").split()[2]) - half, half
        bottom, half = floor(xml)
        self.assertAlmostEqual(bottom, floor(ET.parse(meta.xml_path))[0])
        self.assertGreaterEqual(half, 1 / 6.5)
        lo = meta.actuators["bucket_actuator"].ctrl_lo
        self.assertLess(lo, -1.43)
        self.assertEqual(lo, float(xml.find(".//joint[@name='bucket_tilt']").get("range").split()[0]))

  def test_controller_waits_for_position_and_stops_on_timeout(self):
    for mode, side in (("scoop_sand", 1), ("scoop_gravel", -1)):
      state = site.gf.MachineControlState(mode=mode)
      def step(t, x=0):
        return site.GenesisSiteEngine._update_auto_loader(None, {}, state, [x, 0], 0., t, 1/60)
      self.assertGreater(side * step(0)[1], 0)
      self.assertEqual(step(13), (0., 0.))
      self.assertEqual(state.scoop_stage, 5)
      self.assertEqual(step(14), (0., 0.))
      self.assertGreater(state.aux2_deg, -10)

  def test_dump_only_after_return_to_hopper(self):
    state = site.gf.MachineControlState(mode="scoop_sand")
    def step(t, x, y):
      return site.GenesisSiteEngine._update_auto_loader(None, {}, state, [x, y], 0., t, 1/60)
    step(0, 0, 0)
    step(4, 4.5, 3)
    self.assertLess(step(5, 4.5, 3)[0], 0)
    self.assertGreater(step(7, .5, 0)[0], 0)
    self.assertGreater(state.aux2_deg, 0)
    self.assertEqual(step(10, 4.6, 0)[0], 0)
    step(12, 5, 0)
    self.assertEqual(state.aux2_deg, -82.)
    step(16, 5, 0)
    self.assertEqual(state.scoop_stage, 4)
