"""CPU-only checks for the site scheduler and single-pile controls."""
import ctypes
import functools
import weakref
import pathlib
import sys
import tempfile
import unittest
from types import SimpleNamespace
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from unittest.mock import Mock, patch

import numpy as np

import genesis_site as site
from benchmark_site import Benchmark
from genesis_compat import (_adapter, _bind_with_context_info, _load_gl_functions, _reuse_fill_vectors,
                            _read_particles, _reuse_render_passes, _update_particles,
                            build_small_scene, release_scene_views, render_compat, retain_rebuild_cache,
                            solver_compat, track_scene_arrays, use_host_camera_poses)


class SitePerformanceTests(unittest.TestCase):
  def test_idle_timeout_is_opt_in_and_headless_only(self):
    with patch.object(site.gf, "FleetManager"):
      self.assertEqual(site.GenesisSiteEngine().idle_timeout, 0)
      for timeout in (-1, float("inf"), float("nan")):
        with self.assertRaises(ValueError):
          site.GenesisSiteEngine(idle_timeout=timeout)
      with self.assertRaises(ValueError):
        site.GenesisSiteEngine(show_gui=True, idle_timeout=1)

  def test_streams_prevent_idle_until_last_response_ends(self):
    with patch.object(site.gf, "FleetManager"):
      engine = site.GenesisSiteEngine(idle_timeout=2)
    with patch("genesis_site.time.monotonic", return_value=10) as clock:
      self.assertFalse(engine._wait_if_idle())
      with engine._client_request():
        with self.assertRaises(BrokenPipeError), engine._client_request():
          raise BrokenPipeError()
        clock.return_value = 20
        self.assertFalse(engine._wait_if_idle())
      clock.return_value = 21
      self.assertFalse(engine._wait_if_idle())
      self.assertEqual(engine._clients, 0)
      self.assertEqual(engine._idle_since, 20)

  def test_idle_wakes_on_completed_request_without_changing_manual_pause(self):
    with patch.object(site.gf, "FleetManager"):
      engine = site.GenesisSiteEngine(idle_timeout=1)
    engine.paused = True
    engine._idle_since = 1

    def request(timeout):
      with engine._client_request():
        self.assertTrue(engine.get_telemetry()["idle"])

    with patch("genesis_site.time.monotonic", return_value=5), \
         patch.object(engine._activity, "wait", side_effect=request) as wait:
      self.assertTrue(engine._wait_if_idle())
      wait.assert_called_once()
      self.assertFalse(engine._wait_if_idle())
      self.assertTrue(engine.paused)

  @unittest.skipUnless(site.gs.__version__ == "1.7.0", "Genesis 1.7.0 only")
  def test_scene_view_cleanup_is_scoped_and_handles_build_failure(self):
    from genesis.utils.misc import _reset_ndarray_with_views

    class Array:
      def __init__(self):
        self._tc = self._T_tc = object()
        self._reset = functools.partial(_reset_ndarray_with_views, self)

    before, owned, other, failed = Array(), Array(), Array(), Array()
    other._reset = Mock()
    runtime = SimpleNamespace(ndarrays=weakref.WeakSet([before]))
    with patch("quadrants.lang.impl.get_runtime", return_value=runtime), \
         patch("genesis_compat.dist_version", return_value="1.6.0"):
      with track_scene_arrays("1.7.0") as created:
        runtime.ndarrays.update((owned, other))
      external = owned._tc
      release_scene_views(created)
      self.assertFalse(vars(owned))
      self.assertIsNotNone(external)
      self.assertTrue(hasattr(before, "_tc") and hasattr(other, "_tc"))
      other._reset.assert_not_called()
      with self.assertRaises(RuntimeError), track_scene_arrays("1.7.0"):
        runtime.ndarrays.add(failed)
        raise RuntimeError("failed build")
      self.assertFalse(vars(failed))

  def test_machine_cache_preserves_unchanged_file_and_reloads_source(self):
    with tempfile.TemporaryDirectory() as root:
      folder = pathlib.Path(root)
      source = folder / "model.xml"
      xml = '<mujoco><worldbody><body name="loader"></body></worldbody></mujoco>'
      source.write_text(xml, encoding="utf-8")
      with patch.object(site.gf, "GENESIS_CACHE_DIR", folder):
        path = site.gf.prepare_machine_asset("unit", str(source)).free_xml_path
        self.assertIn("<freejoint", path.read_text(encoding="utf-8"))
        with patch.object(pathlib.Path, "write_bytes") as write:
          site.gf.prepare_machine_asset("unit", str(source))
          write.assert_not_called()
        source.write_text(xml.replace("loader", "truck"), encoding="utf-8")
        site.gf.prepare_machine_asset("unit", str(source))
        self.assertIn("truck", path.read_text(encoding="utf-8"))

  def test_stockpile_files_are_only_written_when_changed(self):
    with tempfile.TemporaryDirectory() as root:
      folder = pathlib.Path(root)
      sand, gravel = folder / "sand.obj", folder / "gravel.obj"
      with patch.object(site.gf, "GENESIS_CACHE_DIR", folder), \
           patch.object(site, "SAND_MOUND_OBJ", sand), patch.object(site, "GRAVEL_MOUND_OBJ", gravel):
        site._ensure_stockpile_meshes()
        expected = sand.read_bytes()
        self.assertNotEqual(expected, gravel.read_bytes())
        with patch.object(pathlib.Path, "write_bytes") as write:
          site._ensure_stockpile_meshes()
          write.assert_not_called()
        sand.write_bytes(b"partial")
        site._ensure_stockpile_meshes()
        self.assertEqual(sand.read_bytes(), expected)

  def test_fill_templates_reuse_values_and_restore_dispatch(self):
    from quadrants import _kernels
    from quadrants.lang.matrix import Vector
    with patch.object(_kernels, "fill_ndarray_matrix", side_effect=lambda a, v: v) as original:
      with self.assertRaises(RuntimeError), _reuse_fill_vectors():
        def fill(data):
          return _kernels.fill_ndarray_matrix(None, Vector(data))
        values = np.array([1, 2, 3], dtype=np.float32)
        first = fill(values)
        self.assertIs(first, fill(values.copy()))
        self.assertIsNot(first, fill(values.astype(np.int32)))
        self.assertIsNot(first, fill(values + 1))
        other = Vector(values[:2])
        self.assertIs(_kernels.fill_ndarray_matrix(None, other), other)
        raise RuntimeError("build error")
      self.assertIs(_kernels.fill_ndarray_matrix, original)

  @unittest.skipUnless(site.gs.__version__ == "1.7.0", "Genesis 1.7.0 only")
  def test_rebuild_cache_restores_prior_policy_on_failure(self):
    from genesis.utils import cache
    with patch.object(cache, "disable_owned_cache_release") as disable, \
         patch.object(cache, "enable_owned_cache_release") as enable, \
         patch.object(cache, "is_owned_cache_release_enabled", return_value=True) as enabled:
      for version, rebuilding in (("1.7.0", False), ("1.7.1", True)):
        with retain_rebuild_cache(version, rebuilding):
          disable.assert_not_called()
      with self.assertRaises(RuntimeError), retain_rebuild_cache("1.7.0", True):
        disable.assert_called_once_with()
        enable.assert_not_called()
        raise RuntimeError("failed build")
      enable.assert_called_once_with()
      enabled.return_value = False
      with retain_rebuild_cache("1.7.0", True):
        pass
      disable.assert_called_once_with()
      enable.assert_called_once_with()

  def test_reset_reuses_scene_and_invalidates_controls_and_camera_state(self):
    engine = self.engine()
    engine.loaded_fleet_version = 2
    engine.scene = Mock()
    engine.main_cam, engine.cab_cam, engine.lidar_cam = Mock(), Mock(), Mock()
    engine._build_scene = Mock()
    engine.machine_states["a"] = Mock()
    engine._last_targets["a"] = Mock()
    engine._last_pose = engine._main_pose = Mock()
    engine._next_frame["main"] = 10.
    engine.sim_time = 7.
    engine.request_reset()
    engine.get_main_jpg()
    with patch("builtins.print"):
      engine._reset_or_rebuild(2)
    engine.scene.reset.assert_called_once_with()
    engine._build_scene.assert_not_called()
    engine.main_cam.set_pose.assert_called_once_with(**site.MAIN_POSE)
    engine.cab_cam.set_pose.assert_called_once_with(**site.CAB_POSE)
    engine.lidar_cam.set_pose.assert_called_once_with(**site.LIDAR_POSE)
    self.assertFalse(engine.machine_states or engine._last_targets or engine._next_frame)
    self.assertIsNone(engine._last_pose)
    self.assertIsNone(engine._main_pose)
    self.assertFalse(engine.reset_requested or engine.rebuilding)
    self.assertEqual(engine.sim_time, 0.)
    self.assertIn("main", engine._requested_views)

  def test_reset_rebuilds_changed_fleet_or_failed_reset(self):
    engine = self.engine()
    engine.loaded_fleet_version = 3
    engine.scene = Mock()
    engine._build_scene = Mock()
    engine._reset_or_rebuild(4)
    engine.scene.reset.assert_not_called()
    engine._build_scene.assert_called_once_with()
    engine.scene.reset.side_effect = RuntimeError("reset failure")
    with patch("builtins.print"):
      engine._reset_or_rebuild(3)
    self.assertEqual(engine._build_scene.call_count, 2)

  def test_vehicle_snapshot_keeps_pose_and_horizontal_speed(self):
    entity = Mock()
    entity.get_pos.return_value = site.torch.tensor([[4., -2., 8.]], requires_grad=True)
    entity.get_quat.return_value = site.torch.tensor([0.5, -0.5, 0.5, -0.5])
    entity.get_vel.return_value = site.torch.tensor([-3., 4., 12.])
    pos, quat, speed = site._vehicle_snapshot(entity)
    self.assertEqual(pos.dtype, np.float64)
    self.assertEqual(quat.dtype, np.float64)
    np.testing.assert_array_equal(pos, [4, -2, 8])
    np.testing.assert_array_equal(quat, [0.5, -0.5, 0.5, -0.5])
    self.assertEqual(speed, 5)

  def test_host_pose_handles_offsets_fov_and_fallback(self):
    class Rasterizer:
      _offscreen = True
      _context = SimpleNamespace(split_envs=False, camera_frustum_shown=False, set_node_pose=Mock())
      _camera_nodes = {1: SimpleNamespace(camera=SimpleNamespace())}

      def update_camera(self, camera):
        self.fallback = camera

    renderer = Rasterizer()
    transform = np.eye(4)
    transform[0, 3] = 2**25 + 1
    camera = SimpleNamespace(uid=1, fov=60, model="pinhole", _is_batched=False, _batch_renderer=None,
                             _rasterizer=renderer, _transform=transform, _envs_offset=np.array([-2**25, 2, 3]))
    use_host_camera_poses(camera, "1.7.0")
    renderer.update_camera(camera)
    node, pose = renderer._context.set_node_pose.call_args.args
    self.assertEqual(pose.dtype, np.float32)
    np.testing.assert_array_equal(pose[:3, 3], [1, 2, 3])
    self.assertEqual(transform[0, 3], 2**25 + 1)
    self.assertAlmostEqual(node.camera.yfov, np.pi / 3)
    camera._is_batched = True
    renderer.update_camera(camera)
    self.assertIs(renderer.fallback, camera)

  def test_late_frame_does_not_drop_an_extra_period_or_replay_long_gaps(self):
    engine = self.engine()
    engine.main_cam = Mock()
    engine._render_main = Mock()
    with patch.object(site.time, "perf_counter") as clock:
      for now, count in [(1.0, 1), (1.052, 2), (1.072, 3), (1.073, 3),
                         (2.0, 4), (2.01, 4), (2.026, 5)]:
        clock.return_value = now
        engine.get_main_jpg()
        engine._update_cameras_and_render(0, None, None, None)
        self.assertEqual(engine._render_main.call_count, count)

  def test_particle_readback_combines_slices_only_within_a_frame(self):
    from genesis.vis.rasterizer_context import RasterizerContext
    torch = site.torch
    # Genesis cache keys include the identity of the rows selection.
    class Rows:
      rows = slice(None)
    nodes = SimpleNamespace(selection=Rows())
    for base in (torch.rand(16, 1, 3), torch.rand(16, 1) > 0.5):
      first, second = base.transpose(0, 1).split([9, 7], dim=1)
      cache = {}
      for view in (first, second):
        result = _read_particles(RasterizerContext, view, nodes, cache)
        np.testing.assert_array_equal(result, view.numpy())
      self.assertEqual(len(cache), 1)
      with patch("genesis.vis.rasterizer_context.tensor_to_array", return_value=base.transpose(0, 1).numpy()) as copy:
        _read_particles(RasterizerContext, first, nodes, {})
        copy.assert_called_once()
      for view in (first[:, ::2], first[:, :1]):
        ctx = Mock()
        _read_particles(ctx, view, nodes, {})
        self.assertIs(ctx._read.call_args.args[0], view)

  def test_particle_upload_matches_genesis_buffers_and_bounds(self):
    from genesis.ext.pyrender.jit_render import JITRenderer

    class Primitive:
      poses = None

    sand = Primitive()

    def renderer():
      return SimpleNamespace(
          _primitive_index={sand: 1}, n_instances=np.array([2, 512, 1]),
          instances_start=np.array([0, 2, 514, 515]), instances_pose=np.zeros((515, 4, 4), np.float32),
          is_instance_placed=np.zeros(3, bool), is_pose_changed=np.zeros(3, bool),
          instance_bounds=np.zeros((3, 2, 3), np.float32), _scene=Mock(),
          bounds_geom=np.tile(np.array([[-0.3, -0.7, -0.2], [0.12, 0.43, 0.4]], np.float32), (3, 1, 1)))

    pos = np.random.default_rng(42).normal(size=(512, 3)).astype(np.float32)
    active = np.ones(512, dtype=bool)
    hidden = np.array([2333333, 6666666, 5201314], np.float32)
    for stride in (0, 7, 1):
      if stride:
        active[::stride] = False
      poses = np.tile(np.eye(4, dtype=np.float32), (1, 512, 1, 1))
      poses[0, :, :3, 3] = np.where(active[:, None], pos, hidden)
      actual, expected = renderer(), renderer()
      JITRenderer.update_poses(expected, (sand,), poses)
      self.assertTrue(_update_particles(actual, sand, pos, active, hidden))
      np.testing.assert_array_equal(sand.poses, poses[0])
      for field in ("instances_pose", "instance_bounds", "is_pose_changed"):
        np.testing.assert_array_equal(getattr(actual, field), getattr(expected, field))
      actual._scene.bump_revision.assert_called_once_with()

    untouched = renderer()
    sand.poses = None
    active[:] = True
    self.assertFalse(_update_particles(untouched, Primitive(), pos, active, hidden))
    untouched.instances_start[2] -= 1
    self.assertFalse(_update_particles(untouched, sand, pos, active, hidden))
    untouched.instances_start[2] += 1
    untouched.is_instance_placed[1] = True
    self.assertFalse(_update_particles(untouched, sand, pos, active, hidden))
    untouched.is_instance_placed[1] = False
    self.assertFalse(_update_particles(untouched, sand, pos, active[:-1], hidden))
    pos[-1, 0] = np.nan
    self.assertFalse(_update_particles(untouched, sand, pos, active, hidden))
    self.assertIsNone(sand.poses)
    untouched._scene.bump_revision.assert_not_called()
    self.assertFalse(untouched.instances_pose.any())

  def test_destroy_scene_releases_renderer_once_before_dropping_references(self):
    engine = self.engine()
    scene = engine.scene = Mock()
    camera = engine.main_cam = engine.cab_cam = engine.lidar_cam = Mock()
    engine.entities["machine"] = Mock()
    engine._last_pose = (engine.entities["machine"], None, None)
    scene.destroy.side_effect = lambda: self.assertIs(engine.main_cam, camera)
    engine._destroy_scene()
    engine._destroy_scene()
    scene.destroy.assert_called_once_with()
    self.assertFalse(engine.entities)
    self.assertIsNone(engine._last_pose)
    self.assertIsNone(engine.scene)
    self.assertEqual((engine.main_cam, engine.cab_cam, engine.lidar_cam), (None, None, None))

  def test_monolithic_build_is_scoped_and_preserves_other_settings(self):
    @dataclass(frozen=True)
    class Config:
      prefer_decomposed_solver: int = 1
      requires_grad: bool = False
      enable_multiblock_island_factor: bool = False
      iterations: int = 50

    class Rigid:
      n_dofs = 26
      n_envs_ = 1

      def _build_config(self):
        self.rigid_config = Config(iterations=37)

    rigid = Rigid()
    scene = SimpleNamespace(sim=SimpleNamespace(rigid_solver=rigid), build=lambda: rigid._build_config())
    self.assertFalse(self.engine().monolithic)
    with self.assertRaises(RuntimeError):
      build_small_scene(scene, "1.8.0")
    with patch("builtins.print"):
      self.assertTrue(build_small_scene(scene, "1.7.0"))
      self.assertEqual(rigid.rigid_config, Config(prefer_decomposed_solver=0, iterations=37))
      self.assertNotIn("_build_config", vars(rigid))
      rigid.n_dofs = 40
      self.assertFalse(build_small_scene(scene, "1.7.0"))
      self.assertEqual(rigid.rigid_config, Config(iterations=37))
    scene.build = Mock(side_effect=RuntimeError("failed"))
    with self.assertRaises(RuntimeError):
      build_small_scene(scene, "1.7.0")
    self.assertNotIn("_build_config", vars(rigid))

  def test_step_latency_excludes_warmup_and_separates_idle_interval(self):
    with patch.object(site.gf, "FleetManager"):
      bench = Benchmark(2, "interactive", "scoop_sand")
    ticks = [0, 1, 1, 1, 1, 1.01, 1.01, 1.04, 1.04, 2, 2, 2.01, 2.01, 2.02, 2.02, 2.02]
    with patch.object(site.GenesisSiteEngine, "_update_cameras_and_render"), patch("builtins.print") as log, \
         patch("benchmark_site.time.perf_counter", side_effect=ticks):
      for i in range(20, 25):
        bench._update_cameras_and_render(i)
    self.assertIn("step_p50_ms=20.00 step_p95_ms=29.00 step_p99_ms=29.80 over_60Hz_pct=50.0",
                  log.call_args_list[0].args[0])
    self.assertIn("step_p95_ms=10.00 step_p99_ms=10.00 over_60Hz_pct=0.0", log.call_args_list[1].args[0])

  def test_soak_latency_resets_after_reporting(self):
    with patch.object(site.gf, "FleetManager"):
      bench = Benchmark(2, "interactive", "scoop_sand", seconds=61)
    ticks = [0, 1, 1, 1, 1, 61, 61, 61.5, 61.5, 62, 62, 62]
    with patch.object(site.GenesisSiteEngine, "_update_cameras_and_render"), patch("builtins.print") as log, \
         patch("benchmark_site.time.perf_counter", side_effect=ticks):
      for i in range(20, 23):
        bench._update_cameras_and_render(i)
    self.assertIn("step_p95_ms=60000.00", log.call_args_list[0].args[0])
    self.assertIn("step_p95_ms=500.00", log.call_args_list[1].args[0])
    self.assertTrue(bench._stop_event.is_set())

  def test_benchmark_disconnect_discards_pending_views_and_resets_counts(self):
    with patch.object(site.gf, "FleetManager"):
      bench = Benchmark(1, "interactive", "scoop_sand")
    with patch.object(site.GenesisSiteEngine, "_update_cameras_and_render"), patch("builtins.print"):
      bench._update_cameras_and_render(20)
      self.assertIn("cab", bench._requested_views)
      bench._publish("cab", lambda pixels: b"jpeg", None, {})
      self.assertEqual(bench._side_rates(0.5), "cab_fps=2.00 radar_fps=0.00")
      bench._update_cameras_and_render(21)
      self.assertFalse(bench._requested_views)
      self.assertEqual(bench.side_frames, {"cab": 0, "radar": 0})

  @unittest.skipUnless(site.gs.__version__ == "1.7.0", "Genesis 1.7.0 only")
  def test_jpeg_retains_numba_allocation_and_preserves_overlay(self):
    from numba import njit

    @njit
    def render(seed):
      rgba = np.arange(48 * 96 * 4, dtype=np.uint8).reshape(48, 96, 4)
      rgba[0, :, :] = seed
      return rgba[::-1, :, :3]

    pixels = render(17)
    expected = site._copy_frame(pixels)
    image = site._jpeg_source(pixels)
    self.assertIsInstance(image, site.Image.Image)
    self.assertEqual(image.mode, "RGBX")
    del pixels
    for i in range(8):
      render(i)
    for label in ("", "#1 SANY cab"):
      self.assertEqual(site._encode_jpeg(image, label, 78), site._encode_jpeg(expected, label, 78))

  def test_jpeg_copies_reusable_or_cropped_sources(self):
    rgba = np.arange(48 * 96 * 4, dtype=np.uint8).reshape(48, 96, 4)
    for pixels in (rgba[::-1, :, :3], rgba[::-1, :50, :3]):
      frame = site._jpeg_source(pixels)
      self.assertFalse(np.shares_memory(pixels, frame))
      np.testing.assert_array_equal(frame, pixels)

  def test_frame_copy_preserves_pixels_and_owns_storage(self):
    rgba = np.arange(5 * 7 * 4, dtype=np.uint8).reshape(5, 7, 4)
    for pixels in (rgba[::-1, :, :3], rgba[:, 1:5, :3], rgba[:, :, :3].copy(),
                   np.arange(35, dtype=np.float32).reshape(5, 7)):
      with self.subTest(strides=pixels.strides):
        frame = site._copy_frame(pixels)
        self.assertTrue(frame.flags.c_contiguous)
        self.assertFalse(np.shares_memory(frame, pixels))
        self.assertEqual(frame.dtype, pixels.dtype)
        np.testing.assert_array_equal(frame, pixels)

  def test_gl_info_preserves_binding_and_handles_failure(self):
    context = Mock()
    context.get_info.return_value = SimpleNamespace(_have_info=True, _have_context=True, vendor="local")
    platform = SimpleNamespace(_window=SimpleNamespace(context=context))
    info = SimpleNamespace(vendor="previous", remove_active_context=Mock())
    gl = SimpleNamespace(gl_info=SimpleNamespace(_gl_info=info), current_context=object())
    bind = Mock()
    _bind_with_context_info(platform, bind, gl)
    bind.assert_called_once_with(platform)
    self.assertEqual(info.vendor, "previous")
    gl.current_context = None
    bind.side_effect = RuntimeError("bind failed")
    with self.assertRaises(RuntimeError):
      _bind_with_context_info(platform, bind, gl)
    self.assertEqual(info.vendor, "local")
    self.assertFalse(info._have_context)
    info.remove_active_context.assert_called_once()

  def test_fixed_pose_still_renders_and_camera_controls_invalidate_it(self):
    engine = self.engine()
    engine.main_cam = Mock()
    engine.main_cam.render.return_value = (np.zeros((8, 8, 3)), None, None, None)
    engine._queue_image = Mock()
    for _ in range(2):
      engine._render_main(None, None)
    engine.main_cam.set_pose.assert_called_once()
    self.assertEqual(engine.main_cam.render.call_count, 2)
    engine.apply_camera({"d_az": 10})
    engine._render_main(None, None)
    self.assertEqual(engine.main_cam.set_pose.call_count, 2)
    engine.apply_camera({"follow": True})
    engine._render_main({}, (5, 0, 0))
    engine._render_main({}, (6, 0, 0))
    self.assertEqual(engine.main_cam.set_pose.call_count, 4)

  @unittest.skipUnless(site.gs.__version__ == "1.7.0", "Genesis 1.7.0 only")
  def test_solver_flags_restored(self):
    from genesis.engine.solvers import mpm_solver
    from genesis.engine.solvers.rigid.constraint import solver as constraint
    from genesis.engine.solvers.rigid.constraint import solver_breakdown as solver
    kernel = solver._kernel_solve_graph._primal
    before = kernel.use_graph
    fixed = [constraint.kernel_solve_init._primal, mpm_solver.kernel_transfer_particles_to_grid._primal]
    initial = [op.use_graph for op in fixed]
    self.assertFalse(self.engine(soil="full").step_graphs)
    self.assertTrue(self.engine(soil="interactive").step_graphs)
    self.assertFalse(self.engine(soil="interactive", step_graphs=False).step_graphs)
    with patch("genesis_compat.sys.platform", "win32"), patch("genesis_compat.dist_version", return_value="1.6.0"):
      with solver_compat("1.7.0", None, step_graphs=True) as active:
        self.assertFalse(active)
        self.assertEqual(kernel.use_graph, before)
      with solver_compat("1.7.0", (8, 9)) as active:
        self.assertFalse(active)
        self.assertEqual([op.use_graph for op in fixed], initial)
        self.assertFalse(kernel.use_graph)
      with patch("quadrants.lang.kernel._GRAPH_ENABLED", False):
        with solver_compat("1.7.0", (8, 9), step_graphs=True) as active:
          self.assertFalse(active)
          self.assertEqual([op.use_graph for op in fixed], initial)
      with patch("quadrants.lang.kernel._GRAPH_ENABLED", True):
        with self.assertRaises(RuntimeError), solver_compat("1.7.0", (8, 9), step_graphs=True) as active:
          self.assertTrue(active)
          self.assertTrue(all(op.use_graph for op in fixed))
          self.assertFalse(kernel.use_graph)
          raise RuntimeError("test solver failure")
      self.assertEqual(kernel.use_graph, before)
      self.assertEqual([op.use_graph for op in fixed], initial)

  def test_gl_arguments_release_references_and_use_current_context(self):
    import numba

    callback = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_int)

    class Wrapper:
      def __init__(self):
        self.gl_funcs = {"draw": callback(lambda x: x + 1)}

    first = _adapter(Wrapper)()
    second = _adapter(Wrapper)()
    self.assertIs(type(first.wrapper_instance), type(second.wrapper_instance))
    self.assertIsNot(first.wrapper_instance.draw, second.wrapper_instance.draw)

    @numba.njit(numba.int32(first.wrapper_type))
    def call(table):
      return table.draw(5)

    self.assertEqual(call(first.wrapper_instance), 6)
    refs = sys.getrefcount(first.wrapper_instance.draw)
    for _ in range(1000):
      self.assertEqual(call(first.wrapper_instance), 6)
    self.assertEqual(sys.getrefcount(first.wrapper_instance.draw), refs)

  def test_gl_resolves_exports_and_extension_addresses_for_each_context(self):
    prototype = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_int)
    exported = prototype(lambda x: x + 1)
    extension = prototype(lambda x: x + 2)
    platform = Mock()
    platform.ctypesloader.buildFunction.side_effect = [exported, AttributeError()]
    platform.PLATFORM.getExtensionProcedure.return_value = ctypes.cast(extension, ctypes.c_void_p).value
    functions = _load_gl_functions((("a", prototype), ("b", prototype)), platform)
    self.assertIs(functions["a"], exported)
    self.assertEqual(functions["b"](5), 7)
    platform.PLATFORM.getExtensionProcedure.assert_called_once_with(b"b")
    platform.ctypesloader.buildFunction.side_effect = AttributeError()
    platform.PLATFORM.getExtensionProcedure.return_value = None
    self.assertIsNone(_load_gl_functions((("b", prototype),), platform))

  def test_gl_adapter_falls_back_when_context_lacks_an_extension(self):
    prototype = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_int)
    calls = []

    class Wrapper:
      def __init__(self):
        calls.append(1)
        self.gl_funcs = {f"draw{i}": prototype(lambda x: x) for i in range(28)}

    factory = _adapter(Wrapper)
    with patch("genesis_compat.sys.platform", "win32"), patch("genesis_compat._load_gl_functions") as load:
      first = factory()
      load.return_value = {name: prototype(lambda x: x + 1) for name in first.gl_funcs}
      second = factory()
      self.assertEqual(len(calls), 1)
      self.assertEqual(second.wrapper_instance.draw0(5), 6)
      self.assertEqual(first.wrapper_instance.draw0(5), 5)
      load.return_value = None
      factory()
      self.assertEqual(len(calls), 2)

  def test_compiled_passes_reuse_signatures_but_not_gl_addresses(self):
    signature = "first"

    def factory():
      return SimpleNamespace(wrapper_type=signature, wrapper_instance=object())

    def compile_passes(renderer):
      renderer.gl = factory()
      for name in ("_forward_pass", "_shadow_mapping_pass", "_read_depth_buf",
                   "_read_color_buf", "_update_buffer_fn"):
        setattr(renderer, name, object())

    compile_mock = Mock(side_effect=compile_passes)
    initialize = _reuse_render_passes(compile_mock, factory)
    a, b, c = [SimpleNamespace(gl=None) for _ in range(3)]
    initialize(a)
    initialize(b)
    initialize(b)
    compile_mock.assert_called_once_with(a)
    self.assertIs(a._forward_pass, b._forward_pass)
    self.assertIsNot(a.gl.wrapper_instance, b.gl.wrapper_instance)
    signature = "second"
    initialize(c)
    self.assertIsNot(c._forward_pass, b._forward_pass)
    self.assertEqual(compile_mock.call_count, 2)

  @unittest.skipUnless(site.gs.__version__ == "1.7.0", "Genesis 1.7.0 only")
  def test_gl_factory_restored_after_failure(self):
    from genesis.ext.pyrender import jit_render
    original = jit_render.GLWrapper
    compile_passes = jit_render.JITRenderer.gen_func_ptr
    with render_compat("1.7.1"):
      self.assertIs(jit_render.GLWrapper, original)
    with self.assertRaises(RuntimeError), render_compat("1.7.0"):
      self.assertIsNot(jit_render.GLWrapper, original)
      self.assertIsNot(jit_render.JITRenderer.gen_func_ptr, compile_passes)
      raise RuntimeError("test renderer failure")
    self.assertIs(jit_render.GLWrapper, original)
    self.assertIs(jit_render.JITRenderer.gen_func_ptr, compile_passes)

  def engine(self, **options):
    with patch.object(site.gf, "FleetManager"):
      return site.GenesisSiteEngine(**options)

  def test_pd_targets_are_independent_and_reissued_after_reset(self):
    engine = self.engine()
    state = site.gf.MachineControlState()
    for iid in ("a", "b"):
      engine.entities[iid] = Mock()
      engine.dof_maps[iid] = {"drive_front_left": 1, "steer_actuator": 2}
      engine.asset_metas[iid] = Mock(actuators={
          "drive_front_left": Mock(kind="velocity", ctrl_lo=-1, ctrl_hi=1),
          "steer_actuator": Mock(kind="position", ctrl_lo=-1, ctrl_hi=1),
      })

    def drive(iid, speed, steer):
      engine._drive_machine({"instance_id": iid, "model_id": "komatsu_wa380"}, state, speed, steer)

    drive("a", 2, 0)
    drive("a", 3, 0)  # Same clamped speed.
    drive("b", 2, 0)
    drive("a", 3, 0.5)
    first = engine.entities["a"]
    first.control_dofs_velocity.assert_called_once_with([1], [1])
    engine.entities["b"].control_dofs_velocity.assert_called_once()
    self.assertEqual(first.control_dofs_position.call_count, 2)
    drive("a", 0, 0.5)
    first.control_dofs_velocity.assert_called_with([0], [1])
    engine._last_pose = (first, None, None)
    with patch.object(engine, "_flush_images", side_effect=InterruptedError):
      with self.assertRaises(InterruptedError):
        engine._build_scene()
    self.assertIsNone(engine._last_pose)
    drive("a", 0, 0.5)
    self.assertEqual(first.control_dofs_velocity.call_count, 3)
    self.assertEqual(first.control_dofs_position.call_count, 3)

  def test_position_delta_keeps_full_cache_and_skips_unchanged_axes(self):
    engine = self.engine()
    state = site.gf.MachineControlState()
    machine = {"instance_id": "a", "model_id": "komatsu_wa380"}
    engine.entities["a"] = ent = Mock()
    engine.dof_maps["a"] = {"steer_actuator": 8, "boom_actuator": 11, "bucket_actuator": 12}
    engine.asset_metas["a"] = Mock(actuators={
        name: Mock(kind="position", ctrl_lo=-1, ctrl_hi=1) for name in engine.dof_maps["a"]
    })
    with patch.object(site.gs, "__version__", "1.7.0"), patch.object(site.gs, "use_zerocopy", True):
      engine._drive_machine(machine, state, 0, 0)
      self.assertEqual(ent.control_dofs_position.call_args.args[1], [8, 11, 12])
      engine._drive_machine(machine, state, 0, 0.5)
      ent.control_dofs_position.assert_called_with(0.31, slice(8, 9))
      engine._drive_machine(machine, state, 0, 0.5)
      self.assertEqual(ent.control_dofs_position.call_count, 2)
      state.aux1_deg += 1
      engine._drive_machine(machine, state, 0, 0.5)
      self.assertEqual(ent.control_dofs_position.call_args.args[1], slice(11, 12))
      engine.show_gui = True
      engine._drive_machine(machine, state, 0, 0.5)
      self.assertEqual(ent.control_dofs_position.call_args.args[1], [8, 11, 12])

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
    with patch.object(site.time, "perf_counter", return_value=1.0) as clock:
      tick()
      engine._render_main.assert_not_called()
      engine.get_main_jpg()
      engine.get_main_jpg()
      tick()
      engine._render_main.assert_called_once()
      engine.get_main_jpg()
      clock.return_value = 1.024
      tick()
      engine._render_main.assert_called_once()
      clock.return_value = 1.025
      tick()
      self.assertEqual(engine._render_main.call_count, 2)
      engine.get_main_jpg()
      clock.return_value = 2.0
      busy = Future()
      engine._encoding["main"] = busy
      tick()
      self.assertEqual(engine._render_main.call_count, 2)
      busy.set_result(None)
      tick()
      self.assertEqual(engine._render_main.call_count, 3)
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
