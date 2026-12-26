"""Scoped solver and offscreen rendering adaptations for Genesis 1.7.0."""

from collections import namedtuple
from contextlib import ExitStack, contextmanager
from functools import lru_cache
from importlib.metadata import version as dist_version
import sys
import weakref

import numpy as np
from numba import njit


@njit
def _point_poses(pos, active, hidden):
  # Genesis draws an inactive particle at gu.nowhere(). Keep it in the
  # bounds calculation, just as for a regular instance at that location.
  poses = np.empty((len(pos), 4, 4), np.float32)
  limits = np.empty((2, 3), np.float32)
  for i in range(len(pos)):
    for axis in range(3):
      x = pos[i, axis] if active[i] else hidden[axis]
      if not np.isfinite(x):
        return None
      if i == 0:
        limits[0, axis] = limits[1, axis] = x
      else:
        limits[0, axis] = min(limits[0, axis], x)
        limits[1, axis] = max(limits[1, axis], x)
      for j in range(3):
        poses[i, axis, j] = axis == j
      poses[i, axis, 3] = x
      poses[i, 3, axis] = 0
    poses[i, 3, 3] = 1
  return poses, limits


@njit
def _transpose_poses(src, dst):
  # Fixed-size matrices allow the compiler to unroll the strided copy.
  for k in range(len(src)):
    for i in range(4):
      for j in range(4):
        dst[k, i, j] = src[k, j, i]


def _update_particles(jit, primitive, pos, active, hidden):
  if (pos.ndim != 2 or pos.shape[1] != 3 or len(pos) < 256 or pos.dtype != np.float32
      or active.shape != (len(pos),) or active.dtype != np.bool_
      or hidden.shape != (3,) or hidden.dtype != np.float32):
    return False
  idx = jit._primitive_index.get(primitive)
  if idx is None or jit.is_instance_placed[idx] or jit.n_instances[idx] != len(pos):
    return False
  start, end = jit.instances_start[idx:idx + 2]
  dst = jit.instances_pose[start:end]
  if dst.shape != (len(pos), 4, 4):
    return False
  result = _point_poses(pos, active, hidden)
  if result is None:
    return False
  poses, limits = result
  primitive.poses = poses
  # Match transform_box's float32 operation order even for asymmetric boxes.
  lo, hi = jit.bounds_geom[idx]
  centre = (lo + hi) * 0.5
  half = (hi - lo) * 0.5
  jit.instance_bounds[idx, 0] = (centre + limits[0]) - half
  jit.instance_bounds[idx, 1] = (centre + limits[1]) + half
  _transpose_poses(poses, dst)
  jit.is_pose_changed[idx] = True
  jit._scene.bump_revision()
  return True


def use_host_camera_poses(camera, version):
  """Keep the offscreen rasterizer's CPU camera matrices on the host."""
  if version != "1.7.0":
    return
  rasterizer = getattr(camera, "_rasterizer", None)
  if (rasterizer is None or not rasterizer._offscreen or rasterizer._context.split_envs
      or "update_camera" in vars(rasterizer)):
    return
  original = type(rasterizer).update_camera
  ref = weakref.ref(rasterizer)
  camera_type = type(camera)

  def update_camera(camera):
    renderer = ref()
    if (type(camera) is not camera_type or camera._is_batched or camera._batch_renderer is not None
        or camera.model == "fisheye" or renderer._context.camera_frustum_shown):
      return original(renderer, camera)
    # Camera.transform calls get_transform(), uploading this NumPy matrix
    # to the simulation device only to read it straight back for OpenGL.
    # Apply the world offset in float64 before casting, just as Genesis does.
    pose = camera._transform.copy()
    pose[:3, 3] += camera._envs_offset
    node = renderer._camera_nodes[camera.uid]
    node.camera.yfov = np.deg2rad(camera.fov)
    renderer._context.set_node_pose(node, pose.astype(np.float32))

  rasterizer.update_camera = update_camera


def _read_particles(ctx, tensor, nodes, arrays_host, dtype=None):
  # The two piles are slices of the same (particles, 1, ...) tensor.
  # Key Genesis's per-sync host cache on that whole array, then slice on
  # the CPU. Never reuse the host snapshot across simulation steps.
  base = getattr(tensor, "_base", None)
  if (base is not None and isinstance(nodes.selection.rows, slice) and nodes.selection.rows == slice(None)
      and tensor.ndim in (2, 3) and tensor.shape[0] == 1
      and base.shape[1:] == (1, *tensor.shape[2:]) and base.dtype == tensor.dtype
      and base.is_contiguous() and tensor.is_contiguous()
      and not tensor.is_neg() and not tensor.is_conj()
      and tensor.shape[1] < len(base) <= 4 * tensor.shape[1]):
    stride = base.stride(0)
    offset = tensor.storage_offset() - base.storage_offset()
    if stride and offset >= 0 and offset % stride == 0:
      first = offset // stride
      last = first + tensor.shape[1]
      if last <= len(base):
        full = ctx._read(base.transpose(0, 1), nodes, arrays_host, dtype=dtype)
        return full[:, first:last]
  return ctx._read(tensor, nodes, arrays_host, dtype=dtype)


def optimize_particle_upload(camera, version):
  if version != "1.7.0":
    return
  context = getattr(getattr(camera, "_rasterizer", None), "_context", None)
  if (getattr(context, "jit", None) is None or "_sync_shape_nodes" in vars(context)
      or "update_poses" in vars(context.jit)):
    return
  from genesis.engine.render_context import Points
  from genesis.utils.geom import nowhere

  ref = weakref.ref(context)
  original = type(context)._sync_shape_nodes
  hidden = nowhere()

  def sync(shape, nodes, arrays_host):
    ctx = ref()
    # Only existing sphere instances in a single rendered world. Leave
    # node creation, markers, pixel points and tetrahedra to Genesis.
    if (isinstance(shape, Points) and not nodes.is_marker and len(nodes.nodes) == 1
        and nodes.tets_mesh is None and shape.radius > 0 and shape.is_active is not None):
      pos = _read_particles(ctx, shape.pos, nodes, arrays_host)
      active = _read_particles(ctx, shape.is_active, nodes, arrays_host, dtype=np.bool_)
      if (len(pos) == len(active) == 1
          and _update_particles(ctx.jit, nodes.nodes[0].mesh.primitives[0], pos[0], active[0], hidden)):
        return
    return original(ctx, shape, nodes, arrays_host)

  context._sync_shape_nodes = sync


def build_small_scene(scene, version) -> bool:
  """Select Genesis's monolithic Newton iteration for a small, single world."""
  if version != "1.7.0":
    raise RuntimeError("--monolithic requires Genesis 1.7.0")
  rigid = scene.sim.rigid_solver
  original = rigid._build_config
  selected = False

  def configure():
    nonlocal selected
    original()
    config = rigid.rigid_config
    if (rigid.n_envs_ != 1 or rigid.n_dofs > 32 or config.requires_grad
        or config.enable_multiblock_island_factor):
      print("[GenesisSite] Outside monolithic test range, using Genesis default", flush=True)
      return
    # Config is immutable and keys compiled kernels. Install a new instance
    # before the solver allocates its data, keeping the native dispatcher.
    fields = {key: getattr(config, key) for key in type(config).__annotations__}
    fields["prefer_decomposed_solver"] = 0
    rigid.rigid_config = type(config)(**fields)
    selected = True
    print(f"[GenesisSite] Monolithic solver selected ({rigid.n_dofs} DOFs)", flush=True)

  if "_build_config" in vars(rigid):
    raise RuntimeError("Rigid solver already has a custom configuration hook")
  rigid._build_config = configure
  try:
    scene.build()
  finally:
    del rigid._build_config
  return selected


def _bind_with_context_info(platform, bind, gl):
  """Reuse this context's capabilities without skipping the actual WGL bind."""
  window = getattr(platform, "_window", None)
  context = getattr(window, "context", None)
  info = gl.gl_info._gl_info
  cached = context.get_info() if context is not None else None
  if gl.current_context is not None or not getattr(cached, "_have_info", False):
    return bind(platform)
  # Pyglet's default GLInfo is invalidated on every Genesis unbind. Its
  # per-context GLInfo already contains the extension list for this window.
  # Do not mark the context active until switch_to actually binds it.
  vars(info).update(vars(cached))
  info._have_context = False
  try:
    return bind(platform)
  except BaseException:
    info.remove_active_context()
    raise


def cache_gl_capabilities(camera, version):
  if sys.platform != "win32" or version != "1.7.0":
    return
  renderer = getattr(getattr(camera, "_rasterizer", None), "_renderer", None)
  platform = getattr(renderer, "_platform", None)
  if type(platform).__module__ != "genesis.ext.pyrender.platforms.pyglet_platform":
    return
  from pyglet import gl, version as pyglet_version
  if pyglet_version != "2.1.19" or "make_current" in vars(platform):
    return
  # Only change the offscreen renderer instance. Avoid a cycle that would
  # keep a previous window alive when a new fleet rebuilds the scene.
  ref = weakref.ref(platform)
  bind = type(platform).make_current
  platform.make_current = lambda: _bind_with_context_info(ref(), bind, gl)


@lru_cache(maxsize=8)
def _functions(names):
  # Reuse the type, never the actual functions: addresses belong to a GL context.
  return namedtuple("SiteGLFunctions", names)


def _load_gl_functions(prototypes, platform):
  """Resolve fresh addresses for the current context using the original ABI."""
  functions = {}
  for name, prototype in prototypes:
    try:
      fn = platform.ctypesloader.buildFunction(prototype, name, platform.PLATFORM.GL)
    except AttributeError:
      try:
        address = platform.PLATFORM.getExtensionProcedure(name.encode())
      except AttributeError:
        return None
      if not address:
        return None
      fn = prototype(address)
    functions[name] = fn
  return functions


def _adapter(original):
  import numba
  prototypes = None

  class SiteGLWrapper(original):
    def __init__(self):
      nonlocal prototypes
      resolved = None
      if prototypes is not None:
        from OpenGL.GL import platform
        resolved = _load_gl_functions(prototypes, platform)
      if resolved is None:
        super().__init__()
        # Genesis registers a new Numba type and 28 attribute wrappers on
        # each construction. Retain only ctypes prototypes when the full
        # Windows table is available. Let Genesis handle partial tables.
        if sys.platform == "win32" and len(self.gl_funcs) == 28:
          prototypes = tuple((name, type(fn)) for name, fn in self.gl_funcs.items())
      else:
        self.gl_funcs = resolved
      # In 1.7.0 unbox_glfunc imports the addresses ndarray via Numba's
      # runtime and leaves a native reference behind on every pass. Pass
      # the existing typed ctypes functions directly using Numba's built-in
      # named tuple conversion.
      functions = _functions(tuple(self.gl_funcs))(**self.gl_funcs)
      self.wrapper_type = numba.typeof(functions)
      self.wrapper_instance = functions

  return SiteGLWrapper


def _reuse_render_passes(compile_passes, factory):
  # These five Numba dispatchers receive the GL function table as their
  # last argument. Only the signatures and available functions are static.
  names = ("_forward_pass", "_shadow_mapping_pass", "_read_depth_buf",
           "_read_color_buf", "_update_buffer_fn")
  cached_type = passes = None

  def initialize(renderer):
    nonlocal cached_type, passes
    if renderer.gl is not None:
      return
    if passes is not None:
      # Always load addresses from the new context. Never keep its window,
      # renderer, buffers or GL function pointers in the pass cache.
      gl = factory()
      if gl.wrapper_type == cached_type:
        renderer.gl = gl
        for name, fn in zip(names, passes):
          setattr(renderer, name, fn)
        return
    compile_passes(renderer)
    cached_type = renderer.gl.wrapper_type
    passes = tuple(getattr(renderer, name) for name in names)

  return initialize


@contextmanager
def track_scene_arrays(version):
  """Track only arrays allocated while building this scene, without owning them."""
  created = weakref.WeakSet()
  if version != "1.7.0" or dist_version("quadrants") != "1.6.0":
    yield created
    return
  from quadrants.lang.impl import get_runtime
  arrays = get_runtime().ndarrays
  before = arrays.copy()
  try:
    yield created
  except BaseException:
    created.update(array for array in arrays if array not in before)
    release_scene_views(created)
    raise
  created.update(array for array in arrays if array not in before)


def release_scene_views(arrays):
  """Break Genesis's DLPack cache cycles left outside Simulator.destroy()."""
  if not arrays:
    return
  from genesis.utils.misc import _reset_ndarray_with_views
  for array in arrays:
    fields = vars(array)
    reset = fields.get("_reset")
    if getattr(reset, "func", None) is not _reset_ndarray_with_views:
      continue
    # Drop only the cached views and their self-bound reset hook. External
    # consumers still own valid storage until their last view is released.
    for key in ("_tc", "_T_tc", "_np", "_T_np", "_reset"):
      fields.pop(key, None)
  arrays.clear()


@contextmanager
def retain_rebuild_cache(version, rebuilding):
  """Bridge the gap between old and new owners, as Genesis InteractiveScene does."""
  if version != "1.7.0" or not rebuilding:
    yield
    return
  from genesis.utils import cache
  restore = cache.is_owned_cache_release_enabled()
  if restore:
    cache.disable_owned_cache_release()
  try:
    yield
  finally:
    if restore:
      cache.enable_owned_cache_release()


@contextmanager
def render_compat(version):
  """Scope the factory change to the lifetime of the singleton Genesis engine."""
  if version != "1.7.0":
    yield
    return
  from genesis.ext.pyrender import jit_render

  original = jit_render.GLWrapper
  factory = _adapter(original)
  compile_passes = jit_render.JITRenderer.gen_func_ptr
  initialize = _reuse_render_passes(compile_passes, factory)
  jit_render.GLWrapper = factory
  jit_render.JITRenderer.gen_func_ptr = initialize
  try:
    yield
  finally:
    if jit_render.JITRenderer.gen_func_ptr is initialize:
      jit_render.JITRenderer.gen_func_ptr = compile_passes
    if jit_render.GLWrapper is factory:
      jit_render.GLWrapper = original


@contextmanager
def _reuse_fill_vectors():
  """Keep a bounded set of host constants for Quadrants template dispatch."""
  from quadrants import _kernels
  from quadrants.lang.matrix import Vector

  original = _kernels.fill_ndarray_matrix

  @lru_cache(maxsize=16)
  def constant(dtype, data):
    return Vector(np.frombuffer(data, dtype=dtype).copy())

  def fill(ndarray, val):
    # Quadrants 1.6.0 specializes this kernel on vector identity. Never
    # retain a caller's mutable vector or a view into device storage.
    if type(val) is Vector and not val.is_host_access:
      values = val.to_numpy()
      if values.shape == (3,) and values.dtype in (np.float32, np.int32):
        val = constant(values.dtype, values.tobytes())
    return original(ndarray, val)

  _kernels.fill_ndarray_matrix = fill
  try:
    yield
  finally:
    if _kernels.fill_ndarray_matrix is fill:
      _kernels.fill_ndarray_matrix = original


@contextmanager
def solver_compat(version, capability, *, step_graphs=False):
  """Scope graph settings to the tested Windows stack and engine lifetime."""
  if (version != "1.7.0" or sys.platform != "win32" or capability != (8, 9)
      or dist_version("quadrants") != "1.6.0"):
    yield False
    return
  from genesis.engine.solvers.rigid.constraint import solver_breakdown
  from quadrants.lang.kernel import _GRAPH_ENABLED

  step_graphs = step_graphs and _GRAPH_ENABLED

  # Keep CUDA graphs for dynamics, collision detection and integration.
  # Quadrants still executes the same solver kernels and iteration limits.
  with ExitStack() as restore:
    restore.enter_context(_reuse_fill_vectors())
    for name in ("_kernel_solve_graph", "_kernel_solve_above_cap_graph",
                 "_kernel_solve_init_above_cap_graph"):
      kernel = getattr(getattr(solver_breakdown, name, None), "_primal", None)
      if getattr(kernel, "use_graph", False):
        restore.callback(setattr, kernel, "use_graph", kernel.use_graph)
        kernel.use_graph = False
    if step_graphs:
      from genesis.engine.couplers import legacy_coupler
      from genesis.engine.solvers import base_solver, mpm_solver
      from genesis.engine.solvers.rigid.abd import misc
      from genesis.engine.solvers.rigid.constraint import solver

      # Fixed launch sequences only. The decomposed solver's graph.do_while
      # kernels above remain disabled even when these graphs are enabled.
      for op in (solver.kernel_solve_init, solver._kernel_solve_monolith,
                 misc.kernel_flush_external_wrenches, base_solver.kernel_set_time,
                 mpm_solver.kernel_compute_F_tmp, mpm_solver.kernel_transfer_particles_to_grid,
                 legacy_coupler.kernel_mpm_grid_update, mpm_solver.kernel_integrate_particles,
                 mpm_solver.kernel_copy_next_to_state, mpm_solver.kernel_reset_dirty_cells):
        kernel = op._primal
        if not kernel.use_graph:
          restore.callback(setattr, kernel, "use_graph", kernel.use_graph)
          kernel.use_graph = True
    yield step_graphs
