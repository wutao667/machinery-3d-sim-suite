"""Scoped solver and offscreen rendering adaptations for Genesis 1.7.0."""

from collections import namedtuple
from contextlib import ExitStack, contextmanager
from functools import lru_cache
from importlib.metadata import version as dist_version
import sys
import weakref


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


def _adapter(original):
  import numba

  class SiteGLWrapper(original):
    def __init__(self):
      super().__init__()
      # In 1.7.0 unbox_glfunc imports the addresses ndarray via Numba's
      # runtime and leaves a native reference behind on every pass. Pass
      # the existing typed ctypes functions directly using Numba's built-in
      # named tuple conversion. Keep Genesis's platform-specific loader.
      functions = _functions(tuple(self.gl_funcs))(**self.gl_funcs)
      self.wrapper_type = numba.typeof(functions)
      self.wrapper_instance = functions

  return SiteGLWrapper


@contextmanager
def render_compat(version):
  """Scope the factory change to the lifetime of the singleton Genesis engine."""
  if version != "1.7.0":
    yield
    return
  from genesis.ext.pyrender import jit_render

  original = jit_render.GLWrapper
  factory = _adapter(original)
  jit_render.GLWrapper = factory
  try:
    yield
  finally:
    if jit_render.GLWrapper is factory:
      jit_render.GLWrapper = original


@contextmanager
def solver_compat(version, capability):
  """Avoid graph replay growth in the constraint loop on the tested Windows stack."""
  if (version != "1.7.0" or sys.platform != "win32" or capability != (8, 9)
      or dist_version("quadrants") != "1.6.0"):
    yield
    return
  from genesis.engine.solvers.rigid.constraint import solver_breakdown

  # Keep CUDA graphs for dynamics, collision detection and integration.
  # Quadrants still executes the same solver kernels and iteration limits.
  with ExitStack() as restore:
    for name in ("_kernel_solve_graph", "_kernel_solve_above_cap_graph",
                 "_kernel_solve_init_above_cap_graph"):
      kernel = getattr(getattr(solver_breakdown, name, None), "_primal", None)
      if getattr(kernel, "use_graph", False):
        restore.callback(setattr, kernel, "use_graph", kernel.use_graph)
        kernel.use_graph = False
    yield
