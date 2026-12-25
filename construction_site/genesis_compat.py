"""Scoped workarounds for two independent memory issues in Genesis 1.7.0."""

from collections import namedtuple
from contextlib import ExitStack, contextmanager
from functools import lru_cache
from importlib.metadata import version as dist_version
import sys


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
