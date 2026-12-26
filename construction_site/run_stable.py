"""Windowless local release entry point for an on-demand Windows task."""
import os
from pathlib import Path
import sys


def main():
  root = Path(__file__).resolve().parent.parent
  # pythonw has no console streams. Capture startup and runtime diagnostics
  # before importing the renderer and its native dependencies.
  sys.stdout = (root / "out.log").open("a", encoding="utf-8", buffering=1)
  sys.stderr = (root / "err.log").open("a", encoding="utf-8", buffering=1)
  os.environ.update(SITE_HOST="127.0.0.1", SITE_UI_PORT="8181", SITE_API_PORT="8182")
  from genesis_site import main as serve
  serve()


if __name__ == "__main__":
  main()
