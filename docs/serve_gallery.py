"""Lightweight local HTTP server for the 3D Machinery Asset Library Gallery (port 8090)."""

from __future__ import annotations

import functools
import http.server
import pathlib
import socketserver

PORT = 8090
ROOT = pathlib.Path(__file__).resolve().parent


class QuietHandler(http.server.SimpleHTTPRequestHandler):
  def end_headers(self) -> None:
    self.send_header("Cache-Control", "no-store")
    super().end_headers()

  def log_message(self, format, *args) -> None:
    pass


def main() -> None:
  handler = functools.partial(QuietHandler, directory=str(ROOT))
  socketserver.TCPServer.allow_reuse_address = True
  with socketserver.ThreadingTCPServer(("127.0.0.1", PORT), handler) as httpd:
    print(f"Machinery 3D Gallery serving at http://127.0.0.1:{PORT}/")
    httpd.serve_forever()


if __name__ == "__main__":
  main()
