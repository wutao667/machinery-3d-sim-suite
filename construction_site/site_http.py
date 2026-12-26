"""HTTP transport for the site. Does not initialize or import Genesis."""
import http.server
import json
import os
from pathlib import Path
import socketserver
import threading
import time
import urllib.parse

import genesis_fleet as gf

UI_HTML_PATH = Path(__file__).with_name("genesis_web_ui.html")
UI_PORT = int(os.environ.get("SITE_UI_PORT", "8081"))
API_PORT = int(os.environ.get("SITE_API_PORT", "8082"))
BIND_HOST = os.environ.get("SITE_HOST", "127.0.0.1")

def start_http_servers(engine, host=BIND_HOST, ui_port=UI_PORT, api_port=API_PORT) -> tuple[socketserver.ThreadingTCPServer, socketserver.ThreadingTCPServer]:
  """Start Port 8081 (Web UI + Main Stream) and Port 8082 (Fleet Bridge + Cab/Radar API)."""

  def wake_on_request(handler):
    return engine._client_request()(handler) if engine.idle_timeout else handler

  class BaseHandler(http.server.BaseHTTPRequestHandler):
    def log_message(self, format, *args) -> None:
      pass

    def _cors(self) -> None:
      self.send_header("Access-Control-Allow-Origin", "*")
      self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
      self.send_header("Access-Control-Allow-Headers", "Content-Type")

    def _send_json(self, obj: dict, code: int = 200) -> None:
      body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
      self.send_response(code)
      self.send_header("Content-Type", "application/json; charset=utf-8")
      self.send_header("Content-Length", str(len(body)))
      self.send_header("Cache-Control", "no-store")
      self._cors()
      self.end_headers()
      self.wfile.write(body)

    def _read_json(self) -> dict:
      length = int(self.headers.get("Content-Length", "0"))
      if length <= 0:
        return {}
      return json.loads(self.rfile.read(length).decode("utf-8"))

    def _stream_mjpeg(self, frame_fn, interval: float | None = None) -> None:
      self.send_response(200)
      self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
      self.send_header("Cache-Control", "no-cache, no-store, must-revalidate")
      self._cors()
      self.end_headers()
      previous = None
      last_sent = 0.0
      try:
        while not engine._stop_event.is_set():
          jpg = frame_fn(previous) if interval is None else frame_fn()
          now = time.monotonic()
          # Each render publishes a new bytes object. Keep a slow heartbeat
          # for disconnected-client detection during long scene rebuilds.
          if interval is not None and jpg is previous and now - last_sent < 2.0:
            time.sleep(interval)
            continue
          previous, last_sent = jpg, now
          self.wfile.write(
              b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
              + str(len(jpg)).encode()
              + b"\r\n\r\n"
              + jpg
              + b"\r\n"
          )
          self.wfile.flush()
          if interval is not None:
            time.sleep(interval)
      except (BrokenPipeError, ConnectionResetError, OSError):
        pass

    def do_GET(self) -> None:
      if urllib.parse.urlparse(self.path).path == "/healthz":
        health = engine.get_health()
        self._send_json(health, code=200 if health["ready"] else 503)
        return
      self._get()

    def do_OPTIONS(self) -> None:
      self.send_response(204)
      self._cors()
      self.end_headers()

  class UIHandler(BaseHandler):
    @wake_on_request
    def _get(self) -> None:
      parsed = urllib.parse.urlparse(self.path)
      if parsed.path in ("/", "/index.html"):
        html = UI_HTML_PATH.read_bytes().replace(b"__SITE_API_PORT__", str(api_srv.server_address[1]).encode())
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(html)))
        self.send_header("Cache-Control", "no-store")
        self._cors()
        self.end_headers()
        self.wfile.write(html)
        return
      if parsed.path == "/main.mjpg":
        self._stream_mjpeg(engine.get_main_jpg)
        return
      if parsed.path == "/api/telemetry":
        self._send_json(engine.get_telemetry())
        return
      self.send_error(404)

    @wake_on_request
    def do_POST(self) -> None:
      parsed = urllib.parse.urlparse(self.path)
      try:
        data = self._read_json()
        if parsed.path == "/api/command":
          engine.apply_command(data)
          self._send_json({"ok": True})
          return
        if parsed.path == "/api/camera":
          engine.apply_camera(data)
          self._send_json({"ok": True})
          return
      except Exception as exc:
        self._send_json({"ok": False, "error": str(exc)}, code=400)
        return
      self.send_error(404)

  class APIHandler(BaseHandler):
    @wake_on_request
    def _get(self) -> None:
      parsed = urllib.parse.urlparse(self.path)
      qs = urllib.parse.parse_qs(parsed.query)
      if parsed.path == "/api/catalog":
        self._send_json(gf.load_catalog())
        return
      if parsed.path == "/api/fleet":
        self._send_json(engine.fleet.get_state())
        return
      if parsed.path == "/api/telemetry":
        self._send_json(engine.get_telemetry())
        return
      if parsed.path == "/keys":
        self._send_json(engine.get_keys())
        return
      if parsed.path == "/stream.mjpg":
        cam = qs.get("cam", ["cab"])[0]
        self._stream_mjpeg(lambda: engine.get_cab_jpg(cam), interval=0.08)
        return
      if parsed.path == "/radar.mjpg":
        view = qs.get("view", ["dual"])[0]
        self._stream_mjpeg(lambda: engine.get_radar_jpg(view), interval=0.10)
        return
      self.send_error(404)

    @wake_on_request
    def do_POST(self) -> None:
      parsed = urllib.parse.urlparse(self.path)
      try:
        data = self._read_json()
        if parsed.path == "/keys":
          engine.set_keys(data)
          self._send_json({"ok": True})
          return
        if parsed.path == "/api/fleet/enter":
          state = engine.fleet.enter_with(str(data.get("model_id", "")))
          self._send_json({"ok": True, "fleet": state})
          return
        if parsed.path == "/api/fleet/add":
          state = engine.fleet.add_machine(str(data.get("model_id", "")))
          self._send_json({"ok": True, "fleet": state})
          return
        if parsed.path == "/api/fleet/remove":
          state = engine.fleet.remove_machine(str(data.get("instance_id", "")))
          self._send_json({"ok": True, "fleet": state})
          return
        if parsed.path == "/api/fleet/select":
          state = engine.fleet.select_machine(int(data.get("index", 0)))
          self._send_json({"ok": True, "fleet": state})
          return
        if parsed.path == "/api/fleet/reset":
          engine.request_reset()
          self._send_json({"ok": True})
          return
      except Exception as exc:
        self._send_json({"ok": False, "error": str(exc)}, code=400)
        return
      self.send_error(404)

  ui_srv = socketserver.ThreadingTCPServer((host, ui_port), UIHandler)
  try:
    api_srv = socketserver.ThreadingTCPServer((host, api_port), APIHandler)
  except Exception:
    ui_srv.server_close()
    raise
  for server, name in ((ui_srv, "GenesisUIServer"), (api_srv, "GenesisAPIServer")):
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True, name=name).start()
    print(f"[GenesisSite] {name} http://{host}:{server.server_address[1]}/", flush=True)
  return ui_srv, api_srv
