"""Transport contracts exercised with two real sockets and no GPU."""
from contextlib import ExitStack
import json
import socket
import unittest
from unittest.mock import Mock
from urllib.request import urlopen

from site_http import start_http_servers


class TransportTests(unittest.TestCase):
  def test_ports_and_commands_are_isolated(self):
    with ExitStack() as stack:
      engines = [Mock(idle_timeout=0), Mock(idle_timeout=0)]
      for engine in engines:
        ui, api = start_http_servers(engine, "127.0.0.1", 0, 0)
        for server in (ui, api):
          stack.callback(server.server_close)
          stack.callback(server.shutdown)
        origin = f"http://127.0.0.1:{ui.server_address[1]}"
        with urlopen(origin, timeout=3) as response:
          html = response.read().decode()
        address = f"http://127.0.0.1:{api.server_address[1]}"
        self.assertIn(address, html)
        self.assertNotIn("__SITE_API_PORT__", html)
        with urlopen(address + "/keys", b'{"w":true}', timeout=3) as response:
          self.assertTrue(json.load(response)["ok"])
        engine.set_keys.assert_called_once_with({"w": True})
      engines[0].set_keys.assert_called_once()

  def test_second_bind_failure_releases_ui(self):
    with socket.socket() as occupied, socket.socket() as probe:
      occupied.bind(("127.0.0.1", 0))
      probe.bind(("127.0.0.1", 0))
      port = probe.getsockname()[1]
      probe.close()
      with self.assertRaises(OSError):
        start_http_servers(Mock(idle_timeout=0), "127.0.0.1", port, occupied.getsockname()[1])
      with socket.socket() as retry:
        retry.bind(("127.0.0.1", port))
