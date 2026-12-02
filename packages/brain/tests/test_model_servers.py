"""The brain's check that its model servers are up before it touches the robot."""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from gemma_bot.brain.gemma import require_servers, server_problem


def _server(code: int, body: dict):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(body).encode())

        def log_message(self, *a):
            pass

    srv = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_port}"


@pytest.fixture
def servers():
    made = []

    def make(code, body):
        srv, url = _server(code, body)
        made.append(srv)
        return url

    yield make
    for srv in made:
        srv.shutdown()
        srv.server_close()


def _closed_port_url():
    srv = HTTPServer(("127.0.0.1", 0), BaseHTTPRequestHandler)
    port = srv.server_port
    srv.server_close()
    return f"http://127.0.0.1:{port}"


def test_ready_server_passes(servers):
    url = servers(200, {"status": "ok"})
    assert server_problem(url) is None
    require_servers(url, url)  # no exit


def test_loading_server_is_reported(servers):
    # llama-server answers 503 while it loads the model
    assert server_problem(servers(503, {"error": {"message": "Loading model"}})) == "still loading its model"


def test_stopped_server_names_the_url_and_the_start_command(servers):
    up, down = servers(200, {"status": "ok"}), _closed_port_url()
    assert server_problem(down).startswith("not running")
    with pytest.raises(SystemExit) as e:
        require_servers(up, down)
    msg = str(e.value)
    assert down in msg and up not in msg
    assert "tools/start_models.sh" in msg
