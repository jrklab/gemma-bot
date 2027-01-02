"""The setup page's checks, without a robot, a camera, a model or the internet."""

import hashlib
import shutil
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest
from fastapi.testclient import TestClient
from feetech_fakes import FakeServos, make_bus

from gemma_bot.feetech import FeetechBus, Motor, MotorNormMode
from gemma_bot.setup import arm, cameras, computer, models, server
from gemma_bot.setup.store import Store

LISTENERS = models._listeners  # the real one, which nothing_served replaces

# --- the computer ---

MAC = {"system": "Darwin", "machine": "arm64", "memory_gib": 32.0, "gpu_gib": 0.0, "disk_free_gib": 100.0, "llama_server": "/x"}


@pytest.mark.parametrize("change, models_, stopped", [
    ({}, "both", False),
    ({"memory_gib": 16.0}, "small", False),
    ({"memory_gib": 8.0}, None, True),
    ({"machine": "x86_64"}, None, True),
    ({"llama_server": None}, "both", True),
    ({"system": "Linux", "machine": "x86_64", "memory_gib": 15.0}, "small", False),  # a "16 GB" laptop
    ({"system": "Linux", "machine": "x86_64", "memory_gib": 64.0}, "small", False),  # no GPU: both would crawl
    ({"system": "Linux", "machine": "x86_64", "gpu_gib": 32.0}, "both", False),
    ({"system": "Windows"}, None, True),
])
def test_what_fits_a_computer(change, models_, stopped):
    v = computer.judge({**MAC, **change})
    assert v["models"] == models_ and bool(v["problems"]) == stopped


# --- the models' files ---

DATA = bytes(range(256)) * 20_000  # 5 MB


@pytest.fixture
def hub(monkeypatch):
    """A Hugging Face that serves DATA, in ranges, cutting each answer after `cut` bytes."""
    class Handler(BaseHTTPRequestHandler):
        cut, ranges = None, []

        def do_GET(self):
            rng = self.headers.get("Range")
            Handler.ranges.append(rng)
            body = DATA[int(rng[6:-1]) if rng else 0:]
            self.send_response(206 if rng else 200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body[: Handler.cut])

        def log_message(self, *a):
            pass

    srv = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    monkeypatch.setattr(models, "HUB", f"http://127.0.0.1:{srv.server_port}")
    yield Handler
    srv.shutdown()
    srv.server_close()


def _file(sha=None, size=len(DATA)):
    return models.ModelFile("m.gguf", "o/r", "c0", "m.gguf", size, sha or hashlib.sha256(DATA).hexdigest())


def _fetch(f, folder, stop=None):
    models.fetch(f, folder, lambda *a: None, stop or threading.Event(), wait=lambda s: None)


def test_a_cut_download_resumes_until_whole(hub, tmp_path):
    hub.cut, hub.ranges = 2_000_000, []
    _fetch(_file(), tmp_path)
    assert (tmp_path / "m.gguf").read_bytes() == DATA and not (tmp_path / "m.gguf.part").exists()
    assert hub.ranges[0] is None and all(r.startswith("bytes=") for r in hub.ranges[1:]) and len(hub.ranges) == 3


def test_a_wrong_file_never_gets_the_name(hub, tmp_path):
    hub.cut = None
    with pytest.raises(models.DownloadError, match="damaged"):
        _fetch(_file(sha="0" * 64), tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_a_users_own_file_is_never_replaced(hub, tmp_path):
    (tmp_path / "m.gguf").write_bytes(b"theirs")
    with pytest.raises(models.DownloadError, match="Move it"):
        _fetch(_file(), tmp_path)
    assert (tmp_path / "m.gguf").read_bytes() == b"theirs"


def test_a_dead_connection_gives_up(monkeypatch, tmp_path):
    monkeypatch.setattr(models, "HUB", "http://127.0.0.1:9")
    with pytest.raises(models.DownloadError, match="internet"):
        _fetch(_file(), tmp_path)


def test_pause_keeps_what_came(hub, tmp_path):
    hub.cut = None
    stop = threading.Event()
    with pytest.raises(models.Stopped):
        models.fetch(_file(), tmp_path, lambda *a: stop.set(), stop)
    assert 0 < (tmp_path / "m.gguf.part").stat().st_size < len(DATA)


def test_the_files_are_the_ones_start_models_opens():
    script = (server.paths.ROOT / "tools" / "start_models.sh").read_text()
    assert all(f.name in script for f in models.files("both"))
    assert all(f"{alias} {url.rsplit(':', 1)[1]} " in script for url, alias in models.ALIAS.items())
    assert set(models.files("small")) < set(models.files("both"))


# --- the model servers ---

def _script(tmp_path, body):
    f = tmp_path / "start.sh"
    f.write_text("#!/usr/bin/env bash\n" + body)
    f.chmod(0o755)
    return f


@pytest.fixture(autouse=True)
def nothing_served(monkeypatch):
    """Not this computer's own model servers, whatever runs here."""
    monkeypatch.setattr(models, "served", lambda url: None)
    monkeypatch.setattr(models, "_listeners", lambda port: [])


def test_another_model_on_gemmas_port_is_named_and_left_alone(tmp_path, monkeypatch):
    s = models.Servers(lambda *a: pytest.fail("passed"), _script(tmp_path, f"touch {tmp_path}/started"), tmp_path / "log")
    monkeypatch.setattr(models, "served", lambda url: "qwen3-4b" if url.endswith("8081") else "gemma4-e2b")
    monkeypatch.setattr(models, "_listeners", lambda port: [(port, "llama-server")])
    monkeypatch.setattr(models, "server_problem", lambda *a, **k: None)
    s.start("both")
    assert _wait(s)["state"] == "failed" and "qwen3-4b (port 8081)" in s.status["error"]
    assert not (tmp_path / "started").exists()
    assert models.in_the_way("small") == []


def _listening(ignore_term=False):
    """Another program, listening on a port of its own."""
    code = ("import signal,socket,time;" + ("signal.signal(signal.SIGTERM, signal.SIG_IGN);" if ignore_term else "")
            + "s=socket.create_server(('127.0.0.1',0));print(s.getsockname()[1],flush=True);time.sleep(60)")
    p = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True)
    return p, int(p.stdout.readline())


@pytest.mark.skipif(not shutil.which("lsof"), reason="lsof finds who has a port")
def test_what_is_in_the_way_is_stopped_when_agreed(monkeypatch):
    monkeypatch.setattr(models, "_listeners", LISTENERS)
    p, port = _listening()
    stubborn, port2 = _listening(ignore_term=True)
    try:
        url = f"http://127.0.0.1:{port}"
        monkeypatch.setattr(models, "URLS", {"small": (url,)})
        monkeypatch.setattr(models, "ALIAS", {url: "gemma4-e2b"})
        others = models.in_the_way("small")
        assert [(o["pid"], o["port"]) for o in others] == [(p.pid, port)]
        assert models.stop_others(others) is None and p.wait(5) is not None
        assert "didn't stop" in models.stop_others([{"pid": stubborn.pid, "name": "x", "port": port2}], wait_s=0.5)
    finally:
        for q in (p, stubborn):
            q.kill()
            q.wait()


def test_only_what_the_button_named_is_stopped(page, monkeypatch):
    ctx, c = page
    ctx.store.answer(models="small")
    ctx.store.passes("models", "x")
    started = []
    monkeypatch.setattr(ctx.servers, "start", lambda choice, stop: started.append(stop))
    other = [{"pid": 42, "name": "qwen3-4b", "port": 8082}]
    monkeypatch.setattr(models, "in_the_way", lambda choice: other)
    assert c.get("/api/gemma/others").json() == {"others": other}
    assert c.post("/api/gemma/start", json={}).status_code == 409 and not started
    assert c.post("/api/gemma/start", json={"stop": [42]}).status_code == 200 and started == [other]


def _wait(servers):
    servers.thread.join(20)
    return servers.status


def test_servers_already_up_are_used_and_left_running(tmp_path, monkeypatch):
    ready = []
    s = models.Servers(lambda *a: ready.append(a), _script(tmp_path, "touch started; sleep 60"), tmp_path / "log")
    monkeypatch.setattr(models, "server_problem", lambda *a, **k: None)
    monkeypatch.setattr(models, "ask_colour", lambda url: ("Red", 0.4))
    s.start("both")
    assert _wait(s)["state"] == "ready" and not s.status["ours"] and s.proc is None and ready


def test_our_servers_start_and_stop(tmp_path, monkeypatch):
    up = tmp_path / "up"
    s = models.Servers(lambda *a: None, _script(tmp_path, f"trap 'rm {up}; exit 0' TERM; echo $1 > {up}; while :; do sleep 0.1; done"), tmp_path / "log")
    monkeypatch.setattr(models, "server_problem", lambda *a, **k: None if up.exists() else "not running")
    monkeypatch.setattr(models, "ask_colour", lambda url: ("red.", 0.4))
    s.start("small")
    assert _wait(s)["state"] == "ready" and s.ours and up.read_text().strip() == "--small"
    s.stop()
    assert not up.exists() and not s.ours


def test_servers_that_dont_start_say_why(tmp_path, monkeypatch):
    s = models.Servers(lambda *a: None, _script(tmp_path, "echo missing model file; exit 1"), tmp_path / "log")
    monkeypatch.setattr(models, "server_problem", lambda *a, **k: "not running")
    s.start("both")
    assert _wait(s)["state"] == "failed" and "missing model file" in s.status["log"]


def test_a_model_that_cant_see_fails(tmp_path, monkeypatch):
    s = models.Servers(lambda *a: pytest.fail("passed"), _script(tmp_path, ""), tmp_path / "log")
    monkeypatch.setattr(models, "server_problem", lambda *a, **k: None)
    monkeypatch.setattr(models, "ask_colour", lambda url: ("Blue", 0.4))
    s.start("small")
    assert _wait(s)["state"] == "failed"


# --- the motors ---

POS, VOLT, LIMIT = 56, 62, 14


def _motors(ids=range(1, 7), volts=74, limit=80, monkeypatch=None):
    servos = FakeServos(list(ids))
    for i in ids:
        servos.set(i, POS, 2, 2000)
        servos.set(i, VOLT, 1, volts)
        servos.set(i, LIMIT, 1, limit)
    passed = []
    monkeypatch.setattr(arm, "refuse_if_busy", lambda port: None)
    m = arm.Motors(passed.append, lambda port: make_bus(FeetechBus, servos, {
        name: Motor(i, "sts3215", MotorNormMode.DEGREES) for i, (name, _) in arm.JOINTS.items()}))
    m.open("/dev/fake")
    return m, servos, passed


def test_six_motors_pass_once_each_is_turned_in_order(monkeypatch):
    m, servos, passed = _motors(monkeypatch=monkeypatch)
    for i in range(1, 7):
        r = m.read()
        assert r["turn"] == i and not r["done"] and not passed
        servos.set(i, POS, 2, 2000 + 200)  # 17.6 degrees
    assert m.read()["done"]
    m.read()
    assert len(passed) == 1
    m.close()
    assert {k[0] for k in servos.log} & {"write", "sync_write"} == set()  # read only, to the end


def test_a_turn_across_the_encoders_zero_is_a_small_turn():
    assert arm._turned(4090, 10) == pytest.approx(16 * 360 / 4096)


def test_swapped_ids_are_caught(monkeypatch):
    m, servos, passed = _motors(monkeypatch=monkeypatch)
    m.read()
    servos.set(3, POS, 2, 2300)  # asked for 1, 3 turned
    r = m.read()
    assert "Motor 3 turned, not motor 1" in r["wrong"] and r["turn"] == 1 and not passed


def test_missing_motors_say_where_to_look(monkeypatch):
    m, _, _ = _motors(ids=(1, 2, 3), monkeypatch=monkeypatch)
    r = m.read()
    assert r["found"] == 3 and "cable going into motor 4" in r["hint"] and r["turn"] is None
    m, _, _ = _motors(ids=(1, 2, 3, 4, 5, 9), monkeypatch=monkeypatch)
    assert "ID 9 answered" in m.read()["hint"]
    m, _, _ = _motors(ids=(), monkeypatch=monkeypatch)
    assert "power supply" in m.read()["hint"]


def test_low_and_high_voltage_are_said(monkeypatch):
    m, _, _ = _motors(volts=60, monkeypatch=monkeypatch)
    assert "only 6.0 V" in m.read()["hint"]
    m, servos, passed = _motors(volts=120, monkeypatch=monkeypatch)
    for i in range(1, 7):  # turned or not, a supply that burns them stops the check
        r = m.read()
        servos.set(i, POS, 2, 2300)
    assert "Unplug the arm's power now" in r["danger"] and r["turn"] is None and not passed
    m, _, _ = _motors(volts=121, limit=140, monkeypatch=monkeypatch)
    r = m.read()
    assert r["danger"] is None and r["hint"] is None and r["turn"] == 1


@pytest.mark.parametrize("limits, volts, version, danger, warn", [
    ([80] * 6, 7.3, "7.4", None, None),  # the owner's arm, as read
    ([140] * 6, 12.1, "12", None, None),
    ([80] * 6, 12.0, "7.4", "burn", None),
    ([80] * 6, 5.0, "7.4", None, "only 5.0 V"),
    ([140] * 6, 7.4, "12", None, "Use a 12 V supply"),  # the safe way to find out
    ([140] * 6, 14.5, "12", "Unplug", None),
    ([80] + [140] * 5, 7.4, None, "mixes", None),
    ([80] + [140] * 5, 12.0, None, "burn", None),  # the worst is said first
    ([255] * 6, 7.4, None, None, "don't say"),
])
def test_the_arms_version_and_its_supply(limits, volts, version, danger, warn):
    r = arm.supply(limits, [volts] * len(limits))
    assert r["version"] == version
    for said, want in ((r["danger"], danger), (r["warn"], warn)):
        assert (said is None) if want is None else want in said


def test_the_port_is_asked_which_arm_it_has(monkeypatch):
    m, servos, _ = _motors(volts=121, limit=140, monkeypatch=monkeypatch)
    assert arm.identify("/dev/fake", m.make_bus)["version"] == "12"
    assert {k[0] for k in servos.log} & {"write", "sync_write"} == set()
    m, _, _ = _motors(ids=(), monkeypatch=monkeypatch)
    with pytest.raises(arm.ArmError, match="No motor answers"):
        arm.identify("/dev/fake", m.make_bus)


def test_the_port_is_let_go_when_the_page_stops_asking(monkeypatch):
    now = [0.0]
    monkeypatch.setattr(arm.time, "sleep", lambda s: now.__setitem__(0, now[0] + 10))
    m = arm.Motors(lambda r: None, lambda port: make_bus(FeetechBus, FakeServos([1]), {"arm_shoulder_pan": Motor(1, "sts3215", MotorNormMode.DEGREES)}),
                   clock=lambda: now[0])
    monkeypatch.setattr(arm, "refuse_if_busy", lambda port: None)
    m.open("/dev/fake")
    for t in threading.enumerate():
        if t is not threading.current_thread() and "_let_go_when_idle" in t.name:
            t.join(5)
    assert m.bus is None


def test_the_motor_check_refuses_beside_the_executor(monkeypatch):
    monkeypatch.setattr(arm, "executor_running", lambda: True)
    with pytest.raises(arm.ArmError, match="port 8000"):
        arm.Motors(lambda r: None).open("/dev/fake")


# --- the page ---

@pytest.fixture
def page(tmp_path, monkeypatch):
    monkeypatch.setattr(computer, "facts", lambda folder: dict(MAC))
    ctx = server.App(Store(tmp_path / "setup.json"), tmp_path / "models")
    client = TestClient(server.make_app(ctx, {"127.0.0.1:8100"}), base_url="http://127.0.0.1:8100")
    client.headers["X-Setup-Token"] = ctx.token
    return ctx, client


def test_only_the_page_itself_can_command(page):
    ctx, c = page
    assert ctx.token in c.get("/").text
    assert c.post("/api/models/pause", headers={"X-Setup-Token": "guess"}).status_code == 403
    assert c.get("/", headers={"Host": "evil.example:8100"}).status_code == 403  # a name pointed at 127.0.0.1


def test_answers_last_between_visits(page, tmp_path):
    _, c = page
    assert c.post("/api/computer/choose", json={"value": "small"}).status_code == 200
    again = Store(tmp_path / "setup.json")
    assert again.answers["models"] == "small" and "computer" in again.passed


def test_changing_the_models_asks_for_their_files_again(page):
    ctx, c = page
    c.post("/api/computer/choose", json={"value": "small"})
    ctx.store.passes("models", "x")
    c.post("/api/computer/choose", json={"value": "small"})
    assert "models" in ctx.store.passed
    c.post("/api/computer/choose", json={"value": "both"})
    assert "models" not in ctx.store.passed


def test_a_sheet_printed_to_fit_is_refused(page):
    ctx, c = page
    ok = {"paper": "a4", "four_squares_mm": 100, "thickness_mm": 1.25, "flat": True}
    for change, why in (({"four_squares_mm": 96}, "100%"), ({"thickness_mm": 0}, "millimetres"), ({"flat": False}, "flat")):
        r = c.post("/api/board", json={**ok, **change})
        assert r.status_code == 409 and why in r.json()["detail"]
    assert c.post("/api/board", json=ok).status_code == 200 and "board" in ctx.store.passed
    for paper in ("a4", "letter"):
        assert c.get(f"/api/board/{paper}.pdf").content.startswith(b"%PDF")
    assert c.get("/api/board/other.pdf").status_code == 404


def test_only_offered_ports_and_cameras_are_taken(page, monkeypatch):
    ctx, c = page
    monkeypatch.setattr(arm, "ports", lambda: [{"device": "/dev/cu.x", "about": "", "allowed": True}])
    monkeypatch.setattr(arm, "access_hint", lambda p: None)
    monkeypatch.setattr(arm, "refuse_if_busy", lambda port: None)  # not this computer's own arm, which may be running
    monkeypatch.setattr(arm, "identify", lambda p: arm.supply([80] * 6, [12.0] * 6))
    r = c.post("/api/ports/choose", json={"value": "/dev/cu.x"})
    assert r.status_code == 409 and "Unplug" in r.json()["detail"] and "connect" not in ctx.store.passed
    monkeypatch.setattr(arm, "identify", lambda p: arm.supply([140] * 6, [12.0] * 6))
    assert c.post("/api/ports/choose", json={"value": "/etc/passwd"}).status_code == 409
    assert c.post("/api/ports/choose", json={"value": "/dev/cu.x"}).status_code == 200
    assert ctx.store.answers["motor_volts"] == "12"
    monkeypatch.setattr(arm, "executor_running", lambda: False)
    monkeypatch.setattr(cameras, "look_apart", lambda out: ([{"camera": "0", "picture": "0.jpg", "size": [640, 480], "dark": True},
                                                             {"camera": "1", "picture": "1.jpg", "size": [640, 480], "dark": False}], ""))
    assert c.post("/api/cameras/choose", json={"value": "1"}).status_code == 409  # not looked yet
    c.post("/api/cameras")
    assert c.post("/api/cameras/choose", json={"value": "0"}).status_code == 409  # black
    assert c.post("/api/cameras/choose", json={"value": "1"}).status_code == 200
    assert ctx.store.answers["camera"] == "1"


def test_a_damaged_answers_file_starts_afresh(tmp_path):
    (tmp_path / "s.json").write_text("{half")
    assert Store(tmp_path / "s.json").answers == {}


def test_linux_cameras_by_their_stable_names(tmp_path):
    for n in ("usb-A-video-index0", "usb-A-video-index1", "usb-B-video-index0"):
        (tmp_path / n).touch()
    assert [s.rsplit("/", 1)[1] for s in cameras.sources(tmp_path)] == ["usb-A-video-index0", "usb-B-video-index0"]
    assert cameras.sources(tmp_path / "none") == [0, 1, 2, 3]


def test_cameras_are_called_by_short_names():
    assert cameras.called("0") == "camera 0"
    assert cameras.called("/dev/v4l/by-id/usb-Innomaker_Innomaker-U20CAM-1080p-S1_SN0001-video-index0") == "Innomaker Innomaker-U20CAM-1080p-S1 SN0001"


def test_install_script_parses():
    subprocess.run(["bash", "-n", str(server.paths.ROOT / "install.sh")], check=True)
