"""Unit tests for the startup session-prewarm helper (api/session_prewarm.py).

Pure stdlib + a stub loopback HTTP server: no real WebUI, no real session
store. The session directory is always a tmp_path injection, so production
data is never touched.
"""

from __future__ import annotations

import json
import sys
import types
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from api import session_prewarm as sp
from api.models import is_safe_session_id


# ── helpers ──────────────────────────────────────────────


class _StubWebUI:
    """Minimal loopback stand-in for /api/sessions and /api/session."""

    def __init__(self, *, visible_ids=None, session_status=200, malformed_list=False):
        self.visible_ids = visible_ids
        self.session_status = session_status
        self.malformed_list = malformed_list
        self.requests = []
        outer = self

        class _H(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def _respond(self, status, body=b""):
                self.send_response(status)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                if body:
                    self.wfile.write(body)

            def do_GET(self):
                outer.requests.append(self.path)
                if self.path.startswith("/api/sessions"):
                    if outer.malformed_list:
                        self._respond(200, b"not-json{")
                    else:
                        ids = outer.visible_ids if outer.visible_ids is not None else []
                        body = json.dumps(
                            {"sessions": [{"session_id": i} for i in ids]}
                        ).encode()
                        self._respond(200, body)
                elif self.path.startswith("/api/session?"):
                    if outer.session_status != 200:
                        self._respond(outer.session_status)
                    else:
                        self._respond(200, b'{"ok":true}')
                else:
                    self._respond(404)

        self.httpd = HTTPServer(("127.0.0.1", 0), _H)
        self.port = self.httpd.server_address[1]
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()

    def stop(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        self.thread.join(timeout=5)

    def session_warms(self):
        return [p for p in self.requests if p.startswith("/api/session?")]


@pytest.fixture
def stub():
    s = _StubWebUI()
    yield s
    s.stop()


@pytest.fixture(autouse=True)
def _fast_and_hermetic(monkeypatch):
    """No pauses between warm targets; fake auth module reporting 'no auth'."""
    monkeypatch.setattr(sp, "_BETWEEN_SESSIONS_SLEEP_SECONDS", 0.0)
    fake_auth = types.ModuleType("api.auth")
    fake_auth.is_auth_enabled = lambda: False
    monkeypatch.setitem(sys.modules, "api.auth", fake_auth)


def _mk(tmp_path, sid, size):
    p = tmp_path / f"{sid}.json"
    p.write_bytes(b"x" * size)
    return p


def _run(monkeypatch, tmp_path, stub):
    monkeypatch.setattr(sp, "_PREWARM_MIN_BYTES", 100)
    sp._run(
        "http",
        "127.0.0.1",
        stub.port,
        session_dir=tmp_path,
        is_safe_sid=is_safe_session_id,
    )


# ── kill switch, host shaping ────────────────────────────


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("1", True),
        ("", True),
        ("disabled", True),
        ("0", False),
        ("false", False),
        ("NO", False),
        (" off ", False),
    ],
)
def test_enabled_matrix(monkeypatch, raw, expected):
    monkeypatch.setenv("HERMES_WEBUI_PREWARM", raw)
    assert sp._enabled() is expected


def test_start_disabled(monkeypatch):
    monkeypatch.setenv("HERMES_WEBUI_PREWARM", "0")
    assert sp.start_session_prewarm("127.0.0.1", 1) is False


def test_start_enabled_spawns_thread(monkeypatch):
    monkeypatch.delenv("HERMES_WEBUI_PREWARM", raising=False)
    calls = []
    monkeypatch.setattr(sp, "_run", lambda *a, **k: calls.append(a))
    assert sp.start_session_prewarm("0.0.0.0", 8787) is True
    deadline = time.monotonic() + 2
    while not calls and time.monotonic() < deadline:
        time.sleep(0.02)
    assert calls and calls[0][1] == "127.0.0.1"  # loopback-mapped host


def test_loopback_and_url_host():
    assert sp._loopback_host("") == "127.0.0.1"
    assert sp._loopback_host("0.0.0.0") == "127.0.0.1"
    assert sp._loopback_host("*") == "127.0.0.1"
    assert sp._loopback_host("::") == "::1"
    assert sp._loopback_host("::1") == "::1"
    assert sp._url_host("::1") == "[::1]"
    assert sp._url_host("127.0.0.1") == "127.0.0.1"


def test_warm_url_is_ipv6_safe():
    # The reviewer's offline probe showed urllib misparses http://::1:8787/...
    url = f"http://{sp._url_host('::1')}:8787/api/session"
    import urllib.parse

    parsed = urllib.parse.urlparse(url)
    assert parsed.hostname == "::1"
    assert parsed.port == 8787


# ── candidate selection ──────────────────────────────────


def test_candidates_threshold_order_and_exclusions(tmp_path, monkeypatch):
    monkeypatch.setattr(sp, "_PREWARM_MIN_BYTES", 100)
    _mk(tmp_path, "small", 99)  # below threshold
    _mk(tmp_path, "mid", 150)
    _mk(tmp_path, "big", 500)
    _mk(tmp_path, "_index", 999)  # reserved underscore stem
    _mk(tmp_path, "_deleted_webui_sessions", 999)
    _mk(tmp_path, "..evil", 999)  # unsafe sid characters (dots)
    out = sp._large_session_candidates(tmp_path, is_safe_session_id, 10)
    assert out == sorted(out, reverse=True)  # size-desc
    assert [sid for _, sid in out] == ["big", "mid"]
    assert sp._large_session_candidates(tmp_path, is_safe_session_id, 1) == [(500, "big")]


# ── _run behavior against the stub ──────────────────────


def test_run_skips_hidden_candidates(monkeypatch, tmp_path, stub, capsys):
    _mk(tmp_path, "aaa1", 200)
    _mk(tmp_path, "bbb2", 300)
    stub.visible_ids = ["bbb2"]
    _run(monkeypatch, tmp_path, stub)
    warmed = stub.session_warms()
    assert len(warmed) == 1 and "session_id=bbb2" in warmed[0]
    out = capsys.readouterr().out
    assert "[prewarm] skipping hidden/archived aaa1" in out
    assert "[prewarm] done (1 warmed, 1 hidden-skipped, 2 candidates)" in out


def test_run_empty_visible_set_skips_all(monkeypatch, tmp_path, stub):
    _mk(tmp_path, "aaa1", 200)
    stub.visible_ids = []
    _run(monkeypatch, tmp_path, stub)
    assert stub.session_warms() == []


def test_run_probe_failure_fallback_warms_all(monkeypatch, tmp_path, stub):
    _mk(tmp_path, "aaa1", 200)
    _mk(tmp_path, "bbb2", 300)
    stub.malformed_list = True
    _run(monkeypatch, tmp_path, stub)
    assert len(stub.session_warms()) == 2


def test_run_stops_on_401(monkeypatch, tmp_path, stub, capsys):
    _mk(tmp_path, "aaa1", 200)
    _mk(tmp_path, "bbb2", 300)
    stub.malformed_list = True  # probe fails -> visibility unknown -> warm all
    stub.session_status = 401
    _run(monkeypatch, tmp_path, stub)
    assert len(stub.session_warms()) == 1  # aborted after the first refusal
    assert "[prewarm] stopping: HTTP 401" in capsys.readouterr().out


def test_run_skips_when_auth_enabled(monkeypatch, tmp_path, stub):
    _mk(tmp_path, "aaa1", 200)
    fake_auth = types.ModuleType("api.auth")
    fake_auth.is_auth_enabled = lambda: True
    monkeypatch.setitem(sys.modules, "api.auth", fake_auth)
    _run(monkeypatch, tmp_path, stub)
    assert stub.requests == []  # bails before any request


def test_run_skips_below_memory_floor(monkeypatch, tmp_path, stub):
    _mk(tmp_path, "aaa1", 200)
    monkeypatch.setattr(sp, "_PREWARM_MIN_MEM_AVAILABLE_KB", 10**12)
    _run(monkeypatch, tmp_path, stub)
    assert stub.requests == []


def test_run_swallows_connection_errors(monkeypatch, tmp_path, stub):
    # Server stopped -> the visibility probe and every warm fail; _run must
    # not propagate anything.
    _mk(tmp_path, "aaa1", 200)
    stub.stop()
    monkeypatch.setattr(sp, "_wait_for_port", lambda *a, **k: True)
    monkeypatch.setattr(sp, "_PREWARM_MIN_BYTES", 100)
    sp._run(
        "http",
        "127.0.0.1",
        stub.port,
        session_dir=tmp_path,
        is_safe_sid=is_safe_session_id,
    )


def test_run_no_candidates(monkeypatch, tmp_path, stub, capsys):
    _mk(tmp_path, "tiny", 10)
    monkeypatch.setattr(sp, "_PREWARM_MIN_BYTES", 100)
    sp._run(
        "http",
        "127.0.0.1",
        stub.port,
        session_dir=tmp_path,
        is_safe_sid=is_safe_session_id,
    )
    assert "[prewarm] no sidecars" in capsys.readouterr().out
    assert stub.session_warms() == []
