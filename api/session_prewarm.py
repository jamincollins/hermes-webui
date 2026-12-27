"""Background prewarm of the largest session transcripts at server startup.

Opening a very large WebUI session (tens of MB, thousands of messages) costs
seconds on its FIRST open after a server restart: the sidecar is not yet in
the resident-session registry, the OS page cache is cold, and the memoized
display merge (``_display_merge_cache``) has not been computed. Steady-state
navigation stays fast (``?msg_limit=`` tail windows + memoized merges), so
the pain concentrates on that first open per giant session.

This module warms the few largest non-hidden sidecars in the background right
after the HTTP server starts serving, by issuing the SAME windowed
``GET /api/session`` the frontend issues over loopback - including whatever
benign post-ownership self-repairs that request performs (duplicate-partial
collapse saves, stale-stream-state clearing). It is not a zero-write path,
but it writes nothing a user's first open would not write. That populates the
resident registry, touches the state.db pages, and fills the display-merge
cache, so a user's first open is a memoized hit.

Design rules:
- Loopback HTTP through the real handler: no duplicated handler logic, and
  cache/diagnostic behavior stays exactly as a normal request's.
- Daemon thread; sequential sessions; small pause between them; per-session
  failures are printed and skipped. Shutdown simply makes requests fail.
- Best-effort only: never raises into the caller, never blocks startup (the
  thread waits for the port itself, bounded).
- Skips when Web UI auth is enabled (loopback requests would 401) or when
  MemAvailable is below a 1 GiB floor (restart-loop memory pressure).
- Disabled with ``HERMES_WEBUI_PREWARM`` set to 0/false/no/off.
- Startup-only by design: a session evicted from the resident registry later
  in the process lifetime is not re-warmed.

Observability: all lifecycle lines print with a ``[prewarm]`` prefix - the
WebUI configures no logging handlers, so ``logging`` output would go nowhere.
"""

import json
import os
import socket
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

_PREWARM_MIN_BYTES = 20 * 1024 * 1024
_PREWARM_MAX_SESSIONS = 3
_PREWARM_MIN_MEM_AVAILABLE_KB = 1024 * 1024  # 1 GiB floor
_PORT_WAIT_SECONDS = 60.0
_REQUEST_TIMEOUT_SECONDS = 90.0
_BETWEEN_SESSIONS_SLEEP_SECONDS = 2.0


def _say(msg: str) -> None:
    print(f"[prewarm] {msg}", flush=True)


def _enabled() -> bool:
    raw = os.environ.get("HERMES_WEBUI_PREWARM", "1").strip().lower()
    return raw not in ("0", "false", "no", "off")


def _loopback_host(host: str) -> str:
    if host in ("", "0.0.0.0", "*", "localhost"):
        return "127.0.0.1"
    if host == "::":
        return "::1"
    return host


def _url_host(host: str) -> str:
    """Bracket IPv6 literals so ``http://[::1]:port/...`` parses correctly."""
    return f"[{host}]" if ":" in host else host


def _build_opener(scheme: str):
    if scheme == "https":
        import ssl

        # The target is our own loopback listener; a self-signed cert (or an
        # IP-hostname mismatch) must not defeat prewarm.
        return urllib.request.build_opener(
            urllib.request.HTTPSHandler(context=ssl._create_unverified_context())
        )
    return urllib.request.build_opener()


def _wait_for_port(host: str, port: int, timeout: float) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            with socket.create_connection((host, port), timeout=2.0):
                return True
        except OSError:
            time.sleep(0.5)
    return False


def _session_dir_and_validator():
    try:
        from api.models import SESSION_DIR, is_safe_session_id

        return Path(SESSION_DIR), is_safe_session_id
    except Exception:
        return None, None


def _mem_available_kb():
    """MemAvailable in kB from /proc/meminfo, or None when unreadable."""
    try:
        with open("/proc/meminfo", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1])
    except (OSError, ValueError, IndexError):
        pass
    return None


def _large_session_candidates(session_dir: Path, is_safe_sid, limit: int) -> list:
    """Largest sidecar files (size, sid) at or above the threshold, size-desc.

    Stems starting with ``_`` are reserved index files (``_index.json``,
    ``_deleted_webui_sessions.json``) and are never session ids.
    """
    out = []
    try:
        for p in session_dir.glob("*.json"):
            stem = p.stem
            if stem.startswith("_") or not is_safe_sid(stem):
                continue
            try:
                size = p.stat().st_size
            except OSError:
                continue
            if size >= _PREWARM_MIN_BYTES:
                out.append((size, stem))
    except OSError:
        _say("session dir scan failed")
        return []
    out.sort(reverse=True)
    return out[:limit]


def _visible_session_ids(scheme: str, host: str, port: int):
    """Best-effort visible (non-hidden) session ids from the list API.

    Returns a set (possibly EMPTY - a valid, definite answer that skips every
    candidate) or None when the probe failed / returned an unexpected shape;
    the caller then warms all size candidates, which is harmless (an archived
    session simply gets a warm cache early).
    """
    url = (
        f"{scheme}://{_url_host(host)}:{port}"
        "/api/sessions?exclude_hidden=1&sidebar_source=webui"
    )
    try:
        req = urllib.request.Request(
            url,
            headers={"Accept": "application/json", "X-Hermes-Internal": "prewarm"},
        )
        with _build_opener(scheme).open(req, timeout=30.0) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        sessions = data.get("sessions") if isinstance(data, dict) else data
        if not isinstance(sessions, list):
            return None
        ids = set()
        for s in sessions:
            if isinstance(s, dict):
                sid = s.get("id") or s.get("session_id")
                if isinstance(sid, str) and not sid.startswith("_"):
                    ids.add(sid)
        return ids
    except Exception:
        return None


def _warm_one(scheme: str, host: str, port: int, sid: str) -> float:
    """Issue the frontend's windowed session load; return elapsed seconds."""
    qs = urllib.parse.urlencode(
        {
            "session_id": sid,
            "messages": "1",
            "msg_limit": "30",
            "resolve_model": "0",
            "expand_renderable": "1",
        }
    )
    url = f"{scheme}://{_url_host(host)}:{port}/api/session?{qs}"
    req = urllib.request.Request(
        url,
        headers={"Accept": "application/json", "X-Hermes-Internal": "prewarm"},
    )
    t0 = time.monotonic()
    with _build_opener(scheme).open(req, timeout=_REQUEST_TIMEOUT_SECONDS) as resp:
        resp.read()
    return time.monotonic() - t0


def _run(scheme: str, host: str, port: int, *, session_dir=None, is_safe_sid=None) -> None:
    loopback = _loopback_host(host)
    if not _wait_for_port(loopback, port, _PORT_WAIT_SECONDS):
        _say(f"port {host}:{port} not accepting within {_PORT_WAIT_SECONDS:.0f}s; skipping")
        return
    try:
        from api.auth import is_auth_enabled

        if is_auth_enabled():
            _say("skipped: Web UI auth is enabled; loopback requests would be rejected")
            return
    except Exception:
        pass  # best-effort; per-request 401/403 handling below is the backstop
    mem = _mem_available_kb()
    if mem is not None and mem < _PREWARM_MIN_MEM_AVAILABLE_KB:
        _say(
            f"skipped: MemAvailable {mem // 1024} MiB below "
            f"{_PREWARM_MIN_MEM_AVAILABLE_KB // 1024} MiB floor"
        )
        return
    if session_dir is None or is_safe_sid is None:
        session_dir, is_safe_sid = _session_dir_and_validator()
    if session_dir is None:
        return
    candidates = _large_session_candidates(session_dir, is_safe_sid, _PREWARM_MAX_SESSIONS)
    if not candidates:
        _say(f"no sidecars >= {_PREWARM_MIN_BYTES // (1024 * 1024)} MB; nothing to do")
        return
    visible = _visible_session_ids(scheme, loopback, port)
    warmed = skipped = 0
    for size, sid in candidates:
        if visible is not None and sid not in visible:
            _say(f"skipping hidden/archived {sid} ({size / 1e6:.1f} MB)")
            skipped += 1
            continue
        # Printed before the request so a slow-request watchdog stack dump
        # (cold opens can exceed its threshold) is attributable to prewarm.
        _say(f"warming {sid} ({size / 1e6:.1f} MB) ...")
        try:
            elapsed = _warm_one(scheme, loopback, port, sid)
        except urllib.error.HTTPError as e:
            if e.code in (401, 403):
                _say(f"stopping: HTTP {e.code} on {sid}; auth appears enabled after all")
                return
            _say(f"warm failed for {sid}: HTTP {e.code}")
            continue
        except Exception as e:
            _say(f"warm failed for {sid}: {type(e).__name__}: {e}")
            continue
        warmed += 1
        _say(f"warmed {sid} ({size / 1e6:.1f} MB) in {elapsed:.2f}s")
        time.sleep(_BETWEEN_SESSIONS_SLEEP_SECONDS)
    _say(f"done ({warmed} warmed, {skipped} hidden-skipped, {len(candidates)} candidates)")


def start_session_prewarm(host: str, port: int, *, scheme: str = "http") -> bool:
    """Spawn the daemon prewarm thread. Returns whether it was started."""
    if not _enabled():
        return False
    try:
        import threading

        t = threading.Thread(
            target=_run,
            args=(scheme, _loopback_host(host), int(port)),
            name="session-prewarm",
            daemon=True,
        )
        t.start()
        return True
    except Exception:
        return False
