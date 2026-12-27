"""Background prewarm of the largest session transcripts at server startup.

Opening a very large WebUI session (tens of MB, thousands of messages) costs
seconds on its FIRST open after a server restart: the sidecar is not yet in
the resident-session registry, the OS page cache is cold, and the memoized
display merge (``_display_merge_cache``) has not been computed. Steady-state
navigation stays fast (``?msg_limit=`` tail windows + memoized merges), so
the pain concentrates on that first open per giant session.

This module warms the few largest non-hidden sidecars in the background right
after the HTTP server starts serving, by issuing the same windowed
``GET /api/session`` the frontend uses over loopback. That populates the
resident registry, touches the state.db pages, and fills the display-merge
cache, so a user's first open is a memoized hit.

Design rules:
- Loopback HTTP through the real handler: no duplicated handler logic, and
  cache/diagnostic behavior stays exactly as a normal request's.
- Daemon thread; sequential sessions; small pause between them; per-session
  exceptions are logged and skipped. Shutdown simply makes the requests fail.
- Best-effort only: never raises into the caller, never blocks startup
  (the thread waits for the port itself, bounded).
- Disabled with ``HERMES_WEBUI_PREWARM`` set to 0/false/no/off.
- Startup-only by design: a session evicted from the resident registry later
  in the process lifetime is not re-warmed.
"""

import json
import logging
import os
import re
import socket
import time
import urllib.parse
import urllib.request
from pathlib import Path

logger = logging.getLogger(__name__)

_PREWARM_MIN_BYTES = 20 * 1024 * 1024
_PREWARM_MAX_SESSIONS = 3
_PORT_WAIT_SECONDS = 60.0
_REQUEST_TIMEOUT_SECONDS = 90.0
_BETWEEN_SESSIONS_SLEEP_SECONDS = 2.0
_SAFE_SID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,127}$")


def _enabled() -> bool:
    raw = os.environ.get("HERMES_WEBUI_PREWARM", "1").strip().lower()
    return raw not in ("0", "false", "no", "off")


def _loopback_host(host: str) -> str:
    if host in ("", "0.0.0.0", "*", "localhost"):
        return "127.0.0.1"
    return host


def _wait_for_port(host: str, port: int, timeout: float) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            with socket.create_connection((host, port), timeout=2.0):
                return True
        except OSError:
            time.sleep(0.5)
    return False


def _session_dir() -> Path | None:
    try:
        from api.models import SESSION_DIR  # lazy: server context, no import cycle

        return Path(SESSION_DIR)
    except Exception:
        logger.debug("prewarm: SESSION_DIR unavailable", exc_info=True)
        return None


def _large_session_candidates(session_dir: Path, limit: int) -> list[tuple[int, str]]:
    """Largest sidecar files (sid, size) at or above the threshold, size-desc."""
    out: list[tuple[int, str]] = []
    try:
        for p in session_dir.glob("*.json"):
            sid = p.stem
            if not _SAFE_SID.match(sid):
                continue
            try:
                size = p.stat().st_size
            except OSError:
                continue
            if size >= _PREWARM_MIN_BYTES:
                out.append((size, sid))
    except OSError:
        logger.debug("prewarm: session dir scan failed", exc_info=True)
        return []
    out.sort(reverse=True)
    return out[:limit]


def _visible_session_ids(scheme: str, host: str, port: int) -> set[str] | None:
    """Best-effort visible (non-hidden) session ids from the list API.

    None means "unknown" - the caller then warms all size candidates, which
    is harmless (an archived session simply gets a warm cache early).
    """
    url = f"{scheme}://{host}:{port}/api/sessions?exclude_hidden=1&sidebar_source=webui"
    try:
        req = urllib.request.Request(url, headers={"Accept": "application/json"})
        with urllib.request.urlopen(req, timeout=30.0) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        sessions = data.get("sessions") if isinstance(data, dict) else data
        if not isinstance(sessions, list):
            return None
        ids = set()
        for s in sessions:
            if isinstance(s, dict):
                sid = s.get("id") or s.get("session_id")
                if isinstance(sid, str) and _SAFE_SID.match(sid):
                    ids.add(sid)
        return ids or None
    except Exception:
        logger.debug("prewarm: visible-id probe failed", exc_info=True)
        return None


def _warm_one(scheme: str, host: str, port: int, sid: str) -> float | None:
    """Issue the frontend's windowed session load; return elapsed seconds."""
    qs = urllib.parse.urlencode(
        {"session_id": sid, "messages": "1", "msg_limit": "30", "resolve_model": "0"}
    )
    url = f"{scheme}://{host}:{port}/api/session?{qs}"
    opener = urllib.request.build_opener()
    if scheme == "https":
        import ssl

        opener = urllib.request.build_opener(
            urllib.request.HTTPSHandler(context=ssl._create_unverified_context())
        )
    t0 = time.monotonic()
    req = urllib.request.Request(url, headers={"Accept": "application/json"})
    with opener.open(req, timeout=_REQUEST_TIMEOUT_SECONDS) as resp:
        resp.read()
    return time.monotonic() - t0


def _run(scheme: str, host: str, port: int) -> None:
    loopback = _loopback_host(host)
    if not _wait_for_port(loopback, port, _PORT_WAIT_SECONDS):
        logger.info("prewarm: port %s:%s not accepting within %.0fs; skipping", host, port, _PORT_WAIT_SECONDS)
        return
    session_dir = _session_dir()
    if session_dir is None:
        return
    candidates = _large_session_candidates(session_dir, _PREWARM_MAX_SESSIONS)
    if not candidates:
        logger.info("prewarm: no sidecars >= %sMB; nothing to do", _PREWARM_MIN_BYTES // (1024 * 1024))
        return
    visible = _visible_session_ids(scheme, loopback, port)
    warmed = 0
    for size, sid in candidates:
        if visible is not None and sid not in visible:
            logger.info("prewarm: skipping hidden/archived %s (%.1fMB)", sid, size / 1e6)
            continue
        try:
            elapsed = _warm_one(scheme, loopback, port, sid)
        except Exception:
            logger.debug("prewarm: warm failed for %s", sid, exc_info=True)
            continue
        warmed += 1
        logger.info("prewarm: warmed %s (%.1fMB) in %.2fs", sid, size / 1e6, elapsed)
        time.sleep(_BETWEEN_SESSIONS_SLEEP_SECONDS)
    logger.info("prewarm: done (%s/%s candidates warmed)", warmed, len(candidates))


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
        logger.debug("prewarm: thread start failed", exc_info=True)
        return False
