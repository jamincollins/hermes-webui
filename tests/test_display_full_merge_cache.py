"""Full-transcript GET /api/session merges are memoized, fail-closed (#9767).

Requests without a msg_limit (the bare shape and ``msg_limit=all``: outline
jump, jump-to-start, search-to-old-match, over-ceiling reloads) used to re-read
every state.db row uncapped and re-run the whole lineage merge/projection
chain on every request -- 20-27s on a 66MB transcript.  They now probe a
separately scoped memo before the state.db read.

Contract verified here:
  1. a cache hit returns a response identical to the uncached one, for both
     the ``msg_limit=all`` and the bare shapes, and skips the state.db read;
  2. any state.db commit for the session, or a sidecar save, invalidates;
  3. the windowed path is unaffected (no cross-scope reuse);
  4. key components only the full path depends on (immediate lineage parent,
     state.db reader kwargs) are covered, and unresolvable ones disable
     caching instead of risking a stale transcript;
  5. a key that moved while the merge ran is never stored;
  6. active sessions are never served or stored; the memo is LRU-bounded;
     owner-position tracking must match between store and hit.
"""
import copy
import sys
import time
from pathlib import Path
from urllib.parse import urlparse

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tests.test_webui_state_db_reconciliation import (  # noqa: E402
    _GetHandler,
    _append_state_db_rows,
    _install_test_session,
    _make_state_db,
)


@pytest.fixture(autouse=True)
def _clean_caches():
    import api.routes as routes

    def _clear():
        with routes._display_merge_cache_lock:
            routes._display_merge_cache.clear()
            routes._display_full_merge_cache.clear()
        with routes._lineage_display_cache_lock:
            routes._lineage_display_cache.clear()

    _clear()
    yield
    _clear()


def _sidecar(n=8, base=1000.0):
    return [
        {
            "role": "user" if i % 2 == 0 else "assistant",
            "content": f"sidecar turn {i}",
            "timestamp": base + i,
        }
        for i in range(n)
    ]


def _state(n=3, base=2000.0):
    return [
        {"role": "assistant" if i % 2 else "user", "content": f"state row {i}", "timestamp": base + i}
        for i in range(n)
    ]


def _get(routes, sid, query):
    handler = _GetHandler(f"/api/session?session_id={sid}&messages=1&resolve_model=0{query}")
    routes._handle_session_get(handler, urlparse(handler.path))
    assert handler.status == 200, handler.wfile.getvalue()[:400]
    return handler.response_json["session"]


def _stable(payload):
    """Drop fields that legitimately vary per request (none expected today)."""
    payload = copy.deepcopy(payload)
    for key in ("_request_id", "server_time"):
        payload.pop(key, None)
    return payload


@pytest.fixture
def env(tmp_path, monkeypatch):
    import api.models as models
    import api.routes as routes

    sid = "20261228_000000_full01"
    session = _install_test_session(monkeypatch, tmp_path, sid, _sidecar())
    # routes imported SESSION_DIR by value; the sidecar signature must see
    # the isolated directory too (same as tests/test_display_merge_cache.py).
    monkeypatch.setattr(routes, "SESSION_DIR", models.SESSION_DIR)
    db = tmp_path / "state.db"
    _make_state_db(db, sid, _state())

    calls = {"n": 0}
    real_reader = routes.get_state_db_session_messages

    def counting_reader(*args, **kwargs):
        calls["n"] += 1
        return real_reader(*args, **kwargs)

    monkeypatch.setattr(routes, "get_state_db_session_messages", counting_reader)
    return type("Env", (), {
        "routes": routes, "models": models, "sid": sid, "db": db,
        "session": session, "calls": calls,
    })


@pytest.mark.parametrize("query", ["&msg_limit=all", ""])
def test_full_hit_is_identical_and_skips_state_db_read(env, query):
    routes = env.routes
    if routes._state_db_session_signature(env.sid) is None:
        pytest.skip("state.db session revision unavailable in this environment")

    first = _get(routes, env.sid, query)
    reads_after_first = env.calls["n"]
    assert reads_after_first >= 1
    assert env.sid in routes._display_full_merge_cache, "full merge was not memoized"

    second = _get(routes, env.sid, query)
    assert _stable(second) == _stable(first)
    assert env.calls["n"] == reads_after_first, "cache hit still read state.db rows"
    contents = [m.get("content") for m in second["messages"]]
    assert "state row 0" in contents and "sidecar turn 0" in contents


def test_state_db_commit_invalidates(env):
    routes = env.routes
    if routes._state_db_session_signature(env.sid) is None:
        pytest.skip("state.db session revision unavailable in this environment")
    _get(routes, env.sid, "&msg_limit=all")
    _append_state_db_rows(env.db, env.sid, [
        {"role": "assistant", "content": "late state row", "timestamp": 3000.0},
    ])
    after = _get(routes, env.sid, "&msg_limit=all")
    assert any(m.get("content") == "late state row" for m in after["messages"])


def test_sidecar_save_invalidates(env):
    routes, models = env.routes, env.models
    if routes._state_db_session_signature(env.sid) is None:
        pytest.skip("state.db session revision unavailable in this environment")
    _get(routes, env.sid, "&msg_limit=all")
    s = models.Session.load(env.sid)
    s.messages.append({"role": "user", "content": "new sidecar turn", "timestamp": 2500.0})
    s.save(touch_updated_at=False)
    with models.LOCK:
        models.SESSIONS.pop(env.sid, None)
    after = _get(routes, env.sid, "&msg_limit=all")
    assert any(m.get("content") == "new sidecar turn" for m in after["messages"])


def test_windowed_path_unaffected_by_full_entry(env):
    routes = env.routes
    _get(routes, env.sid, "&msg_limit=all")
    windowed_after_full = _get(routes, env.sid, "&msg_limit=2")
    with routes._display_merge_cache_lock:
        routes._display_merge_cache.clear()
        routes._display_full_merge_cache.clear()
    windowed_cold = _get(routes, env.sid, "&msg_limit=2")
    assert _stable(windowed_after_full) == _stable(windowed_cold)
    assert windowed_cold["_messages_truncated"] is True


# ── helper-level fail-closed edges ─────────────────────────────────────────

@pytest.fixture
def helper_env(tmp_path, monkeypatch):
    import api.models as models
    import api.routes as routes

    sid = "20261228_000000_full02"
    session = _install_test_session(monkeypatch, tmp_path, sid, _sidecar(4))
    monkeypatch.setattr(routes, "SESSION_DIR", models.SESSION_DIR)
    revision = {"value": ("rev", 1)}
    monkeypatch.setattr(
        routes, "_state_db_session_signature",
        lambda session_id, profile=None: revision["value"],
    )
    return type("HEnv", (), {
        "routes": routes, "models": models, "sid": sid,
        "session": session, "revision": revision, "tmp_path": tmp_path,
    })


def _store(routes, session, kwargs, merged, owner_positions=None):
    sidecar = routes._webui_sidecar_lineage_messages_for_display(session)
    key = routes._display_full_merge_key(
        session, sidecar, kwargs,
        state_db_signature=routes._state_db_session_signature(session.session_id),
    )
    assert key is not None
    return key, routes._display_full_merge_store(
        session, key, merged, kwargs, owner_positions=owner_positions,
    )


def test_store_then_probe_round_trip_and_copies(helper_env):
    routes, s = helper_env.routes, helper_env.session
    kwargs = {"profile": None}
    merged = [dict(m) for m in s.messages]
    _, returned = _store(routes, s, kwargs, merged)
    assert returned is not merged and returned[0] is not merged[0]
    returned[0]["content"] = "CALLER MUTATION"
    merged[1]["content"] = "SOURCE MUTATION"
    summary = {}
    hit = routes._display_full_merge_cached_messages(s, kwargs, summary_out=summary)
    assert hit is not None
    assert [m["content"] for m in hit] == [m["content"] for m in s.messages]
    assert summary.get("visible_count") == len(s.messages)


def test_reader_kwargs_change_misses(helper_env):
    routes, s = helper_env.routes, helper_env.session
    base = {"profile": None}
    _store(routes, s, base, [dict(m) for m in s.messages])
    assert routes._display_full_merge_cached_messages(s, base) is not None
    # Each differing scope is checked against a freshly stored entry: a miss
    # releases the entry, so reusing one store would make later checks vacuous.
    for other in ({"profile": None, "limit": 50000},
                  {"profile": None, "include_row_identity": True}):
        _store(routes, s, base, [dict(m) for m in s.messages])
        assert s.session_id in routes._display_full_merge_cache
        assert routes._display_full_merge_cached_messages(s, other) is None, other


def test_state_db_revision_change_misses(helper_env):
    routes, s = helper_env.routes, helper_env.session
    _store(routes, s, {}, [dict(m) for m in s.messages])
    helper_env.revision["value"] = ("rev", 2)
    assert routes._display_full_merge_cached_messages(s, {}) is None
    # The superseded transcript is released, not pinned until LRU pressure.
    assert s.session_id not in routes._display_full_merge_cache


def test_unresolvable_key_releases_entry(helper_env):
    routes, s = helper_env.routes, helper_env.session
    _store(routes, s, {}, [dict(m) for m in s.messages])
    assert s.session_id in routes._display_full_merge_cache
    helper_env.revision["value"] = None
    assert routes._display_full_merge_cached_messages(s, {}) is None
    assert s.session_id not in routes._display_full_merge_cache


def test_unresolvable_revision_never_keys(helper_env):
    routes, s = helper_env.routes, helper_env.session
    helper_env.revision["value"] = None
    sidecar = routes._webui_sidecar_lineage_messages_for_display(s)
    assert routes._display_full_merge_key(s, sidecar, {}) is None


def test_missing_declared_parent_disables_caching(helper_env):
    routes, s = helper_env.routes, helper_env.session
    s.parent_session_id = "20261228_000000_gone99"
    assert routes._display_full_merge_scope(s, {}) is None
    sidecar = routes._webui_sidecar_lineage_messages_for_display(s)
    assert routes._display_full_merge_key(s, sidecar, {}) is None


def test_parent_sidecar_write_invalidates(helper_env):
    routes, models, s = helper_env.routes, helper_env.models, helper_env.session
    parent = models.Session(
        session_id="20261228_000000_par001",
        messages=[{"role": "user", "content": "parent turn", "timestamp": 1.0}],
    )
    parent.save(touch_updated_at=False)
    s.parent_session_id = parent.session_id
    scope_before = routes._display_full_merge_scope(s, {})
    assert scope_before is not None
    time.sleep(0.01)
    parent.messages.append({"role": "assistant", "content": "parent reply", "timestamp": 2.0})
    parent.save(touch_updated_at=False)
    assert routes._display_full_merge_scope(s, {}) != scope_before


def test_key_moved_during_merge_is_not_stored(helper_env):
    routes, s = helper_env.routes, helper_env.session
    sidecar = routes._webui_sidecar_lineage_messages_for_display(s)
    key = routes._display_full_merge_key(s, sidecar, {}, state_db_signature=("rev", 1))
    helper_env.revision["value"] = ("rev", 2)  # a commit landed mid-merge
    merged = [dict(m) for m in s.messages]
    out = routes._display_full_merge_store(s, key, merged, {})
    assert out is merged
    assert s.session_id not in routes._display_full_merge_cache


def test_active_session_never_served_or_stored(helper_env):
    routes, s = helper_env.routes, helper_env.session
    _store(routes, s, {}, [dict(m) for m in s.messages])
    s.active_stream_id = "stream-live"
    assert routes._display_full_merge_cached_messages(s, {}) is None
    routes._display_full_merge_cache.clear()
    sidecar = routes._webui_sidecar_lineage_messages_for_display(s)
    key = routes._display_full_merge_key(s, sidecar, {}, state_db_signature=("rev", 1))
    merged = [dict(m) for m in s.messages]
    assert routes._display_full_merge_store(s, key, merged, {}) is merged
    assert s.session_id not in routes._display_full_merge_cache


def test_owner_position_tracking_must_match(helper_env):
    routes, s = helper_env.routes, helper_env.session
    _store(routes, s, {}, [dict(m) for m in s.messages], owner_positions={0: 0, 1: 1})
    assert routes._display_full_merge_cached_messages(s, {}) is None
    restored = {"stale": True}
    assert routes._display_full_merge_cached_messages(s, {}, owner_positions=restored) is not None
    assert restored == {0: 0, 1: 1}


def test_lru_bound(helper_env, monkeypatch):
    routes, models = helper_env.routes, helper_env.models
    monkeypatch.setattr(routes, "_DISPLAY_FULL_MERGE_CACHE_MAX", 2)
    sids = []
    for i in range(3):
        sid = f"20261228_000000_lru{i:03d}"
        sess = models.Session(
            session_id=sid,
            messages=[{"role": "user", "content": f"m{i}", "timestamp": float(i + 1)}],
        )
        sess.save(touch_updated_at=False)
        _store(routes, sess, {}, [dict(m) for m in sess.messages])
        sids.append(sid)
    assert list(routes._display_full_merge_cache) == sids[1:]


# ── derived values memoized on a full-merge entry ──────────────────────────

def _served_entry(routes, s, kwargs):
    holder = {}
    hit = routes._display_full_merge_cached_messages(s, kwargs, entry_out=holder)
    assert hit is not None
    return holder["entry"]


def test_derived_value_round_trip(helper_env):
    routes, s = helper_env.routes, helper_env.session
    _store(routes, s, {}, [dict(m) for m in s.messages])
    entry = _served_entry(routes, s, {})
    assert routes._display_full_merge_derived_get(entry, "regeneration_revision", "MISSING") == "MISSING"
    assert routes._display_full_merge_derived_put(s, entry, {}, "regeneration_revision", "rev-abc") is True
    again = _served_entry(routes, s, {})
    assert routes._display_full_merge_derived_get(again, "regeneration_revision") == "rev-abc"
    # A falsy derived value (no revision) is memoized too, distinct from missing.
    assert routes._display_full_merge_derived_put(s, entry, {}, "regeneration_revision", None) is True
    assert routes._display_full_merge_derived_get(entry, "regeneration_revision", "MISSING") is None


def test_derived_put_refused_when_key_moved(helper_env):
    """A value computed while a commit landed must not attach to the old key."""
    routes, s = helper_env.routes, helper_env.session
    _store(routes, s, {}, [dict(m) for m in s.messages])
    entry = _served_entry(routes, s, {})
    helper_env.revision["value"] = ("rev", 2)  # commit lands mid-computation
    assert routes._display_full_merge_derived_put(s, entry, {}, "regeneration_revision", "new") is False
    assert routes._display_full_merge_derived_get(entry, "regeneration_revision", "MISSING") == "MISSING"


def test_derived_put_refused_for_superseded_entry(helper_env):
    routes, s = helper_env.routes, helper_env.session
    _store(routes, s, {}, [dict(m) for m in s.messages])
    old = _served_entry(routes, s, {})
    _store(routes, s, {}, [dict(m) for m in s.messages])  # replaced by a newer store
    assert routes._display_full_merge_cache[s.session_id] is not old
    assert routes._display_full_merge_derived_put(s, old, {}, "hydrated", []) is False


def test_derived_values_do_not_survive_revision_change(helper_env):
    routes, s = helper_env.routes, helper_env.session
    _store(routes, s, {}, [dict(m) for m in s.messages])
    entry = _served_entry(routes, s, {})
    routes._display_full_merge_derived_put(s, entry, {}, "regeneration_revision", "rev-1")
    helper_env.revision["value"] = ("rev", 2)
    # The entry itself is no longer served, so its derived values are unreachable.
    assert routes._display_full_merge_cached_messages(s, {}) is None
    assert s.session_id not in routes._display_full_merge_cache


def test_derived_put_refused_for_active_session(helper_env):
    routes, s = helper_env.routes, helper_env.session
    _store(routes, s, {}, [dict(m) for m in s.messages])
    entry = _served_entry(routes, s, {})
    s.active_stream_id = "stream-live"
    assert routes._display_full_merge_derived_put(s, entry, {}, "hydrated", []) is False


def test_store_exposes_entry_with_empty_derived(helper_env):
    routes, s = helper_env.routes, helper_env.session
    sidecar = routes._webui_sidecar_lineage_messages_for_display(s)
    key = routes._display_full_merge_key(s, sidecar, {}, state_db_signature=("rev", 1))
    holder = {}
    routes._display_full_merge_store(s, key, [dict(m) for m in s.messages], {}, entry_out=holder)
    assert holder["entry"] is routes._display_full_merge_cache[s.session_id]
    assert holder["entry"]["derived"] == {}


@pytest.mark.parametrize("query", ["&msg_limit=all", ""])
def test_full_hit_serves_identical_regeneration_and_hydration(env, query, monkeypatch):
    """Handler-level: memo-served derived values must equal recomputed ones."""
    routes = env.routes
    if routes._state_db_session_signature(env.sid) is None:
        pytest.skip("state.db session revision unavailable in this environment")
    import api.session_ops as session_ops

    calls = {"regen": 0, "hydrate": 0}
    real_regen = session_ops.regeneration_state
    real_hydrate = routes._hydrate_anchor_activity_scenes

    def counting_regen(*a, **k):
        calls["regen"] += 1
        return real_regen(*a, **k)

    def counting_hydrate(*a, **k):
        calls["hydrate"] += 1
        return real_hydrate(*a, **k)

    monkeypatch.setattr(session_ops, "regeneration_state", counting_regen)
    monkeypatch.setattr(routes, "_hydrate_anchor_activity_scenes", counting_hydrate)

    first = _get(routes, env.sid, query)
    after_first = dict(calls)
    # Non-vacuous: both paths must actually run on the uncached request.
    assert after_first["hydrate"] >= 1, after_first
    assert after_first["regen"] >= 1, after_first
    second = _get(routes, env.sid, query)
    assert _stable(second) == _stable(first)
    assert calls["hydrate"] == after_first["hydrate"], "hydration re-ran on a full hit"
    assert calls["regen"] == after_first["regen"], "regeneration state re-read on a full hit"
    # Cold recompute (all display memos cleared) must match the memo-served body.
    with routes._display_merge_cache_lock:
        routes._display_full_merge_cache.clear()
        routes._display_merge_cache.clear()
    cold = _get(routes, env.sid, query)
    assert _stable(cold) == _stable(second)


def test_anchor_scene_saved_after_full_hit_is_served(env):
    """Review R1: hydration must really run, and a later scene save must show.

    The other handler tests use a fixture with no anchor scenes, where
    hydration returns its input unchanged; this one attaches a real scene to
    an assistant message AFTER the full transcript (and its hydrated rows) was
    memoized, then requires the next full GET to carry it, a memo-served repeat
    to equal it, and a forced no-cache recompute to equal both.
    """
    routes, models = env.routes, env.models
    if routes._state_db_session_signature(env.sid) is None:
        pytest.skip("state.db session revision unavailable in this environment")
    # End on an assistant turn so a real regeneration revision is minted (the
    # base fixture ends on a user turn, where the revision is legitimately None).
    _append_state_db_rows(env.db, env.sid, [
        {"role": "assistant", "content": "closing assistant row", "timestamp": 2100.0},
    ])
    first = _get(routes, env.sid, "&msg_limit=all")
    assert first.get("regeneration_revision"), "fixture must exercise the regeneration path"
    assert not any("_anchor_activity_scene" in m for m in first["messages"])
    memo_hit = _get(routes, env.sid, "&msg_limit=all")
    assert memo_hit.get("regeneration_revision") == first["regeneration_revision"]
    idx, target = next(
        (i, m) for i, m in enumerate(first["messages"]) if m.get("role") == "assistant"
    )
    ref = routes._assistant_anchor_scene_message_ref(target)
    assert ref
    scene = {"version": 1, "groups": []}
    s = models.Session.load(env.sid)
    s.anchor_activity_scenes = {
        ref: {"message_ref": ref, "message_index": idx, "scene": scene}
    }
    s.save(touch_updated_at=False)
    with models.LOCK:
        models.SESSIONS.pop(env.sid, None)

    second = _get(routes, env.sid, "&msg_limit=all")
    assert second["messages"][idx].get("_anchor_activity_scene") is not None, (
        "scene saved after a full-merge hit was not served"
    )
    third = _get(routes, env.sid, "&msg_limit=all")  # memo hit, derived rows reused
    assert _stable(third) == _stable(second)
    with routes._display_merge_cache_lock:
        routes._display_full_merge_cache.clear()
        routes._display_merge_cache.clear()
    cold = _get(routes, env.sid, "&msg_limit=all")
    assert _stable(cold) == _stable(third)
