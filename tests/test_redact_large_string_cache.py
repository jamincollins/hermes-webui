"""Large strings are memoized, but only under the redaction policy generation.

``_redact_fn_cached`` memoizes strings up to 16,384 characters in the small
LRU.  An earlier revision of this branch memoized larger strings keyed only on
the text — that was unsafe: ``agent.redact.register_redaction_patterns()``
lets a plugin extend the secret matcher at runtime, and a large blob primed
BEFORE such a registration would keep being served with the newly-registered
secret intact through session, SSE and public-share projections.

The registry does expose a policy generation: the fingerprint objects
(``_PREFIX_RE`` / ``_PREFIX_SUBSTRINGS``) that ``_redaction_policy_state_for``
reads and that ``_rebuild_prefix_matcher()`` rebinds on every registration.
``_sync_redaction_policy`` already rotates the small LRU on a fingerprint move
(#8844).  The large-string memo (``_redact_fn_large_memo``) participates in
the SAME rotation — it is rebound to a fresh empty memo inside the same lock —
so an entry computed under a superseded policy is never served afterwards.
Retention is hard-bounded (per-entry bytes, entry count, total bytes).

Contract verified here:
  1. a large string is redacted exactly like the uncached redactor (the memo
     stores that redactor's output verbatim);
  2. the memo is policy-scoped: priming a large string, registering a runtime
     pattern for it, and re-requesting MUST redact with the new pattern
     (production-registry regression, against the REAL installed
     agent.redact); the rotation replaces the memo object itself;
  3. the memo is byte/count-budgeted and oversized entries are not retained;
  4. large strings never reach the small-string LRU.
"""
import inspect
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from api import helpers  # noqa: E402
from api.helpers import (  # noqa: E402
    _REDACT_CACHE_MAX_TEXT_LEN,
    _redact_fn_cached,
    _redact_fn_uncached,
    _redact_text,
    redact_session_data,
)

SECRET = "gh" + "p_" + "0123456789abcdefghijklmnopqrstuvwxyzAB"


@pytest.fixture(autouse=True)
def _isolate_caches():
    """Start and finish with an empty small LRU and a fresh large memo."""
    helpers._redact_fn_lru.cache_clear()
    helpers._redact_fn_large_memo = helpers._PolicyScopedLargeStringMemo()
    yield
    helpers._redact_fn_lru.cache_clear()
    helpers._redact_fn_large_memo = helpers._PolicyScopedLargeStringMemo()


def _big(secret: str, size: int) -> str:
    """String of exactly ``size`` characters carrying ``secret``."""
    unit = "lorem ipsum dolor sit amet "
    filler = unit * (size // len(unit) + 1)
    text = (filler + secret + filler)[:size]
    assert len(text) == size
    return text


def test_large_string_redaction_matches_uncached():
    text = _big(SECRET, _REDACT_CACHE_MAX_TEXT_LEN + 5000)
    assert len(text) > _REDACT_CACHE_MAX_TEXT_LEN
    assert _redact_fn_cached(text) == _redact_fn_uncached(text)
    assert SECRET not in _redact_fn_cached(text)


def test_large_string_memo_is_policy_scoped_not_small_lru():
    """The memo serves repeat large strings; the small LRU never sees them."""
    text = _big(SECRET, _REDACT_CACHE_MAX_TEXT_LEN + 7000)

    first = _redact_fn_cached(text)
    second = _redact_fn_cached(text)

    assert second == first
    assert helpers._redact_fn_large_memo.get(text) == first
    info = helpers._redact_fn_lru.cache_info()
    assert info.hits == 0 and info.misses == 0 and info.currsize == 0, (
        "large string reached the small-string LRU"
    )


def test_large_memo_respects_entry_and_count_budgets(monkeypatch):
    calls = []

    def fake_redact(text):
        calls.append(text)
        return text + "!"

    monkeypatch.setattr(helpers, "_redact_fn_uncached", fake_redact)

    # Per-entry cap: a string whose input+output exceed the cap is never
    # retained, so every call re-runs the redactor (fail-closed, bounded RSS).
    huge = "x" * (helpers._REDACT_LARGE_CACHE_MAX_ENTRY_BYTES)
    assert len(huge) > _REDACT_CACHE_MAX_TEXT_LEN
    _redact_fn_cached(huge)
    _redact_fn_cached(huge)
    assert len(calls) == 2, "oversized entry was memoized"
    assert helpers._redact_fn_large_memo._bytes == 0

    # Entry-count cap: oldest entries are evicted beyond the budget.
    monkeypatch.setattr(helpers, "_REDACT_LARGE_CACHE_MAX_ENTRIES", 3)
    for i in range(5):
        text = f"budget-probe-{i}-" + "y" * (_REDACT_CACHE_MAX_TEXT_LEN + 100)
        assert _redact_fn_cached(text) == text + "!"
    memo = helpers._redact_fn_large_memo
    assert len(memo._entries) <= 3
    # The most recent entry survived; the oldest did not.
    assert memo.get("budget-probe-4-" + "y" * (_REDACT_CACHE_MAX_TEXT_LEN + 100)) is not None


def test_large_memo_respects_total_byte_budget(monkeypatch):
    """The retained-byte counter must track the entries actually held.

    Regression: eviction once unpacked ``(text, redacted)`` into ``_, victim``
    and subtracted ``getsizeof(victim[0]) + getsizeof(victim[1])`` -- two
    1-character strings -- so the counter only ever grew. Past the budget,
    every put then evicted down to a single entry and the memo silently
    stopped serving a working set far smaller than the budget.
    """
    monkeypatch.setattr(helpers, "_redact_fn_uncached", lambda text: text + "!")
    entry = sys.getsizeof("x" * (_REDACT_CACHE_MAX_TEXT_LEN + 120)) * 2
    # Budget holds exactly three entries.
    monkeypatch.setattr(helpers, "_REDACT_LARGE_CACHE_MAX_BYTES", entry * 3 + 64)
    monkeypatch.setattr(helpers, "_REDACT_LARGE_CACHE_MAX_ENTRIES", 1000)
    probe = "z" * (_REDACT_CACHE_MAX_TEXT_LEN + 100)
    texts = [f"bytes-{i:04d}-" + probe for i in range(12)]
    for text in texts:
        _redact_fn_cached(text)
    memo = helpers._redact_fn_large_memo
    real = sum(sys.getsizeof(k) + sys.getsizeof(v) for k, v in memo._entries.items())
    assert memo._bytes == real, f"counter {memo._bytes} != retained {real}"
    assert memo._bytes <= helpers._REDACT_LARGE_CACHE_MAX_BYTES
    assert len(memo._entries) == 3, "memo collapsed instead of holding its budget"
    assert list(memo._entries) == texts[-3:]


def test_large_memo_keeps_serving_a_small_working_set(monkeypatch):
    """A working set well under budget must stay resident across many inserts."""
    calls = []

    def fake(text):
        calls.append(text)
        return text + "!"

    monkeypatch.setattr(helpers, "_redact_fn_uncached", fake)
    entry = sys.getsizeof("w" * (_REDACT_CACHE_MAX_TEXT_LEN + 120)) * 2
    monkeypatch.setattr(helpers, "_REDACT_LARGE_CACHE_MAX_BYTES", entry * 4 + 64)
    monkeypatch.setattr(helpers, "_REDACT_LARGE_CACHE_MAX_ENTRIES", 1000)
    probe = "w" * (_REDACT_CACHE_MAX_TEXT_LEN + 100)
    # Push far more cumulative bytes than the budget through the memo first.
    for i in range(40):
        _redact_fn_cached(f"churn-{i:04d}-" + probe)
    working = [f"hot-{i}-" + probe for i in range(3)]
    for text in working:
        _redact_fn_cached(text)
    calls.clear()
    for _ in range(10):
        for text in working:
            _redact_fn_cached(text)
    assert calls == [], f"{len(calls)} misses on a 3-entry working set under budget"


def test_small_strings_still_use_the_small_cache():
    small = f"small text {SECRET}"
    assert len(small) <= _REDACT_CACHE_MAX_TEXT_LEN
    first = _redact_fn_cached(small)
    second = _redact_fn_cached(small)
    assert first == second
    assert SECRET not in first
    assert helpers._redact_fn_lru.cache_info().hits >= 1


# ── Production-registry regressions ────────────────────────────────────────
# Uses the REAL installed agent.redact registry (skipped when the agent is not
# importable): the module-level `_redact_fn_uncached` is `_combined_redact`
# only when `agent.redact` imported at helpers import time.

_RUNTIME_TOKEN = "nvapi-" + "A1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6Q7r8S9t0U1v2W3x4Y5z6A7b8C9d0"
_RUNTIME_PATTERN = r"nvapi-[A-Za-z0-9]{60}"


@pytest.fixture
def agent_registry():
    redact = pytest.importorskip("agent.redact", reason="hermes-agent not installed")
    if not hasattr(redact, "register_redaction_patterns"):
        pytest.skip("installed agent.redact has no runtime pattern registry")
    # The regression is only meaningful when api.helpers redacts through the
    # SAME agent.redact module the registry lives in. A test that reloads
    # api.helpers under a stub agent.redact and never rebuilds it against the
    # real module breaks that for the rest of the session (as the agent
    # redactor or as fallback-only); report the cause here instead of an
    # opaque output diff after registration or a silent skip.
    bound = inspect.getclosurevars(helpers._redact_fn_uncached).nonlocals.get(
        "redact_sensitive_text"
    )
    if bound is not redact.redact_sensitive_text:
        where = (
            f"{bound.__module__}.{bound.__qualname__}"
            if callable(bound)
            else f"{helpers._redact_fn_uncached.__name__} (no agent redactor)"
        )
        pytest.fail(
            f"api.helpers redacts through {where}, not the live "
            "agent.redact.redact_sensitive_text: an earlier test left "
            "api.helpers bound to a stub agent.redact"
        )
    reset = getattr(redact, "_reset_plugin_redaction_patterns", None)
    if reset is None:
        pytest.skip("installed agent.redact has no registry reset seam")
    reset()
    yield redact
    reset()


def test_runtime_pattern_registration_is_honored_for_large_strings(agent_registry):
    """Prime → register → the next response must be redacted (fail-closed)."""
    # A marker the WebUI prefilter already trips on, so the large string goes
    # through the redactor both before and after registration.
    text = ("see https://example.invalid/docs lorem ipsum " * 500) + _RUNTIME_TOKEN + " tail"
    assert len(text) > _REDACT_CACHE_MAX_TEXT_LEN
    assert helpers._might_contain_sensitive_text(text)

    # Sanity: the installed registry does not know this token shape yet.
    # If it ever does, the test still proves the cache path stays honest.
    primed = _redact_text(text, _enabled=True)
    session_before = redact_session_data(
        {"messages": [{"role": "assistant", "content": text}]}
    )
    assert session_before["messages"][0]["content"] == primed

    accepted = agent_registry.register_redaction_patterns([_RUNTIME_PATTERN], source="test-7276")
    assert accepted == 1, "the registry rejected the probe pattern"

    oracle = _redact_fn_uncached(text)
    assert _RUNTIME_TOKEN not in oracle, "the registered pattern is not effective"

    assert _redact_text(text, _enabled=True) == oracle
    session_after = redact_session_data(
        {"messages": [{"role": "assistant", "content": text}]}
    )
    assert _RUNTIME_TOKEN not in session_after["messages"][0]["content"]
    assert session_after["messages"][0]["content"] == oracle


def test_policy_rotation_replaces_the_large_memo(agent_registry):
    """Registration rotates the memo object itself; the retired one is dead."""
    text = _big(SECRET, _REDACT_CACHE_MAX_TEXT_LEN + 5000)
    primed = _redact_fn_cached(text)
    old_memo = helpers._redact_fn_large_memo
    assert old_memo.get(text) == primed  # memoized under the old policy

    accepted = agent_registry.register_redaction_patterns([_RUNTIME_PATTERN], source="test-rotation")
    assert accepted == 1

    # The next policy-checked call must detect the fingerprint move and
    # rotate: fresh memo, honest re-redaction under the new pattern.
    again = _redact_fn_cached(text)
    assert helpers._redact_fn_large_memo is not old_memo
    oracle = _redact_fn_uncached(text)
    assert again == oracle
    # The retired memo still holds its old entry but is never consulted:
    # _redact_fn_cached reads the live global only.
    assert old_memo.get(text) == primed