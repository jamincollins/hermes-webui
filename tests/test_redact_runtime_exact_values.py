"""Runtime-registered exact secret values must be masked in every API path.

The Agent masks two kinds of exact values that are registered at runtime, in
the WebUI process itself (agent turns run in-process):
  * vault values  -- ``register_vault_redaction_value`` (browser_vault fills)
  * secret-source values -- ``publish_secret_source_values``
Neither registration moves the pattern fingerprint the WebUI redaction memos
rotate on, and neither value has a marker the WebUI prefilter recognises.
Before the fix, a value registered after a string was first redacted came
back UNMASKED through the text-keyed LRU, the large-string memo, and the
prefilter shortcut (marker-free text never reached the Agent at all).

Contract: after registration, every WebUI redaction entry point masks the
value, exactly as the Agent's own redactor does, for small and large text,
with and without a prefilter marker, and through the share projection's
direct ``_redact_fn_cached`` import.
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from api import helpers  # noqa: E402

# Synthetic, opaque, no vendor prefix: only the exact-value registries can mask it.
VALUE = "Zq7" + "Vw2pLx9" + "Rt4mNb8Kc"
MARK = " see https://example.invalid/docs "  # trips the WebUI prefilter ("://")

CASES = {
    "small_marker": f"login{MARK}pw {VALUE} end",
    "large_marker": ("filler " * 3000) + MARK + VALUE,
    "small_no_marker": f"the password is {VALUE} ok",
    "large_no_marker": ("filler " * 3000) + VALUE,
}


@pytest.fixture
def agent_redact(monkeypatch):
    redact = pytest.importorskip("agent.redact", reason="hermes-agent not installed")
    for name in ("register_vault_redaction_value", "clear_vault_redaction_values"):
        if not hasattr(redact, name):
            pytest.skip(f"installed agent.redact lacks {name}")
    helpers._redact_fn_lru.cache_clear()
    if hasattr(helpers, "_PolicyScopedLargeStringMemo"):
        helpers._redact_fn_large_memo = helpers._PolicyScopedLargeStringMemo()
    redact.clear_vault_redaction_values()
    yield redact
    redact.clear_vault_redaction_values()
    helpers._redact_fn_lru.cache_clear()


@pytest.mark.parametrize("name", sorted(CASES))
def test_vault_value_registered_after_first_redaction_is_masked(agent_redact, name):
    text = CASES[name]
    helpers._redact_text(text, _enabled=True)  # prime every memo tier
    agent_redact.register_vault_redaction_value(VALUE)
    oracle = agent_redact.redact_sensitive_text(text, force=True)
    assert VALUE not in oracle, "oracle: the agent itself must mask the registered value"
    out = helpers._redact_text(text, _enabled=True)
    assert VALUE not in out, f"{name}: registered vault value leaked through the API redactor"


@pytest.mark.parametrize("name", sorted(CASES))
def test_share_projection_entry_point_masks_registered_value(agent_redact, name):
    """api/shares.py imports _redact_fn_cached directly; it must not bypass the fix."""
    text = CASES[name]
    helpers._redact_fn_cached(text)
    agent_redact.register_vault_redaction_value(VALUE)
    assert VALUE not in helpers._redact_fn_cached(text), name


def test_secret_source_value_published_after_first_redaction_is_masked(agent_redact):
    sources = pytest.importorskip("agent.redact_secret_sources")
    if not hasattr(sources, "publish_secret_source_values"):
        pytest.skip("installed agent lacks publish_secret_source_values")
    from hermes_constants import get_hermes_home

    home = str(get_hermes_home())
    text = CASES["large_no_marker"]
    helpers._redact_text(text, _enabled=True)
    try:
        sources.publish_secret_source_values(home, {"PROBE_API_TOKEN": VALUE})
        oracle = agent_redact.redact_sensitive_text(text, force=True)
        if VALUE in oracle:
            pytest.skip("installed agent did not classify the probe value as a secret source")
        assert VALUE not in helpers._redact_text(text, _enabled=True)
    finally:
        sources.publish_secret_source_values(home, {})


def test_clean_text_identity_preserved_when_nothing_registered(agent_redact):
    """No registered values: unchanged strings keep their identity (no-copy path)."""
    text = CASES["small_no_marker"]
    assert helpers._redact_text(text, _enabled=True) is text


# ── profile scope and the api_redact_enabled opt-out (review round 3) ──────
#
# The Agent keys vault values by the profile home active when they were
# registered, and scrubs with the profile home active NOW. In the WebUI that is
# process-global: a streaming turn rebinds HERMES_HOME to its profile for the
# whole turn, independent of which profile the API request belongs to. So the
# per-call scope is wrong both ways (another profile's values stay visible
# during a turn; a profile's own values stop being masked after its turn).
# The WebUI scrub therefore masks every registered value of every profile.


def _register_under(monkeypatch, agent_redact, home, value):
    monkeypatch.setenv("HERMES_HOME", str(home))
    agent_redact.register_vault_redaction_value(value)


@pytest.fixture
def two_profiles(agent_redact, monkeypatch, tmp_path):
    home_a, home_b = tmp_path / "home_a", tmp_path / "home_a" / "profiles" / "pb"
    home_b.mkdir(parents=True)
    yield home_a, home_b
    vault_mod = sys.modules.get("agent.redact_vault_values")
    if vault_mod is not None:
        with vault_mod._VAULT_REDACTION_LOCK:
            vault_mod._VAULT_REDACTION_VALUES.clear()


VALUE_B = "Pq4" + "Xm8rTz2" + "Wk6nHc3Ld"


@pytest.mark.parametrize("name", sorted(CASES))
def test_other_profile_value_masked_regardless_of_active_profile(two_profiles, agent_redact, monkeypatch, name):
    home_a, home_b = two_profiles
    _register_under(monkeypatch, agent_redact, home_b, VALUE_B)   # registered during a pb turn
    monkeypatch.setenv("HERMES_HOME", str(home_a))                # pb turn over; default active
    text = CASES[name].replace(VALUE, VALUE_B)
    assert VALUE_B not in helpers._redact_text(text, _enabled=True), name
    assert VALUE_B not in helpers._redact_fn_cached(text), name


def test_default_value_masked_while_other_profile_turn_is_active(two_profiles, agent_redact, monkeypatch):
    home_a, home_b = two_profiles
    _register_under(monkeypatch, agent_redact, home_a, VALUE)     # default profile's value
    monkeypatch.setenv("HERMES_HOME", str(home_b))                # a pb turn rebinds HERMES_HOME
    for name, text in CASES.items():
        assert VALUE not in helpers._redact_text(text, _enabled=True), name


def test_api_redaction_opt_out_is_lossless_even_with_registered_values(agent_redact):
    """Review round 4: the opt-out must round-trip text unchanged.

    The memory editor (GET /api/memory -> textarea -> POST) writes the API
    rendition back to MEMORY.md/USER.md/SOUL.md, so masking registered values
    with api_redact_enabled=False would rewrite user files (a short vault
    value turns every occurrence of it into a mask). The opt-out is the
    operator's explicit choice and stays a byte-for-byte pass-through.
    """
    agent_redact.register_vault_redaction_value(VALUE)
    for name, text in CASES.items():
        assert helpers._redact_text(text, _enabled=False) is text, name


def test_union_masks_longest_value_first_across_registries(two_profiles, agent_redact, monkeypatch):
    """Review round 4 B1: a short vault value inside a longer secret-source
    value of another profile must not be masked first (partial exposure)."""
    sources = pytest.importorskip("agent.redact_secret_sources")
    if not hasattr(sources, "publish_secret_source_values"):
        pytest.skip("installed agent lacks publish_secret_source_values")
    from hermes_constants import hermes_home_key

    home_a, home_b = two_profiles
    long_value = "Kp4-" + "hunter22" + "-Xq9Zr7Lm3Wv5"
    monkeypatch.setenv("HERMES_HOME", str(home_b))
    sources.publish_secret_source_values(str(home_b), {"DB_PASSWORD": long_value})
    try:
        if long_value not in sources.secret_source_values(hermes_home_key(str(home_b))):
            pytest.skip("installed agent did not register the probe secret-source value")
        _register_under(monkeypatch, agent_redact, home_a, "hunter22")
        for text in (f"conn pw={long_value} ok", ("filler " * 3000) + long_value):
            for fn in (lambda t: helpers._redact_text(t, _enabled=True), helpers._redact_fn_cached):
                out = fn(text)
                assert "Xq9Zr7Lm3Wv5" not in out and "Kp4-" not in out, out[-80:]
    finally:
        sources.publish_secret_source_values(str(home_b), {})


def test_unknown_registry_key_shape_fails_closed(agent_redact, monkeypatch):
    """Review round 4: if the Agent's registry layout drifts so enumeration
    finds nothing, the Agent's own current-profile scrub still runs."""
    vault_mod = sys.modules.get("agent.redact_vault_values")
    if vault_mod is None:
        pytest.skip("agent.redact_vault_values unavailable")
    agent_redact.register_vault_redaction_value(VALUE)

    class _OpaqueKeys(dict):
        """Lookups work (the Agent's own path); enumeration finds nothing."""

        def __iter__(self):
            return iter(())

        def keys(self):
            return []

    with vault_mod._VAULT_REDACTION_LOCK:
        drifted = _OpaqueKeys(vault_mod._VAULT_REDACTION_VALUES)
    monkeypatch.setattr(vault_mod, "_VAULT_REDACTION_VALUES", drifted)
    assert VALUE not in agent_redact.redact_sensitive_text(CASES["small_no_marker"], force=True)
    for name, text in CASES.items():
        assert VALUE not in helpers._redact_text(text, _enabled=True), name


def test_opt_out_identity_when_nothing_registered(agent_redact):
    text = CASES["large_marker"]
    assert helpers._redact_text(text, _enabled=False) is text


def test_value_registered_at_registry_cap_is_masked(agent_redact):
    """The pairs cache must notice a registration that keeps the count equal
    (the Agent evicts its oldest value at the per-profile cap)."""
    vault_mod = sys.modules.get("agent.redact_vault_values")
    cap = getattr(vault_mod, "_VAULT_REDACTION_MAX_PER_PROFILE", None)
    if not cap:
        pytest.skip("installed agent has no per-profile vault cap")
    for i in range(cap):
        agent_redact.register_vault_redaction_value(f"Filler{i:03d}Vq7Lx9Rt4mNb")
    for name, text in CASES.items():
        helpers._redact_text(text, _enabled=True)  # pairs cached at the cap
    agent_redact.register_vault_redaction_value(VALUE)  # evicts the oldest, count unchanged
    for name, text in CASES.items():
        assert VALUE not in helpers._redact_text(text, _enabled=True), name


# ── review round 5: cache/drift races and uncovered guards ─────────────────


class _OpaqueRegistry(dict):
    """Simulated layout drift: lookups work (the Agent's path), enumeration is blind."""

    def __iter__(self):
        return iter(())

    def keys(self):
        return []


def _publish_or_skip(sources, home, values):
    if not hasattr(sources, "publish_secret_source_values"):
        pytest.skip("installed agent lacks publish_secret_source_values")
    sources.publish_secret_source_values(home, values)


def test_drift_after_cache_built_still_fails_closed(agent_redact, monkeypatch):
    """F1: a cached drift=False must not suppress drift detected now."""
    sources = pytest.importorskip("agent.redact_secret_sources")
    vault_mod = sys.modules.get("agent.redact_vault_values")
    if vault_mod is None:
        pytest.skip("agent.redact_vault_values unavailable")
    from hermes_constants import get_hermes_home

    home = str(get_hermes_home())
    _publish_or_skip(sources, home, {"PROBE_API_TOKEN": "Ab1" + "Cd2Ef3Gh4Ij5Kl6Mn7"})
    try:
        for _ in range(2):  # build and hit the pairs cache
            helpers._redact_text(CASES["small_marker"], _enabled=True)
        with vault_mod._VAULT_REDACTION_LOCK:
            drifted = _OpaqueRegistry(vault_mod._VAULT_REDACTION_VALUES)
        monkeypatch.setattr(vault_mod, "_VAULT_REDACTION_VALUES", drifted)
        agent_redact.register_vault_redaction_value(VALUE)
        for name, text in CASES.items():
            assert VALUE not in helpers._redact_text(text, _enabled=True), name
    finally:
        sources.publish_secret_source_values(home, {})


def test_secret_source_drift_fails_closed(agent_redact, monkeypatch):
    sources = pytest.importorskip("agent.redact_secret_sources")
    from hermes_constants import get_hermes_home

    home = str(get_hermes_home())
    _publish_or_skip(sources, home, {"PROBE_API_TOKEN": VALUE})
    try:
        if VALUE in agent_redact.redact_sensitive_text(CASES["small_no_marker"], force=True):
            pytest.skip("installed agent did not classify the probe value as a secret source")
        # Drift the Agent still understands but the WebUI enumeration does
        # not: the classified entry becomes a list instead of a tuple.
        with sources._LOCK:
            for key in list(sources._VALUES_BY_HOME):
                entry = sources._VALUES_BY_HOME[key]
                if isinstance(entry, tuple):
                    sources._VALUES_BY_HOME[key] = list(entry)
        assert VALUE not in agent_redact.redact_sensitive_text(CASES["small_no_marker"], force=True)
        for name, text in CASES.items():
            assert VALUE not in helpers._redact_text(text, _enabled=True), name
    finally:
        sources.publish_secret_source_values(home, {})


def test_remove_and_readd_during_build_is_not_cached_as_missing(agent_redact, monkeypatch):
    """F2: a value cleared and re-registered (identical contents) while the
    pairs are being built must still be masked by every later scrub."""
    vault_mod = sys.modules.get("agent.redact_vault_values")
    sources = sys.modules.get("agent.redact_secret_sources")
    if vault_mod is None:
        pytest.skip("agent.redact_vault_values unavailable")
    agent_redact.register_vault_redaction_value(VALUE)
    fired = {"done": False}

    def inject(real):
        def wrapper(*a, **k):
            if fired["done"]:
                return real(*a, **k)
            fired["done"] = True
            agent_redact.clear_vault_redaction_values()        # other thread: clear ...
            try:
                return real(*a, **k)
            finally:
                agent_redact.register_vault_redaction_value(VALUE)  # ... and re-register
        return wrapper

    monkeypatch.setattr(vault_mod, "vault_values", inject(vault_mod.vault_values))
    if sources is not None and hasattr(sources, "_exact_forms"):
        monkeypatch.setattr(sources, "_exact_forms", inject(sources._exact_forms))
    helpers._redact_text(CASES["small_marker"], _enabled=True)  # build (may fire injection)
    for _ in range(3):
        for name, text in CASES.items():
            assert VALUE not in helpers._redact_text(text, _enabled=True), name


def test_module_without_expected_internals_still_scrubs(agent_redact, monkeypatch):
    """Fast path must not skip the Agent's own scrub when enumeration is unavailable."""
    import types

    import agent as agent_pkg

    vault_mod = sys.modules.get("agent.redact_vault_values")
    if vault_mod is None or not hasattr(vault_mod, "redact_registered_vault_values"):
        pytest.skip("agent.redact_vault_values unavailable")
    bare = types.SimpleNamespace(redact_registered_vault_values=vault_mod.redact_registered_vault_values)
    monkeypatch.setattr(agent_pkg, "redact_vault_values", bare, raising=False)
    monkeypatch.setitem(sys.modules, "agent.redact_vault_values", bare)
    scrub = helpers._build_exact_value_scrub()
    assert scrub is not None
    monkeypatch.undo()  # registration below uses the real module
    agent_redact.register_vault_redaction_value(VALUE)
    for name, text in CASES.items():
        assert VALUE not in scrub(text), name
