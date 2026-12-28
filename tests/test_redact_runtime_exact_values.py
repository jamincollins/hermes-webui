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


@pytest.mark.parametrize("name", sorted(CASES))
def test_registered_values_masked_even_when_api_redaction_disabled(agent_redact, name):
    """The Agent masks registered exact values with redaction off; the API must too."""
    agent_redact.register_vault_redaction_value(VALUE)
    out = helpers._redact_text(CASES[name], _enabled=False)
    assert VALUE not in out, name
    # Opt-out is otherwise honoured: pattern redaction does not run.
    marker_only = "token: " + helpers._SENSITIVE_CASE_MARKERS[0] + "A" * 24
    assert helpers._redact_text(marker_only, _enabled=False) == marker_only


def test_opt_out_identity_when_nothing_registered(agent_redact):
    text = CASES["large_marker"]
    assert helpers._redact_text(text, _enabled=False) is text
