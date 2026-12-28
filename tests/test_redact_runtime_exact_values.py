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
