"""Copy-on-write scrubbing must be output-equivalent to the deep-copy scrub.

``scrub_internal_replay_fields(..., cow=True)`` shares clean records and
subtrees instead of deep-copying them, for callers whose output is serialized
and discarded (the public display projection).  The deep-copy default must
remain byte-identical for the streaming and import boundaries, which rely on
snapshot semantics for live or parsed data.

Contract verified here:
  1. cow output == deep-copy output (deep equality) over a representative
     corpus of message/tool-call/content-part records;
  2. clean records are SHARED (identity) under cow, and dirty records are
     still stripped of every internal replay alias;
  3. the default (no cow) still deep-copies — snapshot semantics intact;
  4. the display projection never mutates its input.
"""
import copy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from api import helpers  # noqa: E402
from api.helpers import (  # noqa: E402
    _PUBLIC_MESSAGE_INTERNAL_FIELDS,
    _public_message_projection,
    _scrub_message_record,
    scrub_internal_replay_fields,
)

_INTERNAL = sorted(_PUBLIC_MESSAGE_INTERNAL_FIELDS)
_ALIAS_KEY = _INTERNAL[0] if _INTERNAL else "_replay_alias"
_ALIAS_KEY_2 = _INTERNAL[1] if len(_INTERNAL) > 1 else "_replay_alias_2"


def _corpus():
    """Representative records: clean, dirty, nested, opaque, non-dict."""
    return [
        # clean scalar-content message (fully shareable)
        {"role": "user", "content": "hello", "created_at": 1.0},
        # clean list-content message (rebuild; parts shareable)
        {
            "role": "assistant",
            "content": [
                {"type": "text", "text": "one"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAA"}},
            ],
            "finish_reason": "stop",
        },
        # dirty message: internal aliases at message level
        {
            "role": "assistant",
            "content": "text",
            _ALIAS_KEY: "private-1",
            _ALIAS_KEY_2: {"nested": "private-2"},
        },
        # dirty message with list content AND internal aliases
        {
            "role": "tool",
            "tool_call_id": "tc-1",
            "content": [{"type": "text", "text": "result"}],
            _ALIAS_KEY: "private-3",
        },
        # message with tool_calls: clean envelope
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call-1",
                    "type": "function",
                    "function": {
                        "name": "terminal",
                        "arguments": '{"command": "ls"}',
                    },
                },
            ],
        },
        # message with tool_calls: dirty envelope + dirty call record
        {
            "role": "assistant",
            "content": "using tool",
            "tool_calls": [
                {
                    "id": "call-2",
                    "function": {
                        "name": "read_file",
                        "arguments": "{}",
                        _ALIAS_KEY: "private-4",
                    },
                    _ALIAS_KEY_2: "private-5",
                },
            ],
        },
        # api_content sidecar (stripped by default; kept when requested)
        {
            "role": "assistant",
            "content": "visible",
            "api_content": "provider-shaped",
        },
        # opaque business payload that must stay byte-for-byte intact
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": "see",
                    "messages": ["not-a-transcript", {"role": "user"}],
                    "tool_calls": [{"function": {"messages": "opaque"}}],
                },
            ],
        },
        # non-dict records
        "bare string",
        ["list", "not", "messages"],
        None,
        42,
    ]


def _strip_internal(record):
    return {k: v for k, v in record.items() if k not in _PUBLIC_MESSAGE_INTERNAL_FIELDS}


def test_cow_output_equals_deep_copy_over_corpus():
    for msg in _corpus():
        deep = _scrub_message_record(copy.deepcopy(msg))
        cow = _scrub_message_record(copy.deepcopy(msg), cow=True)
        assert cow == deep, f"cow output diverged for {msg!r}"
        default = _scrub_message_record(copy.deepcopy(msg))
        assert default == deep


def test_cow_shares_clean_records_and_strips_dirty_ones():
    # Clean scalar message: shared as-is.
    clean = {"role": "user", "content": "hello"}
    assert _scrub_message_record(clean, cow=True) is clean

    # Clean list-content message: new dict, but parts are shared.
    part = {"type": "text", "text": "one"}
    msg = {"role": "assistant", "content": [part]}
    out = _scrub_message_record(msg, cow=True)
    assert out is not msg
    assert out["content"] is not msg["content"]
    assert out["content"][0] is part

    # Dirty message: rebuilt, aliases stripped, NOT shared.
    dirty = {"role": "tool", "content": "r", _ALIAS_KEY: "secret", _ALIAS_KEY_2: "x"}
    out = _scrub_message_record(dirty, cow=True)
    assert out is not dirty
    for key in _INTERNAL:
        assert key not in out
    assert out == _strip_internal(dirty)

    # Dirty tool-call envelope: stripped under cow too.
    tc = {
        "id": "c1",
        "function": {"name": "f", "arguments": "{}", _ALIAS_KEY: "secret"},
        _ALIAS_KEY_2: "secret2",
    }
    out = _scrub_message_record({"role": "assistant", "tool_calls": [tc]}, cow=True)
    call = out["tool_calls"][0]
    assert _ALIAS_KEY_2 not in call
    assert _ALIAS_KEY not in call["function"]
    assert call["function"]["name"] == "f"


def test_default_scrub_keeps_snapshot_deep_copy_semantics():
    """Streaming/import callers (no cow) must still get private deep copies."""
    part = {"type": "text", "text": "one"}
    msg = {"role": "assistant", "content": [part], "tool_calls": [
        {"id": "c1", "function": {"name": "f", "arguments": "{}"}}
    ]}
    out = _scrub_message_record(msg)
    assert out is not msg
    assert out["content"] is not msg["content"]
    assert out["content"][0] is not part
    assert out["content"][0] == part
    assert out["tool_calls"] is not msg["tool_calls"]
    assert out["tool_calls"][0]["function"] is not msg["tool_calls"][0]["function"]

    # Entry point default unchanged: deep copy, aliases stripped.
    dirty = {"role": "user", "content": "x", _ALIAS_KEY: "secret"}
    out = scrub_internal_replay_fields([dirty], message_records=True)[0]
    assert out is not dirty
    assert _ALIAS_KEY not in out
    assert out["content"] == "x"

    # cow=True at the entry point matches the default output.
    cow_out = scrub_internal_replay_fields([copy.deepcopy(dirty)], message_records=True, cow=True)[0]
    assert cow_out == out


def test_api_content_handling_unchanged():
    msg = {"role": "assistant", "content": "v", "api_content": "p"}
    # Default: api_content stripped everywhere (public boundary).
    assert "api_content" not in _scrub_message_record(copy.deepcopy(msg))
    assert "api_content" not in _scrub_message_record(copy.deepcopy(msg), cow=True)
    # preserve: kept under both modes.
    kept = _scrub_message_record(copy.deepcopy(msg), preserve_api_content=True)
    kept_cow = _scrub_message_record(copy.deepcopy(msg), preserve_api_content=True, cow=True)
    assert kept == kept_cow
    assert kept["api_content"] == "p"
    # preserve with empty api_content: not kept (falsy guard), both modes.
    empty = {"role": "assistant", "content": "v", "api_content": ""}
    assert "api_content" not in _scrub_message_record(copy.deepcopy(empty), preserve_api_content=True)
    assert "api_content" not in _scrub_message_record(copy.deepcopy(empty), preserve_api_content=True, cow=True)


def test_projection_never_mutates_input():
    """The display projection must leave the session's records untouched."""
    for msg in _corpus():
        if not isinstance(msg, dict):
            continue
        before = copy.deepcopy(msg)
        _public_message_projection(msg, _enabled=True, _active_turn_token=None)
        assert msg == before, f"projection mutated its input: {msg!r}"


def test_projection_cow_still_strips_and_redacts():
    """cow must not weaken the public contract: aliases gone, secrets redacted."""
    # Proven redaction shape from tests/test_security_redaction.py: a
    # credential=<prefix><suffix> assignment is masked by the hard redactor
    # under a bare pytest process. The prefix comes from the runtime marker
    # table so no credential-shaped literal sits in source.
    marker = next(
        m for m in helpers._SENSITIVE_CASE_MARKERS
        if len(m) == 4 and m.endswith(chr(95))
    )
    secret = marker + "TestCredential1234567890"
    msg = {
        "role": "assistant",
        "content": [
            {"type": "text", "text": f"credential={secret} and docs https://example.invalid"}
        ],
        _ALIAS_KEY: "private-alias",
        "tool_calls": [
            {"id": "c1", "function": {"name": "f", "arguments": "{}"}, _ALIAS_KEY: "a2"}
        ],
    }
    item = _public_message_projection(msg, _enabled=True, _active_turn_token=None)
    assert _ALIAS_KEY not in item
    assert secret not in str(item)
    # Source record untouched.
    assert _ALIAS_KEY in msg
    assert msg["tool_calls"][0][_ALIAS_KEY] == "a2"