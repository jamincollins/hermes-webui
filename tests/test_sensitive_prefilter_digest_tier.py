"""Second-tier (digest-keyed) sensitive-prefilter memo.

The text-keyed LRU in front of the prefilter retains its keys, so it must stay
small (8192 entries, <=2 KiB strings) and thrashed on a large transcript; the
digest tier keeps a 16-byte keyed BLAKE2b digest instead, so it can hold every
string of several large transcripts at bounded cost.

Contract verified here:
  1. the tiered verdict equals the uncached scan on a corpus that exercises
     every marker class, including telegram/discord/phone regex branches;
  2. strings above the LRU byte gate are memoized (scan runs once);
  3. a verdict memoized under the tier is served without rescanning, and an
     LRU eviction falls back to the tier rather than rescanning;
  4. the memo is bounded and evicts in insertion order;
  5. the digest is keyed: an unkeyed BLAKE2b of the same text is not the key.
"""
import collections
import hashlib
import random
import time
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from api import helpers  # noqa: E402


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    helpers._might_contain_sensitive_text_lru.cache_clear()
    # Fresh memo of the MODULE's own container type, so the eviction-cost test
    # exercises the real structure rather than one chosen by the test.
    monkeypatch.setattr(
        helpers,
        "_sensitive_prefilter_digest_memo",
        type(helpers._sensitive_prefilter_digest_memo)(),
    )
    yield
    helpers._might_contain_sensitive_text_lru.cache_clear()


def _corpus():
    rnd = random.Random(9767)
    words = ["lorem", "ipsum", "status", "12:30", "http", "done", "x"]
    texts = []
    for marker in list(helpers._SENSITIVE_CASE_MARKERS) + list(helpers._SENSITIVE_LOWER_MARKERS):
        texts.append(f"prefix {marker}Abc123 suffix")
        texts.append(f"PREFIX {marker.upper()} tail")
    texts += [
        "bot" + "1234567890" + ":" + "A" * 35,          # telegram shape
        "1234567:" + "A" * 35,                           # too-short digit run
        "ping <@" + "1" * 18 + "> now",                  # discord mention
        "ping <@" + "1" * 5 + ">",                       # not a mention
        "call +14155550123 today",                       # phone shape
        "a+14155550123b",                                # phone glued to word
        "plain text with no markers at all",
        "",
    ]
    for _ in range(200):
        texts.append(" ".join(rnd.choice(words) for _ in range(rnd.randint(1, 40))))
    # Large strings, well above the 2 KiB LRU byte gate.
    big = "lorem ipsum " * 600
    texts += [big, big + " sk-" + "B" * 30, big + " +14155550123 ", big.upper()]
    return texts


def test_tiered_verdict_equals_uncached_scan():
    for text in _corpus():
        expected = helpers._might_contain_sensitive_text_uncached(text)
        assert helpers._might_contain_sensitive_text(text) is expected, text[:60]
        # Second call (served from a memo tier) must agree too.
        assert helpers._might_contain_sensitive_text(text) is expected, text[:60]


def test_phone_and_regex_branches_still_trip():
    assert helpers._might_contain_sensitive_text("call +14155550123 today") is True
    assert helpers._might_contain_sensitive_text("ping <@" + "1" * 18 + ">") is True
    assert helpers._might_contain_sensitive_text("bot1234567890:" + "A" * 35) is True
    assert helpers._might_contain_sensitive_text("nothing here") is False


def test_large_strings_are_memoized(monkeypatch):
    calls = []
    real = helpers._might_contain_sensitive_text_uncached

    def counting(text):
        calls.append(len(text))
        return real(text)

    monkeypatch.setattr(helpers, "_might_contain_sensitive_text_uncached", counting)
    big = "clean filler " * 400
    assert sys.getsizeof(big) > helpers._SENSITIVE_PREFILTER_MAX_ENTRY_BYTES
    for _ in range(5):
        assert helpers._might_contain_sensitive_text(big) is False
    assert calls == [len(big)], "large string rescanned instead of memoized"


def test_lru_eviction_falls_back_to_digest_tier(monkeypatch):
    calls = []
    real = helpers._might_contain_sensitive_text_uncached

    def counting(text):
        calls.append(text)
        return real(text)

    monkeypatch.setattr(helpers, "_might_contain_sensitive_text_uncached", counting)
    small = "small clean string"
    helpers._might_contain_sensitive_text(small)
    helpers._might_contain_sensitive_text_lru.cache_clear()  # simulate LRU eviction
    helpers._might_contain_sensitive_text(small)
    assert calls == [small], "LRU miss rescanned instead of using the digest tier"


def test_memo_is_bounded_and_fifo(monkeypatch):
    monkeypatch.setattr(helpers, "_SENSITIVE_PREFILTER_DIGEST_MEMO_MAX", 4)
    texts = [f"bounded text {i} " * 200 for i in range(7)]
    for text in texts:
        helpers._might_contain_sensitive_text(text)
    memo = helpers._sensitive_prefilter_digest_memo
    assert len(memo) == 4
    kept = [helpers._sensitive_prefilter_digest(t) for t in texts[-4:]]
    assert list(memo) == kept


def test_digest_is_keyed():
    text = "keyed digest probe"
    unkeyed = hashlib.blake2b(text.encode("utf-8"), digest_size=16).digest()
    assert helpers._sensitive_prefilter_digest(text) != unkeyed
    assert len(helpers._sensitive_prefilter_digest(text)) == 16


def test_lone_surrogates_do_not_raise():
    text = "broken \ud800 surrogate " * 300
    assert helpers._might_contain_sensitive_text(text) is helpers._might_contain_sensitive_text_uncached(text)


def test_saturated_eviction_stays_cheap(monkeypatch):
    """Review D1: at the real cap, FIFO eviction must be O(1) per insert.

    A plain dict evicted with ``pop(next(iter(d)))`` measured 10.1s for 200k
    evicting inserts at this cap (dummy-slot rescans under the lock);
    OrderedDict.popitem(last=False) measured 0.2s. The scan is stubbed out so
    this times only digest + memo work; the bound is ~10x the good case.
    """
    monkeypatch.setattr(helpers, "_might_contain_sensitive_text_uncached", lambda text: False)
    cap = helpers._SENSITIVE_PREFILTER_DIGEST_MEMO_MAX
    tiered = helpers._might_contain_sensitive_text_tiered
    for i in range(cap):
        tiered(f"fill-{i}")
    assert len(helpers._sensitive_prefilter_digest_memo) == cap
    t0 = time.perf_counter()
    for i in range(200_000):
        tiered(f"evict-{i}")
    elapsed = time.perf_counter() - t0
    assert len(helpers._sensitive_prefilter_digest_memo) == cap
    assert elapsed < 4.0, f"200k evicting inserts took {elapsed:.2f}s"
