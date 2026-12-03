"""Tests for the per-visitor request limits."""
from app.limits import HITS, allow


def test_a_key_is_refused_past_its_limit_until_the_window_passes():
    HITS.clear()
    assert allow("chat:60:1.2.3.4", 2, 60, now=0)
    assert allow("chat:60:1.2.3.4", 2, 60, now=1)
    assert not allow("chat:60:1.2.3.4", 2, 60, now=2)
    assert allow("chat:60:5.6.7.8", 2, 60, now=2)
    assert allow("chat:60:1.2.3.4", 2, 60, now=61)
