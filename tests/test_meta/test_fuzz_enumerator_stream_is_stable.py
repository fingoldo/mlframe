"""The fuzz enumerator's axis draws and combo construction keep producing the same combos for a given seed.

Fuzz tests refer to specific combos by seed, so a faster ``_sample_axes`` / ``_build_combo`` must reproduce the random stream and every
field value exactly. The digest below was taken from the implementation that drew with ``rng.choice`` and built each combo twice
(``FuzzCombo(...)`` then ``dataclasses.replace``).
"""

from __future__ import annotations

import hashlib
import random

from tests.training._fuzz_combo import enumerator

_GOLDEN_DIGEST = "6d9b7e3d79c5fc0bddaffe3a1c38471f"  # pragma: allowlist secret


def _digest() -> str:
    """Digest of 25 sampled axis dicts and the combos built from them."""
    rng = random.Random(11)
    out = []
    for i in range(25):
        axes = enumerator._sample_axes(rng)
        combo = enumerator._build_combo(("cb", "lgb") if i % 2 else ("hgb",), axes, i)
        out.append((sorted(axes.items(), key=lambda kv: kv[0]), repr(combo)))
    return hashlib.md5(repr(out).encode()).hexdigest()  # nosec B324 -- fingerprint, not security


def test_axis_draws_and_built_combos_match_the_recorded_digest():
    """Same seed, same axes and same combos as before the draw loop was inlined and the double construction removed."""
    assert _digest() == _GOLDEN_DIGEST


def test_sample_axes_consumes_the_stream_like_rng_choice():
    """The inlined draw leaves the generator in the state ``rng.choice`` per axis would leave it in."""
    a, b = random.Random(5), random.Random(5)
    drawn = enumerator._sample_axes(a)
    expected = {name: b.choice(values) for name, values in enumerator.AXES.items()}
    assert drawn == expected
    assert a.getstate() == b.getstate()
