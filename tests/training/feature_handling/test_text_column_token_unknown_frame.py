"""Text-column content token must not collapse unknown frame types onto one cache slot."""

from __future__ import annotations

from mlframe.training.feature_handling.apply import _text_column_content_token


def test_distinct_unknown_frames_get_distinct_tokens():
    """Two live non-polars, non-pandas objects never share the literal 0 token."""
    a, b = {"t": ["x"]}, {"t": ["x"]}
    ta, tb = _text_column_content_token(a, "t"), _text_column_content_token(b, "t")
    assert ta != 0
    assert tb != 0
    assert ta != tb
