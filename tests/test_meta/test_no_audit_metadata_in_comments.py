"""Meta-test: process/audit metadata must not accumulate in code comments.

Finding IDs, ``Wave N`` / ``loop iter N`` markers, bare date stamps and audit-directory names belong in git
history and the PR description, not in the source. They are also actively misleading over time: an audit ID
outlives the audit, and a date stamp on a guard tells the next reader nothing about WHY the guard exists.

This ships as a RATCHET rather than a clean gate. A sweep already removed the unambiguous marker forms from ``feature_selection`` and every stale ``suppressed
in <file>:<line>`` self-citation repo-wide, but a large tail remains where a date sits INSIDE a prose sentence and deleting it by regex would destroy the
meaning. Those are baselined; only NEW metadata fails. Drain the baseline by rewriting comments, then refresh it.

Refresh with::

    pytest tests/test_meta/test_no_audit_metadata_in_comments.py --refresh-audit-metadata-baseline
"""

from __future__ import annotations

import io
import re
import sys
import tokenize
from pathlib import Path

import orjson
import pytest


from tests.test_meta._gates_pass import pass_scan, text_of
from tests.test_meta._repo_files import PACKAGE_DIR, repo_files

pytestmark = pytest.mark.timeout(3600)  # the first test of the shared pass runs this worker's part of it

MLFRAME_DIR = PACKAGE_DIR
_BASELINE_PATH = Path(__file__).resolve().parent / "_audit_metadata_baseline.json"

_EXEMPT_PATH_FRAGMENTS = ("__pycache__", "tests", "legacy", "profiling", "explore")

# A comment carrying one of these is a preserved MEASUREMENT record, not process narration: the
# REJECTED-is-not-DELETED rule requires its date to stay, so the line is skipped entirely.
_SANCTIONED = re.compile(r"bench-attempt-rejected|VERDICT|RESULT \(|REJECTED", re.I)

_BANNED = {
    # "FE_STEP_B-8 fix", "(GPU_INFRA_A-11 fix," -- an audit finding ID.
    "finding-id": re.compile(r"\b[A-Z][A-Z_0-9]{4,}-\d+\b(?=\s*(?:fix|,|\)|:))"),
    # The audit directory itself.
    "audit-dir": re.compile(r"\bmrmr_audit_20\d\d-\d\d-\d\d\b"),
    "wave-marker": re.compile(r"\bWave\s+\d+"),
    "loop-iter": re.compile(r"\bloop\s+iter\s+\d+\b"),
    "date-stamp": re.compile(r"\b20\d\d-\d\d-\d\d\b"),
}

# A comment is a substring of its module's text, so a module whose text matches none of the banned patterns has no banned comment and is not tokenized.
_ANY_BANNED = re.compile("|".join(pat.pattern for pat in _BANNED.values()))

# ``Layer NN`` is the FE stack's own architecture vocabulary, not an audit marker -- deliberately NOT banned.


def _comment_lines(text: str):
    """Yield ``(lineno, comment_text)`` for real ``#`` comments only.

    Tokenizing (rather than scanning raw lines) keeps a ``#`` inside a string literal from being mistaken
    for a comment. Docstrings are left to prose review; this gate targets the comment stream.
    """
    try:
        for tok in tokenize.generate_tokens(io.StringIO(text).readline):
            if tok.type == tokenize.COMMENT:
                yield tok.start[0], tok.string
    except (tokenize.TokenError, IndentationError, SyntaxError):
        return


def _refresh_requested() -> bool:
    """True if ``--refresh-audit-metadata-baseline`` was passed on the pytest command line."""
    return "--refresh-audit-metadata-baseline" in sys.argv


def _comment_fingerprint(comment: str) -> str:
    """A stable, short identity for a comment: its own text, normalised and hashed.

    Whitespace is collapsed and the leading ``#`` dropped so a rewrap or a re-indent is not a new comment.
    Hashed rather than embedded verbatim to keep baseline keys short and free of quotes/newlines.
    """
    import hashlib
    import re as _re

    normalised = _re.sub(r"\s+", " ", comment.lstrip("#").strip())
    return hashlib.blake2b(normalised.encode("utf-8"), digest_size=8).hexdigest()


def _candidate_files() -> list[Path]:
    """The files this gate scans; the population canary asserts the list is not empty."""
    return [py for py in repo_files(MLFRAME_DIR) if not any(frag in py.parts for frag in _EXEMPT_PATH_FRAGMENTS)]


def _build_offending_set() -> set[str]:
    """``{"relpath::fingerprint:kind", ...}`` for every banned metadata marker in a comment.

    Keyed on the COMMENT's own text, not on the line it sits at. A line-numbered key made this ratchet fail on edits that added no finding whatsoever: inserting one
    constructor parameter shifted 26 comments and every one of them read as brand new, while the file's marker count was unchanged at 27. That happened three times
    in a single session, and each time the response is to refresh the baseline -- which is exactly the motion through which a REAL new finding would eventually be
    waved through unexamined.

    The line number is not part of the identity of "this comment carries a date stamp"; the comment is.
    """
    return {key for keys in _SCAN.results().values() for key in keys}


def _offending_in_text(text: str, rel: str) -> set[str]:
    """``{"rel::fingerprint:kind"}`` for every banned marker in the comments of one source text."""
    out: set[str] = set()
    if not _ANY_BANNED.search(text):
        return out
    for _lineno, comment in _comment_lines(text):
        if _SANCTIONED.search(comment):
            continue
        for kind, pat in _BANNED.items():
            if pat.search(comment):
                out.add(f"{rel}::{_comment_fingerprint(comment)}:{kind}")
    return out


_SCAN = pass_scan(_candidate_files, lambda py: _offending_in_text(text_of(py), py.relative_to(MLFRAME_DIR).as_posix()))


def test_audit_metadata_detector_catches_each_marker_and_passes_clean_and_sanctioned_comments():
    """Each banned marker kind is reported in a comment; a plain comment, a string literal and a sanctioned record are not."""
    flagged = _offending_in_text("x = 1  # Wave 3 cleanup\ny = 2  # measured 2026-01-02\nz = 3  # loop iter 4\n", "m.py")
    assert {k.rsplit(":", 1)[1] for k in flagged} == {"wave-marker", "date-stamp", "loop-iter"}
    assert {k.rsplit(":", 1)[1] for k in _offending_in_text("# FE_STEP_B-8 fix applied\n", "m.py")} == {"finding-id"}
    assert _offending_in_text("# explains why the loop is bounded\ns = '# Wave 3'\n", "m.py") == set()
    assert _offending_in_text("# REJECTED 2026-01-02: slower\n", "m.py") == set()


def test_no_new_audit_metadata_in_comments():
    """No comment gains a finding ID, wave/iter marker, audit-dir name or date stamp beyond the baseline."""
    if _refresh_requested() or not _BASELINE_PATH.exists():
        _BASELINE_PATH.write_text(orjson.dumps(sorted(_build_offending_set()), option=orjson.OPT_INDENT_2).decode("utf-8"), encoding="utf-8")
        pytest.skip("audit-metadata baseline written")
    current = _build_offending_set()

    baseline = set(orjson.loads(_BASELINE_PATH.read_bytes()))
    added = current - baseline
    drained = baseline - current
    if drained:
        print(f"DRAINED {len(drained)} audit-metadata comment(s); refresh the baseline to lock the win in.", file=sys.stderr)

    assert not added, (
        f"{len(added)} comment(s) gained audit/process metadata. Finding IDs, 'Wave N' / 'loop iter N' markers, "
        "audit-directory names and date stamps belong in git history and the PR description -- a comment should "
        "say WHY the code is the way it is, which outlives any of them. Strip the marker and keep the prose. "
        "A preserved measurement record (bench-attempt-rejected / VERDICT / RESULT) is exempt and keeps its date."
        "\n  " + "\n  ".join(sorted(added))
    )
