"""Wire the cross-project checks py-ci-shared ships that mlframe never ran.

Every rule below is implemented and unit-tested in ``py_ci_shared``; this module is purely the consumption point plus this repo's own allowlists. mlframe
consumed three of roughly forty-six shared checks, so maintained and directly-applicable rules sat unused while the findings they cover kept landing here -- the
same gap pyutilz closed with its own `test_shared_checks_wired.py`, which this mirrors.

Keeping them in ONE file makes "which shared checks does this repo actually run?" answerable by reading a
single import block, rather than by grepping for `py_ci_shared` across a hundred-odd meta modules.

Checks already covered by a first-party mlframe meta test are deliberately NOT re-wired here: the LOC budget (`test_no_file_over_1k_loc.py`), import cycles
(`test_no_import_cycles.py`), the code-audit ratchet (`test_code_audit_baseline.py`, which also catches mutable default arguments), README env-var parity
(`test_readme_env_var_parity.py`) and per-job CI timeouts (`test_x_cicd_dependencies_fixes.py`). Duplicating those would give two baselines for one rule.

Runtime: file reads plus a TOML parse. No network, no imports of mlframe itself.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from py_ci_shared._core.perfile import checked_per_file, run_check

from tests.test_meta._gates_pass import gates

pytestmark = [pytest.mark.timeout(3600), pytest.mark.xdist_group("shared_gates")]  # the first gate test runs the whole shared pass, on one worker

REPO_ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS_DIR = REPO_ROOT / ".github" / "workflows"
PYPROJECT = REPO_ROOT / "pyproject.toml"

# The prose files this repo maintains at the root. `docs/` is out of scope: mkdocs resolves relative links
# against the BUILT site, not the repo root, so a valid mkdocs link reads as dead to a filesystem resolver.
PROSE_FILES = ("README.md", "CONTRIBUTING.md", "CHANGELOG.md", "TESTING.md")

# Deliberately empty: a `continue-on-error: true` inside a BLOCKING workflow turns a gate into a green no-op, and this repo keeps its advisory lint bundle in
# separate warn-only hooks rather than inside blocking jobs. An empty allowlist means any such step has to be justified here rather than appearing silently.
_REVIEWED_ADVISORY_STEPS: set[str] = {
    # Depends on stub availability in a bare environment holding only the wheel and py.typed, which is not this repo's to guarantee: a missing third-party stub is a
    # fact about that package, not a defect here. It exists to surface a public signature annotated with a name that is not exported -- which type-checks in-repo and
    # breaks every consumer -- so its output is worth reading and its verdict is not worth gating on.
    "Type-check the public surface from a consumer position",
    # Sizing a warning class, not enforcing one. The RuntimeWarning filter was measured clean on tests/metrics + tests/calibration + tests/evaluation (1592 tests);
    # this job produces the same number for the feature-engineering and feature-selection trees, where the kernels that emit those warnings live. It becomes blocking
    # by moving the filter into pyproject's filterwarnings once it reads zero, at which point this job and this entry both go away.
    "RuntimeWarning census (advisory)",
    # Several dependency floors are known-optimistic and nobody has measured how many. Blocking on the first run would red the weekly schedule on pre-existing debt
    # rather than on a regression. Flip it once the count is zero.
    "install + smoke at declared floors",
    # Three of these hooks are auto-fixers whose failure mode on a fresh checkout is "I rewrote your files", and nobody has measured how many files that touches. The
    # job exists to close the gap that detect-secrets and shellcheck were enforced only on a machine with hooks installed -- bypassed by --no-verify and by any fork
    # PR. Flip it off once a run reads clean.
    "hooks with no CI counterpart",
    # The declared CVE floors are behind by several advisories and the fixes are sitting in open dependabot
    # PRs, so this reports known debt, not a regression. Flip it off once that backlog is merged.
    "known CVEs in the locked graph (advisory)",
}

# pyutilz and py-ci-shared are first-party upstreams owned by this repo's own maintainer, so the supply-chain threat a commit-SHA pin defends against does not
# apply -- whoever could move those refs could push here directly. They are pinned anyway (see the twelve pin sites across the workflows), for reproducibility
# rather than for security; this prefix list only exempts them from the THIRD-PARTY pinning rule.
_FIRST_PARTY_GIT_PREFIXES = (
    "git+https://github.com/fingoldo/py-ci-shared",
    "git+https://github.com/fingoldo/pyutilz",
)


def _workflow_names() -> list[str]:
    """Every workflow file, so a newly added one is covered without editing this module."""
    return sorted(p.name for p in WORKFLOWS_DIR.glob("*.yml"))


@pytest.mark.parametrize("workflow_name", _workflow_names())
def test_no_undeclared_continue_on_error(workflow_name: str):
    """`continue-on-error: true` turns a blocking gate into a green no-op.

    Parametrised per workflow so the failure names the file rather than handing back one combined blob.
    """
    from py_ci_shared.ci_workflow_gate import assert_continue_on_error_is_reviewed

    assert_continue_on_error_is_reviewed(WORKFLOWS_DIR / workflow_name, reviewed_advisory_steps=_REVIEWED_ADVISORY_STEPS)


def test_declared_entry_points_resolve():
    """Every console script / entry point imports and exposes the attribute it names.

    A broken entry point is invisible until someone installs the package and runs the command, which no test in this repo otherwise does.
    """
    from py_ci_shared.entry_points_resolvable import assert_all_entry_points_resolvable

    assert_all_entry_points_resolvable(PYPROJECT)


def test_no_phantom_markdown_links():
    """Every markdown link in the maintained root prose resolves to a real file.

    A dead link in README/CONTRIBUTING is the first thing a new reader hits and the last thing anyone checks.
    """
    from py_ci_shared.phantom_markdown_links import assert_no_phantom_markdown_links

    existing = [REPO_ROOT / name for name in PROSE_FILES if (REPO_ROOT / name).exists()]
    assert existing, "none of the expected prose files exist, so this check would pass by looking at nothing"
    assert_no_phantom_markdown_links(md_files=existing, repo_root=REPO_ROOT)


def test_pyproject_declares_no_unpinned_git_dependency():
    """A `git+https` direct reference in [project] makes the sdist/wheel unpublishable on PyPI.

    pyutilz is documented in a comment there rather than declared as a git URL for exactly that reason; this
    fails on the commit that turns the comment into a real dependency.
    """
    from py_ci_shared.git_dependency_pins import assert_all_git_dependencies_pinned

    assert_all_git_dependencies_pinned(PYPROJECT, allow_unpinned_url_prefixes=_FIRST_PARTY_GIT_PREFIXES)


def test_dev_requirements_git_dependencies_are_pinned_or_first_party():
    """A THIRD-PARTY git dependency must carry a full commit SHA; only the maintainer's own upstreams float."""
    from py_ci_shared.git_dependency_pins import assert_all_git_dependencies_pinned

    # First-party upstreams are pinned too (no exemption): every py-ci-shared ref is held to one SHA by the pin test.
    assert_all_git_dependencies_pinned(REPO_ROOT / "requirements-dev.txt")


def _scan_from_imports():
    """Call the shared gate; registered for the shared pass."""
    from py_ci_shared.unresolved_imports import assert_all_from_imports_resolve

    assert_all_from_imports_resolve(
        # scripts/ is scanned too (the former top-level profiling/ and benchmarks/ now live under src/**/_benchmarks and are inside src). They sit outside `testpaths`, so
        # nothing collects them and CI stays green while they rot: a package reorganisation left 9 dead module paths across 23 import sites there, and every one of those
        # reproducibility benchmarks was silently unrunnable -- anyone returning to re-measure a perf claim got a ModuleNotFoundError, not a number.
        scan_roots=[REPO_ROOT / "src", REPO_ROOT / "tests", REPO_ROOT / "scripts"],
        package_roots=[REPO_ROOT / "src"],
        resolvable_prefixes=("mlframe",),
        allowlist=(),
    )


_from_imports = gates.add(_scan_from_imports)


def test_every_from_import_resolves():
    """A `from X import Y` naming something X does not define is invisible until that code loads.

    At module scope it is an ImportError at COLLECTION, and pytest-split collects the whole tree in every shard -- one removed helper took 39 of 40 shards red here.
    Inside a function it waits for the branch: a `from ..linear_model import LinearRegression` in the `if self.regressor is None:` arm of
    `ESTransformedTargetRegressor.fit` broke the DOCUMENTED DEFAULT while every test passing an explicit regressor stayed green, and `mlframe.linear_model` never
    existed at all.

    Static resolution -- the target is parsed, never imported -- so this costs no side effects and covers modules whose imports are expensive or hardware-dependent.
    """
    _from_imports()


def _epsilon_padded_check():
    """The per-file form of :func:`_scan_epsilon_padded`."""
    from py_ci_shared.epsilon_padded_denominators import assert_no_epsilon_padded_power_denominators

    return assert_no_epsilon_padded_power_denominators.per_file(
        [REPO_ROOT / "src"],
        exclude=("_benchmarks", "_cpx36_baseline"),
    )


@checked_per_file(_epsilon_padded_check)
def _scan_epsilon_padded():
    """Call the shared gate; registered for the shared pass."""
    run_check(_epsilon_padded_check())


_epsilon_padded = gates.add(_scan_epsilon_padded)


def test_no_epsilon_padded_power_denominators():
    """`a / (b + 1e-12)` is safe while b's scale sits near 1, and unsafe the moment b is a power.

    A power falls off geometrically, so a fixed pad stops being negligible at ordinary inputs and starts deciding the result -- with nothing raising. Both instances
    this caught lived in spatial.py and passed their own suites, whose fixtures used coordinates of order 1 where the pad genuinely is negligible:
    `k / (r**d + 1e-12)` returned 9.999e12 for a true 1e17 at d=8, r=0.01, and `1.0 / (dist**power + 1e-12)` turned inverse-distance weights into [0.282, 0.282,
    0.266, 0.170] where the true weights were [0.940, 0.059, 0.0015, 0.0001] -- an almost unweighted average.

    `_benchmarks` is excluded: a frozen bench copy is meant to keep the shape it was frozen with, which is the whole point of comparing against it.
    """
    _epsilon_padded()


def _hash_of_copy_check():
    """The per-file form of :func:`_scan_hash_of_copy`."""
    from py_ci_shared.hash_fed_by_array_copy import assert_no_hash_fed_by_array_copy

    return assert_no_hash_fed_by_array_copy.per_file([REPO_ROOT / "src"], exclude=("_benchmarks", "_cpx36_baseline"))


@checked_per_file(_hash_of_copy_check)
def _scan_hash_of_copy():
    """Call the shared gate; registered for the shared pass."""
    run_check(_hash_of_copy_check())


_hash_of_copy = gates.add(_scan_hash_of_copy)


def test_no_hash_is_fed_by_an_array_copy():
    """`h.update(a.tobytes())` allocates a second copy of the whole array purely to be hashed.

    `mlframe._array_buffer.array_buffer(a)` hands the hash the existing buffer and produces the identical digest. The sites this replaced hashed whole training
    frames -- a KeyBank fingerprint over X_train, a collinearity cache key over the feature matrix, an RFECV signature over X and y -- on data this package sizes in
    the tens of gigabytes, with the copy paid on every cache lookup.

    The rewrite originally landed as `np.ascontiguousarray(a).data`, spelled out at each site, and that form RAISES on datetime64 and timedelta64: they have no
    buffer-protocol format. `data_signature` crashed on any pandas frame carrying a datetime column until the sites were routed through the leaf helper instead. See
    tests/test_meta/test_array_buffer_is_the_one_way_to_feed_a_hash.py, which also gates the form from reappearing.

    Sites where the rewrite does not apply are not reported: `hash()` and dict keys need a hashable object
    and a memoryview is not one, and a `+`-joined payload has to be restructured rather than substituted.
    """
    _hash_of_copy()

def test_repo_hygiene():
    """No tracked generated files, and no numeric CI gate that passes when its own input broke.

    This one paid for itself immediately: `codecov-full.yml` compared `$count` numerically without proving it non-empty, so a failed `gh api` query printed
    "Skipping run N (0 artifacts)" -- reporting a BROKEN QUERY as a confirmed absence and walking past a run that may have had the data.
    """
    from py_ci_shared.repo_hygiene import assert_repo_hygiene

    assert_repo_hygiene(REPO_ROOT, workflows_dir=WORKFLOWS_DIR)


def test_workflow_paths_exist():
    """Every path a workflow references resolves; a renamed script silently stops being run otherwise."""
    from py_ci_shared.ci_workflow_paths import assert_workflow_paths_exist

    assert_workflow_paths_exist(WORKFLOWS_DIR, REPO_ROOT)


def test_no_count_claim_mismatches():
    """A prose sentence claiming "N of them" must match the list it introduces."""
    from py_ci_shared.phantom_code_references import assert_no_count_claim_mismatches

    assert_no_count_claim_mismatches([REPO_ROOT / name for name in PROSE_FILES if (REPO_ROOT / name).exists()])


# Nothing here is intentionally excluded from CI: the main run is PATHLESS (`pytest -m "not slow and not gpu ..."` collects from rootdir), so every tests/<subdir>
# is reached. An empty set therefore means any NEW subdir that no job collects has to be justified here rather than silently gating nothing.
_INTENTIONALLY_UNREACHED_TEST_DIRS: set = set()


def test_every_test_subdir_is_reachable_from_ci():
    """A new tests/<subdir> that no CI job collects gates nothing.

    Wiring this needed an upstream fix first (py-ci-shared 407cc90): the pathless-invocation detector read pytest-split's `--splits 10 --group 1` values as
    positional test paths, so this repo's pathless run looked targeted and all 20 subdirs came back unreached. Whitelisting them would have recorded a falsehood --
    they are collected -- so the check was fixed rather than silenced.
    """
    from py_ci_shared.ci_test_dir_reachability import assert_every_test_subdir_reachable

    assert_every_test_subdir_reachable(
        repo_root=REPO_ROOT,
        workflows_dir=WORKFLOWS_DIR,
        intentionally_unreached=_INTENTIONALLY_UNREACHED_TEST_DIRS,
    )


# Stale comments are RATCHETED rather than gated outright: `src/` carries 23 of them, and a hard gate would simply be red from the day the check is wired, which
# teaches everyone to ignore it. The baseline freezes what exists so no NEW stale TODO or commented-out call can appear, and the set can only shrink.
_STALE_COMMENT_BASELINE = Path(__file__).resolve().parent / "_stale_comment_baseline.json"


def _stale_comment_keys() -> dict:
    """Current stale comments as {stable key: description}.

    Keyed on `path::<comment text>` rather than `path:line`, because the age check reports a line number and ANY edit above a comment would otherwise present it as
    a brand-new finding. The comment text is what identifies it; where it sits in the file is not.
    """
    from py_ci_shared.stale_comment_age import find_stale_comments

    out: dict = {}
    for problem in find_stale_comments(REPO_ROOT, ["src"], max_age_days=30, require_issue_ref=True):
        location, _, description = problem.partition(": ")
        path = location.rsplit(":", 1)[0]
        snippet = description.split("`")[1] if "`" in description else description
        out[f"{path}::{snippet.strip()}"] = description.strip()
    return out


def test_no_new_stale_todos():
    """A TODO that outlives its own deadline is a decision nobody made, not a plan.

    Refresh via `python tests/test_meta/regen_baselines.py` -- and only after confirming the new entries are genuinely accepted, never to get past a failure.
    """
    import orjson

    found = _stale_comment_keys()
    accepted = orjson.loads(_STALE_COMMENT_BASELINE.read_bytes()) if _STALE_COMMENT_BASELINE.exists() else {}

    new = {k: v for k, v in found.items() if k not in accepted}
    assert not new, "new stale comment(s) -- do it, delete it, or reference an issue:\n  " + "\n  ".join(f"{k}: {v}" for k, v in sorted(new.items()))

    drained = [k for k in accepted if k not in found]
    if drained:
        print(f"\n[stale-comments] {len(drained)} baseline entr(y/ies) DRAINED; refresh to lock the smaller set in.")


def regenerate_baseline() -> None:
    """Rewrite the stale-comment baseline from the current tree. Called by `regen_baselines.py`."""
    import orjson

    payload = orjson.dumps(dict(sorted(_stale_comment_keys().items())), option=orjson.OPT_INDENT_2).decode("utf-8")
    _STALE_COMMENT_BASELINE.write_bytes((payload + chr(10)).encode("utf-8"))  # bytes: text mode on Windows writes CRLF


def _inert_patches_check():
    """The per-file form of :func:`_scan_inert_patches`."""
    from py_ci_shared import inert_patch_targets

    index = inert_patch_targets.module_index([REPO_ROOT / "src"], package_root=REPO_ROOT / "src")
    return inert_patch_targets.scan.per_file(sorted((REPO_ROOT / "tests").rglob("test_*.py")), index)


@checked_per_file(_inert_patches_check)
def _scan_inert_patches():
    """Call the shared gate; registered for the shared pass."""
    return run_check(_inert_patches_check())


_inert_patches = gates.add(_scan_inert_patches)


def test_no_inert_patch_targets():
    """A test that patches an attribute the target module does not have is patching nothing.

    The assignment CREATES the attribute instead of replacing anything the code reads, so the production path runs unpatched while the test's own assertions read
    back whatever the test just wrote -- and the save/restore leaves the invented attribute on the module for the rest of the process, which is the module-pollution
    class CLAUDE.md already calls out.

    Four were found when this was first run: two patched `mlframe.training.core.get_pandas_view_of_polars_df` (every real call site imports it lazily from
    `training.utils` inside a function body, so only the utils patch ever did anything), one reset a `_fallback_logged` latch that had been deliberately replaced by
    a time-based rate limit, and one reset the RawKernel singleton on the discretization facade rather than on the module that owns the global -- so `k1 is k2`
    could pass on a kernel an earlier test had already built.
    """
    findings = _inert_patches()

    assert findings == [], "patched attributes that do not exist on their target module:\n  " + "\n  ".join(
        f"{f.path.relative_to(REPO_ROOT).as_posix()}:{f.lineno} {f.target}" for f in findings
    )


def _scan_database_effects() -> int:
    """Call the shared gate; registered for the shared pass."""
    from py_ci_shared.effect_assertion_parity import assert_effects_are_asserted, build_import_map

    import_map = build_import_map(REPO_ROOT)
    if len(import_map) > 1000:  # a smaller map fails the test, so the effects are not judged on it
        assert_effects_are_asserted(REPO_ROOT, import_map, ())
    return len(import_map)


_database_effects = gates.add(_scan_database_effects)


def test_every_database_effect_is_asserted_by_an_importing_test():
    """A module that commits or executes, whose importing tests never look at that call.

    Zero here, so this is a gate rather than a ratchet and `accepted` is empty on purpose. It is wired now because the count being zero is the cheap moment: the
    same check found fifty-five in a sibling repo, and closing those turned up a resume cache that could serve an empty response as a model's answer and a readiness
    probe that answered 200 without reaching the database.

    The population assertion is not decoration. On a src layout the scan resolved no modules at all until recently, so the check passed having measured nothing --
    green for the one reason a gate must never be green. A count is the cheapest way to notice that.
    """
    modules = _database_effects()
    assert modules > 1000, f"only {modules} modules resolved -- the scan lost its subject and this gate would pass vacuously"


def _src_files() -> list[Path]:
    """Production modules, minus frozen bench copies (kept in the shape they were measured with)."""
    return sorted(p for p in (REPO_ROOT / "src").rglob("*.py") if "_benchmarks" not in p.parts and "_cpx36_baseline" not in p.parts)


# `path::function` -> why the reported timer does not time GPU work. Both are loops the checker reads too widely.
_GPU_TIMING_NOT_GPU_WORK: dict[str, str] = {
    "src/mlframe/feature_selection/filters/_feature_engineering_pairs/_pairs_score.py::_score_one_pair": "times numpy transforms and the CPU numba discretizer; the stop sits in a nested else, so the checker treats the rest of the loop as timed",
    "src/mlframe/feature_selection/filters/_feature_engineering_pairs/_pairs_score_recompute.py::_score_one_pair_step3_step2_transformations_pair_st": "times numpy transforms and the CPU numba discretizer; the stop sits in a nested else, so the checker treats the rest of the loop as timed",
    "src/mlframe/feature_selection/filters/polynom_pair_fe.py::_run_polynom_pair_f_poly_t0_time_perf": "the timer brackets a joblib/Optuna CPU search over caller-supplied pair evaluators; no device launch is timed",
    "src/mlframe/feature_selection/filters/_screen_predictors.py::screen_predictors": "start_time is a runtime-budget origin passed down to callees; nothing is timed here, the only GPU call is cp.random.seed()",
}


def _gpu_timing_files() -> list[Path]:
    """Library and test modules, the corpus of the GPU timing gate."""
    return sorted(p for d in ("src", "tests") for p in (REPO_ROOT / d).rglob("*.py"))


def _gpu_timings_check():
    """The per-file form of :func:`_scan_gpu_timings`."""
    from py_ci_shared.gpu_timing_sync import assert_no_unsynchronized_gpu_timings

    return assert_no_unsynchronized_gpu_timings.per_file(_gpu_timing_files(), root=REPO_ROOT, allowlist=frozenset(_GPU_TIMING_NOT_GPU_WORK))


@checked_per_file(_gpu_timings_check)
def _scan_gpu_timings():
    """Call the shared gate; registered for the shared pass."""
    run_check(_gpu_timings_check())


_gpu_timings = gates.add(_scan_gpu_timings)


def test_gpu_timings_synchronize_the_device():
    """A timer stopped right after a CUDA launch measures the launch, not the work.

    The first run found 46 such timings: benchmark scripts, and the kernel-tuning-cache dispatch timings whose numbers are persisted and pick backends on every
    later run. `mlframe.utils.gpu_sync.synchronize_gpu_if_available` is the fix at each of them.
    """
    files = _gpu_timing_files()
    assert len(files) > 1000, f"only {len(files)} files scanned -- the walk lost its subject"
    _gpu_timings()


def _identity_comparisons_check():
    """The per-file form of :func:`_scan_identity_comparisons`."""
    from py_ci_shared.identity_comparisons import assert_no_identity_comparisons

    return assert_no_identity_comparisons.per_file(_src_files(), root=REPO_ROOT, min_files=500)


@checked_per_file(_identity_comparisons_check)
def _scan_identity_comparisons():
    """Call the shared gate; registered for the shared pass."""
    run_check(_identity_comparisons_check())


_identity_comparisons = gates.add(_scan_identity_comparisons)


def test_no_identity_comparison_of_string_constants():
    """`x is SOME_STRING` holds only while CPython happens to intern both sides.

    The sentinel in polynom_pair_fe is a string on purpose -- it crosses the loky process boundary, where an
    `object()` sentinel loses its identity -- so it must be compared by value.
    """
    _identity_comparisons()


def _naive_utcnow_check():
    """The per-file form of :func:`_scan_naive_utcnow`."""
    from py_ci_shared.naive_utcnow import assert_no_naive_utcnow

    return assert_no_naive_utcnow.per_file(REPO_ROOT / "src")


@checked_per_file(_naive_utcnow_check)
def _scan_naive_utcnow():
    """Call the shared gate; registered for the shared pass."""
    run_check(_naive_utcnow_check())


_naive_utcnow = gates.add(_scan_naive_utcnow)


def test_no_naive_utcnow():
    """`datetime.utcnow()` is deprecated for removal and returns a naive value."""
    _naive_utcnow()


# Findings accepted after review, each with why 0 is not a meaningful value at that site (compared without line numbers).
_OPTIONAL_TRUTHINESS_ACCEPTED: tuple = ()  # every site now says `is not None` (or `> 0` where 0 is not a usable value)


def _scan_optional_truthiness():
    """Call the shared gate; registered for the shared pass."""
    from py_ci_shared.optional_truthiness import assert_optionals_test_for_none

    assert_optionals_test_for_none(files=_src_files(), repo_root=REPO_ROOT, baseline=_OPTIONAL_TRUTHINESS_ACCEPTED, min_subjects=100)


_optional_truthiness = gates.add(_scan_optional_truthiness)


def test_optional_numbers_are_tested_for_none():
    """`if seed:` on an `int | None` reads 0 as absent.

    Two of the 32 first reported were real: `best_desired_score=0.0` never stopped the search and `min_relevance_gain=0.0` switched verbose candidate logging off.
    The rest now say `is not None`, or state explicitly that 0 means disabled. The accepted list holds the sites a wider scan found later (conditional expressions),
    each with the reason 0 is not a value there.
    """
    _optional_truthiness()


_VACUOUS_LOOP_BASELINE = Path(__file__).resolve().parent / "_vacuous_loop_baseline.json"


def _test_files() -> list[Path]:
    """Return every test_*.py file under tests/, sorted."""
    return sorted((REPO_ROOT / "tests").rglob("test_*.py"))


def _floorless_loops_check():
    """The per-file form of :func:`_scan_floorless_loops`."""
    from py_ci_shared.vacuous_loop_assertions import assert_no_new_floorless_loop

    return assert_no_new_floorless_loop.per_file(files=_test_files(), repo_root=REPO_ROOT, baseline_path=_VACUOUS_LOOP_BASELINE)


@checked_per_file(_floorless_loops_check)
def _scan_floorless_loops():
    """Call the shared gate; registered for the shared pass."""
    run_check(_floorless_loops_check())


_floorless_loops = gates.add(_scan_floorless_loops)


def test_no_new_floorless_assert_loop():
    """A test whose only assertions sit inside a loop passes when the loop runs zero times.

    All 451 such loops were given a floor, and five of them turned out to iterate zero times, so the tests named after a
    behaviour were checking nothing. The baseline holds only loops whose emptiness is the passing case (negative scans)
    or whose floor the scanner cannot see, each with its reason. A new one fails; record it only with such a reason.
    """
    _floorless_loops()


def regenerate_vacuous_loop_baseline() -> None:
    """Rewrite the floorless-loop baseline from the current tree. Called by `regen_baselines.py`."""
    import orjson

    from py_ci_shared.vacuous_loop_assertions import find_floorless_loops

    found = {loop.key: "pre-existing, recorded when the check was wired; not yet individually triaged" for loop in find_floorless_loops(_test_files(), REPO_ROOT)}
    payload = orjson.dumps(dict(sorted(found.items())), option=orjson.OPT_INDENT_2).decode("utf-8")
    _VACUOUS_LOOP_BASELINE.write_bytes((payload + chr(10)).encode("utf-8"))  # bytes: text mode on Windows writes CRLF


_FAIL_OPEN_BASELINE = Path(__file__).resolve().parent / "_fail_open_handlers_baseline.json"
# Gate and transform packages: where a handler that keeps a candidate on error ships the candidate the gate existed to stop.
_FAIL_OPEN_SCOPE = ("src/mlframe/training/composite", "src/mlframe/feature_selection")


def _fail_open_files() -> list[Path]:
    """Every module under the gate/transform packages, benchmark folders excluded."""
    return sorted(p for d in _FAIL_OPEN_SCOPE for p in (REPO_ROOT / d).rglob("*.py") if "_benchmarks" not in p.parts)


def _fail_open_check():
    """The per-file form of :func:`_scan_fail_open`."""
    from py_ci_shared.fail_open_handlers import assert_no_new_fail_open_handlers

    return assert_no_new_fail_open_handlers.per_file(files=_fail_open_files(), repo_root=REPO_ROOT, baseline_path=_FAIL_OPEN_BASELINE)


@checked_per_file(_fail_open_check)
def _scan_fail_open():
    """Call the shared gate; registered for the shared pass."""
    run_check(_fail_open_check())


_fail_open = gates.add(_scan_fail_open)


def test_no_new_fail_open_handlers():
    """A failure inside a gate must not disable the gate: no new admit-on-error, error-returns-True, quiet fallback or NaN-skipped reject.

    The composite gates kept a spec whenever evaluating it raised, and the tiny rerank's threshold skipped a NaN score, so the
    specs that failed were the ones that shipped. The composite backlog is fixed or carries a reason in the baseline; the
    feature-selection entries were recorded when the check was wired and are not yet triaged.
    """
    files = _fail_open_files()
    assert len(files) > 300, f"scanned only {len(files)} modules; the scope paths no longer match the tree"
    _fail_open()


# Library code is where a silent fallback changes a result; the benchmark folders and test helpers are not judged by it.
_CONCURRENCY_SCAN_FILES_SRC = sorted(p for p in (REPO_ROOT / "src").rglob("*.py") if "_benchmarks" not in p.parts)
_CONCURRENCY_SCAN_FILES = _CONCURRENCY_SCAN_FILES_SRC + sorted((REPO_ROOT / "tests").rglob("*.py"))


def _library_fail_open_check():
    """The per-file form of :func:`_scan_library_fail_open`."""
    from py_ci_shared.fail_open_handlers import find_fail_open_handlers

    return find_fail_open_handlers.per_file(_CONCURRENCY_SCAN_FILES_SRC, REPO_ROOT)


@checked_per_file(_library_fail_open_check)
def _scan_library_fail_open():
    """Call the shared gate; registered for the shared pass."""
    return run_check(_library_fail_open_check())


_library_fail_open = gates.add(_scan_library_fail_open)


def test_no_silent_default_return_in_library():
    """An ``except`` that returns a default and logs nothing hands the failure to the caller as an ordinary value.

    Same rule family as the fail-open gate, scoped to the library: the handler must log the exception type, at WARNING where the
    default changes a visible result and at DEBUG for an expected fallback.
    """
    assert len(_CONCURRENCY_SCAN_FILES_SRC) > 1000, "the library scan lost most of its files"
    found = [h for h in _library_fail_open() if h.rule == "silent_default_return"]
    assert not found, f"{len(found)} silent default returns: " + "; ".join(h.scope + f" line {h.lineno}" for h in found)


def _lock_across_io_check():
    """The per-file form of :func:`_scan_lock_across_io`."""
    from py_ci_shared.lock_held_across_io import assert_no_lock_held_across_io

    return assert_no_lock_held_across_io.per_file(_CONCURRENCY_SCAN_FILES, min_files=1000)


@checked_per_file(_lock_across_io_check)
def _scan_lock_across_io():
    """Call the shared gate; registered for the shared pass."""
    run_check(_lock_across_io_check())


_lock_across_io = gates.add(_scan_lock_across_io)


def test_no_lock_held_across_io():
    """A blocking call (connect, subprocess, sleep, file write) inside a ``with lock:`` stalls every thread waiting for that lock."""
    _lock_across_io()


# Accepted check-then-act sites: a cache read, an unlocked compute, then a locked write. A concurrent miss computes the same
# pure value twice, which is the cost of not holding the lock across the compute. Each entry is (file suffix, function name).
_CHECK_THEN_ACT_EXEMPT: dict[tuple[str, str], str] = {
    ("filters/_fe_resident_operands.py", "resident_code_operand"): (
        "upload memo of candidate bin codes keyed by (role, id) and checked against the array itself and a content probe; the probe, range scan and upload run "
        "outside the lock (holding it there queued the FE stages: 194 s instead of 90 s at 100000 x 500). Two threads that miss upload equal codes and the "
        "second store replaces an equal entry; a race costs one repeated upload, never a different result."
    ),
    ("_feature_engineering_pairs/_pairs_gates.py", "permutation_mi_bias"): (
        "permutation MI bias memo keyed by the bytes of both code arrays, reps and seed: deterministic memo: the lookup and the store each take the lock, and "
        "the value is computed outside it so concurrent FE stages do not queue behind one computation; two threads that miss on the same key both compute the "
        "same value and the second store replaces an equal entry, so a race costs one repeated computation, never a different result."
    ),
    ("filters/_gpu_resident_basis.py", "_centred_target"): (
        "centred-target memo keyed by the device pointer, shape and dtypes and checked against the target array itself: deterministic memo: the lookup and the "
        "store each take the lock, and the value is computed outside it so concurrent FE stages do not queue behind one computation; two threads that miss on "
        "the same key both compute the same value and the second store replaces an equal entry, so a race costs one repeated computation, never a different "
        "result."
    ),
    ("filters/_orthogonal_hsic_fe.py", "_hsic_y_side_prep"): (
        "HSIC y-side memo keyed by the estimator, sample geometry, seed and sampled target bytes: deterministic memo: the lookup and the store each take the "
        "lock, and the value is computed outside it so concurrent FE stages do not queue behind one computation; two threads that miss on the same key both "
        "compute the same value and the second store replaces an equal entry, so a race costs one repeated computation, never a different result."
    ),
    ("filters/_permutation_mi_direct_paths.py", "_target_classes"): (
        "target-class memo keyed by the matrix address, target columns, bins and dtype and checked against a weak reference to the matrix and a content probe: "
        "deterministic memo: the lookup and the store each take the lock, and the value is computed outside it so concurrent FE stages do not queue behind one "
        "computation; two threads that miss on the same key both compute the same value and the second store replaces an equal entry, so a race costs one "
        "repeated computation, never a different result."
    ),
    ("filters/_plugin_mi_numpy_twin.py", "quantile_bin_numpy"): (
        "quantile-bin memo keyed by a BLAKE2 digest of the column bytes, n_bins, dtype and length: deterministic memo: the lookup and the store each take the "
        "lock, and the value is computed outside it so concurrent FE stages do not queue behind one computation; two threads that miss on the same key both "
        "compute the same value and the second store replaces an equal entry, so a race costs one repeated computation, never a different result."
    ),
    ("filters/_mi_greedy_cmi_chunks.py", "_batched_cmi_in_chunks"): (
        "the chunk width that fitted last time is a starting HINT: the lookup and the later store each take the lock, and a concurrent call that stores a different width only changes where the next "
        "attempt starts, because every attempt halves on an out-of-memory error until it fits; no result depends on which width was stored."
    ),
    ("filters/_orthogonal_bootstrap_mi_fe.py", "_replicate_mi"): (
        "memo of per-column MI against fixed resamples and labels, keyed by the content of the column, the resamples and the labels: the lookup and the store each take the lock and the scoring is "
        "deliberately not held under it; two calls that both miss compute the same vector and store an identical value."
    ),
    ("filters/_unary_credit_design_gpu.py", "_design_arrays_device_impl"): (
        "design and residual memos of pure functions of the design content and the target: the build is on the card and takes tens of milliseconds, so the lock covers each lookup and each "
        "store-then-evict and is not held across it; a concurrent call for the same design waits on its per-key event (_DESIGN_PENDING) instead of building, and two calls that both miss the residual "
        "memo compute the same vector and store an identical value."
    ),
    ("reporting/diagnostics_dispatch.py", "_psi_heatmap_cached"): (
        "PSI heatmap memo keyed by the frame signature, the timestamp axis and the feature set: two targets that both miss build the same matrix and the "
        "last write stores an identical value; the lock covers each lookup and the evict-then-insert, and is deliberately not held across the build "
        "so the targets of a run do not queue behind one another."
    ),
    ("filters/_fe_resident_operands.py", "resident_column_major"): (
        "column-major device copy of a resident matrix keyed by the buffer pointer, shape and dtype: the transposed copy takes tens of milliseconds on the card and is not built under the operand lock; "
        "two threads that both miss build the same copy, and the second store re-checks the key under the lock and returns the first copy, so every caller of one matrix shares one view."
    ),
    ("filters/_adaptive_nbins_columns.py", "compute_col_edges"): (
        "edge memo of a pure computation keyed by the column's content and settings: two threads that both miss compute the same edges "
        "and the last write stores an identical value; the lock is taken for each lookup and store, not across the compute."
    ),
    ("filters/_confirm_predictor_helpers.py", "top_up"): (
        "prefetch table of one walk: top_up and result run only on the walk's own thread (confirm_in_gain_order calls both in sequence); "
        "the pool workers run confirm() and never touch the table."
    ),
    ("filters/_gpu_resident_select.py", "_quantile_plan"): (
        "quantile plan is a pure function of (n, quantile fractions, device); a concurrent miss rebuilds the identical plan."
    ),
    ("_orthogonal_univariate_fe/_orth_extra_basis_fe_helpers.py", "cached_stable_argsort"): (
        "order memo keyed by the content hash of the 1-D array; a concurrent miss sorts the same content to the same order."
    ),
    ("filters/_binned_numeric_agg_fe.py", "_fold_layout"): (
        "fold-layout memo keyed by (rows, folds, seed): a pure function of the key, so two threads that both miss build the same read-only layout and the last write "
        "stores an identical value; the lock covers each lookup and the evict-then-insert and is not held across the permutation of up to 500000 rows."
    ),
    ("filters/_binned_numeric_agg_fe.py", "_group_selection_y_codes"): (
        "target-codes memo keyed by the content hash of the target: a pure function of the key, so a concurrent miss computes the same read-only codes; the lock is "
        "taken for each lookup and store, not across the 86 ms quantile pass."
    ),
    ("engineered_recipes/_orth_basis_recipes.py", "_as_float64"): (
        "widened-column memo keyed by the source buffer identity, layout and dtype and validated against the live base on every hit: a concurrent miss widens the same "
        "bytes and the last write stores an identical read-only array; the lock covers each lookup and the evict-then-insert."
    ),
    ("training/io.py", "load_mlframe_model"): (
        "loaded-model memo keyed by path, mtime and the load flags: the verify, unzip and unpickle of a model take seconds and must not run under the lock (every other "
        "load and cache hit would queue behind one); two threads that load the same file both load it and the second put overwrites with an equivalent object."
    ),
    ("filters/supervised_binning.py", "_encode_mdlp_target"): (
        "target-encoding memo keyed by the target's content hash and the encoding settings; a concurrent miss encodes the same labels."
    ),
    ("filters/_hermite_fe_mi.py", "plugin_mi_classif_batch_dispatch"): (
        "MI memo: a column's MI is a pure function of its content and bin count. Measured 1.72x on 4 threads (cold misses); "
        "holding the lock across the compute would serialise that."
    ),
    ("filters/_optimal_joint_edges.py", "column_facts"): (
        "column facts are a pure function of the column content. Part of edges_optimal_joint, measured 2.77x on 4 threads."
    ),
    ("filters/_optimal_joint_edges.py", "memo"): ("generic memo of a pure compute callable. Part of edges_optimal_joint, measured 2.77x on 4 threads."),
    ("filters/_optimal_joint_edges.py", "fold_target"): (
        "binned validation target of one fold is a pure function of (y, fold). Part of edges_optimal_joint, measured 2.77x on 4 threads."
    ),
    ("filters/_family_maxt_gate.py", "_label_bits_block"): (
        "a label bit-set block is a pure function of (rows, m, classes, generator state, labels). The draw runs outside the lock because holding it would serialise the "
        "permutation drawing of concurrent families; the write block re-checks the key under the lock, so a concurrent miss draws the block twice but stores and counts it once."
    ),
    ("filters/_target_encoding_fe.py", "column_string_codes"): (
        "string coding of a column is a pure function of its content. Measured only 1.18x on 4 threads (GIL-bound), kept as an exemption "
        "by explicit owner choice to keep even that."
    ),
    ("filters/discretization/_null_binner.py", "_slot"): (
        "code column of (column, edges) is a pure function of both; re-checked under the lock before the insert. Encoding outside the lock: "
        "100k optimal_joint honest floor 12.4 s -> 10.9 s (slot building thread time 15.0 s -> 11.1 s)."
    ),
    ("filters/_optimal_joint_edges.py", "content_key"): (
        "content hash of a view of a read-only array is a pure function of the view; a concurrent miss hashes the column twice (0.77 ms at 100k rows)."
    ),
    ("filters/discretization/_null_binner.py", "codes"): (
        "per-(column, bin count) edge slot is a pure function of the column and count. Measured 0.62x under 4 threads (8 permutations, 200k rows): outer threads only add contention over the nested per-feature threading, so holding the lock across compute would cost nothing here."
    ),
    ("filters/_adaptive_nbins_columns.py", "_unique_facts"): (
        "content-keyed memo of unique_with_counts: a concurrent miss computes the same facts and the last write stores an identical value; the lock covers each lookup and store."
    ),
    ("filters/_adaptive_nbins_columns.py", "_memoised_fallback"): (
        "identity-and-settings memo of the fallback edges: a pure function of the key, so a concurrent miss stores the same edges."
    ),
    ("filters/_feature_engineering_pairs/_pairs_operand_floor.py", "_permutation_bank"): (
        "permutation bank keyed by (n, n_perm, seed): the draw is deterministic, so a concurrent miss stores identical permutations."
    ),
    ("filters/_mah.py", "_x_plan"): (
        "quantile plan keyed by the column's content or owner identity: a pure function of the key; a concurrent miss stores the same plan."
    ),
    ("filters/_mah.py", "_y_binning_by_multiset"): (
        "target map keyed by the label-count multiset: a pure function of the key; a concurrent miss stores the same map."
    ),
    ("filters/_resident_candidate_mi.py", "_pair_index_arrays"): (
        "pair-index upload memo keyed by (device, pairs): a concurrent miss uploads the same arrays and the store overwrites an identical value."
    ),
    ("filters/_unified_fe_gate.py", "raw_mi_noise_floor"): (
        "raw-MI noise-floor memo keyed by the matrix and target hashes: a pure function of the key; both branches re-read the memo under the lock before computing."
    ),
    ("reporting/_diagnostics_adversarial.py", "_render_adversarial_panel"): (
        "adversarial-validation memo keyed by the frames' signature; the fit runs outside the lock by design, and two misses store the same spec (audit 26-F22)."
    ),
    ("training/composite/discovery/_per_base_x.py", "get_or_build"): (
        "double-checked insert: the second block re-reads under the lock and the first stored value wins (audit 34-F28)."
    ),
    ("training/suite_artefact_cache.py", "_adopt_unknown_disk_entries"): (
        "only called from _evict_lru_locked, whose callers hold self._lock; the gate cannot see the caller's lock."
    ),
}


def _check_then_act_check():
    """The per-file form of :func:`_scan_check_then_act`."""
    from py_ci_shared.check_then_act_outside_lock import find_check_then_act_outside_lock

    return find_check_then_act_outside_lock.per_file(_CONCURRENCY_SCAN_FILES, min_files=1000)


@checked_per_file(_check_then_act_check)
def _scan_check_then_act():
    """Call the shared gate; registered for the shared pass."""
    return run_check(_check_then_act_check())


_check_then_act = gates.add(_scan_check_then_act)


def test_no_check_then_act_outside_lock():
    """A membership test and a later write to the same shared dict must share one lock block, or two threads both act on the test.

    Accepted exceptions are listed in ``_CHECK_THEN_ACT_EXEMPT``; each must still match a live finding, so a fixed site drops out.
    """
    import re

    found = _check_then_act()
    matched: set[tuple[str, str]] = set()
    unexempt = []
    for f in found:
        path = f.path.replace("\\", "/")
        m = re.search(r"written here in (\w+)", f.message)
        name = m.group(1) if m else ""
        hit = next((k for k in _CHECK_THEN_ACT_EXEMPT if path.endswith(k[0]) and k[1] == name), None)
        if hit is None:
            unexempt.append(f)
        else:
            matched.add(hit)
    assert not unexempt, f"{len(unexempt)} check-then-act-outside-lock finding(s) not in _CHECK_THEN_ACT_EXEMPT:\n  " + "\n  ".join(
        f.render() for f in unexempt
    )
    stale = sorted(set(_CHECK_THEN_ACT_EXEMPT) - matched)
    assert not stale, f"_CHECK_THEN_ACT_EXEMPT entries no longer match a finding (remove them): {stale}"


def _mutable_placeholders_check():
    """The per-file form of :func:`_scan_mutable_placeholders`."""
    from py_ci_shared.shared_mutable_placeholder import assert_no_shared_mutable_placeholders

    return assert_no_shared_mutable_placeholders.per_file(_CONCURRENCY_SCAN_FILES, min_files=1000)


@checked_per_file(_mutable_placeholders_check)
def _scan_mutable_placeholders():
    """Call the shared gate; registered for the shared pass."""
    run_check(_mutable_placeholders_check())


_mutable_placeholders = gates.add(_scan_mutable_placeholders)


def test_no_shared_mutable_placeholder_returned_by_reference():
    """A mutable module- or enclosing-scope placeholder returned by name hands every caller the same object."""
    _mutable_placeholders()


def _sql_probes_check():
    """The per-file form of :func:`_scan_sql_probes`."""
    from py_ci_shared.no_source_text_tests import assert_no_source_text_tests

    return assert_no_source_text_tests.per_file(sorted((REPO_ROOT / "tests").rglob("*.py")), min_files=3000)


@checked_per_file(_sql_probes_check)
def _scan_sql_probes():
    """Call the shared gate; registered for the shared pass."""
    run_check(_sql_probes_check())


_sql_probes = gates.add(_scan_sql_probes)


def test_no_source_text_sql_probes_in_tests():
    """A test asserting on the spelling of a SQL statement passes for a query that filters nothing; run the query and check its rows."""
    _sql_probes()


# Each function allowed to write a module registry at runtime, with how its entries survive into another process.
_REGISTRY_REPLAY_WRITERS = {
    "register_transform_if_absent": "the single locked writer of chain_* transforms; discovery registers through it and every wrapper naming a chain "
    "replays it on load via reregister_auto_chain_transforms",
    "_register_or_get": "per-process provider cache (weakref lifecycle); no pickled object names an entry",
    "_do_load": "per-process provider cache load path; no pickled object names an entry",
    "create_binary_transformations": "a memo of a deterministic builder keyed by the preset: every process that asks for a preset rebuilds the entry on its first call, so no load-time replay is needed",
    "create_unary_transformations": "a memo of a deterministic builder keyed by the preset: every process that asks for a preset rebuilds the entry on its first call, so no load-time replay is needed",
}


def _scan_registry_replay():
    """Call the shared gate; registered for the shared pass."""
    from py_ci_shared.runtime_registry_mutation import assert_writes_have_replay

    files = sorted(p for p in (REPO_ROOT / "src").rglob("*.py") if "_benchmarks" not in p.parts)
    assert_writes_have_replay(files=files, repo_root=REPO_ROOT, replay_writers=_REGISTRY_REPLAY_WRITERS, min_files=1000)


_registry_replay = gates.add(_scan_registry_replay)


def test_runtime_registry_writes_have_a_replay():
    """A registry entry added at runtime must be replayed on load, or a pickled object naming it fails in another process.

    An auto-discovered chain transform was registered during discovery only, so a saved composite raised ``UnknownTransformError`` in a new interpreter.
    """
    _registry_replay()


def _discarded_copy_check():
    """The per-file form of :func:`_scan_discarded_copy`."""
    from py_ci_shared.discarded_model_copy import assert_no_discarded_model_copy

    files = sorted(p for p in (REPO_ROOT / "src").rglob("*.py") if "_benchmarks" not in p.parts)
    return assert_no_discarded_model_copy.per_file(files=files, repo_root=REPO_ROOT, allowed={}, min_files=1000)


@checked_per_file(_discarded_copy_check)
def _scan_discarded_copy():
    """Call the shared gate; registered for the shared pass."""
    run_check(_discarded_copy_check())


_discarded_copy = gates.add(_scan_discarded_copy)


def test_no_discarded_model_copy():
    """A config rebuilt with ``model_copy(update=...)`` must reach a consumer, or later phases read the original.

    Discovery was auto-enabled on a local copy that post-processing never saw, so the cross-target ensemble and the lag
    failsafe were skipped for every auto-enabled run.
    """
    _discarded_copy()


# Constructor parameters accepted although nothing reads them, with why that is acceptable here.
_UNREAD_INIT_PARAMS_ALLOWED = {
    "max_batch": "vendored infonet model (feature_selection/filters/_vendored); upstream's signature is kept verbatim",
    "num_filters": "vendored infonet model; upstream's signature is kept verbatim",
    # Fields of plain result holders (DenoiseResult, the ensemble-selection results): stored for the caller to read, not settings.
    "denoised": "DenoiseResult field, read by the caller of FloatPrecisionDenoiser",
    "denominator": "DenoiseResult field, read by the caller of FloatPrecisionDenoiser",
    "residual_score": "DenoiseResult field, read by the caller of FloatPrecisionDenoiser",
    "removal_votes": "BackwardEliminationResult field, read by the caller of the ensemble selection",
    "removed_order": "Backward/StepwiseEliminationResult field, read by the caller of the ensemble selection",
    "n_picks": "CaruanaSelectionResult field, read by the caller of the ensemble selection",
}


def _unread_init_check():
    """The per-file form of :func:`_scan_unread_init`."""
    from py_ci_shared.unread_init_params import assert_no_unread_init_params

    files = sorted(p for p in (REPO_ROOT / "src").rglob("*.py") if "_benchmarks" not in p.parts)
    return assert_no_unread_init_params.per_file(files=files, repo_root=REPO_ROOT, allowlist=_UNREAD_INIT_PARAMS_ALLOWED, min_files=1000)


@checked_per_file(_unread_init_check)
def _scan_unread_init():
    """Call the shared gate; registered for the shared pass."""
    run_check(_unread_init_check())


_unread_init = gates.add(_scan_unread_init)


def test_no_unread_constructor_parameters():
    """A parameter that is stored and never read still shows up in get_params, a repr and a grid search, and ignores the value.

    Five ``moe_*`` parameters of CompositeTargetEstimator were advertised as a default-ON gate while the gate read its
    settings from the discovery config, so setting them on the estimator did nothing and said nothing.
    """
    _unread_init()


# Env reads in the composite scope that are deliberately not boolean flags. Empty: the two pipeline-cache byte/fraction
# overrides live in training/strategies, outside the scanned scope, and the check rejects allowlist entries it never meets.
_ENV_FLAG_ALLOWED: dict[str, str] = {}


def _env_flags_check():
    """The per-file form of :func:`_scan_env_flags`."""
    from py_ci_shared.env_flag_parsing import assert_env_flags_use_one_parser

    scope = [REPO_ROOT / "src" / "mlframe" / "training" / part for part in ("composite", "core", "reporting")]
    files = sorted(p for root in scope for p in root.rglob("*.py") if "_benchmarks" not in p.parts)
    return assert_env_flags_use_one_parser.per_file(files=files, repo_root=REPO_ROOT / "src", prefixes=("MLFRAME_",), allowed=_ENV_FLAG_ALLOWED, min_files=200)


@checked_per_file(_env_flags_check)
def _scan_env_flags():
    """Call the shared gate; registered for the shared pass."""
    run_check(_env_flags_check())


_env_flags = gates.add(_scan_env_flags)


def test_composite_env_flags_go_through_one_parser():
    """Every boolean switch in the composite, core and reporting paths reads the same on/off vocabulary.

    They were parsed three ways: ``not os.environ.get(NAME)`` (so ``NAME=0`` turned the switch on), an ad-hoc
    ``in ("1", "true", "yes")`` that ignores ``on``, and ``== "1"`` that ignores everything else.
    """
    _env_flags()


# The receivers that hold a CompositeTargetDiscoveryConfig; a bare ``cfg`` elsewhere is a calibration or conformal config.
_DISCOVERY_CONFIG_RECEIVERS = frozenset({"config", "cfg", "self.config", "self.cfg", "_cfg", "disc_cfg", "_disc_cfg"})


def _getattr_defaults_check():
    """The per-file form of :func:`_scan_getattr_defaults`."""
    from py_ci_shared.config_getattr_default_parity import assert_getattr_defaults_match_schema

    from mlframe.training.configs import CompositeTargetDiscoveryConfig

    composite = REPO_ROOT / "src" / "mlframe" / "training" / "composite"
    core = REPO_ROOT / "src" / "mlframe" / "training" / "core"
    files = sorted(p for p in composite.rglob("*.py") if "_benchmarks" not in p.parts)
    files += sorted(p for p in core.rglob("*.py") if "composite" in p.name or "composite" in str(p.parent))
    return assert_getattr_defaults_match_schema.per_file(
        files=files, repo_root=REPO_ROOT / "src", schema_classes=[CompositeTargetDiscoveryConfig], allowed={},
        min_files=150, receiver_names=_DISCOVERY_CONFIG_RECEIVERS, receiver_suffixes=("_discovery_config",),
    )


@checked_per_file(_getattr_defaults_check)
def _scan_getattr_defaults():
    """Call the shared gate; registered for the shared pass."""
    run_check(_getattr_defaults_check())


_getattr_defaults = gates.add(_scan_getattr_defaults)


def test_getattr_defaults_match_the_discovery_config():
    """A ``getattr(cfg, "field", <literal>)`` fallback must be the field's own default, or a duck-typed config behaves differently.

    The drift gate read ``reject_on_alpha_drift`` as False while the config declared True; the same scan found 48 more,
    from ``require_beats_raw_baseline`` to ``max_total_composite_targets``.
    """
    _getattr_defaults()


def _survivorship_check():
    """The per-file form of :func:`_scan_survivorship`."""
    from py_ci_shared.survivorship_scoring import assert_no_survivorship_scoring

    files = sorted(p for p in (REPO_ROOT / "src").rglob("*.py") if "_benchmarks" not in p.parts)
    return assert_no_survivorship_scoring.per_file(files=files, repo_root=REPO_ROOT, allowed={}, min_files=1000)


@checked_per_file(_survivorship_check)
def _scan_survivorship():
    """Call the shared gate; registered for the shared pass."""
    run_check(_survivorship_check())


_survivorship = gates.add(_scan_survivorship)


def test_no_metric_is_scored_on_survivors_only():
    """A metric taken over ``isfinite(prediction)`` rows alone scores the model where it happened to work.

    Four y-scale gates did exactly that: a spec whose inverse collapsed on 40% of the holdout was judged on the other
    60% and shipped, while the estimator would have paid the median-fill error on every dropped row.
    """
    _survivorship()


# How many composite tests concede a defect in their prose and pin it with exact equality. A reading list, not a gate: the
# phrases are common in honest edge-case tests ("degenerate input"), so only growth fails. Lower it when one is reworked.
_CONCEDED_DEFECT_PINS_COMPOSITE = 26


def _conceded_pins_check():
    """The per-file form of :func:`_scan_conceded_pins`."""
    from py_ci_shared.conceded_defect_pins import find_conceded_defect_pins

    files = sorted((REPO_ROOT / "tests" / "training" / "composite").rglob("test_*.py"))
    return find_conceded_defect_pins.per_file(files, REPO_ROOT)


@checked_per_file(_conceded_pins_check)
def _scan_conceded_pins():
    """Call the shared gate; registered for the shared pass."""
    return run_check(_conceded_pins_check())


_conceded_pins = gates.add(_scan_conceded_pins)


def test_conceded_defect_pins_in_the_composite_tests_do_not_grow():
    """A new composite test that admits the behaviour is wrong and then pins it exactly has to be a ``test_known_defect_<id>``.

    Seven such tests guarded four real composite defects: the fix turned them red, so the defect read as a contract.
    """
    found = _conceded_pins()
    assert len(found) <= _CONCEDED_DEFECT_PINS_COMPOSITE, (
        f"{len(found)} composite tests concede a defect and pin it (recorded {_CONCEDED_DEFECT_PINS_COMPOSITE}); rename a "
        "deliberate pin to test_known_defect_<finding id>_..., or assert the correct behaviour: " + "; ".join(map(repr, found))
    )
    assert len(found) >= _CONCEDED_DEFECT_PINS_COMPOSITE, f"only {len(found)} left; lower _CONCEDED_DEFECT_PINS_COMPOSITE to {len(found)} so the drop is kept"


def regenerate_fail_open_baseline() -> None:
    """Rewrite the fail-open baseline from the current tree, keeping every existing note. Called by `regen_baselines.py`."""
    import orjson

    from py_ci_shared.fail_open_handlers import find_fail_open_handlers

    old: dict = orjson.loads(_FAIL_OPEN_BASELINE.read_bytes()) if _FAIL_OPEN_BASELINE.exists() else {}
    counts: dict[str, int] = {}
    found: dict[str, str] = {}
    for h in find_fail_open_handlers(_fail_open_files(), REPO_ROOT):
        counts[h.scope] = counts.get(h.scope, 0) + 1
        key = h.scope if counts[h.scope] == 1 else f"{h.scope}#{counts[h.scope]}"
        found[key] = old.get(key, "pre-existing, recorded when the check was wired; not yet triaged")
    payload = orjson.dumps(dict(sorted(found.items())), option=orjson.OPT_INDENT_2).decode("utf-8")
    _FAIL_OPEN_BASELINE.write_bytes((payload + chr(10)).encode("utf-8"))  # bytes: text mode on Windows writes CRLF


# Synthetic timestamps for generated benchmark data: naive on purpose, like the user frames they stand in for.
_TIMEZONE_ALLOWED: dict = {}


def test_timezone_honest(monkeypatch, tmp_path):
    """Non-test code states its time frame: no naive `datetime.now()` / `datetime(...)`, elapsed time is monotonic.

    Runs ruff's DTZ rules over every directory that holds Python, including ones `[tool.ruff] exclude` drops. pyproject's ruff config `extend`s
    `$PY_CI_SHARED_DIR/configs/ruff-base.toml`; the DTZ rules are selected explicitly, so when no checkout is configured an empty base stands in for it.
    """
    import os

    from py_ci_shared.timezone_honest import assert_timezone_honest

    if not os.environ.get("PY_CI_SHARED_DIR"):
        (tmp_path / "configs").mkdir()
        (tmp_path / "configs" / "ruff-base.toml").write_text("", encoding="utf-8")
        monkeypatch.setenv("PY_CI_SHARED_DIR", str(tmp_path))
    assert_timezone_honest(REPO_ROOT, scan_paths=("src", "scripts"), allowed=_TIMEZONE_ALLOWED)


_FUNCTION_LENGTH_BASELINE = Path(__file__).resolve().parent / "_function_length_baseline.json"


def _long_functions_check():
    """The per-file form of :func:`_scan_long_functions`."""
    from py_ci_shared.function_length import assert_functions_do_not_grow

    return assert_functions_do_not_grow.per_file(_src_files(), REPO_ROOT, _FUNCTION_LENGTH_BASELINE, limit=150, min_functions=5000)


@checked_per_file(_long_functions_check)
def _scan_long_functions():
    """Call the shared gate; registered for the shared pass."""
    run_check(_long_functions_check())


_long_functions = gates.add(_scan_long_functions)


def test_long_functions_do_not_grow():
    """No new function over 150 lines, and the long ones already there may not get longer.

    Ratcheted per `path::qualname`, so moving a function does not reset it. A function that shrinks must have its
    ceiling lowered: refresh via `python tests/test_meta/regen_baselines.py`.
    """
    _long_functions()


def regenerate_function_length_baseline() -> None:
    """Rewrite the function-length ceilings from the current tree. Called by `regen_baselines.py`."""
    from py_ci_shared.function_length import function_lengths, write_length_baseline

    write_length_baseline(_FUNCTION_LENGTH_BASELINE, function_lengths(_src_files(), REPO_ROOT), limit=150)


# Documents that legitimately name things the code does not contain.
_DOC_PARITY_EXCLUDED = {
    "CHANGELOG.md",  # names symbols as they were when each entry was written
    "audits/",  # historical findings and dispositions
    "research/",  # design notes for things not built yet
    "docs/MRMR_RESEARCH.md",
    "docs/pysr_fe_upgrade_research.md",
    "docs/date_features_kaggle_research.md",
    "docs/BENCHMARK_PREREGISTRATION.md",  # binding pre-registration: frozen by design, never edited after the fact
    "src/mlframe/feature_selection/_benchmarks/fs_hybrid/AGENT_IDEAS_ROUND4.md",  # idea backlog
    "src/mlframe/feature_engineering/transformer/RESULTS.md",  # experiment log
    "tests/perf/results/",  # measurement logs
    "tests/feature_selection/MRMR_AUDIT_2026_06_22.md",  # audit record
}
# Names that exist only once formatted at runtime, or that belong to another tool.
_DOC_PARITY_IGNORED = {
    "rolling_mean_w30",  # f"rolling_mean_w{W} (ts)" for W in (7, 30)
    "test_log_loss_micro",  # f"{split_name}_log_loss_micro"
    "--python-backtrace",  # nsys CLI flags, documented as absent/present in nsys itself
    "--python-functions-trace",
    "--cuda-gpu-arch",  # clang-tidy / clang option in the CUDA.md clang-tidy recipe (LLVM clang, not this repo); the recipe is correct
    # CLAUDE.md: flags of external tools, a deliberately bad example name, and a rename it records
    "--write",  # py_ci_shared.black_filtered_apply
    "--metrics",  # nvprof
    "--events",  # nvprof
    # CUDA.md: flags and metric names of nvprof / Nsight Compute / Nsight Systems, and the example kernel pattern name in its guide
    "--maxrregcount",  # nvcc register cap (CUDA.md section 14, measured with no gain)
    "occupancy_aware_block_size",  # pyutilz GPU helpers CUDA.md section 14 records as unused here
    "optimal_threads_per_block",
    "--csv",  # ncu export
    "--print-gpu-trace",  # nvprof
    "--kernel-name",  # ncu filter
    "--launch-count",  # ncu filter
    "--binary",  # ncu helper script
    "--source-folders",  # ncu import option
    "issue_slot_utilization",
    "dram_read_throughput",
    "dram_write_throughput",
    "gld_transactions_per_request",
    "flop_dp_efficiency",  # nvprof metric name the CUDA guide quotes (the profiler's own identifier, not one of ours)
    "shared_load_transactions_per_request",
    "stall_memory_dependency",
    "stall_exec_dependency",
    "local_load_transactions",
    "local_store_transactions",
    "warp_reduce_sum",  # the CUDA warp-reduction example pattern the guide shows
    "test_thing_works",  # the name CLAUDE.md tells you NOT to use
    "test_fused_bundle_returns_none_on_tied_scores",  # "was X, now Y" history
}


def test_docs_name_real_identifiers():
    """A backticked flag or snake_case identifier in a document must occur somewhere in the code.

    Its first run found a classification baseline table listing two time-series baselines that were never built,
    a scenario name that had since gained a word, and a guide citing an internal note as if it were code.
    """
    from py_ci_shared.doc_identifier_parity import assert_doc_identifiers_exist

    assert_doc_identifiers_exist(REPO_ROOT, exclude_docs=_DOC_PARITY_EXCLUDED, ignore=_DOC_PARITY_IGNORED)


_EXTRAS_BULLET = r'(?m)mlframe\[([\w-]+)\]"\s+#\s*(.+)$'
_ALL_EXTRAS_LINE = r'mlframe\[(all)\]"\s+#\s*all runtime extras: ([\w, ]+?) \('


def test_readme_install_block_matches_the_extras():
    """Every extras group has a README install line naming exactly its packages, and `[all]` names its groups.

    Its first run found `[transformer_ann]` advertised as hnswlib while the group installs pynndescent, `[signal]` advertised with antropy it does not contain, six
    groups missing packages, and nine groups with no line at all. Aggregates (`all`, `transformer_full`, `gpu-cuda12`) are checked by member group instead; `dev`
    names its headline tools only, the full list being pyproject's.
    """
    import re

    from py_ci_shared.docs_inventory_parity import assert_no_inventory_drift, find_aggregate_group_drift, find_extras_documentation_drift

    readme = REPO_ROOT / "README.md"
    assert re.search(_ALL_EXTRAS_LINE, readme.read_text(encoding="utf-8")), "the [all] line no longer states its member groups"
    problems = find_extras_documentation_drift(PYPROJECT, readme, _EXTRAS_BULLET, undocumented_groups=("all", "dev", "transformer_full", "gpu-cuda12"))
    problems += find_aggregate_group_drift(PYPROJECT, readme, _ALL_EXTRAS_LINE)
    assert_no_inventory_drift(problems, "README install block vs pyproject extras")


def _user_docs() -> list[Path]:
    """The maintained, user-facing prose: root docs plus docs/ guides and recipes, minus research and roadmap notes."""
    docs = [REPO_ROOT / name for name in PROSE_FILES if (REPO_ROOT / name).exists()]
    docs += sorted((REPO_ROOT / "docs").glob("*.md")) + sorted((REPO_ROOT / "docs" / "examples").glob("*.md"))
    return [p for p in docs if not any(k in p.name for k in ("RESEARCH", "research", "PREREGISTRATION", "ROADMAP", "BACKLOG"))]


def test_docs_name_real_paths():
    """A backticked repo path in the docs must exist; paths may be written relative to the subpackage they sit in."""
    from py_ci_shared.docs_inventory_parity import assert_no_inventory_drift, find_phantom_doc_paths

    src = REPO_ROOT / "src" / "mlframe"
    roots = [REPO_ROOT / "src", src, src / "training", src / "training" / "composite", src / "feature_selection", src / "feature_selection" / "filters"]
    problems = find_phantom_doc_paths(
        _user_docs(), REPO_ROOT, search_roots=roots,
        ignore=("infer/my_featureset/lgb.dump", "infer/my_featureset/lgb.dump.sha256"),  # an example layout, not a repo path
    )
    assert_no_inventory_drift(problems, "backticked paths in the docs")


def test_docs_use_only_declared_markers():
    """A `@pytest.mark.<name>` shown in the docs is a collection error under --strict-markers if undeclared."""
    from py_ci_shared.docs_inventory_parity import assert_no_inventory_drift, find_undeclared_markers

    assert_no_inventory_drift(find_undeclared_markers([*_user_docs(), REPO_ROOT / "CLAUDE.md"], PYPROJECT), "pytest markers named in the docs")


def test_package_doctests_pass():
    """The examples in docstrings run and print what they say.

    Nothing ran them before: the first run failed 26 of 80, every one a documentation error (undefined names,
    stale API, missing expected output, a `>>>` where `...` belonged). Modules under `_benchmarks` are skipped:
    they are scripts that execute on import. The floor keeps deleting examples from turning this green.
    """
    import doctest

    from py_ci_shared.package_doctests import assert_package_doctests_pass

    assert_package_doctests_pass("mlframe", skip_parts=("_benchmarks",), min_examples=100, optionflags=doctest.ELLIPSIS | doctest.NORMALIZE_WHITESPACE)


# Rounds whose findings carry a `**Disposition:** VERDICT. text` line. The older rounds record status only in their
# tracker table, which this check does not read; listing the rounds keeps a format change from passing vacuously.
_DISPOSITION_ROUNDS = ("audits/ci_review_2026-09-08", "audits/full_audit_2026-09-01")


@pytest.mark.parametrize("round_dir", _DISPOSITION_ROUNDS)
def test_resolved_dispositions_name_real_files(round_dir):
    """A finding marked RESOLVED/PARTIAL that names a file must name one that exists (repo- or package-relative)."""
    from py_ci_shared.audit_disposition_parity import assert_dispositions_name_real_artefacts

    src = REPO_ROOT / "src" / "mlframe"
    roots = [REPO_ROOT / "src", src, *sorted(p for p in src.iterdir() if p.is_dir())]
    assert_dispositions_name_real_artefacts(REPO_ROOT / round_dir, REPO_ROOT, search_roots=roots)


# Names the reference detector reads as tests but that are not test functions.
_DISPOSITION_TEST_NAMES_KNOWN = (
    "xcut_nondiscriminating_asserts.md: `test_preds`: no test of that name in tests/",  # a dict key, not a test
    "xcut_test_quality.md: `test_no_single_shot_timing_assertion`: no test of that name in tests/",  # a meta-test module name
)


def _scan_audit_test_names():
    """Call the shared gate; registered for the shared pass."""
    from py_ci_shared.disposition_test_references import assert_disposition_tests_exist

    files = sorted((REPO_ROOT / "audits").rglob("*.md"))
    assert_disposition_tests_exist(files, REPO_ROOT, known=_DISPOSITION_TEST_NAMES_KNOWN, min_files=100)


_audit_test_names = gates.add(_scan_audit_test_names)


def test_tests_named_by_audits_exist():
    """A disposition saying "covered by test_x" must name a test that exists."""
    _audit_test_names()


_NON_PRODUCT = "tests/scripts/_benchmarks are not the shipped package; tests have their own blocking twin hook"
# Every place a blocking gate narrows its scope or lowers its bar, with why. A new narrowing fails until it is
# written down here; a removed one fails until its entry goes.
_DECLARED_NARROWINGS: dict[str, str] = {
    r"pre-commit::check-added-large-files::exclude=^uv\.lock$": "the lockfile is large by nature and generated",
    r"pre-commit::mixed-line-ending::exclude=\.(bat|cmd|ps1)$": "Windows scripts keep CRLF",
    r"pre-commit::check-json::exclude=\.vscode/": "VS Code settings are JSON with comments",
    r"pre-commit::end-of-file-fixer::exclude=\.secrets\.baseline$": "generated by detect-secrets, rewritten on every scan",
    r"pre-commit::trailing-whitespace::exclude=(\.secrets\.baseline|\.patch|\.diff)$": "detect-secrets rewrites its baseline on every scan; a .patch/.diff carries its empty context lines as a lone space, stripping it corrupts the patch",
    r"pre-commit::codespell-blocking::exclude=(^|/)(tests|scripts|legacy)/": _NON_PRODUCT,
    r"pre-commit::black-filtered-blocking::exclude=(^|/)(tests|scripts|legacy)/": _NON_PRODUCT,
    r"pre-commit::bandit-blocking::exclude=(^|/)(tests|scripts|legacy)/": _NON_PRODUCT,
    r"pre-commit::interrogate-blocking::--fail-under=100": "100 is the strictest bar, not a lowered one",
    r"pre-commit::interrogate-blocking::exclude=(^|/)(tests|scripts|legacy|_benchmarks)/": _NON_PRODUCT,
    r"pre-commit::vulture-blocking::--min-confidence=80": "the confidence floor CI's lint-blocking vulture run uses too",
    r"pre-commit::black-filtered-tests-blocking::files=^tests/": "the tests twin of the src hook",
    r"pre-commit::bandit-tests-blocking::files=^tests/": "the tests twin of the src hook",
    r"pre-commit::interrogate-tests-blocking::files=^tests/": "the tests twin of the src hook",
    r"pre-commit::codespell-tests-blocking::files=^tests/": "the tests twin of the src hook",
    r"pre-commit::yamllint-blocking::files=^(\.github/workflows/.*\.ya?ml|\.pre-commit-config\.yaml)$": "yamllint targets the CI and hook configs",
    r"pre-commit::zizmor-blocking::files=^\.github/workflows/.*\.ya?ml$": "zizmor audits GitHub workflows only",
    r"pre-commit::mypy-full-manual::exclude=(^|/)(legacy)/": "legacy frozen scripts, not the package",
    r"pre-commit::mypy::files=^(src/mlframe/calibration/|src/mlframe/utils/safe_pickle\.py$|src/mlframe/system/_gpu_guard\.py$|src/mlframe/metrics/(_numba_params|rank_correlation|_core_precision_mape)\.py$)": "the strict-typed beachhead modules; pinned to pyproject's override list by test_precommit_mypy_beachhead_coverage",
    r"pyproject::[tool.ruff]::exclude": "tests use the tests ruff config via their own hook; the rest is not the shipped package",
    r"pyproject::[tool.mypy]::exclude": "frozen bench/profiling scripts, not the package",
    "ci.yml::lint-blocking::with::interrogate-fail-under=100": "100 is the strictest bar, not a lowered one",
    "ci.yml::test-meta::Run tests/test_meta::run::-m=not slow and not gpu and not multigpu": "slow, gpu and multigpu tests run in deep-nightly.yml, not on every PR",
    "ci.yml::test::Run tests::run::--ignore=tests/test_meta": "the meta suite has its own test-meta job, so the shard job skips it",
    "ci.yml::lint-advisory::with::pip-audit-ignore-vulns=PYSEC-2025-194 PYSEC-2026-139 PYSEC-2026-3447": "advisories with no fixed release in the pinned dependency set; tracked as dependency debt, not a code defect",
    "ci.yml::lint-advisory::with::pip-audit-skip-packages=pyutilz py-ci-shared": "first-party packages pinned to git commits and not on PyPI, so the advisory scan cannot resolve them",
    "pandas-matrix.yml::test::Pandas-facing tests::run::-k=pandas and not speedup": "the matrix checks correctness only; the wall-clock claims run in the dedicated speedup jobs",
    "pandas-matrix.yml::test::Pandas-facing tests::run::-m=not slow and not gpu and not multigpu": "slow, gpu and multigpu tests run in the dedicated deep and GPU jobs",
    "polars-matrix.yml::test::Polars-facing tests::run::-k=polars and not speedup": "the matrix checks correctness only; the wall-clock claims run in the dedicated speedup jobs",
    "polars-matrix.yml::test::Polars-facing tests::run::-m=not slow and not gpu and not multigpu": "slow, gpu and multigpu tests run in the dedicated deep and GPU jobs",
    r"pre-commit::kernel-tuning-ensure::files=^src/mlframe/.*\.py$": "the kernel tuning check covers the whole shipped package tree, which is the same tree this pattern names",
    "pre-commit::pydoclint-blocking::files=^src/mlframe/": "pydoclint checks the whole shipped package; the pattern names that package tree",
    "ci.yml::test-heavy-serial::Run tests/training/test_core.py (serial, group ${{ matrix.group }}/4)::run::-m=not slow and not gpu and not multigpu": "hosted runners have no GPU; slow tests run in deep-nightly",
    "ci.yml::test::Run tests::run::--ignore=tests/training/test_core.py": "run by the dedicated serial test-heavy-serial job on every Python version",
    "ci.yml::test::Run tests::run::-m=not slow and not gpu and not multigpu": "hosted runners have no GPU; slow tests run in deep-nightly",
    "deep-nightly.yml::deep::Run the deep suite::run::-m=not gpu and not multigpu": "hosted runners have no GPU; this is the job that runs the slow tests",
    "deep-nightly.yml::runtime-warnings::Run the per-push set with RuntimeWarning as an error::run::--ignore=tests/training/test_core.py": "the RuntimeWarning census mirrors the per-push selection; test_core.py has its own job",
    "deep-nightly.yml::runtime-warnings::Run the per-push set with RuntimeWarning as an error::run::-m=not slow and not gpu and not multigpu": "mirrors the per-push selection it takes the RuntimeWarning census of",
    "dep-floors.yml::lowest-direct::Fast test subset::run::-m=not slow and not gpu and not multigpu": "a dependency-floor smoke run over metrics and calibration, not the suite",
    "macos-abort-probe.yml::probe::Run the three aborting tests (advisory probe, records how they end and never blocks)::run::-m=not slow and not gpu and not multigpu": "an informational probe of three named tests, not a gate",
    "numba-coverage.yml::numba-disabled-coverage::Run kernel-heavy test suites with NUMBA_DISABLE_JIT=1::run::--ignore=tests/feature_selection/biz_val": "business-value fits are slow and gate outcomes, not line coverage of numba bodies",
    "numba-coverage.yml::numba-disabled-coverage::Run kernel-heavy test suites with NUMBA_DISABLE_JIT=1::run::--ignore=tests/training/test_core.py": "run by the dedicated serial test-heavy-serial-numba-disabled job",
    "numba-coverage.yml::numba-disabled-coverage::Run kernel-heavy test suites with NUMBA_DISABLE_JIT=1::run::-m=not slow and not gpu and not multigpu": "hosted runners have no GPU; slow tests run in deep-nightly",
    "numba-coverage.yml::test-heavy-serial-numba-disabled::Run tests/training/test_core.py (serial, group ${{ matrix.group }}/4) with NUMBA_DISABLE_JIT=1::run::-m=not slow and not gpu and not multigpu": "hosted runners have no GPU; slow tests run in deep-nightly",
    "pre-commit::bandit-blocking::-ll=": "low-severity bandit classes (assert_used, subprocess import) are noise on this codebase; medium and high block",
    "pre-commit::bandit-tests-blocking::-ll=": "tests assert by design; medium and high still block",
    "pre-commit::detect-secrets::exclude=(\\.secrets\\.baseline|tests/test_meta/_discovery_algo_version_baseline\\.json)$": "the secrets baseline lists accepted hashes itself; the algo-version baseline is content hashes that read as secrets",
    "pyproject::[tool.mypy]::ignore_missing_imports": "third-party libraries without type stubs (catboost, lightgbm, numba...) would otherwise fail every import",
    "pyproject::[tool.pytest.ini_options]::addopts::--ignore=legacy": "frozen legacy code, not tests",
    "pyproject::[tool.pytest.ini_options]::testpaths": "the test suite lives under tests/",
    "sklearn-matrix-ci.yml::test::Composite-target test sweep::run::-m=sklearn_matrix": "a sklearn-version matrix sweep of the marked composite tests; the full suite runs in ci.yml",
}


def test_blocking_gate_narrowings_are_declared():
    """A blocking gate that skips files or lowers its bar says why, here; an undeclared one is a gate quietly shrinking."""
    from py_ci_shared.gate_integrity import assert_coverage_gate_parity, assert_narrowings_declared

    assert_narrowings_declared(REPO_ROOT / ".pre-commit-config.yaml", WORKFLOWS_DIR, _DECLARED_NARROWINGS, PYPROJECT,
                               ("tool.ruff", "tool.mypy", "tool.pytest.ini_options", "tool.coverage.report"))
    assert_coverage_gate_parity(PYPROJECT, WORKFLOWS_DIR)


def test_gates_run_their_tools_with_the_project_config():
    """A hook or CI step running a configured tool must pass its config, and a gate called blocking must be able to fail.

    Its first run found both blocking bandit hooks running without `-c pyproject.toml`, so `[tool.bandit]` never applied there.
    """
    from py_ci_shared.gate_config_honesty import assert_gates_honest

    assert_gates_honest(REPO_ROOT / ".pre-commit-config.yaml", sorted(WORKFLOWS_DIR.glob("*.yml")), PYPROJECT)


def _pytest_runner_commands() -> list:
    """Every CI step that runs pytest, as (label, command) pairs."""
    from py_ci_shared.gate_config_honesty import gate_commands

    return [(label, command) for label, (command, _name) in gate_commands(None, sorted(WORKFLOWS_DIR.glob("*.yml"))).items() if "pytest" in command]


def _pytest_addopts() -> str:
    """Return the pytest addopts from pyproject.toml as a single string."""
    from py_ci_shared._toml_compat import tomllib

    addopts = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))["tool"]["pytest"]["ini_options"].get("addopts", "")
    return " ".join(addopts) if isinstance(addopts, list) else str(addopts)


def _marked_check(marker: str, min_marked: int):
    """The per-file form of :func:`_scan_marked`."""
    from py_ci_shared.marker_runner_coverage import assert_every_marked_test_is_selected

    return assert_every_marked_test_is_selected.per_file(REPO_ROOT / "tests", REPO_ROOT, marker=marker, commands=_pytest_runner_commands(),
                                         addopts=_pytest_addopts(), min_marked=min_marked)


@checked_per_file(_marked_check)
def _scan_marked(marker: str, min_marked: int) -> None:
    """Call the shared gate; registered for the shared pass."""
    run_check(_marked_check(marker, min_marked))


_MARKER_FLOORS = (("slow", 100), ("gpu", 50), ("fuzz", 1))
_slow_marked = gates.add(_scan_marked, *_MARKER_FLOORS[0])
_gpu_marked = gates.add(_scan_marked, *_MARKER_FLOORS[1])
_fuzz_marked = gates.add(_scan_marked, *_MARKER_FLOORS[2])


@pytest.mark.parametrize("marker,min_marked", _MARKER_FLOORS)
def test_marked_tests_are_selected_by_some_ci_run(marker, min_marked):
    """The per-push run deselects `slow`/`gpu`; some other CI run must select them, or they never run anywhere."""
    assert_selected = {"slow": _slow_marked, "gpu": _gpu_marked, "fuzz": _fuzz_marked}[marker]
    assert_selected()


# Every status word a tracker row in audits/ uses. Wider than the checker's default four because the rounds were written weeks apart with their own words (DONE in
# the mrmr rounds, CLOSED per report in 2026-07-21, FIXED / CONSOLIDATED in 2026-09-05, COMPLETE per cluster in 2026-08-28); mapping them onto four would change
# what the rows say. A new word has to be added here, which is the point: a typo'd status is otherwise uncounted.
_TRACKER_STATUSES = (
    "OPEN", "RESOLVED", "WON'T FIX", "DEFERRED", "NOT A DEFECT", "TODO", "DONE", "FIXED", "CLOSED", "COMPLETE", "REJECTED",
    "DOC", "FUTURE", "PARTIAL", "PARTIALLY RESOLVED", "CONSOLIDATED", "NOT CONSOLIDATED", "SUPERSEDED", "CHECKED",
    "UNRESOLVED",
)
_TRACKERS = sorted((REPO_ROOT / "audits").glob("*/_TRACKER.md"))
# The eleven rounds that exist today; the floor stops a moved or renamed audits/ tree from parametrising to nothing.
_MIN_TRACKERS = 11


def test_audit_trackers_exist():
    """The tracker glob still finds the rounds, so the parametrised check below is not silently empty."""
    assert len(_TRACKERS) >= _MIN_TRACKERS, f"only {len(_TRACKERS)} audits/*/_TRACKER.md found; expected at least {_MIN_TRACKERS}"


@pytest.mark.parametrize("tracker", _TRACKERS, ids=lambda p: p.parent.name)
def test_audit_tracker_statuses_are_countable(tracker):
    """Every tracker row that names a status names it as the first cell in the one `**WORD**` spelling.

    Its first run found no tracker in that form: every status was free text in the LAST column (``RESOLVED (base_seed forwarded; ...)``), so nothing could count a
    round. Converting them surfaced ten 2026-08-05 rows in a table with no header that no count had ever included, one round (2026-09-01) whose tracker carried no
    status at all, and one (reporting 2026-09-06) with no tracker.
    """
    from py_ci_shared.audit_round_format import assert_tracker_statuses_countable

    assert_tracker_statuses_countable(tracker, statuses=_TRACKER_STATUSES, min_rows=5)


# Trackers carrying a `| File | Findings | <STATUS> ... |` summary over `### `<file>`` sections of rows. The older
# rounds keep their counts in prose and per-severity headings, which this check does not parse; they were recounted by hand when their rows were converted.
_SUMMARISED_TRACKERS = ("audits/reporting_audit_2026-09-06/_TRACKER.md", "audits/2026-10-04/_TRACKER.md", "audits/2026-10-09/_TRACKER.md")


@pytest.mark.parametrize("tracker", _SUMMARISED_TRACKERS)
def test_audit_tracker_summaries_agree_with_rows(tracker):
    """A tracker's summary counts are recomputed from its rows and must match.

    Its first run was on a summary written for it. The hand recount that preceded it found three stale summaries:
    2026-08-05 said 67 P1 over 68 rows, 2026-08-28's per-cluster dispositions predated the reconciliation its own
    prose describes (13 FUTURE against 3), and 2026-09-05's 124 findings sit on 125 rows.
    """
    from py_ci_shared.tracker_summary_parity import assert_tracker_summaries_agree

    assert_tracker_summaries_agree(REPO_ROOT / "audits", REPO_ROOT / tracker, statuses=_TRACKER_STATUSES)


def _benchmark_side_effects_check():
    """The per-file form of :func:`_scan_benchmark_side_effects`."""
    from py_ci_shared.import_time_global_side_effects import assert_import_time_global_side_effects

    return assert_import_time_global_side_effects.per_file(
        REPO_ROOT / "src" / "mlframe" / "feature_selection" / "_benchmarks",
        imported_by=REPO_ROOT / "tests",
    )


@checked_per_file(_benchmark_side_effects_check)
def _scan_benchmark_side_effects():
    """Call the shared gate; registered for the shared pass."""
    run_check(_benchmark_side_effects_check())


_benchmark_side_effects = gates.add(_scan_benchmark_side_effects)


def test_no_import_time_global_side_effects_in_benchmarks_imported_by_tests():
    """A benchmark module that a test imports must not change the whole process when it is imported.

    The gate flags module-level ``logging.disable``, root-logger surgery, blanket warning filters, ``sys.stdout``
    assignment and similar statements. Each xdist worker imports every collected test module, so one such statement
    silences or reconfigures every later test in that worker. Modules no test imports are scripts and are out of scope.
    """
    _benchmark_side_effects()
