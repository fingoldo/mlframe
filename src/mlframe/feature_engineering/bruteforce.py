"""FE using bruteforce symbolic-regression search via PySR."""

from __future__ import annotations

__all__ = [
    "DEFAULT_BINARY_OPERATORS",
    "DEFAULT_UNARY_OPERATORS",
    "run_pysr_feature_engineering",
]

import logging
import textwrap
import threading
import warnings
from typing import Any, Dict, List, Optional, Union

import numpy as np
import pandas as pd
import polars as pl

from pyutilz.system import clean_ram

logger = logging.getLogger(__name__)

# Refuse PySR runs whose sampled frame would exceed this many bytes after polars-side imputation. PySR routes the full ndarray through sklearn ``check_array``, which densifies once on the Python side and once again inside Julia -- on 100+ GB frames the doubled materialisation is the actual OOM trigger. Override via ``MLFRAME_PYSR_INPUT_BYTES_LIMIT``.
_DEFAULT_PYSR_INPUT_BYTES_LIMIT = 2_000_000_000

# Module-level lock serialises Julia access across threads of ONE process (it is not shared with process-based joblib workers). PySR spawns Julia subprocesses that contend for the same .julia/ precompile cache and shared memory; the lock keeps them sequential per-process.
#
# CONTRACT: callers MUST set ``n_jobs=1`` at the joblib level when ``pysr_enabled=True``. The lock is held across the entire ``model.fit()`` call (potentially hours on tabular FE search), so any sibling worker waiting on PySR FE blocks for the same duration. Throughput-oriented FE parallelism is incompatible with PySR; pick one.
_PYSR_LOCK = threading.Lock()

DEFAULT_BINARY_OPERATORS: List[str] = ["+", "*"]
DEFAULT_UNARY_OPERATORS: List[str] = ["log", "inv(x) = 1/x"]
# Cap expression complexity: maxsize=14 keeps trees human-readable while still discovering ratios/products of 3-4 features.
_DEFAULT_PYSR_MAXSIZE = 14
# 2000 iterations is the empirical knee where PySR loss plateaus on tabular FE search; more iterations rarely improve the Pareto front but linearly cost Julia time.
_DEFAULT_PYSR_NITERATIONS = 2000
# 30k rows is enough for stable symbolic-regression fitness on tabular data; larger samples dominate Julia runtime without changing the discovered expressions.
_DEFAULT_SAMPLE_SIZE = 30_000


def _pysr_bytes_limit() -> int:
    """Byte budget of the frame handed to PySR: ``MLFRAME_PYSR_INPUT_BYTES_LIMIT`` when it is a positive integer, else the default."""
    from mlframe.utils.env_flags import env_int

    return env_int("MLFRAME_PYSR_INPUT_BYTES_LIMIT", _DEFAULT_PYSR_INPUT_BYTES_LIMIT, minimum=1)


def _kfold_target_encode(
    df: pd.DataFrame,
    cols: List[str],
    target: pd.Series,
    n_splits: int = 5,
    random_state: Optional[int] = None,
) -> pd.DataFrame:
    """Out-of-fold CatBoostEncoder target encoding.

    Each row's encoded value is computed from a fold of which that row is NOT a member, so the
    target never leaks into its own feature. Equivalent to ``cross_val_predict``-style OOF
    encoding. Used when the caller asks for ``leakage_free=True``.
    """
    from category_encoders import CatBoostEncoder
    from sklearn.model_selection import KFold

    kf = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    # Pre-allocate an ndarray buffer and wrap once at return: avoids per-fold pd.DataFrame.iloc[val_idx, :] = ... block-consolidation copies that pandas
    # incurs when writing into a pre-existing typed DataFrame. Measured 1.46x speedup vs the prior DataFrame-then-iloc-assign pattern on N=10000, K=5, NC=10.
    out_arr = np.empty((len(df), len(cols)), dtype=np.float64)
    for fold_idx, (train_idx, val_idx) in enumerate(kf.split(df)):
        encoder = CatBoostEncoder(cols=cols, return_df=True)
        encoder.fit(df.iloc[train_idx][cols], target.iloc[train_idx])
        out_arr[val_idx, :] = encoder.transform(df.iloc[val_idx][cols]).values
        logger.debug("Fold %d/%d encoded.", fold_idx + 1, n_splits)
    return pd.DataFrame(out_arr, index=df.index, columns=cols)


def median_fill_polars(frame: pl.DataFrame) -> pl.DataFrame:
    """Impute every numeric column's NaN/null with that column's median, inside the Arrow buffer.

    Median rather than 0 so PySR's candidate-score ranking does not silently collapse missing rows
    onto real-zero rows -- a fill of 0 invents a mode at 0 and shifts central tendency.

    ``drop_nans()`` BEFORE ``median()`` is required: polars 1.x ``Series.median()`` includes NaN in
    the sort order, so on [1,2,3,4,NaN,6,7,8,9,10] it returns 6.5 (the mid-pair of a 10-element
    sort) rather than 6.0 (the median of the 9 finite values). Verified against polars 1.x.
    """
    import polars.selectors as cs

    return frame.with_columns([cs.numeric().fill_nan(cs.numeric().drop_nans().median()).fill_null(cs.numeric().drop_nans().median())])


def median_fill_pandas(frame: pd.DataFrame) -> pd.DataFrame:
    """Impute numeric columns' NaN with the column median; leave every other dtype alone.

    Numeric-only on purpose: ``.fillna(0)`` on a Categorical carrying a NaN raises "Cannot setitem
    on a Categorical with a new category (0)", and categoricals are dropped or encoded downstream
    anyway, so their NaNs stay put here.
    """
    numeric_cols = frame.select_dtypes(include=[np.number]).columns
    if len(numeric_cols):
        frame[numeric_cols] = frame[numeric_cols].fillna(frame[numeric_cols].median())
    return frame


def sanitize_pysr_column_names(columns: list) -> list:
    """Replace PySR-reserved characters ("-", "=") with "_" and suffix collisions with _2, _3, ... so every returned name is unique."""
    renamed = [col.replace("-", "_").replace("=", "_") for col in columns]
    seen: dict = {}
    final_names: list = []
    for name in renamed:
        if name in seen:
            seen[name] += 1
            final_names.append(f"{name}_{seen[name]}")
        else:
            seen[name] = 1
            final_names.append(name)
    return final_names


def _pysr_name_map(columns: list, reserved_names: List[str], reserved_prefix: str) -> Dict[str, str]:
    """Map every original column name to the name it carries after ``_rename_pysr_frame`` (sanitise, de-duplicate, then reserved-prefix)."""
    final = sanitize_pysr_column_names(list(columns))
    return {old: (reserved_prefix + new if new in reserved_names else new) for old, new in zip(columns, final)}


def _drop_missing_target_rows(df: Union[pd.DataFrame, pl.DataFrame], target_col: str) -> Union[pd.DataFrame, pl.DataFrame]:
    """Drop rows whose numeric target is null/NaN/inf, so a missing label is never imputed into a fabricated median target."""
    if isinstance(df, pl.DataFrame):
        if target_col not in df.columns or not df.schema[target_col].is_numeric():
            return df
        keep = df[target_col].is_finite().fill_null(False)
        n_drop = int(len(df) - keep.sum())
        out = df.filter(keep) if n_drop else df
    elif isinstance(df, pd.DataFrame):
        if target_col not in df.columns or not pd.api.types.is_numeric_dtype(df[target_col]):
            return df
        keep_np = np.isfinite(df[target_col].to_numpy(dtype=np.float64, na_value=np.nan))
        n_drop = int(keep_np.size - keep_np.sum())
        out = df.loc[keep_np] if n_drop else df
    else:
        return df
    if n_drop:
        logger.warning("run_pysr_feature_engineering: dropping %d rows with a non-finite target %r (not imputed)", n_drop, target_col)
    return out


def _sample_pysr_frame(df: Union[pd.DataFrame, pl.DataFrame], sample_size: int, random_state: Optional[int], bytes_limit: int, fill_nans: bool = True) -> pd.DataFrame:
    """Sample ``df`` down to ``sample_size`` rows as a pandas frame, median-imputed (unless ``fill_nans`` is False) and checked against the byte limit."""
    if isinstance(df, pl.DataFrame):
        n = min(sample_size, len(df))
        sampled = df.sample(n, seed=random_state) if random_state is not None else df.sample(n)
        # Polars-side per-column median imputation: keeps the fill inside the Arrow buffer so the downstream ``to_pandas()`` allocates exactly once. Numeric-only because non-numeric columns (Utf8 / Datetime / Duration) hit the dtype-mismatch path on polars 1.x and would either be dropped or encoded downstream anyway. Median (not 0) preserves central tendency so PySR's candidate-score ranking does not silently collapse NaN rows onto real-0 rows.
        #
        # ``drop_nans()`` BEFORE ``median()`` is required: polars 1.x ``Series.median()`` includes NaN in the sort order, so on [1,2,3,4,NaN,6,7,8,9,10] it returns 6.5 (mid-pair of the 10-element sort) instead of 6.0 (median of the 9 finite values). Verified against polars 1.x.
        if fill_nans:
            sampled = median_fill_polars(sampled)
        sampled_bytes = sampled.estimated_size()
        if sampled_bytes > bytes_limit:
            raise ValueError(
                f"PySR input frame is {sampled_bytes:,} bytes after sampling -- exceeds the {bytes_limit:,}-byte limit. "
                "PySR's sklearn check_array + Julia bridge densify the frame twice, so the in-process peak is ~2x this. "
                "Either lower sample_size, drop columns before calling, or raise MLFRAME_PYSR_INPUT_BYTES_LIMIT."
            )
        # bench-attempt-rejected (2026-05-24): use_pyarrow_extension_array=True measured 3.0x SLOWER on the downstream PySR path (10.2 ms vs 3.4 ms at N=10k D=50,
        # default-to-pandas+sklearn.check_array end-to-end). PySR routes through sklearn check_array which densifies pyarrow-backed dtypes back to float64 ndarrays;
        # the extra Arrow->numpy round-trip dominates. Stick with bare to_pandas() here.
        return sampled.to_pandas()
    if isinstance(df, pd.DataFrame):
        n = min(sample_size, len(df))
        # ``df.sample`` returns a fresh frame with its own block manager, but pandas may still share the underlying ndarray block for unchanged columns. The downstream rename + cat-cast steps then mutate the caller's block via shared references. Materialise once here (BlockManager copy on construction) so the rest of the function operates on an isolated frame.
        tmp_df = df.sample(n, random_state=random_state)
        sampled_bytes = int(tmp_df.memory_usage(deep=False).sum())
        if sampled_bytes > bytes_limit:
            raise ValueError(
                f"PySR input frame is {sampled_bytes:,} bytes after sampling -- exceeds the {bytes_limit:,}-byte limit. "
                "PySR's sklearn check_array + Julia bridge densify the frame twice, so the in-process peak is ~2x this. "
                "Either lower sample_size, drop columns before calling, or raise MLFRAME_PYSR_INPUT_BYTES_LIMIT."
            )
        # Pandas-side per-column median imputation on numeric columns only. ``.fillna(0)`` on a Categorical with a NaN would raise ``Cannot setitem on a Categorical with a new category (0)``; categoricals get dropped or encoded downstream anyway, so leave their NaNs alone here.
        return median_fill_pandas(tmp_df) if fill_nans else tmp_df
    raise TypeError(f"Input must be a pandas or polars DataFrame, got {type(df).__name__}.")


def _rename_pysr_frame(tmp_df: pd.DataFrame, reserved_names: List[str], reserved_prefix: str) -> pd.DataFrame:
    """Sanitise column names for PySR and prefix the reserved ones, returning a frame that owns its own block storage."""
    # Sanitise PySR-reserved characters ("-", "=") into "_" and suffix collisions ("col-x" and "col=x" both map to "col_x") with _2, _3, ... so each renamed column retains a unique identity; pandas with dupe columns silently collapses to one when read via dict-comprehension over .columns.
    _final_names = sanitize_pysr_column_names(list(tmp_df.columns))
    # Build a fresh BlockManager via dict-of-Series so the renamed frame owns its column Index AND its block storage. ``tmp_df.columns = _final_names`` would reassign the column Index but leave the underlying blocks aliased to the caller's frame (when caller passed a view like ``df.head(N)``); later ``tmp_df[col] = ...astype("category")`` mutations would then broadcast-copy through the shared block manager and corrupt the caller's frame. The dict-of-Series construction with ``copy=False`` keeps the ndarrays themselves zero-copy but rebinds them under a brand-new BlockManager that is no longer aliased to the caller.
    tmp_df = pd.DataFrame(
        {new_name: tmp_df[old_name] for old_name, new_name in zip(list(tmp_df.columns), _final_names)},
        copy=False,
    )
    return tmp_df.rename(
        columns={col: reserved_prefix + col for col in reserved_names if col in tmp_df.columns},
    )


def _string_columns_to_categorical(tmp_df: pd.DataFrame, string_categorical_threshold: int, verbose: int) -> pd.DataFrame:
    """Cast low-cardinality string columns to categorical and drop the high-cardinality ones."""
    str_cols = tmp_df.select_dtypes(include=["object", "string"]).columns.tolist()
    cols_to_drop_str: List[str] = []
    for col in str_cols:
        unique_vals = tmp_df[col].nunique()
        if unique_vals <= string_categorical_threshold:
            tmp_df[col] = tmp_df[col].astype("category")
        else:
            cols_to_drop_str.append(col)
            if verbose > 0:
                logger.info("Dropping string column %r with %d unique values.", col, unique_vals)
    if cols_to_drop_str:
        tmp_df = tmp_df.drop(columns=cols_to_drop_str)
    return tmp_df


def _encode_pysr_categoricals(
    tmp_df: pd.DataFrame,
    target: pd.Series,
    encode_categoricals: bool,
    leakage_free: bool,
    leakage_free_n_splits: int,
    random_state: Optional[int],
    verbose: int,
) -> pd.DataFrame:
    """Encode the categorical columns with CatBoostEncoder (OOF unless legacy) or drop them when encoding is disabled."""
    cat_cols = tmp_df.select_dtypes(include=["category"]).columns.tolist()
    if encode_categoricals and cat_cols:
        if leakage_free:
            logger.info(
                "CatBoostEncoder running in OOF/KFold mode (%d splits) over %d categorical columns: %s",
                leakage_free_n_splits,
                len(cat_cols),
                cat_cols,
            )
            tmp_df[cat_cols] = _kfold_target_encode(
                tmp_df,
                cat_cols,
                target,
                n_splits=leakage_free_n_splits,
                random_state=random_state,
            )
        else:
            # The legacy path fits CatBoostEncoder on the full sample with the target visible -
            # classic supervised-encoding leak. Surface as a warning so the operator can switch
            # to leakage_free=True (slower, but holdout-honest).
            _leak_msg = (
                "run_pysr_feature_engineering: TARGET-ENCODING LEAK detected - "
                "CatBoostEncoder.fit_transform on the full sample leaks the target "
                "into the categorical encoding; downstream holdout metrics will "
                f"be optimistically biased. Columns: {cat_cols}. Pass leakage_free=True for an "
                "OOF-encoded path."
            )
            # stacklevel=3 attributes the warning to run_pysr_feature_engineering's caller, as it did before this split.
            warnings.warn(_leak_msg, stacklevel=3)
            logger.warning(_leak_msg)
            from category_encoders import CatBoostEncoder

            encoder = CatBoostEncoder(cols=cat_cols, return_df=True)
            tmp_df[cat_cols] = encoder.fit_transform(tmp_df[cat_cols], target)
        if verbose > 0:
            logger.info("Encoded %d categorical column(s) via CatBoostEncoder.", len(cat_cols))
    elif not encode_categoricals and cat_cols:
        if verbose > 0:
            logger.info("Dropping categorical columns: %s", cat_cols)
        tmp_df = tmp_df.drop(columns=cat_cols)
    return tmp_df


def _build_pysr_params(pysr_params: Optional[Dict], pysr_params_override: Optional[Dict]) -> Dict:
    """Merge the module defaults with the caller's params, the override dict winning last."""
    default_params: Dict = dict(
        maxsize=_DEFAULT_PYSR_MAXSIZE,
        niterations=_DEFAULT_PYSR_NITERATIONS,
        binary_operators=list(DEFAULT_BINARY_OPERATORS),
        unary_operators=list(DEFAULT_UNARY_OPERATORS),
        extra_sympy_mappings={"inv": lambda x: 1 / x},
        elementwise_loss="loss(prediction, target) = abs(prediction - target)",
        turbo=True,
        bumper=True,
    )

    final_params = {**default_params, **(pysr_params or {})}
    if pysr_params_override:
        final_params.update(pysr_params_override)
    return final_params


def run_pysr_feature_engineering(
    df: Union[pd.DataFrame, pl.DataFrame],
    target_col: str,
    drop_columns: Optional[List[str]] = None,
    reserved_names: Optional[List[str]] = None,
    reserved_prefix: str = "reserved_",
    sample_size: int = _DEFAULT_SAMPLE_SIZE,
    encode_categoricals: bool = True,
    string_categorical_threshold: int = 100,
    pysr_params: Optional[Dict] = None,
    pysr_params_override: Optional[Dict] = None,
    leakage_free: bool = True,
    leakage_free_n_splits: int = 5,
    random_state: Optional[int] = None,
    verbose: int = 1,
    fill_nans: bool = True,
) -> Any:
    """Run symbolic regression on a sampled frame using PySR.

    Parameters
    ----------
    df
        Input pandas or polars DataFrame.
    target_col
        Column to use as the regression target.
    drop_columns
        Columns to drop from the feature matrix (other target columns, identifiers like
        ``ts`` / ``secid``, etc.). The caller's list is never mutated.
    reserved_names
        Column names that would clash with PySR-reserved identifiers (e.g. ``im``); they get
        renamed with ``reserved_prefix``. Defaults to ``["im"]``.
    reserved_prefix
        Prefix applied to ``reserved_names``.
    sample_size
        How many rows to sample from ``df``.
    encode_categoricals
        ``True`` -> encode categorical columns with CatBoostEncoder; ``False`` -> drop them.
    string_categorical_threshold
        Maximum unique values allowed in string columns to treat them as categoricals.
    pysr_params
        Dict merged on top of the module defaults.
    pysr_params_override
        Dict applied last; wins over both defaults and ``pysr_params``.
    leakage_free
        ``True`` (default) runs CatBoostEncoder in OOF/KFold mode (no row sees its own target). Set ``False``
        only for legacy / quick-look exploratory runs where holdout-honesty is not required; a warning fires
        in that case because downstream metrics will be optimistically biased.
    leakage_free_n_splits
        Number of folds when ``leakage_free=True``.
    random_state
        Forwarded to ``.sample(...)`` and the KFold splitter for reproducibility.
    verbose
        ``0`` = silent; ``>0`` = log info + warn about excluded columns.
    fill_nans
        ``True`` (default) median-imputes numeric NaN/null in the sampled features; ``False`` leaves them untouched (the caller owns NaN handling).

    Returns
    -------
    Trained PySRRegressor instance.

    Examples
    --------
    >>> run_pysr_feature_engineering(  # doctest: +SKIP
    ...     df,
    ...     target_col="target_UP",
    ...     drop_columns=["target_UP", "target_DOWN"],
    ...     pysr_params_override=dict(niterations=200),
    ... )
    """
    # Lazy heavy imports: importing this module shouldn't pay PySR/Julia startup cost.
    from pysr import PySRRegressor

    if reserved_names is None:
        reserved_names = ["im"]

    _bytes_limit = _pysr_bytes_limit()

    if not isinstance(df, (pl.DataFrame, pd.DataFrame)):
        raise TypeError(f"Input must be a pandas or polars DataFrame, got {type(df).__name__}.")
    if target_col not in df.columns:
        raise ValueError(f"Target column {target_col!r} not found in dataframe.")
    # target_col / drop_columns are given in the caller's spelling; translate them through the same sanitise + reserved-prefix mapping as the frame.
    name_map = _pysr_name_map(list(df.columns), reserved_names, reserved_prefix)
    missing_drop = [c for c in (drop_columns or []) if c not in name_map]
    if missing_drop:
        raise ValueError(f"drop_columns not found in dataframe: {missing_drop!r}")
    df = _drop_missing_target_rows(df, target_col)

    tmp_df = _sample_pysr_frame(df, sample_size, random_state, _bytes_limit, fill_nans)

    clean_ram()

    tmp_df = _rename_pysr_frame(tmp_df, reserved_names, reserved_prefix)

    target_final = name_map[target_col]
    target = tmp_df[target_final].copy()

    # Work on a local copy so the caller's drop_columns list is not mutated.
    drop_set = {name_map[c] for c in (drop_columns or [])}
    drop_set.add(target_final)
    cols_to_drop = [c for c in drop_set if c in tmp_df.columns]
    tmp_df = tmp_df.drop(columns=cols_to_drop)

    datetime_cols = tmp_df.select_dtypes(include=["datetime64", "datetimetz"]).columns.tolist()
    if datetime_cols and verbose > 0:
        wrapped_names = textwrap.fill(", ".join(datetime_cols), width=80)
        logger.info("Excluding %d datetime columns: %s", len(datetime_cols), wrapped_names)
    tmp_df = tmp_df.drop(columns=datetime_cols)

    tmp_df = _string_columns_to_categorical(tmp_df, string_categorical_threshold, verbose)
    tmp_df = _encode_pysr_categoricals(tmp_df, target, encode_categoricals, leakage_free, leakage_free_n_splits, random_state, verbose)

    non_numeric = tmp_df.select_dtypes(exclude=[np.number]).columns.tolist()
    if non_numeric:
        if verbose > 0:
            logger.info("Dropping non-numeric columns: %s", non_numeric)
        tmp_df = tmp_df.drop(columns=non_numeric)

    clean_ram()

    fe_model = PySRRegressor(**_build_pysr_params(pysr_params, pysr_params_override))

    with _PYSR_LOCK:
        fe_model.fit(tmp_df, target)
    clean_ram()

    if verbose > 0:
        logger.info("Best equation:\n%s", fe_model.get_best())
        logger.info("All equations:\n%s", fe_model.equations.equation.tolist())

    return fe_model
