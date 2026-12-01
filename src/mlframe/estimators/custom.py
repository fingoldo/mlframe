"""Specialized estimators that can be iincluded into sklearn's ML pipelines."""

from __future__ import annotations

# ----------------------------------------------------------------------------------------------------------------------------
# LOGGING
# ----------------------------------------------------------------------------------------------------------------------------

import logging

logger = logging.getLogger(__name__)

# ----------------------------------------------------------------------------------------------------------------------------
# Normal Imports
# ----------------------------------------------------------------------------------------------------------------------------

import pandas as pd, numpy as np
from scipy.ndimage import shift
from sklearn.preprocessing import KBinsDiscretizer, OrdinalEncoder
from sklearn.base import BaseEstimator, TransformerMixin, ClassifierMixin, RegressorMixin

from numbers import Number
from typing import cast

from scipy.special import boxcox
from sklearn.preprocessing import PowerTransformer

from sklearn.utils import check_array, check_random_state
from sklearn.utils.validation import check_is_fitted
from sklearn.exceptions import NotFittedError
from sklearn.compose import TransformedTargetRegressor
from sklearn.base import clone

# ----------------------------------------------------------------------------------------------------------------------------
# Inits
# ----------------------------------------------------------------------------------------------------------------------------

# Module-level PowerTransformer removed: it was never fit and unsafe across threads.
# Callers should pass a fitted PowerTransformer to inv_box_cox_plus_c via the `transformer` kwarg.

# sklearn 1.6 renamed check_array's force_all_finite -> ensure_all_finite (force_all_finite
# is deprecated in 1.6 and removed in 1.8). Resolve once at import time so call sites stay
# clean and the same source supports the 1.5-1.8 matrix.
import sklearn as _skl
_skl_ver = tuple(int(p) for p in _skl.__version__.split(".")[:2])
_FORCE_ALL_FINITE_KW = {"ensure_all_finite": True} if _skl_ver >= (1, 6) else {"force_all_finite": True}

# ----------------------------------------------------------------------------------------------------------------------------
# Core
# ----------------------------------------------------------------------------------------------------------------------------


class ESTransformedTargetRegressor(TransformedTargetRegressor):
    """Adds custom early stopping capabilities to vanilla TransformedTargetRegressor."""
    def __init__(
        self,
        regressor=None,
        *,
        transformer=None,
        func=None,
        inverse_func=None,
        check_inverse=True,
        es_fit_param_name: str | None = None,
    ):
        # forward to parent __init__ so any new sklearn
        # TransformedTargetRegressor attrs (e.g. validate_inverse, _n_features_out)
        # added in minor sklearn releases are populated -- the prior manual
        # re-assignment of the 5 known attrs would silently drop new ones from
        # get_params/clone introspection.
        super().__init__(
            regressor=regressor,
            transformer=transformer,
            func=func,
            inverse_func=inverse_func,
            check_inverse=check_inverse,
        )
        self.es_fit_param_name = es_fit_param_name

    def _transform_y(self, y):
        """Validate ``y`` and apply the fitted ``transformer_``, squeezing a (n, 1) result back to 1D.

        Used both by ``fit`` (to transform the target before feeding the inner regressor) and to
        transform any early-stopping eval-set targets found in ``fit_params[es_fit_param_name]``.
        """
        y = check_array(
            y,
            input_name="y",
            accept_sparse=False,
            ensure_2d=False,
            dtype="numeric",
            allow_nd=True,
            **_FORCE_ALL_FINITE_KW,
        )
        if y.ndim == 1:
            y_2d = y.reshape(-1, 1)
        else:
            y_2d = y
        # transform y and convert back to 1d array if needed
        y_trans = self.transformer_.transform(y_2d)
        # sklearn FunctionTransformer can return a 1D array
        # even with validate=True (when the wrapped func returns a 1D array
        # itself). The dim-check below handles both shapes; not actionable.
        if y_trans.ndim == 2 and y_trans.shape[1] == 1:
            y_trans = y_trans.squeeze(axis=1)

        return y_trans

    def fit(self, X, y, **fit_params):
        """Fit the model according to the given training data.

        Parameters
        ----------
        X : {array-like, sparse matrix} of shape (n_samples, n_features)
            Training vector, where `n_samples` is the number of samples and
            `n_features` is the number of features.

        y : array-like of shape (n_samples,)
            Target values.

        **fit_params : dict
            Parameters passed to the `fit` method of the underlying
            regressor.

        Returns
        -------
        self : object
            Fitted estimator.
        """
        if y is None:
            raise ValueError(f"This {self.__class__.__name__} estimator " "requires y to be passed, but the target y is None.")
        y = check_array(
            y,
            input_name="y",
            accept_sparse=False,
            ensure_2d=False,
            dtype="numeric",
            allow_nd=True,
            **_FORCE_ALL_FINITE_KW,
        )

        # store the number of dimension of the target to predict an array of
        # similar shape at predict
        self._training_dim = y.ndim

        # transformers are designed to modify X which is 2d dimensional, we
        # need to modify y accordingly.
        if y.ndim == 1:
            y_2d = y.reshape(-1, 1)
        else:
            y_2d = y
        self._fit_transformer(y_2d)

        y_trans = self._transform_y(y_2d)
        if self.regressor is None:
            from sklearn.linear_model import LinearRegression

            self.regressor_ = LinearRegression()
        else:
            self.regressor_ = clone(self.regressor)

        if self.es_fit_param_name:
            """print(type(fit_params[self.es_fit_param_name]))
            for idx, val_set in enumerate(fit_params[self.es_fit_param_name]):
                print(type(val_set))"""
            es_param = []
            multisets = False
            if self.es_fit_param_name in fit_params:
                for idx, val_set in enumerate(fit_params[self.es_fit_param_name]):
                    if isinstance(val_set, (tuple, list)):
                        es_param.append((val_set[0], self._transform_y(val_set[1])))
                        multisets = True
                    else:
                        if idx == 1:
                            es_param.append(self._transform_y(val_set))
                        else:
                            es_param.append(val_set)

            if es_param:
                """print(type(es_param))
                for idx, val_set in enumerate(es_param):
                    print('after',type(val_set))"""
                fit_params[self.es_fit_param_name] = tuple(es_param) if not multisets else es_param
        self.regressor_.fit(X, y_trans, **fit_params)

        if hasattr(self.regressor_, "feature_names_in_"):
            self.feature_names_in_ = self.regressor_.feature_names_in_

        return self


class PdOrdinalEncoder(OrdinalEncoder):
    """Ordinal encoder that preserves pandas column names and always emits int32 codes.

    Wraps sklearn's ``OrdinalEncoder``: ``transform`` returns a DataFrame with the
    original column labels when given a DataFrame, else an ndarray. Missing values are
    encoded as ``-1`` by default (not NaN) so codes stay in a well-defined integer range;
    NaN codes in the output raise rather than silently casting to a platform ``INT_MIN``.
    """

    # default ``encoded_missing_value`` flipped from
    # ``np.nan`` to ``-1``. Pre-fix, NaN -> int32 produced platform-dependent
    # INT_MIN sentinels that broke downstream code expecting codes in [0, K)
    # AND collided with no real category but obscured the missing-value contract.
    # Callers needing nan-on-missing behaviour should pass it explicitly and
    # NOT use ``.astype(np.int32)`` -- this class always coerces to int.
    def __init__(self, categories='auto', dtype=np.float32, handle_unknown='error', unknown_value=None, encoded_missing_value=-1, min_frequency=None, max_categories=None):
        super().__init__(categories=categories,dtype=dtype,handle_unknown=handle_unknown,unknown_value=unknown_value,encoded_missing_value=encoded_missing_value,min_frequency=min_frequency,max_categories=max_categories)

    def transform(self, X):
        """Ordinal-encode ``X``, returning a DataFrame with original columns if given one, else an ndarray of int32 codes."""
        if isinstance(X, pd.DataFrame):
            col_names = X.columns.tolist()
            row_index = X.index
        else:
            col_names = None
            row_index = None

        X = super().transform(X)
        # if caller overrode encoded_missing_value=np.nan,
        # surface NaN explicitly instead of producing platform-dependent INT_MIN
        # via astype(int32). NaN-in-int32 is undefined behaviour.
        # pd.isna reads the native dtype; the old float64 cast copied the whole output just to test for NaN (22-F36).
        if np.any(pd.isna(np.asarray(X))):
            raise ValueError(
                "PdOrdinalEncoder.transform: NaN codes in output -- caller set "
                "encoded_missing_value=np.nan but transform unconditionally casts to int32. "
                "Either keep encoded_missing_value=-1 (default) or change dtype contract."
            )
        # Cast the ndarray first (copy=False reuses the buffer when it is already int32),
        # only wrapping into a DataFrame when the caller passed named columns. The prior
        # ``pd.DataFrame(X).astype(np.int32)`` forced a full broadcast-copy on every call.
        X = np.asarray(X).astype(np.int32, copy=False)
        if col_names:
            return pd.DataFrame(data=X, columns=col_names, index=row_index, copy=False)
        else:
            return X


class PdKBinsDiscretizer(KBinsDiscretizer):
    """K-bins discretizer that preserves pandas column names and emits int32 bin codes.

    Wraps sklearn's ``KBinsDiscretizer``: ``transform`` densifies any sparse (onehot)
    output and returns a DataFrame with the original column labels when given a DataFrame,
    else an ndarray, casting the result to int32.
    """

    def __init__(self, n_bins=5, encode="onehot", strategy="quantile", dtype=None, subsample=200_000, random_state=None):
        super().__init__(n_bins=n_bins, encode=encode, strategy=strategy, dtype=dtype, subsample=subsample, random_state=random_state)

    def transform(self, X):
        """Discretize ``X`` into bins, densifying sparse onehot output and returning int32 codes (DataFrame if input was one)."""
        if isinstance(X, pd.DataFrame):
            col_names = X.columns.tolist()
            row_index = X.index
        else:
            col_names = None
            row_index = None

        X = super().transform(X)
        # KBinsDiscretizer with encode='onehot' returns sparse; densify for pandas path
        if hasattr(X, "toarray"):
            X = X.toarray()
        # Cast in place first (copy=False reuses an already-int32 buffer); wrap only when
        # named columns are needed, avoiding the broadcast-copy of the prior DataFrame path.
        X = np.asarray(X).astype(np.int32, copy=False)
        if col_names:
            if X.shape[1] != len(col_names):
                # onehot output has one column per bin, not per input feature
                col_names = list(self.get_feature_names_out(col_names))
            return pd.DataFrame(data=X, columns=col_names, index=row_index, copy=False)
        else:
            return X

def _avg_classifier_fit(self, X, y):
    """Shared ``fit`` for the nprobs-averaging classifier siblings (ArithmAvgClassifier/GeomAvgClassifier):
    validate ``nprobs`` against the actual feature count and record ``classes_``/``n_features_in_``; does no
    real training."""
    X = check_array(X)
    # ``nprobs`` columns are averaged in predict_proba; a value exceeding the
    # available feature count would silently average an empty / short slice
    # (NaN or a wrong-width mean) instead of erroring.
    if self.nprobs is None or self.nprobs < 1 or self.nprobs > X.shape[1]:
        raise ValueError(f"nprobs must be in [1, n_features={X.shape[1]}]; got {self.nprobs!r}.")
    self.classes_ = np.unique(y)
    self.n_features_in_ = X.shape[1]
    return self


def _avg_classifier_predict(self, X):
    """Shared ``predict`` for the nprobs-averaging classifier siblings: argmax class over ``predict_proba``'s
    two columns."""
    check_is_fitted(self)
    X = check_array(X)
    return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


class ArithmAvgClassifier(ClassifierMixin, BaseEstimator):
    """Binary classifier that averages the first ``nprobs`` columns of X as the positive-class probability.

    Treats X as a matrix of pre-computed probabilities (e.g. outputs of several base models).
    ``predict_proba`` clips those columns to [0, 1], takes their arithmetic mean as P(class=1),
    and returns ``[1 - p, p]``; ``predict`` is the argmax over ``classes_``.
    """

    def __init__(self, nprobs):
        self.nprobs = nprobs

    fit = _avg_classifier_fit
    predict = _avg_classifier_predict

    def predict_proba(self, X):
        """Average the first ``nprobs`` columns of ``X`` (clipped to [0, 1]) into P(class=1) and return ``[1-p, p]``."""
        check_is_fitted(self)
        X = check_array(X)
        # X carries pre-computed probability columns; clip into [0, 1] so a stray
        # out-of-range feature does not yield negative / >1 "probabilities" (the
        # GeomAvgClassifier sibling already clips -- keep the two consistent).
        posProbs = np.mean(np.clip(X[:, : self.nprobs], 0.0, 1.0), axis=1).reshape(-1, 1)
        return np.concatenate([1 - posProbs, posProbs], axis=1)


class GeomAvgClassifier(ClassifierMixin, BaseEstimator):
    """Binary classifier that geometrically averages the first ``nprobs`` columns of X as the positive-class probability.

    Like ``ArithmAvgClassifier`` but combines the pre-computed probability columns via a
    geometric mean, computed in log space (``exp(mean(log(clip(x, eps, 1))))``) for numerical
    stability. Returns ``[1 - p, p]`` from ``predict_proba``; ``predict`` is the argmax.
    """

    def __init__(self, nprobs):
        self.nprobs = nprobs

    fit = _avg_classifier_fit
    predict = _avg_classifier_predict

    def predict_proba(self, X):
        """Geometrically average the first ``nprobs`` columns of ``X`` (log-space, clipped to [0, 1]) into P(class=1)."""
        check_is_fitted(self)
        X = check_array(X)
        # Geometric mean is undefined on negatives, and ``a ** (1/n)`` returns
        # NaN with a RuntimeWarning when ``np.prod(...) < 0``. The estimator
        # documents that X carries pre-computed probability columns (values
        # in [0, 1]) - silently clip into the valid domain so a stray
        # ``-0.0`` from a downstream softmax-eps doesn't poison every row,
        # and use the log-sum-exp form to avoid intermediate over/underflow
        # for nprobs>=2 (a 10-way product of small probs collapses to 0.0
        # in float64). Pre-fix the test cluster around np.prod hit
        # "invalid value encountered in sqrt" on every check_estimator call
        # because sklearn's synthetic X is N(0, 1) including negatives.
        _x = np.clip(X[:, : self.nprobs].astype(np.float64), 0.0, 1.0)
        # log-mean-exp: posProbs = exp(mean(log(x))) so 0-prob rows return 0
        # instead of nan from log(0); use a tiny epsilon to keep the log finite.
        _logx = np.log(np.clip(_x, 1e-300, 1.0))
        posProbs = np.exp(_logx.mean(axis=1)).reshape(-1, 1)
        return np.concatenate([1 - posProbs, posProbs], axis=1)


class PureRandomClassifier(ClassifierMixin, BaseEstimator):
    """Random-prediction baseline. Respects `random_state` for reproducibility.

    ``nprobs`` is accepted for signature parity with the averaging classifiers and is ignored: the number of probability columns
    always follows ``len(classes_)``.

    Follows sklearn conventions: stores `classes_`, `n_features_in_` in fit,
    and `predict` returns original class labels (not argmax indices).
    """

    def __init__(self, nprobs=2, random_state=None):
        self.nprobs = nprobs
        self.random_state = random_state

    def fit(self, X, y):
        """Record ``classes_``/``n_features_in_`` and derive a fixed predict-time RNG seed from ``random_state``."""
        X = np.asarray(X)
        y = np.asarray(y)
        self.random_state_ = check_random_state(self.random_state)
        # Concrete predict-time seed so predict_proba is DETERMINISTIC given X (sklearn contract: repeated
        # predict on the same X must return the same output). Consuming self.random_state_ per predict would
        # advance the RNG and make two identical predict() calls differ.
        self._predict_seed_ = int(self.random_state_.randint(0, 2**31 - 1))
        self.classes_ = np.unique(y)
        self.n_features_in_ = X.shape[1] if X.ndim > 1 else 1
        return self

    def predict(self, X):
        """Return the argmax class over ``predict_proba``'s random draws."""
        proba = self.predict_proba(X)
        return self.classes_[np.argmax(proba, axis=1)]

    def predict_proba(self, X):
        """Draw random class probabilities from a fixed per-instance seed (uniform for binary, Dirichlet-like for multiclass)."""
        check_is_fitted(self, "_predict_seed_")
        shape = np.shape(X)
        if len(shape) == 2 and shape[1] != self.n_features_in_:
            raise ValueError(f"X has {shape[1]} features, but this estimator was fitted with {self.n_features_in_}.")
        rng = np.random.RandomState(self._predict_seed_)  # fresh each call -> deterministic given X
        n = len(X)
        n_cls = len(self.classes_)
        if n_cls == 2:
            posProbs = rng.random_sample(n).reshape(-1, 1)
            return np.concatenate([1 - posProbs, posProbs], axis=1)
        # Multiclass: sample Dirichlet-like rows (uniform then normalize).
        raw = rng.random_sample((n, n_cls))
        return raw / raw.sum(axis=1, keepdims=True)


class MyDecorrelator(TransformerMixin, BaseEstimator):
    """Drops features that are highly correlated with an already-kept feature, per `threshold`."""

    def __init__(self, threshold):
        self.threshold = threshold

    def fit(self, X, y=None):
        """Compute pairwise correlations and mark later-indexed columns of any pair exceeding ``threshold`` for dropping."""
        feature_names_in = list(X.columns) if isinstance(X, pd.DataFrame) else None
        X = pd.DataFrame(X)
        corr_matrix = X.corr()
        # Vectorized upper-triangle (k=1) decorrelation: a column is dropped when its absolute correlation
        # with any EARLIER column exceeds the threshold. ``np.triu(..., k=1)`` keeps only the entries above
        # the diagonal, so for column index ``c`` the kept rows are ``i < c`` -- the later column of each
        # correlated pair is the one dropped, matching the original ``for j in range(i)`` double loop exactly.
        cols = corr_matrix.columns
        abs_corr = np.abs(corr_matrix.to_numpy())
        # Canonical form: always INTEGER POSITIONS, resolved against the fit-time column order, regardless
        # of whether `fit` saw a DataFrame (string names) or an ndarray (already positions). Pre-fix,
        # correlated_features_ was keyed by whatever `fit` happened to see, so calling `transform` with the
        # OTHER container type (e.g. fit on a DataFrame, transform on an ndarray) made `j not in
        # correlated_features_` True for every j (a string set never contains an int) -- every column was
        # silently kept, defeating the transformer with no error.
        # Greedy pass (audit 03-F7): a column is dropped only when it correlates with a column that was KEPT, so a chain A~B~C does not also drop C.
        kept: list[int] = []
        dropped: set[int] = set()
        for c in range(abs_corr.shape[0]):
            if kept and bool((abs_corr[kept, c] > self.threshold).any()):
                dropped.add(c)
            else:
                kept.append(c)
        self.correlated_features_ = dropped
        # sklearn expects the attribute to be absent when fit saw no column names, not present as None.
        if feature_names_in is not None:
            self.feature_names_in_ = np.asarray(feature_names_in, dtype=object)
        self.n_features_in_ = len(cols)
        return self

    def transform(self, X, y=None, **kwargs):
        """Drop the columns flagged as correlated in ``fit``, without wrapping the input into a fresh DataFrame."""
        check_is_fitted(self)
        n_cols = X.shape[1] if hasattr(X, "shape") else len(np.asarray(X)[0])
        if n_cols != self.n_features_in_:
            raise ValueError(f"MyDecorrelator.transform: X has {n_cols} columns but was fit on {self.n_features_in_}.")
        # correlated_features_ is always integer positions (see fit's comment) -- position-based indexing
        # works identically for a DataFrame or an ndarray input, regardless of which type `fit` saw.
        if isinstance(X, pd.DataFrame):
            # By the NAMES recorded at fit when the frame still has them all: the positions were fixed against the fit-time column order, so a reordered
            # frame dropped the wrong columns with no error (audit 22-F21). Without names (fit on an ndarray) the positions are all there is.
            fit_names = getattr(self, "feature_names_in_", None)
            if fit_names is not None and all(name in X.columns for name in fit_names):
                drop_labels = [fit_names[c] for c in self.correlated_features_]
            else:
                drop_labels = [X.columns[c] for c in self.correlated_features_]
            return X.drop(labels=drop_labels, axis=1)
        keep = [j for j in range(n_cols) if j not in self.correlated_features_]
        return np.asarray(X)[:, keep]


def create_dummy_lagged_predictions(y_true: np.ndarray, strategy: str = "constant_lag", lag: int = 1) -> np.ndarray:
    """We can't created such estimator directly, as y_true is never passed during predict().
    So this helper func is just for train set.
    """
    # Only "constant_lag" is implemented; accepting "adaptive_lag" would leave ``y_pred`` unassigned -> UnboundLocalError at return.
    if strategy != "constant_lag":
        raise ValueError(f"strategy must be 'constant_lag'; got {strategy!r}.")
    if lag < 1:
        raise ValueError(f"lag must be at least 1 (a lag <= 0 would shift future values into the prediction); got {lag}.")
    if y_true.size == 0:
        raise ValueError("y_true is empty; cannot compute a median-imputed lagged prediction.")
    if strategy == "constant_lag":
        shift_params: "int | tuple[int, int]"
        if y_true.ndim == 1:
            shift_params = lag
        elif y_true.ndim == 2:
            shift_params = (lag, 0)
        else:
            raise ValueError("Not supported target dimensionality")

        cval = np.median(y_true, axis=0) if y_true.ndim == 1 else np.median(y_true.flatten(), axis=0)

        y_pred = shift(y_true, shift=shift_params, cval=cval)

    return np.asarray(y_pred)


# ----------------------------------------------------------------------------------------------------------------------------
# Target transforming functions
# ----------------------------------------------------------------------------------------------------------------------------


def qubed(x: np.ndarray) -> np.ndarray:
    """Return ``x ** 3`` elementwise (a target transform; its inverse is the cube root)."""
    return cast(np.ndarray, np.power(x, 3))


def log_plus_c(x: np.ndarray, c: float = 0.0) -> np.ndarray:
    """Return ``log(x + c)`` with the argument clipped to a tiny positive floor to avoid ``log(0)``/negatives.

    Shift ``c`` moves the domain so non-positive targets become loggable. Inverse: ``inv_log_plus_c``.
    """
    return np.log(np.clip(x + c, 1e-16, None))


def inv_log_plus_c(x: np.ndarray, c: float = 0.0) -> np.ndarray:
    """Inverse of ``log_plus_c``: return ``exp(x) - c``."""
    return cast(np.ndarray, np.exp(x) - c)


def box_cox_plus_c(x: np.ndarray, c: float = 50.0, lmbda: float = -1) -> np.ndarray:
    """Return the Box-Cox transform of ``x + c`` with fixed power ``lmbda`` (argument clipped positive).

    The ``+ c`` shift makes non-positive targets Box-Cox-able. Inverse: ``inv_box_cox_plus_c``.
    """
    return cast(np.ndarray, boxcox(np.clip(x + c, 1e-16, None), lmbda))


def inv_box_cox_plus_c(x: np.ndarray, c: float = 50.0, lmbda: float = -1, transformer: "PowerTransformer | None" = None) -> np.ndarray:
    """Inverse of ``box_cox_plus_c``: undo the Box-Cox with the given ``lmbda`` then subtract ``c``.

    Requires a fitted ``PowerTransformer`` passed via ``transformer=`` (used for the inverse
    Box-Cox); raises ``NotFittedError`` otherwise.
    """
    if transformer is None:
        raise NotFittedError(
            "inv_box_cox_plus_c requires a fitted PowerTransformer passed via `transformer=`. "
            "The previous module-level instance was removed because it was never fit and was unsafe across threads."
        )
    return cast(np.ndarray, transformer._box_cox_inverse_tranform(x, lmbda=lmbda) - c)


def _winsorize_upper(target: np.ndarray, threshold: float, rel_limit: float, real_span: float, distribution: str) -> None:
    """Squeeze the values above ``threshold`` into ``(threshold, threshold + rel_limit]`` in place."""
    idx = np.where(target > threshold)[0]
    if len(idx) == 0:
        return
    if distribution == "linear":
        target[idx] = threshold + (target[idx] - threshold) * rel_limit / real_span
    else:
        ranks = np.argsort(np.argsort(target[idx]))
        target[idx] = threshold + (ranks + 1) * rel_limit / len(ranks)


def _winsorize_lower(target: np.ndarray, threshold: float, rel_limit: float, real_span: float, distribution: str) -> None:
    """Squeeze the values below ``threshold`` into ``[threshold - rel_limit, threshold)`` in place."""
    idx = np.where(target < threshold)[0]
    if len(idx) == 0:
        return
    if distribution == "linear":
        target[idx] = threshold - (threshold - target[idx]) * rel_limit / real_span
    else:
        ranks = np.argsort(np.argsort(target[idx])[::-1])
        target[idx] = threshold - (ranks + 1) * rel_limit / len(ranks)


def soft_winsorize(
    data: np.ndarray,
    abs_lower_threshold: float,
    rel_lower_limit: float,
    abs_upper_threshold: float,
    rel_upper_limit: float,
    distribution: str = "quantile",
    inplace: bool = False,
) -> np.ndarray:
    """Analog of np.clip, but soft: does not lose SO much information.
    Instead of simple clipping, applies linear transformation so that max datapoint (subject to clipping to upper_clipping_threshold otherwise)
    becomes upper_clipping_threshold+rel_upper_limit.

    >>arr = np.array([1,2,156,3,4,5,150,],dtype="float32")
    >>soft_winsorize(arr, 2, 0.2, 140, 5, distribution="quantile") # everything above 140 will be distributed between 140 and 145 (+5 is relative), and under 2 between 1.8 and 2 (0.2 is relative)
    >>arr
    array([  1.8,   2. , 145. ,   3. ,   4. ,   5. , 142.5], dtype=float32)

    """
    # assert -> ValueError so -O preserves input validation.
    if distribution not in ("linear", "quantile"):
        raise ValueError(f"distribution must be 'linear' or 'quantile'; got {distribution!r}.")

    rel_max_real_diff = np.max(data) - abs_upper_threshold
    rel_min_real_diff = abs_lower_threshold - np.min(data)
    if rel_max_real_diff <= 0:
        raise ValueError(
            f"abs_upper_threshold={abs_upper_threshold} is at or above the data max "
            f"({np.max(data)}); no data to winsorize above (zero span would divide by zero)."
        )
    if rel_min_real_diff <= 0:
        raise ValueError(
            f"abs_lower_threshold={abs_lower_threshold} is at or below the data min "
            f"({np.min(data)}); no data to winsorize below (zero span would divide by zero)."
        )

    target = data if inplace else data.copy()
    _winsorize_upper(target, abs_upper_threshold, rel_upper_limit, rel_max_real_diff, distribution)
    _winsorize_lower(target, abs_lower_threshold, rel_lower_limit, rel_min_real_diff, distribution)
    return target


def identity(x: np.ndarray) -> np.ndarray:
    """Return ``x`` unchanged (no-op target transform / its own inverse)."""
    return x


def clip_to_quantiles(arr: np.ndarray, quantile: float = 0.01, method: str = "winsor_quantile", winsor_rel_muliplier: float = 0.05) -> np.ndarray:
    """Clips ndarray to its symmetric quantiles either soft (soft_winsorize) or hard (np.clip) way."""
    # assert -> ValueError so -O preserves input validation.
    # Pre-fix bad ``method`` slipped past and the elif chain returned None.
    if method not in ("hard", "winsor_linear", "winsor_quantile"):
        raise ValueError(f"method must be 'hard', 'winsor_linear', or 'winsor_quantile'; " f"got {method!r}.")
    if not isinstance(quantile, Number):
        raise TypeError(f"quantile must be a number; got {type(quantile).__name__}.")
    if not (0 <= quantile <= 1):
        raise ValueError(f"quantile must be in [0, 1]; got {quantile!r}.")
    if not isinstance(winsor_rel_muliplier, Number):
        raise TypeError(f"winsor_rel_muliplier must be a number; got {type(winsor_rel_muliplier).__name__}.")
    if not (0 <= winsor_rel_muliplier <= 1):
        raise ValueError(f"winsor_rel_muliplier must be in [0, 1]; got {winsor_rel_muliplier!r}.")

    # np.quantile on empty input raises an opaque IndexError
    # in numpy>=1.22. Public utility may receive post-filter empty arrays; treat
    # empty as identity (nothing to clip).
    arr_arr = np.asarray(arr)
    if arr_arr.size == 0:
        return np.asarray(arr_arr.copy())

    if quantile > 0.5:
        quantile_from, quantile_to = np.quantile(arr, q=[1 - quantile, quantile])
    else:
        quantile_from, quantile_to = np.quantile(arr, q=[quantile, 1 - quantile])

    if method == "hard":
        return np.asarray(np.clip(arr, quantile_from, quantile_to))
    # The relative band is a magnitude: scaling by the signed quantile pushed values the wrong way for negative targets.
    rel_upper = abs(float(quantile_to)) * winsor_rel_muliplier
    rel_lower = abs(float(quantile_from)) * winsor_rel_muliplier
    distribution = "linear" if method == "winsor_linear" else "quantile"
    # A side with nothing beyond its quantile (ties at the extreme: binary or count targets) has nothing to winsorize and is skipped.
    # float64 working copy: soft squeezing writes fractional values, which an integer array would silently truncate (audit 03-F8).
    out = np.array(arr, dtype=np.float64) if np.issubdtype(np.asarray(arr).dtype, np.integer) else np.array(arr, copy=True)
    _winsorize_upper(out, quantile_to, rel_upper, float(np.max(out)) - quantile_to, distribution)
    _winsorize_lower(out, quantile_from, rel_lower, quantile_from - float(np.min(out)), distribution)
    return out


def clip_to_quantiles_winsor_quantile(arr: np.ndarray) -> np.ndarray:
    """Soft-winsorize ``arr`` to its 1%/99% quantiles (quantile-spread tails, 5% relative margin).

    Preset wrapper over ``clip_to_quantiles`` for use as a target transform.
    """
    return clip_to_quantiles(
        arr,
        quantile=0.01,
        method="winsor_quantile",
        winsor_rel_muliplier=0.05,
    )


def clip_to_quantiles_hard(arr: np.ndarray) -> np.ndarray:
    """Hard-clip (``np.clip``) ``arr`` to its 1%/99% quantiles. Preset wrapper over ``clip_to_quantiles``."""
    return clip_to_quantiles(arr, quantile=0.01, method="hard")


class IdentityEstimator(BaseEstimator):
    """Pass-through estimator: returns selected existing feature(s) as-is instead of learning & predicting.

    This is useful for benchmarking: treats a pre-computed column as the model's "prediction", so you can
    compare downstream metrics against real models. For classifier usage (IdentityClassifier), the caller
    must ensure the selected feature already contains values drawn from `self.classes_` (fitted from y).

    Note: `predict` returns the raw feature slice — it is NOT sklearn-standard label-from-argmax behaviour.
    """

    def __init__(self, feature_names: list | None = None, feature_indices: list | None = None):
        self.feature_names = feature_names
        self.feature_indices = feature_indices

    def fit(self, X, y, **fit_params):
        """Record the input width (and names, for a frame), plus sorted ``classes_`` from ``y`` when acting as a classifier."""
        if hasattr(X, "columns"):
            self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        _shape = getattr(X, "shape", None)
        if _shape is None:
            _shape = np.shape(X)
        if len(_shape) == 2:
            self.n_features_in_ = int(_shape[1])
        if isinstance(self, ClassifierMixin):
            # object-dtype label set with mixed types
            # (None + str) would TypeError on Python sorted(); use np.sort
            # when dtype is numeric, str-key fallback otherwise.
            # np.unique SORTS, so an object ndarray holding None next to strings raised before the sorted-key fallback below could run; pd.unique
            # collects the distinct values without comparing them (audit 22-F19).
            if isinstance(y, pd.Series):
                _y_arr = y.unique()
            else:
                _y_np = np.asarray(y)
                _y_arr = pd.unique(_y_np.ravel()) if _y_np.dtype == object else np.unique(_y_np)
            if hasattr(_y_arr, "dtype") and _y_arr.dtype != object:
                self.classes_ = np.sort(_y_arr)
            else:
                self.classes_ = np.array(sorted(_y_arr, key=lambda v: (v is None, str(v))))
        # Set on every fit: a fit with no width or label record would otherwise leave nothing for sklearn's fitted check to find.
        self.is_fitted_ = True
        return self

    def predict(self, X):
        """Return the selected feature column(s) from ``X`` verbatim, by name or positional index."""
        check_is_fitted(self, "is_fitted_")
        if isinstance(X, (pd.DataFrame, pd.Series)):
            if self.feature_names:
                return X.loc[:, self.feature_names].to_numpy()
            else:
                # assert -> ValueError so -O doesn't
                # strip the guard. Constructor default is None for both
                # feature_names and feature_indices; calling predict()
                # without setting EITHER would raise an opaque IndexError
                # rather than a clear missing-config message.
                if self.feature_indices is None:
                    raise ValueError("IdentityEstimator: neither feature_names nor " "feature_indices set on the instance; pass one at " "construction time.")
                return X.iloc[:, self.feature_indices].to_numpy()
        else:
            if self.feature_indices is None:
                raise ValueError("IdentityEstimator: feature_indices not set; pass " "feature_indices at construction for ndarray inputs.")
            return X[:, self.feature_indices]


class IdentityRegressor(RegressorMixin, IdentityEstimator):
    """Regressor flavour of ``IdentityEstimator``: ``predict`` returns the selected feature column(s) verbatim."""

    pass


class IdentityClassifier(ClassifierMixin, IdentityEstimator):
    """Classifier flavour of ``IdentityEstimator``: treats selected feature column(s) as pre-computed class probabilities.

    ``predict`` returns the raw feature slice; ``predict_proba`` coerces it into a valid
    probability matrix (one clipped, row-normalised column per class in ``classes_`` order).
    Useful as a benchmarking baseline that feeds an existing probability column through the metrics.
    """

    def predict_proba(self, X):
        """Coerce the selected feature column(s) into a valid, clipped, row-normalised class-probability matrix."""
        check_is_fitted(self, "is_fitted_")
        last_class_probs = self.predict(X)
        if len(self.classes_) == 2 and last_class_probs.ndim == 1:
            # Clip like the multiclass branch: an out-of-range score must not yield a negative or >1 probability (audit 22-F20).
            _p = np.clip(np.asarray(last_class_probs, dtype=np.float64), 0.0, 1.0)
            return np.vstack([1 - _p, _p]).T
        # Multiclass: the raw feature slice is neither clipped, normalised, nor aligned
        # to ``classes_``. Coerce it into a valid probability matrix (one column per class,
        # in ``classes_`` order, clipped to [0, 1] and row-normalised to sum to 1) so it
        # honours the sklearn predict_proba contract instead of returning arbitrary values.
        probs = np.asarray(last_class_probs, dtype=np.float64)
        if probs.ndim == 1:
            probs = probs.reshape(-1, 1)
        n_classes = len(self.classes_)
        if probs.shape[1] != n_classes:
            raise ValueError(
                f"IdentityClassifier.predict_proba: selected feature block has "
                f"{probs.shape[1]} columns but there are {n_classes} classes; the "
                f"feature must carry one probability column per class in classes_ order."
            )
        probs = np.clip(probs, 0.0, 1.0)
        row_sums = probs.sum(axis=1, keepdims=True)
        # Rows that sum to 0 after clipping have no information -> fall back to uniform.
        zero_rows = row_sums[:, 0] == 0.0
        if zero_rows.any():
            probs[zero_rows] = 1.0
            row_sums = probs.sum(axis=1, keepdims=True)
        return probs / row_sums
