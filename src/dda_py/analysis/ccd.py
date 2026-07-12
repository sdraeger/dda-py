"""Normalized conditional cross-dynamical statistics.

The formulas and diagnostics mirror ``dda-rs::ccd_stats`` while using NumPy's
SVD implementation.  No SciPy dependency is required.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from enum import Enum
from typing import Sequence, Tuple

import numpy as np


class CcdStatistic(str, Enum):
    LEGACY_RMSE_GAIN = "legacy_rmse_gain"
    DELTA_SSE = "delta_sse"
    PARTIAL_R2 = "partial_r2"
    LOG_MSE_RATIO = "log_mse_ratio"
    RESIDUALIZED_DELTA_SSE = "residualized_delta_sse"
    RESIDUALIZED_PARTIAL_R2 = "residualized_partial_r2"
    RESIDUALIZED_LOG_MSE_RATIO = "residualized_log_mse_ratio"


class NullMode(str, Enum):
    NONE = "none"
    CIRCULAR_SHIFT = "circular_shift"
    BLOCK_PERMUTATION = "block_permutation"
    PSEUDO_ONSET = "pseudo_onset"


@dataclass(frozen=True)
class CcdStatConfig:
    statistic: CcdStatistic = CcdStatistic.LEGACY_RMSE_GAIN
    epsilon: float = 1e-12
    rank_tolerance: float = 1e-10
    constant_tolerance: float = 1e-12


@dataclass(frozen=True)
class CcdRegressionDiagnostics:
    n_rows: int
    n_features_baseline: int
    n_features_full: int
    rank_baseline: int
    rank_full: int
    sse0: float
    sse1: float
    mse0: float
    mse1: float
    nesting_ok: bool
    condition_number_baseline: float
    condition_number_full: float


@dataclass(frozen=True)
class CcdStatResult:
    statistic: CcdStatistic
    value: float
    diagnostics: CcdRegressionDiagnostics


@dataclass(frozen=True)
class NullConfig:
    null_mode: NullMode = NullMode.NONE
    n_null: int = 0
    rng_seed: int = 0
    min_shift: int = 1
    block_length: int = 16
    epsilon: float = 1e-12


@dataclass(frozen=True)
class NullCalibration:
    observed_stat: float
    null_values: np.ndarray
    empirical_p: float
    null_median: float
    null_mad: float
    z_mad: float
    null_percentile_rank: float


@dataclass(frozen=True)
class EndpointConfig:
    epsilon: float = 1e-12


@dataclass(frozen=True)
class EndpointSummary:
    legacy_ratio: float
    log_ratio: float
    delta_legacy_ratio: float
    delta_log_ratio: float
    pseudo_null_median: float
    pseudo_null_mad: float
    z_onset: float
    empirical_p: float


@dataclass(frozen=True)
class _RegressionFit:
    sse: float
    mse: float
    rank: int
    condition_number: float


def compute_ccd_statistic(
    y: Sequence[float],
    x0: Sequence[Sequence[float]],
    xj: Sequence[Sequence[float]],
    config: CcdStatConfig = CcdStatConfig(),
) -> CcdStatResult:
    """Compare nested baseline and source-augmented regression designs."""
    response = np.asarray(y, dtype=float)
    baseline = np.asarray(x0, dtype=float)
    source = np.asarray(xj, dtype=float)
    _validate_designs(response, baseline, source)

    baseline_valid = np.isfinite(response) & np.isfinite(baseline).all(axis=1)
    full_valid = baseline_valid & np.isfinite(source).all(axis=1)
    if not np.array_equal(baseline_valid, full_valid):
        raise ValueError(
            "CCD baseline and full models would use different valid row sets"
        )
    if not full_valid.any():
        raise ValueError("CCD statistic has no finite valid rows")

    response = response[full_valid]
    baseline = baseline[full_valid]
    source = source[full_valid]
    degenerate = np.flatnonzero(np.var(source, axis=0) <= config.constant_tolerance)
    if degenerate.size:
        raise ValueError(
            f"CCD source design has degenerate column {int(degenerate[0])}"
        )

    full = np.column_stack((baseline, source))
    fit0 = _fit_ols(response, baseline, config.rank_tolerance)
    fit1 = _fit_ols(response, full, config.rank_tolerance)
    statistic = CcdStatistic(config.statistic)
    if statistic.value.startswith("residualized_"):
        diagnostics_fit = _residualized_fit(
            response, baseline, source, config.rank_tolerance
        )
        value = _residualized_statistic(statistic, diagnostics_fit, config.epsilon)
    else:
        diagnostics_fit = (fit0, fit1)
        value = _nested_statistic(statistic, fit0, fit1, config.epsilon)

    if not np.isfinite(value):
        raise ValueError(f"CCD statistic {statistic.value} produced a non-finite value")

    diagnostic0, diagnostic1 = diagnostics_fit
    diagnostics = CcdRegressionDiagnostics(
        n_rows=response.size,
        n_features_baseline=baseline.shape[1],
        n_features_full=full.shape[1],
        rank_baseline=diagnostic0.rank,
        rank_full=diagnostic1.rank,
        sse0=diagnostic0.sse,
        sse1=diagnostic1.sse,
        mse0=diagnostic0.mse,
        mse1=diagnostic1.mse,
        nesting_ok=True,
        condition_number_baseline=diagnostic0.condition_number,
        condition_number_full=diagnostic1.condition_number,
    )
    return CcdStatResult(
        statistic=statistic, value=float(value), diagnostics=diagnostics
    )


def compute_ccd_statistic_from_matrices(
    y: Sequence[float],
    x0: Sequence[Sequence[float]],
    xj: Sequence[Sequence[float]],
    config: CcdStatConfig = CcdStatConfig(),
) -> CcdStatResult:
    """Matrix-oriented alias matching the ``dda-rs`` public API."""
    return compute_ccd_statistic(y, x0, xj, config)


def legacy_rmse_gain_from_rmse(baseline_rmse: float, full_rmse: float) -> float:
    if math.isnan(baseline_rmse) or math.isnan(full_rmse):
        return math.nan
    return baseline_rmse - full_rmse


def partial_r2_from_rmse(baseline_rmse: float, full_rmse: float) -> float:
    if not math.isfinite(baseline_rmse) or not math.isfinite(full_rmse):
        return math.nan
    if baseline_rmse <= 0.0:
        return math.nan
    return 1.0 - full_rmse**2 / baseline_rmse**2


def log_mse_ratio_from_rmse(
    baseline_rmse: float, full_rmse: float, epsilon: float = 1e-12
) -> float:
    if (
        not math.isfinite(baseline_rmse)
        or not math.isfinite(full_rmse)
        or epsilon < 0.0
    ):
        return math.nan
    return _log_ratio(baseline_rmse**2, full_rmse**2, epsilon)


def empirical_p_value(observed: float, null_values: Sequence[float]) -> float:
    finite = _finite_values(null_values)
    return (1.0 + np.count_nonzero(finite >= observed)) / (1.0 + finite.size)


def search_aware_null_maxima(
    null_replicates: Sequence[Sequence[float]],
) -> np.ndarray:
    maxima = []
    for replicate in null_replicates:
        finite = _finite_values(replicate)
        maxima.append(float(finite.max()) if finite.size else -math.inf)
    return np.asarray(maxima, dtype=float)


def search_aware_empirical_p_value(
    observed: float, null_replicates: Sequence[Sequence[float]]
) -> float:
    return empirical_p_value(observed, search_aware_null_maxima(null_replicates))


def calibrate_against_null(
    observed: float, null_values: Sequence[float], epsilon: float = 1e-12
) -> NullCalibration:
    finite = _finite_values(null_values)
    null_median = _median(finite)
    null_mad = _mad(finite, null_median)
    percentile = (
        float(np.count_nonzero(finite <= observed) / finite.size)
        if finite.size
        else math.nan
    )
    return NullCalibration(
        observed_stat=float(observed),
        null_values=finite,
        empirical_p=empirical_p_value(observed, finite),
        null_median=null_median,
        null_mad=null_mad,
        z_mad=(observed - null_median) / (null_mad + epsilon),
        null_percentile_rank=percentile,
    )


def circular_shift_offsets(
    series_len: int, n_null: int, min_shift: int = 1, rng_seed: int = 0
) -> np.ndarray:
    if series_len <= 1:
        raise ValueError("circular-shift null requires at least two samples")
    minimum = max(int(min_shift), 1)
    if minimum >= series_len:
        raise ValueError(
            f"min_shift={minimum} must be smaller than series length {series_len}"
        )
    rng = random.Random(rng_seed)
    return np.asarray(
        [rng.randrange(minimum, series_len) for _ in range(n_null)], dtype=np.int64
    )


def circular_shift_series(series: Sequence[float], shift: int) -> np.ndarray:
    values = np.asarray(series, dtype=float)
    return np.roll(values, int(shift)) if values.size else values.copy()


def block_permute_series(
    series: Sequence[float], block_length: int, rng_seed: int = 0
) -> np.ndarray:
    if block_length <= 0:
        raise ValueError("block permutation requires block_length > 0")
    values = np.asarray(series, dtype=float)
    if not values.size:
        return values.copy()
    blocks = [
        values[start : start + block_length]
        for start in range(0, values.size, block_length)
    ]
    random.Random(rng_seed).shuffle(blocks)
    return np.concatenate(blocks)


def endpoint_summary(
    t_pre: float,
    t_ictal: float,
    t_null1: float,
    t_null2: float,
    pseudo_null: Sequence[float],
    config: EndpointConfig = EndpointConfig(),
) -> EndpointSummary:
    legacy_ratio = _divide(t_ictal, t_pre)
    null_ratio = _divide(t_null2, t_null1)
    log_ratio = _log_ratio(t_ictal, t_pre, config.epsilon)
    null_log_ratio = _log_ratio(t_null2, t_null1, config.epsilon)
    finite = _finite_values(pseudo_null)
    null_median = _median(finite)
    null_mad = _mad(finite, null_median)
    return EndpointSummary(
        legacy_ratio=legacy_ratio,
        log_ratio=log_ratio,
        delta_legacy_ratio=legacy_ratio - null_ratio,
        delta_log_ratio=log_ratio - null_log_ratio,
        pseudo_null_median=null_median,
        pseudo_null_mad=null_mad,
        z_onset=(t_ictal - null_median) / (null_mad + config.epsilon),
        empirical_p=empirical_p_value(t_ictal, finite),
    )


def _validate_designs(y: np.ndarray, baseline: np.ndarray, source: np.ndarray) -> None:
    if y.ndim != 1:
        raise ValueError("y must be one-dimensional")
    if baseline.ndim != 2 or source.ndim != 2:
        raise ValueError("x0 and xj must be two-dimensional")
    if not y.size:
        raise ValueError("CCD statistic requires at least one row")
    if y.size != baseline.shape[0] or y.size != source.shape[0]:
        raise ValueError(
            f"CCD statistic row mismatch: y={y.size}, "
            f"x0={baseline.shape[0]}, xj={source.shape[0]}"
        )
    if baseline.shape[1] == 0 or source.shape[1] == 0:
        raise ValueError("CCD statistic requires nonempty baseline and source designs")


def _fit_ols(
    y: np.ndarray, design: np.ndarray, rank_tolerance: float
) -> _RegressionFit:
    coefficients, singular_values, tolerance = _svd_solve(design, y, rank_tolerance)
    residual = y - design @ coefficients
    sse = float(residual @ residual)
    nonzero = singular_values[singular_values > tolerance]
    condition_number = (
        float(singular_values.max() / nonzero.min()) if nonzero.size else math.inf
    )
    return _RegressionFit(
        sse=sse,
        mse=sse / y.size,
        rank=int(nonzero.size),
        condition_number=condition_number,
    )


def _svd_solve(
    design: np.ndarray, values: np.ndarray, rank_tolerance: float
) -> Tuple[np.ndarray, np.ndarray, float]:
    u, singular_values, vt = np.linalg.svd(design, full_matrices=False)
    sigma_max = float(singular_values.max()) if singular_values.size else 0.0
    tolerance = max(
        rank_tolerance,
        max(design.shape) * np.finfo(float).eps * max(sigma_max, 1.0),
    )
    keep = singular_values > tolerance
    if not keep.any():
        shape = (design.shape[1],) + values.shape[1:]
        return np.zeros(shape, dtype=float), singular_values, tolerance
    projected = u[:, keep].T @ values
    if projected.ndim == 1:
        projected = projected / singular_values[keep]
    else:
        projected = projected / singular_values[keep, None]
    return vt[keep].T @ projected, singular_values, tolerance


def _residualized_fit(
    y: np.ndarray, baseline: np.ndarray, source: np.ndarray, rank_tolerance: float
) -> Tuple[_RegressionFit, _RegressionFit]:
    beta_y, _, _ = _svd_solve(baseline, y, rank_tolerance)
    y_residual = y - baseline @ beta_y
    beta_source, _, _ = _svd_solve(baseline, source, rank_tolerance)
    source_residual = source - baseline @ beta_source
    baseline_sse = float(y_residual @ y_residual)
    residual_baseline = _RegressionFit(
        sse=baseline_sse,
        mse=baseline_sse / y.size,
        rank=0,
        condition_number=math.nan,
    )
    return residual_baseline, _fit_ols(y_residual, source_residual, rank_tolerance)


def _partial_r2(sse0: float, sse1: float) -> float:
    return math.nan if sse0 <= 0.0 else 1.0 - sse1 / sse0


def _nested_statistic(
    statistic: CcdStatistic,
    baseline: _RegressionFit,
    full: _RegressionFit,
    epsilon: float,
) -> float:
    if statistic is CcdStatistic.LEGACY_RMSE_GAIN:
        return math.sqrt(baseline.mse) - math.sqrt(full.mse)
    if statistic is CcdStatistic.DELTA_SSE:
        return baseline.sse - full.sse
    if statistic is CcdStatistic.PARTIAL_R2:
        return _partial_r2(baseline.sse, full.sse)
    return _log_ratio(baseline.mse, full.mse, epsilon)


def _residualized_statistic(
    statistic: CcdStatistic,
    fits: Tuple[_RegressionFit, _RegressionFit],
    epsilon: float,
) -> float:
    baseline, full = fits
    if statistic is CcdStatistic.RESIDUALIZED_DELTA_SSE:
        return baseline.sse - full.sse
    if statistic is CcdStatistic.RESIDUALIZED_PARTIAL_R2:
        return _partial_r2(baseline.sse, full.sse)
    return _log_ratio(baseline.mse, full.mse, epsilon)


def _log_ratio(numerator: float, denominator: float, epsilon: float) -> float:
    with np.errstate(divide="ignore", invalid="ignore"):
        return float(np.log(np.divide(numerator + epsilon, denominator + epsilon)))


def _divide(numerator: float, denominator: float) -> float:
    with np.errstate(divide="ignore", invalid="ignore"):
        return float(np.divide(numerator, denominator))


def _finite_values(values: Sequence[float]) -> np.ndarray:
    array = np.asarray(values, dtype=float).reshape(-1)
    return array[np.isfinite(array)]


def _median(values: np.ndarray) -> float:
    return float(np.median(values)) if values.size else math.nan


def _mad(values: np.ndarray, center: float) -> float:
    return _median(np.abs(values - center)) if math.isfinite(center) else math.nan


__all__ = [
    "CcdStatistic",
    "NullMode",
    "CcdStatConfig",
    "CcdRegressionDiagnostics",
    "CcdStatResult",
    "NullConfig",
    "NullCalibration",
    "EndpointConfig",
    "EndpointSummary",
    "compute_ccd_statistic",
    "compute_ccd_statistic_from_matrices",
    "legacy_rmse_gain_from_rmse",
    "partial_r2_from_rmse",
    "log_mse_ratio_from_rmse",
    "empirical_p_value",
    "search_aware_null_maxima",
    "search_aware_empirical_p_value",
    "calibrate_against_null",
    "circular_shift_offsets",
    "circular_shift_series",
    "block_permute_series",
    "endpoint_summary",
]
