import math

import numpy as np
import pytest

from dda_py import (
    CcdStatConfig,
    CcdStatistic,
    block_permute_series,
    calibrate_against_null,
    circular_shift_offsets,
    circular_shift_series,
    compute_ccd_statistic,
    empirical_p_value,
    log_mse_ratio_from_rmse,
    partial_r2_from_rmse,
    search_aware_empirical_p_value,
    search_aware_null_maxima,
)


def test_nested_ols_sse_is_nonnegative():
    y = [1.0, 2.0, 3.0, 4.0, 5.0]
    x0 = [[1.0, value] for value in range(5)]
    xj = [[value**2] for value in range(5)]
    result = compute_ccd_statistic(
        y, x0, xj, CcdStatConfig(statistic=CcdStatistic.DELTA_SSE)
    )
    assert result.value >= -1e-10
    assert result.diagnostics.sse1 <= result.diagnostics.sse0 + 1e-10


def test_zero_new_span_has_near_zero_increment():
    y = [1.0, 2.3, 2.7, 4.4, 4.8]
    x0 = [[1.0, value] for value in range(5)]
    xj = [[float(value)] for value in range(5)]
    result = compute_ccd_statistic(
        y, x0, xj, CcdStatConfig(statistic=CcdStatistic.PARTIAL_R2)
    )
    assert abs(result.value) < 1e-8


def test_residualized_source_component_is_detected():
    y = [1.0, 3.0, 5.0, 7.0, 11.0, 13.0]
    x0 = [[1.0, value] for value in (-2, -1, 0, 1, 2, 3)]
    xj = [[value] for value in (1, -1, 1, -1, 1, -1)]
    result = compute_ccd_statistic(
        y,
        x0,
        xj,
        CcdStatConfig(statistic=CcdStatistic.RESIDUALIZED_PARTIAL_R2),
    )
    assert result.value > 0.05


def test_normalized_rmse_helpers_match_rust_formulas():
    assert partial_r2_from_rmse(4.0, 2.0) == pytest.approx(0.75)
    assert log_mse_ratio_from_rmse(4.0, 2.0, 0.0) == pytest.approx(math.log(4.0))


def test_changed_valid_row_set_is_rejected():
    y = [1.0, 2.0, 3.0, 4.0]
    x0 = [[1.0, value] for value in range(4)]
    xj = [[0.0], [1.0], [math.nan], [3.0]]
    with pytest.raises(ValueError, match="different valid row sets"):
        compute_ccd_statistic(y, x0, xj)


def test_degenerate_source_column_is_rejected():
    y = [1.0, 2.0, 3.0, 4.0]
    x0 = [[1.0, value] for value in range(4)]
    xj = [[2.0]] * 4
    with pytest.raises(ValueError, match="degenerate column"):
        compute_ccd_statistic(y, x0, xj)


def test_null_helpers_match_rust_semantics():
    assert empirical_p_value(3.0, [0.0, 1.0, 3.0, 4.0]) == pytest.approx(0.6)
    replicates = [[0.1, 0.9, 0.2], [0.8, 0.1, 0.1], [0.2, 0.3, 0.7]]
    np.testing.assert_allclose(search_aware_null_maxima(replicates), [0.9, 0.8, 0.7])
    assert search_aware_empirical_p_value(0.75, replicates) == pytest.approx(0.75)


def test_seeded_surrogates_are_reproducible():
    first = circular_shift_offsets(100, 8, min_shift=10, rng_seed=123)
    second = circular_shift_offsets(100, 8, min_shift=10, rng_seed=123)
    np.testing.assert_array_equal(first, second)
    assert np.all((first >= 10) & (first < 100))
    np.testing.assert_allclose(circular_shift_series([1, 2, 3, 4], 1), [4, 1, 2, 3])

    series = np.arange(12, dtype=float)
    permuted = block_permute_series(series, 3, rng_seed=456)
    np.testing.assert_allclose(permuted, block_permute_series(series, 3, rng_seed=456))
    assert permuted.size == series.size


def test_null_calibration_reports_mad_z_score():
    result = calibrate_against_null(5.0, [1.0, 2.0, 3.0, 4.0])
    assert result.empirical_p == pytest.approx(0.2)
    assert np.isfinite(result.z_mad)
    assert result.null_percentile_rank == 1.0
