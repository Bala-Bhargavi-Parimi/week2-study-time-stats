import math
import numpy as np
import pytest

from study_time_stats import (
    run_gradient_descent,
    safe_pearson_correlation,
    summarize_array,
)


def test_base_study_hours_hand_calculated_stats():
    hours = np.array([1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0], dtype=float)
    stats = summarize_array(hours)

    # Sum = 22.5 -> mean = 22.5 / 8 = 2.8125
    # Sorted middle two values (4th and 5th): 2.5 and 3.0 -> median = 2.75
    # Sum of squared deviations = 12.46875 -> pop_var = 1.55859375, sample_var = 1.78125
    assert math.isclose(stats["mean"], 2.8125, rel_tol=1e-9)
    assert math.isclose(stats["median"], 2.75, rel_tol=1e-9)
    assert math.isclose(stats["pop_var"], 1.55859375, rel_tol=1e-9)
    assert math.isclose(stats["sample_var"], 1.78125, rel_tol=1e-9)
    assert math.isclose(stats["pop_std"], math.sqrt(1.55859375), rel_tol=1e-9)
    assert math.isclose(stats["sample_std"], math.sqrt(1.78125), rel_tol=1e-9)


def test_outlier_shifts_mean_and_variance_more_than_median():
    base = np.array([1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0], dtype=float)
    outlier = base.copy()
    outlier[-1] = 25.0

    base_stats = summarize_array(base)
    out_stats = summarize_array(outlier)

    # New sum = 42.5 -> mean = 5.3125; median stays 2.75
    assert math.isclose(out_stats["mean"], 5.3125, rel_tol=1e-9)
    assert math.isclose(out_stats["median"], 2.75, rel_tol=1e-9)
    assert out_stats["mean"] - base_stats["mean"] > 2.0
    assert out_stats["pop_var"] > base_stats["pop_var"] * 10.0


def test_constant_vector_correlation_is_none():
    const_x = np.full(8, 5.0, dtype=float)
    y = np.array([42.0, 48.0, 55.0, 62.0, 68.0, 74.0, 81.0, 88.0], dtype=float)
    assert safe_pearson_correlation(const_x, y) is None


def test_gradient_descent_reduces_loss_for_small_rate():
    x = np.array([1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0], dtype=float)
    y = np.array([2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 10.0], dtype=float)

    steps, w_hist, loss_hist = run_gradient_descent(x, y, rate=0.01, steps=20, w_init=0.0)
    assert len(steps) == 20
    assert len(w_hist) == 20
    assert len(loss_hist) == 20
    assert loss_hist[-1] < loss_hist[0]
    assert abs(w_hist[-1] - 2.0) < 0.05


def test_empty_array_raises_value_error():
    with pytest.raises(ValueError):
        summarize_array(np.array([], dtype=float))