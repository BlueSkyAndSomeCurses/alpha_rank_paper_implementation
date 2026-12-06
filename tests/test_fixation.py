"""
Validate fixation probabilities against a high-precision geometric sum.
"""

from decimal import Decimal, localcontext
import math
import sys
import warnings

import numpy as np
import pytest

from alpharank import fixation_probability


def reference_probability(advantage, alpha, m):
    """
    Evaluate Eq. (8) directly, independently of the closed-form implementation.
    """
    with localcontext() as context:
        context.prec = 100
        strength = Decimal.from_float(float(advantage)) * Decimal.from_float(float(alpha))
        return float(1 / sum((-strength * i).exp() for i in range(m)))


@pytest.mark.parametrize("m", [2, 5, 50])
@pytest.mark.parametrize("alpha", [0.0, 1e-12, 0.5, 10.0])
@pytest.mark.parametrize("advantage", [-1.0, -1e-12, 0.0, 1e-12, 1.0])
def test_matches_high_precision_direct_sum(advantage, alpha, m):
    actual = fixation_probability(advantage, alpha=alpha, m=m)
    expected = reference_probability(advantage, alpha, m)
    assert actual == pytest.approx(expected, rel=2e-13, abs=0)
    assert 0 < actual <= 1


@pytest.mark.parametrize("m", [2, 50, sys.maxsize])
def test_neutral_selection(m):
    assert fixation_probability(0, alpha=100, m=m) == 1 / m
    assert fixation_probability(-100, alpha=0, m=m) == 1 / m


def test_two_individuals_matches_logistic():
    assert fixation_probability(1.2, alpha=0.7, m=2) == pytest.approx(
        1 / (1 + math.exp(-0.84))
    )


def test_monotonicity_and_forward_reverse_ratio():
    probabilities = [fixation_probability(d, alpha=1, m=10) for d in [-2, -1, 0, 1, 2]]
    assert all(a < b for a, b in zip(probabilities, probabilities[1:]))
    forward = fixation_probability(0.3, alpha=2, m=10)
    reverse = fixation_probability(-0.3, alpha=2, m=10)
    assert forward / reverse == pytest.approx(math.exp(9 * 0.6))


def test_extreme_positive_strength_has_no_overflow_warning():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert fixation_probability(1e308, alpha=1e308, m=50) == 1
        assert fixation_probability(1, alpha=1e308, m=50) == 1


@pytest.mark.parametrize("advantage, alpha", [(-1000, 1), (-1e308, 1e308)])
def test_underflow_is_reported(advantage, alpha):
    with pytest.warns(RuntimeWarning, match="underflowed"):
        assert fixation_probability(advantage, alpha=alpha, m=50) == 0


def test_subnormal_probability_is_preserved():
    actual = fixation_probability(-740, alpha=1, m=2)
    assert actual > 0
    assert actual == reference_probability(-740, 1, 2)


@pytest.mark.parametrize("advantage", [5e-324, -5e-324, 1e-300, -1e-300])
def test_tiny_advantage_remains_neutral_to_float_precision(advantage):
    assert fixation_probability(advantage, alpha=1, m=50) == pytest.approx(1 / 50)


def test_numpy_scalars():
    assert fixation_probability(np.float64(0), alpha=np.int64(1), m=np.int64(50)) == 0.02


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf, True, np.bool_(False), "1", 1j, [1]])
def test_invalid_scalar_inputs(value):
    with pytest.raises(ValueError):
        fixation_probability(value, alpha=1, m=50)
    with pytest.raises(ValueError):
        fixation_probability(1, alpha=value, m=50)


def test_negative_alpha():
    with pytest.raises(ValueError, match="nonnegative"):
        fixation_probability(1, alpha=-1, m=50)


@pytest.mark.parametrize("m", [0, 1, -2, 2.0, True, np.bool_(True), "50", sys.maxsize + 1])
def test_invalid_population_sizes(m):
    with pytest.raises(ValueError):
        fixation_probability(1, alpha=1, m=m)
