"""
Finite-population fixation probabilities from the paper's Eq. (9).
"""

import math
from numbers import Real
from operator import index
import sys
import warnings

import numpy as np


def _finite_real(value: float, name: str) -> float:
    """
    Validate a finite real scalar without accepting strings or booleans.
    """
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite real scalar")
    try:
        result = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} must be representable as a finite float") from exc
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def fixation_probability(payoff_advantage: float, *, alpha: float, m: int) -> float:
    """
    Return the probability that one mutant replaces a resident population.

    payoff_advantage is mutant fitness minus resident fitness. alpha must be
    finite and nonnegative; m is an integer population size in [2, sys.maxsize].
    This scalar API follows Eq. (9) of arXiv:1903.01373v4. Neutral selection
    (zero advantage or alpha) gives 1/m. Positive advantage favors fixation.

    Evaluate exponential differences with expm1. For negative advantage, use
    an equivalent expression containing only nonpositive exponential arguments.
    If a positive probability rounds to zero in float64, return zero and emit
    RuntimeWarning so callers can detect lost transition probabilities.
    """
    advantage = _finite_real(payoff_advantage, "payoff_advantage")
    intensity = _finite_real(alpha, "alpha")
    if intensity < 0:
        raise ValueError("alpha must be nonnegative")
    if isinstance(m, (bool, np.bool_)):
        raise ValueError("m must be an integer population size")
    try:
        population = index(m)
    except TypeError as exc:
        raise ValueError("m must be an integer population size") from exc
    if not 2 <= population <= sys.maxsize:
        raise ValueError("m must be between 2 and sys.maxsize")

    strength = intensity * abs(advantage)
    if strength == 0:
        return 1.0 / population

    # expm1 preserves relative accuracy even for subnormal strengths. A product
    # overflowing to infinity is safe here: expm1(-inf) is exactly -1.
    favorable = math.expm1(-strength) / math.expm1(-population * strength)
    if advantage > 0:
        return favorable

    # Combine in log space to avoid prematurely underflowing an intermediate
    # exponential before multiplication by the favorable probability.
    log_probability = math.log(favorable) - (population - 1) * strength
    probability = math.exp(log_probability)
    if probability == 0:
        warnings.warn(
            "Fixation probability underflowed to zero; reduce alpha or payoff "
            "scale before constructing a chain that requires positive transitions.",
            RuntimeWarning,
            stacklevel=2,
        )
    return probability
