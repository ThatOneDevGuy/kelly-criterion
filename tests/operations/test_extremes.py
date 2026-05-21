"""Boundary / extreme-value tests.

Generators in `conftest.py` keep inputs in 'comfortable' ranges. This file
deliberately exercises the corners — exact boundary values (p=0, p=1, f=1),
near-singular inputs (very small std, very small or large odds), and
combinations the property tests rarely touch.
"""

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from kelly_criterion._internal import engine


# ---- exact boundary values: closed-form Kelly answers ----


@given(b=st.floats(min_value=0.01, max_value=100.0))
def test_certain_win_bets_everything(b):
    # p=1 ⇒ f* = p - (1-p)/b = 1
    assert engine.binary_optimal_fraction(1.0, b) == pytest.approx(1.0)


@given(b=st.floats(min_value=0.01, max_value=100.0))
def test_certain_loss_caps_short_at_minus_one_over_b(b):
    # p=0 ⇒ f* = -1/b
    assert engine.binary_optimal_fraction(0.0, b) == pytest.approx(-1.0 / b)


@given(b=st.floats(min_value=0.01, max_value=100.0))
def test_max_fraction_implies_certainty(b):
    # f=1 ⇒ p=1
    assert engine.binary_implied_win_probability(1.0, b) == pytest.approx(1.0)


@given(b=st.floats(min_value=0.01, max_value=100.0))
def test_min_fraction_implies_zero_probability(b):
    # f=-1/b ⇒ p=0
    assert engine.binary_implied_win_probability(-1.0 / b, b) == pytest.approx(0.0)


# ---- error paths near the rejection threshold ----


@given(b=st.floats(min_value=0.01, max_value=100.0))
def test_implied_p_rejects_just_past_upper_band(b):
    with pytest.raises(ValueError, match="outside the valid range"):
        engine.binary_implied_win_probability(1.0 + 1e-3, b)


@given(b=st.floats(min_value=0.01, max_value=100.0))
def test_implied_p_rejects_just_past_lower_band(b):
    with pytest.raises(ValueError, match="outside the valid range"):
        engine.binary_implied_win_probability(-1.0 / b - 1e-3, b)


# ---- extreme parameter magnitudes (no error path; just verify no crash) ----


@given(
    p=st.floats(min_value=1e-6, max_value=1.0 - 1e-6),
    b=st.floats(min_value=1e-4, max_value=1e4),
)
def test_optimal_fraction_handles_extreme_magnitudes(p, b):
    f = engine.binary_optimal_fraction(p, b)
    assert np.isfinite(f)


@given(
    m=st.floats(min_value=-1.0, max_value=1.0),
    s=st.floats(min_value=0.05, max_value=20.0),
)
def test_continuous_optimal_fraction_handles_extreme_magnitudes(m, s):
    f = engine.continuous_lognormal_optimal_fraction(m, s)
    assert np.isfinite(f)
    assert 0.0 <= f <= 1.0


@given(s=st.floats(min_value=0.05, max_value=0.2))
def test_continuous_lognormal_corner_at_one_for_dominant_asset(s):
    # m ≥ s²/2 ⇒ optimum at f = 1 (the symbolically-derived right corner).
    m = s * s
    f = engine.continuous_lognormal_optimal_fraction(m, s)
    assert f == 1.0


# ---- discrete: many outcomes ----


@given(n=st.integers(min_value=10, max_value=30))
def test_discrete_forward_handles_many_outcomes(n):
    # Uniform probabilities, alternating positive / negative returns
    p = [1.0 / n] * n
    r = [(0.5 if i % 2 == 0 else -0.5) for i in range(n)]
    f = engine.discrete_optimal_fraction(p, r)
    assert np.isfinite(f)
    foc = float(np.sum(np.asarray(p) * np.asarray(r) / (1.0 + f * np.asarray(r))))
    assert foc == pytest.approx(0.0, abs=1e-5)
