"""Engine math for binary Kelly: forward + two inverses.

Prime basis: three closed-form mappings between (p, b, f). Each direction is
tested against its formula with Hypothesis; roundtrips glue them.
"""

import pytest
from hypothesis import given
from hypothesis import strategies as st

from kelly_criterion._internal import engine
from tests.conftest import (
    feasible_binary_implied_b_inputs,
    feasible_binary_implied_p_inputs,
    odds,
    probabilities,
)


@given(p=probabilities, b=odds)
def test_optimal_fraction_matches_closed_form(p, b):
    expected = p - (1.0 - p) / b
    assert engine.binary_optimal_fraction(p, b) == pytest.approx(expected)


@given(inputs=feasible_binary_implied_p_inputs())
def test_implied_win_probability_matches_closed_form(inputs):
    f, b = inputs
    expected = (b * f + 1.0) / (b + 1.0)
    assert engine.binary_implied_win_probability(f, b) == pytest.approx(expected)


@given(inputs=feasible_binary_implied_b_inputs())
def test_implied_odds_matches_closed_form(inputs):
    f, p = inputs
    expected = (1.0 - p) / (p - f)
    assert engine.binary_implied_odds(f, p) == pytest.approx(expected)


@given(p=probabilities, data=st.data())
def test_implied_odds_rejects_when_fraction_meets_or_exceeds_p(p, data):
    f = data.draw(st.floats(min_value=p, max_value=1.0))
    with pytest.raises(ValueError, match="shorting"):
        engine.binary_implied_odds(f, p)


@given(b=odds, data=st.data())
def test_implied_win_probability_rejects_when_fraction_too_large(b, data):
    f = data.draw(st.floats(min_value=1.0 + 1e-3, max_value=10.0))
    with pytest.raises(ValueError, match="outside the valid range"):
        engine.binary_implied_win_probability(f, b)


@given(b=odds, data=st.data())
def test_implied_win_probability_rejects_when_fraction_too_negative(b, data):
    # f must be < -1/b. The lower bound -1e4 is well below -1/b for any b in
    # the odds strategy (b >= 1e-2 ⇒ -1/b >= -100), so the range is always valid.
    f = data.draw(st.floats(min_value=-1e4, max_value=-1.0 / b - 1e-3))
    with pytest.raises(ValueError, match="outside the valid range"):
        engine.binary_implied_win_probability(f, b)


# ---- gluing: forward composes with each inverse into identity ----


@given(p=probabilities, b=odds)
def test_forward_then_implied_p_recovers_p(p, b):
    f_star = engine.binary_optimal_fraction(p, b)
    assert engine.binary_implied_win_probability(f_star, b) == pytest.approx(p)


@given(p=probabilities, b=odds)
def test_forward_then_implied_b_recovers_b(p, b):
    f_star = engine.binary_optimal_fraction(p, b)
    assert engine.binary_implied_odds(f_star, p) == pytest.approx(b)
