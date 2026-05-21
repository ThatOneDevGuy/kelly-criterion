"""Shift wrapper: evaluates a terminal at two field values, reports the delta."""

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

import kelly_criterion as kc
from kelly_criterion import Shift
from tests.conftest import (
    continuous_interior_inputs,
    discrete_inverse_inputs,
    feasible_binary_implied_p_inputs,
    fractions,
    odds,
    probabilities,
)


@given(b=odds, f_from_b=feasible_binary_implied_p_inputs(), f_to_b=feasible_binary_implied_p_inputs())
def test_shift_endpoints_match_independent_queries(b, f_from_b, f_to_b):
    # Use the b from f_from_b for consistency; pick endpoints feasible at that b
    f_from, b = f_from_b
    f_to = max(-1.0 / b, min(1.0, f_to_b[0]))  # clamp to feasible band at this b
    base = kc.binary().with_odds(b)
    s = base.shift(from_fraction=f_from, to_fraction=f_to).implied_win_probability()
    assert isinstance(s, Shift)
    assert s.before == pytest.approx(base.with_fraction(f_from).implied_win_probability())
    assert s.after == pytest.approx(base.with_fraction(f_to).implied_win_probability())


@given(inputs_from=feasible_binary_implied_p_inputs(), data=st.data())
def test_shift_delta_equals_after_minus_before(inputs_from, data):
    f_from, b = inputs_from
    f_to = data.draw(st.floats(min_value=-1.0 / b, max_value=1.0))
    s = (
        kc.binary()
        .with_odds(b)
        .shift(from_fraction=f_from, to_fraction=f_to)
        .implied_win_probability()
    )
    assert s.delta == pytest.approx(s.after - s.before)


@given(in_from=discrete_inverse_inputs(), data=st.data())
def test_shift_works_for_array_terminal(in_from, data):
    r, f_from = in_from
    # Reuse the same returns for the 'to' endpoint, picking another feasible f
    r_max, r_min = max(r), min(r)
    f_lo = -1.0 / r_max + 1e-3 if r_max > 0 else -0.99
    f_hi = -1.0 / r_min - 1e-3 if r_min < 0 else 0.99
    f_to = data.draw(st.floats(min_value=f_lo, max_value=f_hi))
    s = (
        kc.discrete()
        .with_returns(r)
        .shift(from_fraction=f_from, to_fraction=f_to)
        .implied_probabilities()
    )
    # Discrete terminals return ndarrays, so the Shift's three fields are
    # ndarrays (not floats). Narrow for pyright + document the expectation.
    assert isinstance(s.before, np.ndarray)
    assert isinstance(s.after, np.ndarray)
    assert isinstance(s.delta, np.ndarray)
    n = len(r)
    assert s.before.shape == (n,) and s.after.shape == (n,) and s.delta.shape == (n,)
    np.testing.assert_allclose(s.delta, s.after - s.before)
    assert s.before.sum() == pytest.approx(1.0)
    assert s.after.sum() == pytest.approx(1.0)


@given(p=probabilities, data=st.data())
def test_shift_over_a_non_fraction_field(p, data):
    # implied_win_probability depends on odds; shifting over odds (with f and p
    # both fixed) produces a real delta. Pick b_from and b_to first, then draw
    # f from the band feasible for both — avoids degenerate ranges when f is
    # just below zero (which would push the required b_min above any cap).
    b_from = data.draw(st.floats(min_value=0.5, max_value=20.0))
    b_to = data.draw(st.floats(min_value=0.5, max_value=20.0))
    f_min = max(-1.0 / b_from, -1.0 / b_to) + 1e-6
    f = data.draw(st.floats(min_value=f_min, max_value=0.99))
    base = kc.binary().with_win_probability(p).with_fraction(f)
    s = base.shift(from_odds=b_from, to_odds=b_to).implied_win_probability()
    assert s.before == pytest.approx((b_from * f + 1.0) / (b_from + 1.0))
    assert s.after == pytest.approx((b_to * f + 1.0) / (b_to + 1.0))


@given(triple_from=continuous_interior_inputs(), triple_to=continuous_interior_inputs())
def test_shift_for_continuous_implied_log_mean(triple_from, triple_to):
    # Shift over fraction with log_std fixed: results should match running
    # implied_log_mean independently at the two fraction endpoints.
    s = triple_from[1]
    f_from = triple_from[2]
    f_to = triple_to[2]
    base = kc.continuous().with_log_std(s)
    result = base.shift(from_fraction=f_from, to_fraction=f_to).implied_log_mean()
    assert result.before == pytest.approx(
        base.with_fraction(f_from).implied_log_mean()
    )
    assert result.after == pytest.approx(
        base.with_fraction(f_to).implied_log_mean()
    )


def test_shift_rejects_unknown_field():
    with pytest.raises(TypeError, match="no 'wat' field"):
        kc.binary().shift(from_wat=1, to_wat=2)


@given(f=fractions, b=odds)
def test_shift_rejects_mismatched_axes(f, b):
    with pytest.raises(ValueError, match="axes must match"):
        kc.binary().shift(from_fraction=f, to_odds=b)


@given(inputs_from=feasible_binary_implied_p_inputs(), inputs_to=feasible_binary_implied_p_inputs())
def test_shift_rejects_non_terminal_dispatch(inputs_from, inputs_to):
    f_from, b = inputs_from
    f_to = max(-1.0 / b, min(1.0, inputs_to[0]))
    shift = (
        kc.binary()
        .with_odds(b)
        .shift(from_fraction=f_from, to_fraction=f_to)
    )
    with pytest.raises(AttributeError, match="not one"):
        _ = shift.with_fraction
