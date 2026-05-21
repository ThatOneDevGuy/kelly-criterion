"""Tests for `q.is_feasible(terminal_name)` — probes whether a terminal can
be called on a query without raising."""

import pytest
from hypothesis import given
from hypothesis import strategies as st

import kelly_criterion as kc
from tests.conftest import (
    discrete_inverse_inputs,
    feasible_binary_implied_b_inputs,
    feasible_binary_implied_p_inputs,
    odds,
    probabilities,
)


@given(p=probabilities, b=odds)
def test_is_feasible_true_when_required_fields_set(p, b):
    q = kc.binary().with_win_probability(p).with_odds(b)
    assert q.is_feasible("optimal_fraction") is True


@given(p=probabilities)
def test_is_feasible_false_when_field_missing(p):
    q = kc.binary().with_win_probability(p)  # odds missing
    assert q.is_feasible("optimal_fraction") is False


@given(inputs=feasible_binary_implied_b_inputs())
def test_is_feasible_true_for_feasible_binary_inverse(inputs):
    f, p = inputs
    q = kc.binary().with_fraction(f).with_win_probability(p)
    assert q.is_feasible("implied_odds") is True


@given(p=probabilities, data=st.data())
def test_is_feasible_false_for_infeasible_binary_inverse(p, data):
    f = data.draw(st.floats(min_value=p, max_value=1.0))  # f >= p => no valid odds
    q = kc.binary().with_fraction(f).with_win_probability(p)
    assert q.is_feasible("implied_odds") is False


@given(inputs=feasible_binary_implied_p_inputs())
def test_is_feasible_true_for_feasible_binary_implied_p(inputs):
    f, b = inputs
    q = kc.binary().with_fraction(f).with_odds(b)
    assert q.is_feasible("implied_win_probability") is True


@given(b=odds, data=st.data())
def test_is_feasible_false_when_fraction_outside_band(b, data):
    f = data.draw(st.floats(min_value=1.0 + 1e-3, max_value=10.0))
    q = kc.binary().with_fraction(f).with_odds(b)
    assert q.is_feasible("implied_win_probability") is False


@given(inputs=discrete_inverse_inputs())
def test_is_feasible_true_for_feasible_discrete_inverse(inputs):
    r, f = inputs
    q = kc.discrete().with_returns(r).with_fraction(f)
    assert q.is_feasible("implied_probabilities") is True


def test_is_feasible_raises_for_non_terminal_name():
    with pytest.raises(ValueError, match="not a @terminal"):
        kc.binary().is_feasible("with_odds")


def test_is_feasible_raises_for_made_up_name():
    with pytest.raises(ValueError, match="not a @terminal"):
        kc.binary().is_feasible("totally_made_up")
