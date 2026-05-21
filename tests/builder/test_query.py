"""Query basics: frozen immutability, with_X correctness, terminal dispatch."""

from dataclasses import FrozenInstanceError

import numpy as np
import pytest
from hypothesis import given

import kelly_criterion as kc
from kelly_criterion._internal import engine
from tests.conftest import (
    continuous_interior_inputs,
    discrete_forward_inputs,
    discrete_inverse_inputs,
    feasible_binary_implied_b_inputs,
    feasible_binary_implied_p_inputs,
    fractions,
    log_stds,
    odds,
    probabilities,
)


# ---- frozen / immutability ----


@given(b=odds)
def test_binary_query_is_frozen(b):
    q = kc.binary().with_odds(b)
    with pytest.raises(FrozenInstanceError):
        q.odds = b  # type: ignore[misc]


@given(b=odds)
def test_with_field_returns_new_instance_without_mutating_original(b):
    q = kc.binary()
    q2 = q.with_odds(b)
    assert q is not q2
    assert q.odds is None
    assert q2.odds == b


# ---- binary terminals match the engine ----


@given(p=probabilities, b=odds)
def test_binary_optimal_fraction_via_builder(p, b):
    via_builder = kc.binary().with_win_probability(p).with_odds(b).optimal_fraction()
    assert via_builder == pytest.approx(engine.binary_optimal_fraction(p, b))


@given(inputs=feasible_binary_implied_p_inputs())
def test_binary_implied_win_probability_via_builder(inputs):
    f, b = inputs
    via_builder = kc.binary().with_fraction(f).with_odds(b).implied_win_probability()
    assert via_builder == pytest.approx(engine.binary_implied_win_probability(f, b))


@given(inputs=feasible_binary_implied_b_inputs())
def test_binary_implied_odds_via_builder(inputs):
    f, p = inputs
    via_builder = kc.binary().with_fraction(f).with_win_probability(p).implied_odds()
    assert via_builder == pytest.approx(engine.binary_implied_odds(f, p))


@given(p=probabilities)
def test_binary_terminal_rejects_missing_field(p):
    with pytest.raises(ValueError, match="odds"):
        kc.binary().with_win_probability(p).optimal_fraction()


# ---- discrete terminals match the engine ----


@given(inputs=discrete_forward_inputs())
def test_discrete_optimal_fraction_via_builder(inputs):
    p, r = inputs
    via_builder = (
        kc.discrete().with_returns(r).with_probabilities(p).optimal_fraction()
    )
    via_engine = engine.discrete_optimal_fraction(p, r)
    assert via_builder == pytest.approx(via_engine, abs=1e-4)


@given(inputs=discrete_inverse_inputs())
def test_discrete_implied_probabilities_via_builder(inputs):
    r, f = inputs
    via_builder = kc.discrete().with_returns(r).with_fraction(f).implied_probabilities()
    via_engine = engine.discrete_implied_probabilities_maxent(r, f)
    np.testing.assert_allclose(via_builder, via_engine)


@given(f=fractions)
def test_discrete_terminal_rejects_missing_returns(f):
    with pytest.raises(ValueError, match="returns"):
        kc.discrete().with_fraction(f).implied_probabilities()


# ---- continuous terminals match the engine ----


@given(triple=continuous_interior_inputs())
def test_continuous_optimal_fraction_via_builder(triple):
    m, s = triple[0], triple[1]
    via_builder = (
        kc.continuous().with_log_mean(m).with_log_std(s).optimal_fraction()
    )
    assert via_builder == pytest.approx(
        engine.continuous_lognormal_optimal_fraction(m, s)
    )


@given(triple=continuous_interior_inputs())
def test_continuous_implied_log_mean_via_builder(triple):
    s, f = triple[1], triple[2]
    via_builder = (
        kc.continuous().with_fraction(f).with_log_std(s).implied_log_mean()
    )
    assert via_builder == pytest.approx(
        engine.continuous_lognormal_implied_log_mean(f, s)
    )


@given(triple=continuous_interior_inputs())
def test_continuous_implied_log_std_via_builder(triple):
    m, f = triple[0], triple[2]
    via_builder = (
        kc.continuous().with_fraction(f).with_log_mean(m).implied_log_std()
    )
    assert via_builder == pytest.approx(
        engine.continuous_lognormal_implied_log_std(f, m)
    )


@given(s=log_stds)
def test_continuous_terminal_rejects_missing_field(s):
    with pytest.raises(ValueError, match="log_std"):
        kc.continuous().with_log_mean(s).optimal_fraction()
