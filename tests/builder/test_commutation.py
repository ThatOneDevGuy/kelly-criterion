"""Commutation tests for the fluent builder: gluing local correctness into
global consistency across compositions of methods."""

import numpy as np
from hypothesis import given
from hypothesis import strategies as st

import kelly_criterion as kc
from tests.conftest import (
    odds,
    probabilities,
)


@given(p=probabilities, b=odds)
def test_distinct_with_calls_commute(p, b):
    a = kc.binary().with_win_probability(p).with_odds(b)
    c = kc.binary().with_odds(b).with_win_probability(p)
    assert a == c, f"queries differ: a={a}, c={c}"


@given(first=odds, second=odds)
def test_same_field_with_is_later_write_wins(first, second):
    q = kc.binary().with_odds(first).with_odds(second)
    assert q.odds == second


@given(b=odds, overlay=st.floats(min_value=-0.99, max_value=0.99), data=st.data())
def test_shift_axis_overrides_prior_with_on_same_axis(b, overlay, data):
    f_from = data.draw(st.floats(min_value=-1.0 / b, max_value=1.0))
    f_to = data.draw(st.floats(min_value=-1.0 / b, max_value=1.0))
    with_overlay = (
        kc.binary()
        .with_odds(b)
        .with_fraction(overlay)
        .shift(from_fraction=f_from, to_fraction=f_to)
        .implied_win_probability()
    )
    without_overlay = (
        kc.binary()
        .with_odds(b)
        .shift(from_fraction=f_from, to_fraction=f_to)
        .implied_win_probability()
    )
    assert with_overlay == without_overlay


@given(b=odds, overlay=st.floats(min_value=-0.99, max_value=0.99), data=st.data())
def test_sweep_axis_overrides_prior_with_on_same_axis(b, overlay, data):
    n = data.draw(st.integers(min_value=2, max_value=6))
    fractions_arr = np.array(
        [data.draw(st.floats(min_value=-1.0 / b, max_value=1.0)) for _ in range(n)]
    )
    with_overlay = (
        kc.binary()
        .with_odds(b)
        .with_fraction(overlay)
        .sweep(fraction=fractions_arr)
        .implied_win_probability()
    )
    without_overlay = (
        kc.binary().with_odds(b).sweep(fraction=fractions_arr).implied_win_probability()
    )
    np.testing.assert_allclose(with_overlay, without_overlay)


@given(
    overlay_f=st.floats(min_value=-0.99, max_value=0.99),
    overlay_b=odds,
    data=st.data(),
)
def test_grid_axes_override_prior_withs_on_same_axes(overlay_f, overlay_b, data):
    n_b = data.draw(st.integers(min_value=2, max_value=4))
    odds_arr = np.array(
        [data.draw(st.floats(min_value=0.5, max_value=20.0)) for _ in range(n_b)]
    )
    # Binding constraint: f > -1/max(b) (see note in test_grid).
    f_lo = -1.0 / float(np.max(odds_arr)) + 1e-3
    n_f = data.draw(st.integers(min_value=2, max_value=4))
    fractions_arr = np.array(
        [data.draw(st.floats(min_value=f_lo, max_value=1.0)) for _ in range(n_f)]
    )
    with_overlays = (
        kc.binary()
        .with_fraction(overlay_f)
        .with_odds(overlay_b)
        .grid(fraction=fractions_arr, odds=odds_arr)
        .implied_win_probability()
    )
    without_overlays = (
        kc.binary().grid(fraction=fractions_arr, odds=odds_arr).implied_win_probability()
    )
    np.testing.assert_allclose(with_overlays, without_overlays)


@given(p=probabilities, data=st.data())
def test_with_calls_before_wrapper_preserve_unrelated_fields(p, data):
    # Sweep over fraction with win_probability set on the base — implied_odds
    # needs each fraction < p (feasibility), and the with_win_probability set
    # on the base must NOT be erased by the wrapper.
    n = data.draw(st.integers(min_value=2, max_value=5))
    fractions_arr = np.array(
        [data.draw(st.floats(min_value=-0.99, max_value=p - 1e-3)) for _ in range(n)]
    )
    out = (
        kc.binary().with_win_probability(p).sweep(fraction=fractions_arr).implied_odds()
    )
    expected = (1.0 - p) / (p - fractions_arr)
    np.testing.assert_allclose(out, expected)
