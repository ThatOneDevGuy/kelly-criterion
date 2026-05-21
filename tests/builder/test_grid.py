"""Grid wrapper: Cartesian-product version of sweep."""

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

import kelly_criterion as kc
from tests.conftest import (
    _returns_with_mixed_signs,
    odds,
)


@given(b=odds, data=st.data())
def test_grid_single_axis_matches_sweep(b, data):
    n = data.draw(st.integers(min_value=2, max_value=6))
    fractions_arr = np.array(
        [data.draw(st.floats(min_value=-1.0 / b, max_value=1.0)) for _ in range(n)]
    )
    g = kc.binary().with_odds(b).grid(fraction=fractions_arr).implied_win_probability()
    s = kc.binary().with_odds(b).sweep(fraction=fractions_arr).implied_win_probability()
    np.testing.assert_allclose(g, s)


@given(data=st.data())
def test_grid_two_axis_matches_outer_product_of_formula(data):
    n_f = data.draw(st.integers(min_value=2, max_value=4))
    n_b = data.draw(st.integers(min_value=2, max_value=4))
    odds_arr = np.array(
        [data.draw(st.floats(min_value=0.5, max_value=20.0)) for _ in range(n_b)]
    )
    # Pick fractions that are feasible for ALL odds values: f >= -1/min(odds).
    # The binding feasibility constraint is f > -1/max(b), since -1/b grows
    # toward zero as b grows — the largest b sets the tightest lower bound on f.
    f_lo = -1.0 / float(np.max(odds_arr)) + 1e-3
    fractions_arr = np.array(
        [data.draw(st.floats(min_value=f_lo, max_value=1.0)) for _ in range(n_f)]
    )
    out = kc.binary().grid(fraction=fractions_arr, odds=odds_arr).implied_win_probability()
    assert out.shape == (n_f, n_b)
    expected = (odds_arr[None, :] * fractions_arr[:, None] + 1.0) / (odds_arr[None, :] + 1.0)
    np.testing.assert_allclose(out, expected)


@given(data=st.data())
def test_grid_with_array_terminal_adds_trailing_axis(data):
    n_outcomes = data.draw(st.integers(min_value=2, max_value=4))
    r = data.draw(_returns_with_mixed_signs(n_outcomes))
    r_max, r_min = max(r), min(r)
    f_lo = -1.0 / r_max + 1e-3 if r_max > 0 else -0.99
    f_hi = -1.0 / r_min - 1e-3 if r_min < 0 else 0.99
    n_grid = data.draw(st.integers(min_value=2, max_value=4))
    fractions_arr = np.array(
        [data.draw(st.floats(min_value=f_lo, max_value=f_hi)) for _ in range(n_grid)]
    )
    out = (
        kc.discrete().with_returns(r).grid(fraction=fractions_arr).implied_probabilities()
    )
    assert out.shape == (n_grid, n_outcomes)
    np.testing.assert_allclose(out.sum(axis=1), 1.0)


@given(b=odds, data=st.data())
def test_grid_exposes_shape_and_values(b, data):
    n_f = data.draw(st.integers(min_value=2, max_value=5))
    n_b = data.draw(st.integers(min_value=2, max_value=5))
    fractions_arr = np.array(
        [data.draw(st.floats(min_value=-1.0 / b, max_value=1.0)) for _ in range(n_f)]
    )
    odds_arr = np.array(
        [data.draw(st.floats(min_value=0.5, max_value=20.0)) for _ in range(n_b)]
    )
    grid = kc.binary().grid(fraction=fractions_arr, odds=odds_arr)
    assert grid.shape == (n_f, n_b)
    np.testing.assert_array_equal(grid.values["fraction"], fractions_arr)
    np.testing.assert_array_equal(grid.values["odds"], odds_arr)


def test_grid_rejects_empty_call():
    with pytest.raises(ValueError, match="at least one"):
        kc.binary().grid()


@given(b=odds, n=st.integers(min_value=2, max_value=5))
def test_grid_rejects_non_terminal_dispatch(b, n):
    grid = kc.binary().grid(odds=np.full(n, b))
    with pytest.raises(AttributeError, match="not one"):
        _ = grid.with_odds
