"""Fusion tests: composed-operation results should match direct equivalents.

These tests verify identities like:

    sweep(X=arr).T()[i]            ≡  with_X(arr[i]).T()
    grid(X=ax, Y=ay).T()[i, j]     ≡  with_X(ax[i]).with_Y(ay[j]).T()
    shift(from_X=v, to_X=v).T()    ≡  (T@v, T@v, 0)
    binary().with_p(p).with_b(b).optimal_fraction() then implied → recovers (p, b)

These are distinct from:
  * **commutation** tests (do ops commute when they should), which live in
    test_commutation.py;
  * **per-op** tests (does each terminal compute the right thing), which
    live in tests/operations/.

Identity tests (forward-then-inverse) are a special case of fusion: the
composition of forward and inverse is the identity map.
"""

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

import kelly_criterion as kc
from tests.conftest import (
    continuous_interior_inputs,
    discrete_inverse_inputs,
    odds,
    probabilities,
)


# ---------- sweep element-wise fusion ----------


@given(b=odds, data=st.data())
def test_binary_sweep_each_element_matches_direct(b, data):
    """For each i, `q.sweep(fraction=arr)[i]` matches `q.with_fraction(arr[i]).T()`."""
    f_lo = -1.0 / b + 1e-3
    fractions = np.array([data.draw(st.floats(min_value=f_lo, max_value=0.99)) for _ in range(4)])
    swept = kc.binary().with_odds(b).sweep(fraction=fractions).implied_win_probability()
    assert swept.shape == (4,)
    for i in range(4):
        direct = kc.binary().with_odds(b).with_fraction(float(fractions[i])).implied_win_probability()
        assert float(swept[i]) == pytest.approx(direct)


@given(inputs=discrete_inverse_inputs(), data=st.data())
def test_discrete_sweep_each_element_matches_direct(inputs, data):
    """Sweep over fraction in the discrete inverse: each row matches the direct query."""
    r, f0 = inputs
    rmax, rmin = max(r), min(r)
    f_lo = -1.0 / rmax + 1e-3 if rmax > 0 else -0.99
    f_hi = -1.0 / rmin - 1e-3 if rmin < 0 else 0.99
    fractions = np.array(
        [data.draw(st.floats(min_value=f_lo, max_value=f_hi)) for _ in range(3)]
    )
    swept = kc.discrete().with_returns(r).sweep(fraction=fractions).implied_probabilities()
    assert swept.shape == (3, len(r))
    for i, f in enumerate(fractions):
        direct = kc.discrete().with_returns(r).with_fraction(float(f)).implied_probabilities()
        np.testing.assert_allclose(swept[i], direct, atol=1e-10)
    del f0  # only used to inherit the discrete_inverse_inputs draw context


@given(triple=continuous_interior_inputs())
def test_continuous_sweep_each_element_matches_direct(triple):
    """Continuous fraction sweep: each implied_log_mean matches the direct query."""
    s, f_optimal = triple[1], triple[2]
    # Pick a small sweep centered on the optimal, staying away from 0 and 1.
    delta = min(0.1, f_optimal - 1e-3, 1.0 - f_optimal - 1e-3)
    fractions = np.array([f_optimal - delta, f_optimal, f_optimal + delta])
    swept = kc.continuous().with_log_std(s).sweep(fraction=fractions).implied_log_mean()
    assert swept.shape == (3,)
    for i, f in enumerate(fractions):
        direct = kc.continuous().with_log_std(s).with_fraction(float(f)).implied_log_mean()
        assert float(swept[i]) == pytest.approx(direct, abs=1e-8)


@given(b=odds, data=st.data())
def test_sweep_of_length_one_matches_direct_query(b, data):
    """A length-1 sweep is a length-1 array containing the direct-query result."""
    f = data.draw(st.floats(min_value=-1.0 / b + 1e-3, max_value=0.99))
    swept = kc.binary().with_odds(b).sweep(fraction=[f]).implied_win_probability()
    assert swept.shape == (1,)
    direct = kc.binary().with_odds(b).with_fraction(f).implied_win_probability()
    assert float(swept[0]) == pytest.approx(direct)


# ---------- grid element-wise fusion ----------


@given(data=st.data())
def test_binary_grid_each_cell_matches_direct(data):
    """`grid(fraction=fs, odds=bs)[i,j]` matches `with_fraction(fs[i]).with_odds(bs[j]).T()`."""
    n_f = data.draw(st.integers(min_value=2, max_value=4))
    n_b = data.draw(st.integers(min_value=2, max_value=4))
    odds_arr = np.array([data.draw(st.floats(min_value=0.5, max_value=5.0)) for _ in range(n_b)])
    # Restrict fractions to the band feasible for *every* odds in the grid.
    # For each b, feasibility is f > -1/b; the joint lower bound is max over
    # b of -1/b, i.e. -1/max(b) (the largest b gives the tightest lower bound).
    f_lo = -1.0 / float(odds_arr.max()) + 1e-3
    fractions = np.array(
        [data.draw(st.floats(min_value=f_lo, max_value=0.99)) for _ in range(n_f)]
    )
    grid = kc.binary().grid(fraction=fractions, odds=odds_arr).implied_win_probability()
    assert grid.shape == (n_f, n_b)
    for i, j in np.ndindex(n_f, n_b):
        direct = (
            kc.binary()
            .with_fraction(float(fractions[i]))
            .with_odds(float(odds_arr[j]))
            .implied_win_probability()
        )
        assert float(grid[i, j]) == pytest.approx(direct)


@given(p=probabilities, b=odds, data=st.data())
def test_grid_unit_shape_matches_direct_query(p, b, data):
    """A 1×1 grid is a (1,1) array containing the direct-query result."""
    f = data.draw(st.floats(min_value=-1.0 / b + 1e-3, max_value=p - 1e-4))
    grid = (
        kc.binary()
        .with_win_probability(p)
        .grid(fraction=[f], odds=[b])
        .implied_win_probability()
    )
    assert grid.shape == (1, 1)
    direct = kc.binary().with_fraction(f).with_odds(b).implied_win_probability()
    assert float(grid[0, 0]) == pytest.approx(direct)


# ---------- shift edge case: zero-distance ----------


@given(b=odds, data=st.data())
def test_shift_over_zero_distance_has_zero_delta(b, data):
    """`shift(from_X=v, to_X=v)` should produce before == after and delta == 0."""
    f = data.draw(st.floats(min_value=-1.0 / b + 1e-3, max_value=0.99))
    s = kc.binary().with_odds(b).shift(from_fraction=f, to_fraction=f).implied_win_probability()
    assert s.before == pytest.approx(s.after)
    assert s.delta == pytest.approx(0.0, abs=1e-12)


# ---------- forward-then-inverse via the builder layer ----------


@given(p=probabilities, b=odds)
def test_binary_forward_then_inverse_via_builder(p, b):
    """`optimal_fraction` then `implied_win_probability` / `implied_odds` recovers (p, b)."""
    f = kc.binary().with_win_probability(p).with_odds(b).optimal_fraction()
    p_back = kc.binary().with_fraction(f).with_odds(b).implied_win_probability()
    b_back = kc.binary().with_fraction(f).with_win_probability(p).implied_odds()
    assert p_back == pytest.approx(p)
    assert b_back == pytest.approx(b)


@given(inputs=discrete_inverse_inputs())
def test_discrete_inverse_then_forward_via_builder(inputs):
    """`implied_probabilities` then `optimal_fraction` recovers `fraction`."""
    r, f = inputs
    p_implied = kc.discrete().with_returns(r).with_fraction(f).implied_probabilities()
    f_back = kc.discrete().with_returns(r).with_probabilities(p_implied).optimal_fraction()
    assert f_back == pytest.approx(f, abs=1e-5)


@given(triple=continuous_interior_inputs())
def test_continuous_forward_then_inverse_via_builder(triple):
    """`optimal_fraction` then `implied_log_mean` / `implied_log_std` recovers (m, s)."""
    m, s, _ = triple
    f = kc.continuous().with_log_mean(m).with_log_std(s).optimal_fraction()
    m_back = kc.continuous().with_fraction(f).with_log_std(s).implied_log_mean()
    s_back = kc.continuous().with_fraction(f).with_log_mean(m).implied_log_std()
    assert m_back == pytest.approx(m, abs=1e-6)
    assert s_back == pytest.approx(s, abs=1e-6)


# ---------- shape coherence: single-axis grid == sweep ----------


@given(b=odds, data=st.data())
def test_grid_single_axis_matches_sweep_same_shape(b, data):
    """A grid with one axis should produce a 1-D result identical to sweep on
    that axis (no spurious extra dimension)."""
    f_lo = -1.0 / b + 1e-3
    fractions = np.array(
        [data.draw(st.floats(min_value=f_lo, max_value=0.99)) for _ in range(5)]
    )
    grid = kc.binary().with_odds(b).grid(fraction=fractions).implied_win_probability()
    swept = kc.binary().with_odds(b).sweep(fraction=fractions).implied_win_probability()
    assert grid.shape == swept.shape == (5,)
    np.testing.assert_allclose(grid, swept)
