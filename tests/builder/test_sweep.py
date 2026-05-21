"""Sweep wrapper: zips one or more axes and broadcasts each terminal call."""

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
def test_sweep_scalar_terminal_matches_per_element_formula(b, data):
    n = data.draw(st.integers(min_value=2, max_value=10))
    fractions_arr = np.array(
        [data.draw(st.floats(min_value=-1.0 / b, max_value=1.0)) for _ in range(n)]
    )
    out = kc.binary().with_odds(b).sweep(fraction=fractions_arr).implied_win_probability()
    expected = (b * fractions_arr + 1.0) / (b + 1.0)
    np.testing.assert_allclose(out, expected)


@given(data=st.data())
def test_sweep_array_terminal_adds_trailing_axis(data):
    n = data.draw(st.integers(min_value=2, max_value=5))
    r = data.draw(_returns_with_mixed_signs(n))
    r_max, r_min = max(r), min(r)
    f_lo = -1.0 / r_max + 1e-3 if r_max > 0 else -0.99
    f_hi = -1.0 / r_min - 1e-3 if r_min < 0 else 0.99
    sweep_len = data.draw(st.integers(min_value=2, max_value=6))
    fractions_arr = np.array(
        [data.draw(st.floats(min_value=f_lo, max_value=f_hi)) for _ in range(sweep_len)]
    )
    out = (
        kc.discrete().with_returns(r).sweep(fraction=fractions_arr).implied_probabilities()
    )
    assert out.shape == (sweep_len, n)
    np.testing.assert_allclose(out.sum(axis=1), 1.0)


@given(data=st.data())
def test_sweep_zips_multiple_axes(data):
    n = data.draw(st.integers(min_value=2, max_value=8))
    odds_arr = np.array(
        [data.draw(st.floats(min_value=0.5, max_value=20.0)) for _ in range(n)]
    )
    fractions_arr = np.array(
        [data.draw(st.floats(min_value=-1.0 / b, max_value=1.0)) for b in odds_arr]
    )
    out = kc.binary().sweep(fraction=fractions_arr, odds=odds_arr).implied_win_probability()
    expected = (odds_arr * fractions_arr + 1.0) / (odds_arr + 1.0)
    np.testing.assert_allclose(out, expected)


@given(b=odds, data=st.data())
def test_sweep_preserves_input_via_values(b, data):
    n = data.draw(st.integers(min_value=2, max_value=6))
    arr = np.array(
        [data.draw(st.floats(min_value=-1.0 / b, max_value=1.0)) for _ in range(n)]
    )
    sweep = kc.binary().with_odds(b).sweep(fraction=arr)
    np.testing.assert_array_equal(sweep.values["fraction"], arr)
    assert len(sweep) == arr.size


@given(
    n_a=st.integers(min_value=2, max_value=5),
    n_b=st.integers(min_value=2, max_value=5),
)
def test_sweep_rejects_mismatched_lengths(n_a, n_b):
    if n_a == n_b:
        return  # only test the mismatched case
    with pytest.raises(ValueError, match="length"):
        kc.binary().sweep(
            fraction=np.linspace(-0.1, 0.1, n_a),
            odds=np.linspace(1.0, 5.0, n_b),
        )


def test_sweep_rejects_empty_call():
    with pytest.raises(ValueError, match="at least one"):
        kc.binary().sweep()


@given(b=odds, n=st.integers(min_value=2, max_value=5))
def test_sweep_rejects_non_terminal_dispatch(b, n):
    sweep = kc.binary().sweep(odds=np.full(n, b))
    with pytest.raises(AttributeError, match="not one"):
        _ = sweep.with_fraction
