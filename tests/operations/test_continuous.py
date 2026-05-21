"""Engine math for continuous (one-period lognormal) Kelly: forward + two inverses.

No closed form for the lognormal-Kelly objective; the prime basis is the
Kelly first-order condition itself (E[(exp(X)-1)/((1-f) + f·exp(X))] = 0),
which the engine produces by numerical quadrature. Gluing tests verify that
forward-then-inverse recovers the original parameter.
"""

import numpy as np
import pytest
from hypothesis import given
from scipy.integrate import quad

from kelly_criterion._internal import derivations as d
from kelly_criterion._internal import engine
from tests.conftest import continuous_interior_inputs, log_stds


def _foc(f: float, m: float, s: float) -> float:
    """Numerical evaluation of dG/df via the symbolic integrand."""
    val, _ = quad(d.continuous_foc_integrand_fn, -np.inf, np.inf,
                  args=(f, m, s), epsabs=1e-12, epsrel=5e-10)
    return val


# ---- prime basis: forward satisfies the Kelly FOC ----


@given(triple=continuous_interior_inputs())
def test_optimal_fraction_satisfies_kelly_foc(triple):
    m, s, f = triple
    assert 0.0 < f < 1.0, f"expected interior optimum, got f={f}"
    assert _foc(f, m, s) == pytest.approx(0.0, abs=1e-6), (
        f"FOC violated at f={f}, m={m}, s={s}"
    )


# ---- corner conditions ----


@given(s=log_stds)
def test_corner_at_zero_when_asset_unprofitable(s):
    # foc_at_zero = exp(m + s²/2) - 1 ≤ 0 ⇔ m ≤ -s²/2. Pick such an m.
    m = -s * s
    f = engine.continuous_lognormal_optimal_fraction(m, s)
    assert f == 0.0


@given(s=log_stds)
def test_corner_at_one_when_asset_dominant(s):
    # foc_at_one = 1 - exp(-m + s²/2) ≥ 0 ⇔ m ≥ s²/2. Pick such an m.
    m = s * s
    f = engine.continuous_lognormal_optimal_fraction(m, s)
    assert f == 1.0


# ---- inverses also satisfy the FOC ----


@given(triple=continuous_interior_inputs())
def test_implied_log_mean_satisfies_kelly_foc(triple):
    s, f = triple[1], triple[2]
    m_back = engine.continuous_lognormal_implied_log_mean(f, s)
    assert _foc(f, m_back, s) == pytest.approx(0.0, abs=1e-6)


@given(triple=continuous_interior_inputs())
def test_implied_log_std_satisfies_kelly_foc(triple):
    m, f = triple[0], triple[2]
    s_back = engine.continuous_lognormal_implied_log_std(f, m)
    assert _foc(f, m, s_back) == pytest.approx(0.0, abs=1e-6)


# ---- gluing: forward composed with each inverse recovers the input ----


@given(triple=continuous_interior_inputs())
def test_forward_then_implied_m_recovers_m(triple):
    m, s, f = triple
    m_back = engine.continuous_lognormal_implied_log_mean(f, s)
    assert m_back == pytest.approx(m, abs=1e-6)


@given(triple=continuous_interior_inputs())
def test_forward_then_implied_s_recovers_s(triple):
    m, s, f = triple
    s_back = engine.continuous_lognormal_implied_log_std(f, m)
    assert s_back == pytest.approx(s, abs=1e-6)


# ---- error paths ----


@given(s=log_stds)
def test_implied_log_mean_rejects_corner_fractions(s):
    with pytest.raises(ValueError, match="fraction"):
        engine.continuous_lognormal_implied_log_mean(0.0, s)
    with pytest.raises(ValueError, match="fraction"):
        engine.continuous_lognormal_implied_log_mean(1.0, s)


def test_implied_log_std_rejects_corner_fractions():
    with pytest.raises(ValueError, match="fraction"):
        engine.continuous_lognormal_implied_log_std(0.0, 0.05)
    with pytest.raises(ValueError, match="fraction"):
        engine.continuous_lognormal_implied_log_std(1.0, 0.05)
