"""Tests for the lambdified callables in `derivations.py`.

The symbolic derivations live in src/kelly_criterion/_internal/derivations.py
and produce numpy callables used by engine.py. These tests verify each
callable's defining property — usually the Kelly FOC, sometimes a gluing
identity that ties one derivation to another.

Module-load asserts in derivations.py catch the symbolic-identity layer
(e.g. `d²log M/df² ≡ −(eˣ−1)²/M²`, `dC/dμ ≡ Var_softmax[w]`); these tests
exercise the *lambdified* output on random inputs from Hypothesis.
"""

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from scipy.integrate import quad

from kelly_criterion._internal import derivations as d
from kelly_criterion._internal import engine
from tests.conftest import (
    continuous_interior_inputs,
    discrete_forward_inputs,
    discrete_inverse_inputs,
    log_stds,
    odds,
    probabilities,
)


# ---------- binary gradient / Hessian ----------


@given(p=probabilities, b=odds)
def test_binary_gradient_zero_at_optimum(p, b):
    """dG/df evaluated at the closed-form f* should be ~0."""
    f_star = float(d.binary_optimal_fraction_fn(p, b))
    grad = float(d.binary_growth_grad_fn(f_star, p, b))
    assert grad == pytest.approx(0.0, abs=1e-10)


@given(p=probabilities, b=odds)
def test_binary_hessian_strictly_negative_at_optimum(p, b):
    """G is strictly concave at f*; the Hessian is negative."""
    f_star = float(d.binary_optimal_fraction_fn(p, b))
    hess = float(d.binary_growth_hess_fn(f_star, p, b))
    assert hess < -1e-12


@given(p=probabilities, b=odds, f=st.floats(min_value=-0.5, max_value=0.5))
def test_binary_hessian_strictly_negative_throughout_feasible(p, b, f):
    """G is strictly concave on the open feasible region (not just at f*)."""
    if not (-1.0 / b < f < 1.0):
        return
    hess = float(d.binary_growth_hess_fn(f, p, b))
    assert hess < -1e-12


# ---------- discrete gradient / Hessian ----------


@given(inputs=discrete_forward_inputs(), data=st.data())
def test_discrete_gradient_matches_closed_form_sum(inputs, data):
    """`discrete_growth_grad_fn` matches the elementwise sum Σ p_i·r_i/(1+f·r_i)."""
    p, r = inputs
    pa = np.asarray(p, dtype=float)
    ra = np.asarray(r, dtype=float)
    rmax, rmin = float(ra.max()), float(ra.min())
    f = data.draw(st.floats(min_value=-1.0 / rmax + 1e-3, max_value=-1.0 / rmin - 1e-3))
    expected = float(np.sum(pa * ra / (1.0 + f * ra)))
    actual = d.discrete_growth_grad_fn(pa, ra, f)
    assert actual == pytest.approx(expected, abs=1e-12)


@given(inputs=discrete_forward_inputs(), data=st.data())
def test_discrete_hessian_matches_closed_form_sum(inputs, data):
    """`discrete_growth_hess_fn` matches the elementwise sum −Σ p_i·r_i²/(1+f·r_i)²."""
    p, r = inputs
    pa = np.asarray(p, dtype=float)
    ra = np.asarray(r, dtype=float)
    rmax, rmin = float(ra.max()), float(ra.min())
    f = data.draw(st.floats(min_value=-1.0 / rmax + 1e-3, max_value=-1.0 / rmin - 1e-3))
    expected = float(-np.sum(pa * ra * ra / (1.0 + f * ra) ** 2))
    actual = d.discrete_growth_hess_fn(pa, ra, f)
    assert actual == pytest.approx(expected, abs=1e-12)


@given(inputs=discrete_forward_inputs())
def test_discrete_hessian_strictly_negative_at_optimum(inputs):
    """G is strictly concave at the numerical optimum returned by the engine."""
    p, r = inputs
    f_star = engine.discrete_optimal_fraction(p, r)
    hess = d.discrete_growth_hess_fn(np.asarray(p), np.asarray(r), f_star)
    assert hess < -1e-12


# ---------- gluing: discrete (N=2) ↔ binary ----------


@given(p=probabilities, b=odds, data=st.data())
def test_discrete_gradient_N2_matches_binary(p, b, data):
    """Discrete gradient with returns [b, -1] should match the binary gradient."""
    f = data.draw(st.floats(min_value=-1.0 / b + 1e-3, max_value=0.99))
    discrete_grad = d.discrete_growth_grad_fn(
        np.array([p, 1.0 - p]), np.array([b, -1.0]), f
    )
    binary_grad = float(d.binary_growth_grad_fn(f, p, b))
    assert discrete_grad == pytest.approx(binary_grad, rel=1e-12, abs=1e-12)


@given(p=probabilities, b=odds, data=st.data())
def test_discrete_hessian_N2_matches_binary(p, b, data):
    """Discrete Hessian at N=2 should match the binary Hessian."""
    f = data.draw(st.floats(min_value=-1.0 / b + 1e-3, max_value=0.99))
    discrete_hess = d.discrete_growth_hess_fn(
        np.array([p, 1.0 - p]), np.array([b, -1.0]), f
    )
    binary_hess = float(d.binary_growth_hess_fn(f, p, b))
    assert discrete_hess == pytest.approx(binary_hess, rel=1e-12, abs=1e-12)


# ---------- maxent: C(μ) numerical monotonicity ----------


def _C_at(w: np.ndarray, mu: float) -> float:
    """The maxent constraint function — softmax(μw) · w."""
    x = mu * w
    x -= float(x.max())
    e = np.exp(x)
    return float(np.sum(w * e) / np.sum(e))


@given(
    inputs=discrete_inverse_inputs(),
    mu1=st.floats(min_value=-5.0, max_value=5.0),
    mu2=st.floats(min_value=-5.0, max_value=5.0),
)
def test_maxent_constraint_monotone_in_mu(inputs, mu1, mu2):
    """C(μ) is non-decreasing in μ (symbolic claim verified numerically)."""
    r, f = inputs
    ra = np.asarray(r, dtype=float)
    w = ra / (1.0 + f * ra)
    mu_lo, mu_hi = (mu1, mu2) if mu1 <= mu2 else (mu2, mu1)
    assert _C_at(w, mu_hi) >= _C_at(w, mu_lo) - 1e-12


@given(inputs=discrete_inverse_inputs())
def test_maxent_constraint_limit_min_max(inputs):
    """C(μ → ±∞) → min/max of w. Approximated by very large |μ|."""
    r, f = inputs
    ra = np.asarray(r, dtype=float)
    w = ra / (1.0 + f * ra)
    assert _C_at(w, 1e6) == pytest.approx(float(w.max()), abs=1e-9)
    assert _C_at(w, -1e6) == pytest.approx(float(w.min()), abs=1e-9)


# ---------- continuous: stable integrand branch consistency ----------


@given(triple=continuous_interior_inputs())
def test_continuous_foc_integrand_continuous_at_branch_boundary(triple):
    """The piecewise integrand switches branches at x = m + s·z = 0; both
    branches must agree there (continuity of the algebraic identity)."""
    m, s, _ = triple
    z_boundary = -m / s
    eps = 1e-9
    f_test = 0.4  # arbitrary feasible f
    # Evaluate the integrand just on either side of the boundary.
    just_above = d.continuous_foc_integrand_fn(z_boundary + eps, f_test, m, s)
    just_below = d.continuous_foc_integrand_fn(z_boundary - eps, f_test, m, s)
    assert just_above == pytest.approx(just_below, abs=1e-8)
    # Same for the log-growth integrand.
    just_above_g = d.continuous_log_growth_integrand_fn(z_boundary + eps, f_test, m, s)
    just_below_g = d.continuous_log_growth_integrand_fn(z_boundary - eps, f_test, m, s)
    assert just_above_g == pytest.approx(just_below_g, abs=1e-8)


# ---------- continuous: corner-FOC closed forms agree with integration ----------


@given(m=st.floats(min_value=-0.3, max_value=0.3), s=log_stds)
def test_continuous_foc_at_zero_matches_integration(m, s):
    """`continuous_foc_at_zero_fn(m, s) = exp(m + s²/2) - 1` (the lognormal
    mean minus 1) should equal the integrated FOC at f → 0⁺."""
    closed = float(d.continuous_foc_at_zero_fn(m, s))
    integrated, _ = quad(
        d.continuous_foc_integrand_fn, -np.inf, np.inf,
        args=(1e-10, m, s), epsabs=1e-12, epsrel=5e-10,
    )
    # Use combined absolute/relative tolerance — the closed form can be huge
    # when s is large (lognormal mean blows up exponentially).
    tol = max(1e-7, abs(closed) * 1e-7)
    assert abs(closed - integrated) < tol


@given(m=st.floats(min_value=-0.3, max_value=0.3), s=log_stds)
def test_continuous_foc_at_one_matches_integration(m, s):
    """`continuous_foc_at_one_fn(m, s) = 1 - exp(-m + s²/2)` should equal the
    integrated FOC at f → 1⁻."""
    closed = float(d.continuous_foc_at_one_fn(m, s))
    integrated, _ = quad(
        d.continuous_foc_integrand_fn, -np.inf, np.inf,
        args=(1.0 - 1e-10, m, s), epsabs=1e-12, epsrel=5e-10,
    )
    tol = max(1e-7, abs(closed) * 1e-7)
    assert abs(closed - integrated) < tol


# ---------- continuous: FOC monotone in m ----------


@given(triple=continuous_interior_inputs(), delta=st.floats(min_value=1e-3, max_value=0.05))
def test_continuous_foc_strictly_increasing_in_m(triple, delta):
    """∂FOC/∂m = E[exp(X)/M²] > 0 (symbolic), so FOC must strictly increase
    when m is bumped up at fixed (f, s)."""
    m, s, f = triple
    foc_lo = engine._continuous_foc(f, m, s)
    foc_hi = engine._continuous_foc(f, m + delta, s)
    assert foc_hi > foc_lo
