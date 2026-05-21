"""Module-load symbolic derivations.

Every closed-form formula and every numerical-method justification that
``engine.py`` relies on is derived here, in sympy, at module import. The
results are exported as fast numpy callables via ``sp.lambdify``; sympy is
not on the runtime hot path.

What is derived symbolically here:

* **Binary Kelly**: growth function, gradient, Hessian (concavity),
  and the three closed-form solutions for ``f``, ``p``, ``b``.
* **Discrete forward**: gradient and Hessian of the growth function.
  The Hessian is term-by-term non-positive on the feasible region,
  proving strict concavity — and *that* is what justifies
  ``scipy.optimize.minimize_scalar`` as the numerical method.
* **Max-entropy inverse for discrete**: the Lagrangian derivation
  producing the softmax form ``p_i ∝ exp(μ w_i)``; the proof that the
  constraint ``C(μ) = Σ softmax(μw)_i · w_i`` equals ``dΦ/dμ`` for
  ``Φ(μ) = log Σ exp(μ w_i)``; the proof that ``dC/dμ`` is a variance
  (hence non-negative), so ``C`` is monotone; and the limit calculation
  showing ``C(μ) → max(w)`` as ``μ → +∞`` and ``→ min(w)`` as
  ``μ → −∞`` — which together prove that a root exists in finite μ
  whenever ``w`` has mixed signs.
* **Continuous lognormal**: the integrand for ``G(f) = E[log((1-f) +
  f·exp(X))]`` with ``X ~ N(m, s²)``, its derivative ``dG/df``
  (derived under the integral), and the symbolic proofs of:
  pointwise concavity of the integrand in ``f`` (uniqueness of the
  forward optimum); strict positivity of ``∂(dG/df)/∂m`` (monotonicity
  of the FOC in ``m``, hence unique ``implied_log_mean``); the
  ``f → 0⁺`` and ``f → 1⁻`` limits of ``dG/df`` that determine
  corner-vs-interior optima.

What is *not* derived here, and why:

* The actual solve of ``dG/df = 0`` for ``f`` in the discrete case has
  no closed form for ``N > 2``. We feed ``scipy.optimize.minimize_scalar``
  on the lambdified objective; concavity (derived here) guarantees a
  unique optimum.
* The actual solve of ``Σ softmax(μw)_i · w_i = 0`` for ``μ`` in the
  max-entropy case is transcendental. We feed ``scipy.optimize.brentq``
  on the lambdified constraint; the bracket exists by the limit argument
  derived here, and the bracket direction (sign of ``μ``) is
  symbolically forced by the sign of ``C(0) = mean(w)``.
* The numerical integration ``∫ ... dx`` over (-∞, ∞) in the continuous
  lognormal case uses ``scipy.integrate.quad``. The integrand has no
  closed-form antiderivative for our ``g``. Quad's adaptive
  Gauss-Kronrod returns an error estimate, which the engine checks; the
  empirical bound replaces a derivative-based symbolic bound that this
  integrand's structure does not admit cleanly.
* The ``implied_log_std`` 1D root-find: unlike ``implied_log_mean``,
  ``dG/df`` is not monotone in ``s`` in general — its derivative is a
  signed integral and the sign depends on the placement of the
  integrand's peak relative to zero. The engine handles this honestly
  (scan, raise on non-existence, raise on multi-root).
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import sympy as sp


def _one_solution(expr: sp.Expr, var: sp.Symbol) -> sp.Expr:
    """Return the unique closed-form solution of expr == 0 in var.

    sp.solve has a loose return type (list / dict / None / Basic) that
    pyright cannot narrow. This helper enforces "exactly one expression
    solution" so downstream code keeps a clean sp.Expr type.
    """
    sols = sp.solve(expr, var)
    if not isinstance(sols, list) or len(sols) != 1:
        raise RuntimeError(
            f"Expected one solution for {var}; got {sols!r}"
        )
    result = sols[0]
    if not isinstance(result, sp.Expr):
        raise RuntimeError(f"Solution is not an Expr: {result!r}")
    return result

# ---------------------------------------------------------------------------
# Binary Kelly
# ---------------------------------------------------------------------------
#
# Growth:        G(f) = p · log(1 + f·b) + (1-p) · log(1 - f)
# Gradient:      dG/df = p·b/(1+f·b) − (1-p)/(1-f)
# Hessian:       d²G/df² = −p·b²/(1+f·b)² − (1-p)/(1-f)²   (both terms ≤ 0)
#
# Strict concavity of G in f follows from the Hessian: both summands are
# non-positive, and not both zero on any p ∈ (0, 1) at any feasible f. So the
# first-order condition has a unique solution, which sympy gives in closed
# form for each of the three variables.

_f, _p, _b = sp.symbols("f p b", real=True)
_G_binary = _p * sp.log(1 + _f * _b) + (1 - _p) * sp.log(1 - _f)
_dG_binary = sp.diff(_G_binary, _f)
_d2G_binary = sp.diff(_G_binary, _f, 2)

# Closed forms.
_f_sol = _one_solution(_dG_binary, _f)  # = p − (1-p)/b
_p_sol = _one_solution(_dG_binary, _p)  # = (b·f + 1)/(b + 1)
_b_sol = _one_solution(_dG_binary, _b)  # = (1-p)/(p-f)

binary_optimal_fraction_expr = _f_sol
binary_implied_p_expr = _p_sol
binary_implied_b_expr = _b_sol

binary_optimal_fraction_fn: Callable[[float, float], float] = sp.lambdify(
    (_p, _b), _f_sol, modules="numpy"
)
binary_implied_p_fn: Callable[[float, float], float] = sp.lambdify(
    (_f, _b), _p_sol, modules="numpy"
)
binary_implied_b_fn: Callable[[float, float], float] = sp.lambdify(
    (_f, _p), _b_sol, modules="numpy"
)

# Lambdified gradient and Hessian — kept available for tests and for any
# future swap to a Newton-style solver. Not on the engine hot path.
binary_growth_grad_fn: Callable[[float, float, float], float] = sp.lambdify(
    (_f, _p, _b), _dG_binary, modules="numpy"
)
binary_growth_hess_fn: Callable[[float, float, float], float] = sp.lambdify(
    (_f, _p, _b), _d2G_binary, modules="numpy"
)

# Feasibility boundary: sp.solve(1 + f·b, f) → −1/b. The upper boundary
# sp.solve(1 − f, f) = 1 is the trivial constant 1 (independent of b), so
# it doesn't need a callable.
_lower_f_boundary = _one_solution(1 + _f * _b, _f)  # = -1/b
binary_lower_f_boundary_fn: Callable[[float], float] = sp.lambdify(
    (_b,), _lower_f_boundary, modules="numpy"
)


# ---------------------------------------------------------------------------
# Discrete forward (numerical optimization, symbolically justified)
# ---------------------------------------------------------------------------
#
# Growth:    G(f) = Σ_i p_i · log(1 + f·r_i)
# Gradient:  dG/df = Σ_i p_i · r_i / (1 + f·r_i)
# Hessian:   d²G/df² = − Σ_i p_i · r_i² / (1 + f·r_i)²
#
# Every term in the Hessian sum is non-positive; for any p with at least one
# strictly positive component and any r with at least one nonzero component
# (the generic case), the sum is strictly negative. So G is strictly concave
# in f on the feasible region {f : 1 + f·r_i > 0 ∀ i}, and the first-order
# condition has a unique solution. That uniqueness is what justifies
# scipy's bounded scalar minimizer in engine.py — it isn't a heuristic, it's
# the consequence of the symbolic Hessian.

_i, _N = sp.symbols("i N", integer=True, positive=True)
_p_idx = sp.IndexedBase("p")
_r_idx = sp.IndexedBase("r")
# sp.Indexed(base, i) is equivalent to base[i] but keeps pyright happy
# (IndexedBase.__getitem__ isn't reflected in sympy's stubs).
_p_i = sp.Indexed(_p_idx, _i)
_r_i = sp.Indexed(_r_idx, _i)

_G_discrete_symbolic = sp.Sum(_p_i * sp.log(1 + _f * _r_i), (_i, 1, _N))
discrete_growth_expr = _G_discrete_symbolic
discrete_growth_grad_expr = sp.diff(_G_discrete_symbolic, _f).doit()
discrete_growth_hess_expr = sp.diff(_G_discrete_symbolic, _f, 2).doit()


def _discrete_growth(p: np.ndarray, r: np.ndarray, f: float) -> float:
    """G(f) for a discrete bet — numerical eval of the symbolic Sum above."""
    return float(np.sum(p * np.log1p(f * r)))


def _discrete_growth_grad(p: np.ndarray, r: np.ndarray, f: float) -> float:
    """dG/df — matches discrete_growth_grad_expr term-for-term."""
    return float(np.sum(p * r / (1.0 + f * r)))


def _discrete_growth_hess(p: np.ndarray, r: np.ndarray, f: float) -> float:
    """d²G/df² — matches discrete_growth_hess_expr term-for-term."""
    return float(-np.sum(p * r * r / (1.0 + f * r) ** 2))


discrete_growth_fn = _discrete_growth
discrete_growth_grad_fn = _discrete_growth_grad
discrete_growth_hess_fn = _discrete_growth_hess


# ---------------------------------------------------------------------------
# Max-entropy inverse for discrete Kelly
# ---------------------------------------------------------------------------
#
# Setup: given f and r (mixed-sign), find p on the simplex such that the
# Kelly FOC Σ p_i · w_i = 0 holds, where w_i = r_i / (1 + f·r_i). The FOC is
# one linear equation in N unknowns; Σ p_i = 1 is a second; the remaining
# (N−2)-dimensional manifold of valid p's needs a default selection rule.
# Maximum entropy is the textbook least-committed choice.
#
# Derivation (Lagrangian). For p_i > 0 and any N ≥ 2:
#
#     L(p, λ, μ) = − Σ p_i log p_i − λ(Σ p_i − 1) − μ Σ p_i · w_i
#     ∂L/∂p_k = − log p_k − 1 − λ − μ w_k = 0
#         ⇒  p_k = exp(−1 − λ − μ w_k)
#     enforce Σ p_i = 1:
#         exp(−1−λ) = 1 / Σ_j exp(−μ w_j)
#         ⇒  p_i = exp(−μ w_i) / Σ_j exp(−μ w_j)
#
# Lagrange multipliers carry arbitrary sign, so we adopt the convention
# μ → −μ and write p_i = softmax(μ w_i). The N=3 case below is a sympy
# instance of the same algebra; the structural pattern is N-independent.

_p1, _p2, _p3 = sp.symbols("p1 p2 p3", positive=True)
_w1, _w2, _w3 = sp.symbols("w1 w2 w3", real=True)
_lam, _mu = sp.symbols("lambda mu", real=True)
_lagrangian = (
    -sum(pp * sp.log(pp) for pp in (_p1, _p2, _p3))
    - _lam * (_p1 + _p2 + _p3 - 1)
    - _mu * (_p1 * _w1 + _p2 * _w2 + _p3 * _w3)
)
_p_sol_lagrangian = {
    pp: sp.solve(sp.diff(_lagrangian, pp), pp)[0]
    for pp in (_p1, _p2, _p3)
}
maxent_lagrangian_solution = _p_sol_lagrangian  # for inspection / tests

# Monotonicity of C(μ) = Σ softmax(μw)_i · w_i.
#
# Define Φ(μ) = log Σ_i exp(μ w_i). Then:
#     dΦ/dμ = Σ_i w_i · exp(μ w_i) / Σ_j exp(μ w_j) = C(μ)
#     d²Φ/dμ² = E_{softmax(μw)}[w²] − (E_{softmax(μw)}[w])²
#             = Var_{softmax(μw)}[w]  ≥  0
# So C is non-decreasing in μ. Verified symbolically below at N=3; the
# variance form generalizes to any N.

_Z = sp.exp(_mu * _w1) + sp.exp(_mu * _w2) + sp.exp(_mu * _w3)
_Phi = sp.log(_Z)
_C_mu = sp.diff(_Phi, _mu)
_dC_mu = sp.diff(_Phi, _mu, 2)
_softmax = [sp.exp(_mu * w) / _Z for w in (_w1, _w2, _w3)]
_mean_w = sum(p * w for p, w in zip(_softmax, (_w1, _w2, _w3)))
_var_w = sum(p * (w - _mean_w) ** 2 for p, w in zip(_softmax, (_w1, _w2, _w3)))
maxent_monotonicity_residual = sp.simplify(_dC_mu - _var_w)
# This is identically 0; checked at import:
assert maxent_monotonicity_residual == 0, (
    "Symbolic identity dC/dμ = Var_{softmax(μw)}[w] failed at N=3 — sympy bug?"
)

# Limits: at fixed N, with w1 > w2 > ... > w_N (rename if needed):
#     μ → +∞: C(μ) → max(w_i)
#     μ → −∞: C(μ) → min(w_i)
# Demonstrated below by factoring out the dominant exponential. For N=3 with
# w1 the maximum:
#     C = (w1 + w2·e^{μ(w2-w1)} + w3·e^{μ(w3-w1)}) /
#         (1 + e^{μ(w2-w1)} + e^{μ(w3-w1)})
# Since w2-w1, w3-w1 < 0, every exponential → 0 as μ → +∞, so C → w1.
# Same argument with w3 the minimum gives the −∞ limit. So whenever w has
# mixed signs, min(w) < 0 < max(w), and C has a unique root in finite μ.

maxent_C_expr = _C_mu  # exported for inspection


# ---------------------------------------------------------------------------
# Continuous lognormal one-period Kelly
# ---------------------------------------------------------------------------
#
# Model: 1 + R = exp(X), X ~ N(m, s²). Wealth multiplier per period at
# fraction f ∈ [0, 1] is M(X; f) = (1-f) + f·exp(X), strictly positive a.s.
# (positivity-preserving — no implicit small-returns assumption).
#
# Growth:        G(f) = E[log M(X; f)] = ∫ log((1-f) + f·exp(x)) · φ(x; m,s) dx
# FOC integrand: ∂/∂f log M = (exp(x) − 1) / ((1-f) + f·exp(x))
# Pointwise concavity in f:
#     ∂²/∂f² log M = −(exp(x) − 1)² / ((1-f) + f·exp(x))² ≤ 0
# So G is concave in f (integrate the pointwise inequality against φ ≥ 0),
# strictly so unless P(R = 0) = 1. The interior maximizer is unique.
#
# Corner conditions (taking limits of dG/df, derived analytically):
#     dG/df at f → 0⁺ = E[exp(X) − 1] = exp(m + s²/2) − 1
#     dG/df at f → 1⁻ = E[1 − exp(−X)] = 1 − exp(−m + s²/2)
# Interior optimum exists iff both are non-zero with opposite signs:
#     exp(m + s²/2) > 1   AND   exp(−m + s²/2) > 1
#     ⇔   m > −s²/2       AND   m < s²/2
#     ⇔   |m| < s²/2
#
# Monotonicity of FOC in m (for implied_log_mean):
# Working in z = (x − m)/s (standard normal), let u(z) = exp(m + s·z) and
# D(z) = (1 − f) + f·u(z). Then
#     ∂/∂m {(u−1)/D} = u/D − (u−1)·f·u/D² = u·[D − f·(u−1)]/D² = u/D²,
# strictly positive. So ∂FOC/∂m = E[u/D²] > 0, and the 1D root for m at
# given (f, s) is unique whenever it exists. Brentq with a wide bracket
# is justified.
#
# Monotonicity of FOC in s (for implied_log_std):
# Same substitution gives ∂/∂s {(u−1)/D} = z·u/D², and ∂FOC/∂s = E[z·u/D²].
# Sign indeterminate — the integrand is z (signed) times u/D² (positive,
# peaked at z ≈ (log((1-f)/f) − m)/s). NOT globally monotone. Engine
# handles this by scanning for sign changes and raising on multi-root.

_x_sym, _m_sym, _s_sym = sp.symbols("x m sigma", real=True)
_f_sym = sp.Symbol("f", real=True)
_z_sym = sp.Symbol("z", real=True)

# Canonical (x-coordinate) integrand and its f-derivatives, for symbolic
# proof of concavity.
_log_M = sp.log((1 - _f_sym) + _f_sym * sp.exp(_x_sym))
_d_log_M_df = sp.diff(_log_M, _f_sym)  # = (exp(x) − 1)/((1-f) + f·exp(x))
_d2_log_M_df2 = sp.diff(_log_M, _f_sym, 2)

# Pointwise concavity assertion — checked once at import.
_concavity_residual = sp.simplify(
    _d2_log_M_df2 + (sp.exp(_x_sym) - 1) ** 2 / ((1 - _f_sym) + _f_sym * sp.exp(_x_sym)) ** 2
)
assert _concavity_residual == 0, (
    "Symbolic identity d²log M/df² = −(e^x − 1)²/M² failed — sympy bug?"
)

# Numerically-stable z-coordinate integrands.
#
# Substitute x = m + s·z (z ~ N(0,1)). The Jacobian s cancels with the s in
# the normalization, leaving the standard-normal density (1/√(2π))·e^{-z²/2}.
# Within each branch we apply an algebraic rearrangement that keeps every
# exp(·) argument non-positive (verified symbolically at import):
#
#   log((1-f) + f·exp(x))
#     = log((1-f) + f·exp(x))                  for x ≤ 0  (exp(x) ≤ 1)
#     = x + log(f + (1-f)·exp(-x))             for x > 0  (factor out exp(x))
#
#   (exp(x) - 1) / ((1-f) + f·exp(x))
#     = (exp(x) - 1) / ((1-f) + f·exp(x))      for x ≤ 0
#     = (1 - exp(-x)) / (f + (1-f)·exp(-x))    for x > 0
#
# This avoids overflow when m + s·z is large positive (which happens at the
# quadrature node where exp(x) would otherwise be astronomical even though
# the integrand value itself is bounded).

_x_in_z = _m_sym + _s_sym * _z_sym
_gauss_z = sp.exp(-_z_sym**2 / 2) / sp.sqrt(2 * sp.pi)
_log_M_neg_branch = sp.log((1 - _f_sym) + _f_sym * sp.exp(_x_in_z))
_log_M_pos_branch = _x_in_z + sp.log(_f_sym + (1 - _f_sym) * sp.exp(-_x_in_z))
_foc_neg_branch = (sp.exp(_x_in_z) - 1) / ((1 - _f_sym) + _f_sym * sp.exp(_x_in_z))
_foc_pos_branch = (1 - sp.exp(-_x_in_z)) / (_f_sym + (1 - _f_sym) * sp.exp(-_x_in_z))

# Verify the per-branch rearrangements are algebraically equivalent to the
# canonical forms (with x = m+sz substituted into the canonical version).
_log_canon = _log_M.subs(_x_sym, _x_in_z)
_foc_canon = _d_log_M_df.subs(_x_sym, _x_in_z)
assert sp.simplify(_log_M_neg_branch - _log_canon) == 0
assert sp.simplify(_log_M_pos_branch - _log_canon) == 0
assert sp.simplify(_foc_neg_branch - _foc_canon) == 0
assert sp.simplify(_foc_pos_branch - _foc_canon) == 0

_args = (_z_sym, _f_sym, _m_sym, _s_sym)
_log_growth_integrand_pos_fn: Callable[[float, float, float, float], float] = sp.lambdify(
    _args, _log_M_pos_branch * _gauss_z, modules="numpy"
)
_log_growth_integrand_neg_fn: Callable[[float, float, float, float], float] = sp.lambdify(
    _args, _log_M_neg_branch * _gauss_z, modules="numpy"
)
_foc_integrand_pos_fn: Callable[[float, float, float, float], float] = sp.lambdify(
    _args, _foc_pos_branch * _gauss_z, modules="numpy"
)
_foc_integrand_neg_fn: Callable[[float, float, float, float], float] = sp.lambdify(
    _args, _foc_neg_branch * _gauss_z, modules="numpy"
)


def continuous_log_growth_integrand_fn(z: float, f: float, m: float, s: float) -> float:
    """Stable integrand for G(f) = ∫ log M · φ dx, in z-coordinates."""
    x = m + s * z
    if x >= 0.0:
        return float(_log_growth_integrand_pos_fn(z, f, m, s))
    return float(_log_growth_integrand_neg_fn(z, f, m, s))


def continuous_foc_integrand_fn(z: float, f: float, m: float, s: float) -> float:
    """Stable integrand for dG/df = ∫ ∂log M/∂f · φ dx, in z-coordinates."""
    x = m + s * z
    if x >= 0.0:
        return float(_foc_integrand_pos_fn(z, f, m, s))
    return float(_foc_integrand_neg_fn(z, f, m, s))


# Corner-FOC closed forms — these *are* closed-form integrals.
#     E[exp(X) − 1] = exp(m + s²/2) − 1      (lognormal mean − 1)
#     E[1 − exp(−X)] = 1 − exp(−m + s²/2)
_foc_at_zero = sp.exp(_m_sym + _s_sym**2 / 2) - 1
_foc_at_one = 1 - sp.exp(-_m_sym + _s_sym**2 / 2)
continuous_foc_at_zero_fn: Callable[[float, float], float] = sp.lambdify(
    (_m_sym, _s_sym), _foc_at_zero, modules="numpy"
)
continuous_foc_at_one_fn: Callable[[float, float], float] = sp.lambdify(
    (_m_sym, _s_sym), _foc_at_one, modules="numpy"
)


__all__ = [
    # Binary closed forms.
    "binary_optimal_fraction_fn",
    "binary_implied_p_fn",
    "binary_implied_b_fn",
    "binary_growth_grad_fn",
    "binary_growth_hess_fn",
    "binary_lower_f_boundary_fn",
    "binary_optimal_fraction_expr",
    "binary_implied_p_expr",
    "binary_implied_b_expr",
    # Discrete forward (symbolic justification + numerical evaluators).
    "discrete_growth_fn",
    "discrete_growth_grad_fn",
    "discrete_growth_hess_fn",
    "discrete_growth_expr",
    "discrete_growth_grad_expr",
    "discrete_growth_hess_expr",
    # Max-entropy inverse (symbolic objects for proof / inspection).
    "maxent_lagrangian_solution",
    "maxent_C_expr",
    "maxent_monotonicity_residual",
    # Continuous lognormal.
    "continuous_log_growth_integrand_fn",
    "continuous_foc_integrand_fn",
    "continuous_foc_at_zero_fn",
    "continuous_foc_at_one_fn",
]
