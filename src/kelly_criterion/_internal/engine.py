"""Pure Kelly math. Dispatch targets only; no fluent API lives here.

All derivations and concavity / monotonicity / limit arguments live in
``derivations.py``; this module imports their lambdified callables and
layers input validation, feasibility messaging, and (where the
mathematical solution is numerical) scipy machinery on top. Each numerical
step here is justified by a symbolic statement made in derivations.py;
see the section headers for cross-references.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq

from kelly_criterion._internal import derivations as d


# ---------- numerical tolerances --------------------------------------------
#
# Each tolerance below is paired with the symbolic argument that justifies it.

# Probability simplex tolerance for input validation.
_PROB_SUM_TOL = 1e-9

# Feasibility-band buffer for the discrete forward root-finder.
# Justification: derivations.py shows dG/df → +∞ at f = -1/r_max⁺ and
# dG/df → -∞ at f = -1/r_min⁻, so the FOC root is strictly interior.
# The buffer keeps brentq from sampling the singular endpoints.
_FEASIBILITY_EPS = 1e-9

# Treat |C(0)| below this as exactly 0 (μ = 0 root, uniform p).
# Justification: this is brentq's expected precision on a well-bracketed
# continuous root with xtol set below.
_MAXENT_C0_TOL = 1e-12

# brentq tolerance.
_BRENTQ_XTOL = 1e-14

# Hard cap on bracket-doubling iterations for the max-entropy μ search.
# Symbolic argument (in derivations.py) shows the root is always finite
# when w has mixed signs; exceeding this cap means something has broken.
_MAXENT_BRACKET_LIMIT = 1e9

# Tolerances for scipy.integrate.quad in the continuous lognormal case.
# Quad refines adaptively until abserr ≤ max(epsabs, epsrel · |value|); we
# post-check the same combined criterion below, multiplied by a safety
# margin, to catch the rare cases where quad warns but doesn't raise.
# epsrel=5e-10 is the tightest setting that avoids roundoff warnings on the
# near-boundary integrands (large s near f ∈ {0, 1}); still 9-digit relative
# precision, well beyond what brentq's outer search needs.
_QUAD_EPSABS = 1e-12
_QUAD_EPSREL = 5e-10
_QUAD_SAFETY = 100.0

# Buffer keeping f away from the {0, 1} boundary in continuous lognormal
# brentq searches. Justification: derivations.py shows dG/df is continuous
# on (0, 1) with the closed-form corner values evaluated separately, so
# brentq on (eps, 1 - eps) is sufficient when the corner check rules out
# corner optima.
_F_EPS = 1e-9


# ---------- binary ----------
#
# Convention: a unit stake wins `odds` (net) with probability p, and loses 1
# with probability 1 - p. Kelly fraction f maximizes E[log(1 + f * R)].
#
# All three variables are linked by one equation, so fixing any two pins the
# third. Sympy solves the FOC dG/df = 0 for each of f, p, b in turn; see
# derivations.binary_*_expr for the symbolic closed forms.


def binary_optimal_fraction(win_probability: float, odds: float) -> float:
    _check_probability(win_probability, "win_probability")
    _check_positive(odds, "odds")
    return float(d.binary_optimal_fraction_fn(win_probability, odds))


def binary_implied_win_probability(fraction: float, odds: float) -> float:
    _check_positive(odds, "odds")
    p = float(d.binary_implied_p_fn(fraction, odds))
    if not 0.0 <= p <= 1.0:
        lower = float(d.binary_lower_f_boundary_fn(odds))
        raise ValueError(
            f"No probability in [0, 1] implies fraction={fraction} at odds={odds}; "
            f"closed-form gives p={p}, outside the valid range. The feasible "
            f"fraction band for these odds is [-1/odds, 1] = [{lower:.6g}, 1]."
        )
    return p


def binary_implied_odds(fraction: float, win_probability: float) -> float:
    _check_probability(win_probability, "win_probability")
    if win_probability <= fraction:
        raise ValueError(
            "No positive odds justify staking this fraction at this win "
            f"probability ({win_probability=}, {fraction=}); the implied "
            "Kelly bet would require shorting."
        )
    return float(d.binary_implied_b_fn(fraction, win_probability))


# ---------- discrete forward ----------
#
# Maximize G(f) = Σ p_i · log(1 + f·r_i). No closed form for general N.
# derivations.py shows:
#   • d²G/df² < 0 on the open feasible region (strict concavity),
#   • dG/df → +∞ as f → -1/r_max⁺ and dG/df → -∞ as f → -1/r_min⁻.
# Together these force a unique interior root of dG/df = 0, and they
# bracket it. So we use brentq on the symbolic gradient — high precision
# by construction, no post-hoc convergence check needed.


def discrete_optimal_fraction(
    probabilities: Sequence[float],
    returns: Sequence[float],
) -> float:
    p = np.asarray(probabilities, dtype=float)
    r = np.asarray(returns, dtype=float)
    if p.shape != r.shape:
        raise ValueError("probabilities and returns must be the same length")
    if not np.isclose(p.sum(), 1.0, atol=_PROB_SUM_TOL):
        raise ValueError(f"probabilities must sum to 1 (got {p.sum()})")
    if np.any(p < 0):
        raise ValueError("probabilities must be non-negative")

    rmax = float(np.max(r))
    rmin = float(np.min(r))
    # Feasibility band from sp.solve(1 + f·r = 0, f) for each i.
    # All-same-sign returns leave the band one-sided unbounded; Kelly is
    # then degenerate (a free lunch in one direction). Surface that
    # rather than silently capping with a (-1, 1) leverage box, which is a
    # domain choice not derivable from Kelly math.
    if rmax <= 0 or rmin >= 0:
        raise ValueError(
            f"discrete_optimal_fraction requires mixed-sign returns; "
            f"got returns spanning [{rmin}, {rmax}], all same sign. "
            "Kelly fraction is unbounded in this regime."
        )
    lo = -1.0 / rmax + _FEASIBILITY_EPS
    hi = -1.0 / rmin - _FEASIBILITY_EPS
    if lo >= hi:
        raise ValueError("No feasible Kelly fraction for these outcomes")

    def gradient(f: float) -> float:
        return d.discrete_growth_grad_fn(p, r, f)

    raw = brentq(gradient, lo, hi, xtol=_BRENTQ_XTOL)
    if not isinstance(raw, float):
        raise TypeError(f"brentq returned unexpected {type(raw).__name__}; expected float")
    return raw


# ---------- discrete max-entropy inverse ----------
#
# Given (returns, fraction), the FOC Σ p_i · w_i = 0 with w_i = r_i / (1 + f·r_i)
# is one linear constraint on the simplex {p ≥ 0, Σp = 1}. We pick the
# maximum-entropy solution (Lagrangian derivation in derivations.py),
# which has the softmax form p_i = exp(μ·w_i)/Σ exp(μ·w_j). The remaining
# 1D problem — find μ such that Σ softmax(μw)_i · w_i = 0 — is solved
# numerically with brentq, justified by the symbolic monotonicity and
# limit arguments derived alongside.


def discrete_implied_probabilities_maxent(
    returns: Sequence[float],
    fraction: float,
) -> np.ndarray:
    r = np.asarray(returns, dtype=float)
    if r.size == 0:
        raise ValueError("returns must be non-empty")

    denom = 1.0 + fraction * r
    if np.any(denom <= 0):
        raise ValueError(
            f"fraction={fraction} drives the wealth multiplier non-positive for "
            f"at least one outcome (returns={r.tolist()})"
        )
    w = r / denom

    # Symbolic fact: for any p on the simplex with all w_i sharing a sign,
    # Σ p_i · w_i carries the same sign and is never zero. So this case
    # has no maxent solution.
    if np.all(w > 0) or np.all(w < 0):
        raise ValueError(
            f"No probability vector makes fraction={fraction} Kelly-optimal for "
            f"returns={r.tolist()}: every outcome's marginal contribution shares "
            "the same sign, so Σ p_i · w_i cannot be zero."
        )

    def constraint(mu: float) -> float:
        x = mu * w
        x -= np.max(x)
        e = np.exp(x)
        return float(np.sum(w * e) / np.sum(e))

    # Derivations.py: C(0) = mean(w). If that's already ~0, μ = 0 is the
    # root and softmax(0·w) is uniform.
    c0 = constraint(0.0)
    if abs(c0) < _MAXENT_C0_TOL:
        return np.full_like(r, 1.0 / r.size)

    # C is monotone non-decreasing in μ (variance form, derived
    # symbolically). C(μ → -∞) → min(w) < 0 and C(μ → +∞) → max(w) > 0
    # (mixed-sign w was guaranteed above). So the sign of C(0) forces the
    # root's side:
    if c0 > 0:
        # root at μ < 0
        lo, hi = -1.0, 0.0
        while constraint(lo) > 0:
            lo *= 2.0
            if lo < -_MAXENT_BRACKET_LIMIT:
                raise RuntimeError(
                    "Max-entropy bracket search exceeded magnitude limit on "
                    "the negative side; the symbolic monotonicity/limit "
                    "argument says this should not happen."
                )
    else:
        # root at μ > 0
        lo, hi = 0.0, 1.0
        while constraint(hi) < 0:
            hi *= 2.0
            if hi > _MAXENT_BRACKET_LIMIT:
                raise RuntimeError(
                    "Max-entropy bracket search exceeded magnitude limit on "
                    "the positive side; the symbolic monotonicity/limit "
                    "argument says this should not happen."
                )

    raw = brentq(constraint, lo, hi, xtol=_BRENTQ_XTOL)
    if not isinstance(raw, float):
        raise TypeError(f"brentq returned unexpected {type(raw).__name__}; expected float")
    mu = raw
    x = mu * w
    x -= np.max(x)
    e = np.exp(x)
    return e / np.sum(e)


# ---------- continuous lognormal one-period ----------
#
# Returns model: 1 + R = exp(X), X ~ Normal(m, s²). The wealth multiplier
# M(X; f) = (1-f) + f·exp(X) is strictly positive for any f ∈ [0, 1] —
# no implicit small-returns assumption. derivations.py shows G(f) is
# concave in f (pointwise d²log M/df² ≤ 0), and derives:
#
#   dG/df at f → 0⁺ = exp(m + s²/2) − 1            (lognormal_mean − 1)
#   dG/df at f → 1⁻ = 1 − exp(−m + s²/2)
#
# Interior optimum exists iff the two have opposite signs (i.e. |m| < s²/2);
# else the optimum is at f = 0 (asset is unprofitable) or f = 1 (asset is
# so favorable it pays to hold all of it).


def _quad_or_raise(integrand, *args, label: str) -> float:
    value, abserr = quad(
        integrand, -np.inf, np.inf, args=args,
        epsabs=_QUAD_EPSABS, epsrel=_QUAD_EPSREL,
    )
    tolerance = max(_QUAD_EPSABS, _QUAD_EPSREL * abs(value)) * _QUAD_SAFETY
    if abserr > tolerance:
        raise RuntimeError(
            f"{label}: scipy.integrate.quad returned error estimate {abserr:g}, "
            f"exceeding combined tolerance {tolerance:g}."
        )
    return float(value)


def _continuous_foc(f: float, m: float, s: float) -> float:
    return _quad_or_raise(
        d.continuous_foc_integrand_fn, f, m, s,
        label=f"continuous FOC integral (f={f}, m={m}, s={s})",
    )


def continuous_lognormal_optimal_fraction(log_mean: float, log_std: float) -> float:
    _check_positive(log_std, "log_std")
    foc_at_zero = float(d.continuous_foc_at_zero_fn(log_mean, log_std))
    foc_at_one = float(d.continuous_foc_at_one_fn(log_mean, log_std))
    if foc_at_zero <= 0.0:
        return 0.0
    if foc_at_one >= 0.0:
        return 1.0
    raw = brentq(_continuous_foc, _F_EPS, 1.0 - _F_EPS,
                 args=(log_mean, log_std), xtol=_BRENTQ_XTOL)
    if not isinstance(raw, float):
        raise TypeError(f"brentq returned unexpected {type(raw).__name__}; expected float")
    return raw


def continuous_lognormal_implied_log_mean(fraction: float, log_std: float) -> float:
    if not 0.0 < fraction < 1.0:
        raise ValueError(
            f"continuous_lognormal_implied_log_mean requires fraction ∈ (0, 1); "
            f"got fraction={fraction}. (The lognormal Kelly objective is only "
            "well-defined on this interval.)"
        )
    _check_positive(log_std, "log_std")

    # Symbolic fact (derivations.py): ∂FOC/∂m = E[exp(X)/M²] > 0, so the FOC
    # is strictly increasing in m. Limits: -1/(1-f) at m → -∞ and 1/f at
    # m → +∞. So a unique root exists; we just need a bracket.
    def foc_at(m: float) -> float:
        return _continuous_foc(fraction, m, log_std)

    m_lo, m_hi = -1.0, 1.0
    while foc_at(m_lo) > 0.0:
        m_lo *= 2.0
        if m_lo < -_MAXENT_BRACKET_LIMIT:
            raise RuntimeError(
                "implied_log_mean: bracket search exceeded magnitude limit "
                "on the negative side; the symbolic monotonicity/limit "
                "argument says this should not happen."
            )
    while foc_at(m_hi) < 0.0:
        m_hi *= 2.0
        if m_hi > _MAXENT_BRACKET_LIMIT:
            raise RuntimeError(
                "implied_log_mean: bracket search exceeded magnitude limit "
                "on the positive side; the symbolic monotonicity/limit "
                "argument says this should not happen."
            )
    raw = brentq(foc_at, m_lo, m_hi, xtol=_BRENTQ_XTOL)
    if not isinstance(raw, float):
        raise TypeError(f"brentq returned unexpected {type(raw).__name__}; expected float")
    return raw


def continuous_lognormal_implied_log_std(fraction: float, log_mean: float) -> float:
    if not 0.0 < fraction < 1.0:
        raise ValueError(
            f"continuous_lognormal_implied_log_std requires fraction ∈ (0, 1); "
            f"got fraction={fraction}. (The lognormal Kelly objective is only "
            "well-defined on this interval.)"
        )

    # The forward Kelly fraction satisfies sign(f − 0.5) = sign(log_mean):
    # by symmetry of the FOC integrand around f = 0.5 when log_mean = 0, and
    # by monotonicity of the FOC in log_mean (∂FOC/∂m = E[exp(X)/M²] > 0,
    # derived in derivations.py) elsewhere. So:
    #   log_mean = 0: f* = 0.5 for any s. Inverse is degenerate.
    #   log_mean > 0 with fraction ≤ 0.5: f* > 0.5 always, no s gives f ≤ 0.5.
    #   log_mean < 0 with fraction ≥ 0.5: symmetric, no s gives f ≥ 0.5.
    if log_mean == 0.0:
        raise ValueError(
            "continuous_lognormal_implied_log_std: log_mean=0 makes f*=0.5 "
            "for every log_std, so the inverse is degenerate (any log_std "
            "is consistent with fraction=0.5; no log_std is consistent with "
            "any other fraction)."
        )
    if (log_mean > 0.0 and fraction <= 0.5) or (log_mean < 0.0 and fraction >= 0.5):
        raise ValueError(
            f"continuous_lognormal_implied_log_std: no log_std satisfies the "
            f"Kelly FOC for fraction={fraction}, log_mean={log_mean}. The "
            f"Kelly fraction lies on the same side of 0.5 as sign(log_mean); "
            f"the given fraction is on the other side."
        )

    # Symbolic fact (derivations.py): ∂FOC/∂s is a *signed* integral whose
    # sign depends on where the integrand's peak sits relative to z = 0; not
    # globally monotone in s. So we scan a coarse logarithmic grid of s
    # values, then take the unique sign change. Raise on no-root and on
    # multi-root rather than silently picking one.
    def foc_at(s: float) -> float:
        return _continuous_foc(fraction, log_mean, s)

    # The interior-optimum regime requires s² > 2|m|. Outside, no s makes
    # this fraction Kelly-optimal. We sample s ∈ [1e-3, 1e2] on a log grid.
    grid = np.geomspace(1e-3, 1e2, 64)
    vals = np.array([foc_at(float(s)) for s in grid])
    signs = np.sign(vals)
    # Find indices where the sign changes between consecutive samples.
    sign_changes = np.where(np.diff(signs) != 0)[0]
    if sign_changes.size == 0:
        raise ValueError(
            f"continuous_lognormal_implied_log_std: no log_std in [1e-3, 1e2] "
            f"satisfies the Kelly FOC for fraction={fraction}, log_mean={log_mean}. "
            "Either no solution exists in this regime, or it lies outside the "
            "scanned range."
        )
    if sign_changes.size > 1:
        raise ValueError(
            f"continuous_lognormal_implied_log_std: multiple log_std values "
            f"satisfy the Kelly FOC for fraction={fraction}, log_mean={log_mean} "
            f"({sign_changes.size} sign changes detected on the log-spaced grid). "
            "The inverse is ambiguous in this regime; specify additional "
            "constraints or solve the forward problem from candidate (m, s) pairs."
        )
    idx = int(sign_changes[0])
    raw = brentq(foc_at, float(grid[idx]), float(grid[idx + 1]), xtol=_BRENTQ_XTOL)
    if not isinstance(raw, float):
        raise TypeError(f"brentq returned unexpected {type(raw).__name__}; expected float")
    return raw


# ---------- helpers ----------


def _check_probability(p: float, name: str) -> None:
    if not 0.0 <= p <= 1.0:
        raise ValueError(f"{name} must be in [0, 1] (got {p})")


def _check_positive(x: float, name: str) -> None:
    if x <= 0:
        raise ValueError(f"{name} must be positive (got {x})")
