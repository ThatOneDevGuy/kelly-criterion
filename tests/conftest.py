"""Hypothesis strategies for property-based testing.

Every test input the suite uses is drawn from one of the strategies below.
Outputs are computed by formula (or by property — e.g. the Kelly first-order
condition for operations without a closed form), never hardcoded. Hypothesis
explores edge regions deliberately and shrinks failing examples, so when a
test breaks the smallest input that triggers it is what gets reported.

Strategy naming:
  - Plain strategies (`probabilities`, `odds`, ...) for independent inputs.
  - `@st.composite` strategies for inputs that depend on each other (e.g.
    `feasible_binary_implied_p_inputs` returns (f, b) pairs where the inverse
    is well-defined).
"""

from __future__ import annotations

import numpy as np
from hypothesis import strategies as st


# ---------- atomic strategies ---------------------------------------------


probabilities = st.floats(min_value=1e-3, max_value=1 - 1e-3)
"""A probability in (0, 1), bounded a touch off the boundaries."""

odds = st.floats(min_value=1e-2, max_value=1e2)
"""Net odds in [0.01, 100], spanning four orders of magnitude."""

fractions = st.floats(min_value=-0.99, max_value=0.99)
"""A Kelly fraction in (-1, 1)."""

log_stds = st.floats(min_value=0.1, max_value=2.0)
"""Log-volatility (σ of X = log(1+R)), away from zero."""


# ---------- composite strategies for interdependent inputs ---------------


@st.composite
def feasible_binary_implied_p_inputs(draw) -> tuple[float, float]:
    """(fraction, odds) for which `binary_implied_win_probability` returns a
    valid probability in [0, 1]. Requires f ∈ [-1/b, 1]."""
    b = draw(odds)
    f = draw(st.floats(min_value=-1.0 / b, max_value=1.0))
    return f, b


@st.composite
def feasible_binary_implied_b_inputs(draw) -> tuple[float, float]:
    """(fraction, probability) for which `binary_implied_odds` returns a
    positive odds value. Requires f < p."""
    p = draw(probabilities)
    f = draw(st.floats(min_value=-0.99, max_value=p - 1e-4))
    return f, p


@st.composite
def continuous_interior_inputs(draw) -> tuple[float, float, float]:
    """(log_mean, log_std, fraction) triples where the lognormal Kelly
    objective has an interior optimum at the given fraction *and* both
    inverse terminals are well-posed.

    Strategy: draw a signed magnitude |m| ∈ [0.01, 0.5] (bounded away from
    zero — at m=0, the inverse implied_log_std is degenerate by symmetry,
    derived in engine.py). Then draw s such that s² > 2|m| with a 10%
    buffer (so we're strictly inside the interior regime derived in
    derivations.py). Compute f from the forward Kelly; by construction
    both inverses are well-posed at this triple.
    """
    abs_m = draw(st.floats(min_value=0.01, max_value=0.5))
    sign = draw(st.sampled_from([-1.0, 1.0]))
    m = sign * abs_m
    s_min = float(np.sqrt(2.0 * abs_m)) * 1.1
    s = draw(st.floats(min_value=s_min, max_value=max(s_min + 0.1, 2.0)))
    from kelly_criterion._internal import engine as _e
    f = _e.continuous_lognormal_optimal_fraction(m, s)
    return m, s, f


def _returns_with_mixed_signs(n: int) -> st.SearchStrategy[list[float]]:
    """A length-n list of returns with at least one positive and one negative."""

    @st.composite
    def strategy(draw) -> list[float]:
        n_pos = draw(st.integers(min_value=1, max_value=n - 1))
        positives = [
            draw(st.floats(min_value=0.05, max_value=3.0)) for _ in range(n_pos)
        ]
        negatives = [
            draw(st.floats(min_value=-0.8, max_value=-0.05))
            for _ in range(n - n_pos)
        ]
        return positives + negatives

    return strategy()


def _simplex_of_size(n: int) -> st.SearchStrategy[list[float]]:
    """A length-n probability vector summing to 1 with all entries > 0."""

    @st.composite
    def strategy(draw) -> list[float]:
        raw = [draw(st.floats(min_value=0.05, max_value=1.0)) for _ in range(n)]
        total = sum(raw)
        return [x / total for x in raw]

    return strategy()


@st.composite
def discrete_forward_inputs(draw) -> tuple[list[float], list[float]]:
    """(probabilities, returns) for `discrete_optimal_fraction`. Same length,
    probabilities on the simplex, returns mixed-sign."""
    n = draw(st.integers(min_value=2, max_value=6))
    return draw(_simplex_of_size(n)), draw(_returns_with_mixed_signs(n))


@st.composite
def discrete_inverse_inputs(draw) -> tuple[list[float], float]:
    """(returns, fraction) for `discrete_implied_probabilities_maxent`. The
    fraction is drawn from the feasible band derived from the returns."""
    n = draw(st.integers(min_value=2, max_value=6))
    r = draw(_returns_with_mixed_signs(n))
    r_max, r_min = max(r), min(r)
    f_lo = -1.0 / r_max + 1e-3 if r_max > 0 else -0.99
    f_hi = -1.0 / r_min - 1e-3 if r_min < 0 else 0.99
    f = draw(st.floats(min_value=f_lo, max_value=f_hi))
    return r, f
