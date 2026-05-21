"""Engine math for discrete multi-outcome Kelly: forward + max-entropy inverse.

No closed form at general N. The prime basis is each operation's defining
property — the Kelly first-order condition — verified at the returned value.
Gluing: N=2 must agree with binary closed forms.
"""

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from kelly_criterion._internal import engine
from tests.conftest import (
    discrete_forward_inputs,
    discrete_inverse_inputs,
    feasible_binary_implied_p_inputs,
    odds,
    probabilities,
)


def _kelly_foc(p: np.ndarray, r: np.ndarray, f: float) -> float:
    return float(np.sum(p * r / (1.0 + f * r)))


@given(inputs=discrete_forward_inputs())
def test_optimal_fraction_satisfies_kelly_foc(inputs):
    p, r = inputs
    f = engine.discrete_optimal_fraction(p, r)
    foc = _kelly_foc(np.asarray(p), np.asarray(r), f)
    assert foc == pytest.approx(0.0, abs=1e-5), (
        f"FOC violated: foc={foc}, f={f}, p={p}, r={r}"
    )


@given(inputs=discrete_inverse_inputs())
def test_implied_probabilities_lies_on_simplex(inputs):
    r, f = inputs
    p = engine.discrete_implied_probabilities_maxent(r, f)
    assert p.sum() == pytest.approx(1.0), f"p sums to {p.sum()}, not 1: {p}"
    assert np.all(p > 0), f"p has non-positive entries: {p}"


@given(inputs=discrete_inverse_inputs())
def test_implied_probabilities_satisfies_kelly_foc(inputs):
    r, f = inputs
    p = engine.discrete_implied_probabilities_maxent(r, f)
    foc = _kelly_foc(p, np.asarray(r), f)
    assert foc == pytest.approx(0.0, abs=1e-8), (
        f"FOC violated: foc={foc}, f={f}, r={r}, p={p.tolist()}"
    )


@given(
    n=st.integers(min_value=2, max_value=5),
    f=st.floats(min_value=0.01, max_value=0.1),
    data=st.data(),
)
def test_implied_probabilities_rejects_when_all_returns_share_sign(n, f, data):
    r = [data.draw(st.floats(min_value=0.1, max_value=3.0)) for _ in range(n)]
    with pytest.raises(ValueError, match="shares|same sign"):
        engine.discrete_implied_probabilities_maxent(r, f)


# ---- gluing: N=2 discrete must agree with binary ----


@given(p=probabilities, b=odds)
def test_two_outcome_forward_matches_binary(p, b):
    f_binary = engine.binary_optimal_fraction(p, b)
    f_discrete = engine.discrete_optimal_fraction([p, 1.0 - p], [b, -1.0])
    assert f_discrete == pytest.approx(f_binary, abs=1e-4)


@given(inputs=feasible_binary_implied_p_inputs())
def test_two_outcome_inverse_matches_binary(inputs):
    f, b = inputs
    p_binary = engine.binary_implied_win_probability(f, b)
    # Skip degenerate p=0 or p=1 — implied_probabilities_maxent requires p > 0
    # (the FOC-feasibility check rejects edge cases at exact boundary).
    if not (0.05 < p_binary < 0.95):
        return
    probs = engine.discrete_implied_probabilities_maxent([b, -1.0], f)
    assert probs[0] == pytest.approx(p_binary, abs=1e-5)
    assert probs[1] == pytest.approx(1.0 - p_binary, abs=1e-5)
