"""Query types — the fluent builders users chain against.

Each query is a frozen dataclass with optional fields; ``.with_<field>(...)``
returns a new instance, so the same partial query can serve as a template
across a sweep or shift:

    template = kc.binary().with_odds(2.0)
    for f in [0.1, 0.2, 0.3]:
        print(f, template.with_fraction(f).implied_win_probability())

    template.sweep(fraction=fractions).implied_win_probability()
    template.shift(from_fraction=0.20, to_fraction=0.15).implied_win_probability()
    template.grid(fraction=fs, odds=bs).implied_win_probability()

See ``/kelly`` for the surface map and per-domain feasibility rules.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field, replace

import numpy as np

from kelly_criterion._internal import engine
from kelly_criterion._internal.dispatch import _QueryMixin
from kelly_criterion._internal.helpers import required, terminal


# ---------- binary ----------


@dataclass(frozen=True)
class BinaryQuery(_QueryMixin):
    """A binary Kelly query — one bet with two outcomes (win pays ``odds``,
    loss costs the stake).

    Fields ``win_probability`` (``p``), ``odds`` (``b``), ``fraction`` (``f``)
    are linked by the Kelly identity ``f = p − (1−p)/b``; pinning any two
    determines the third in closed form. ``.with_*`` setters store values
    verbatim — validation runs at the terminal.

    See: ``/kelly`` §Binary.
    """

    win_probability: float | None = None
    odds: float | None = None
    fraction: float | None = None

    def with_win_probability(self, p: float) -> "BinaryQuery":
        return replace(self, win_probability=p)

    def with_odds(self, b: float) -> "BinaryQuery":
        return replace(self, odds=b)

    def with_fraction(self, f: float) -> "BinaryQuery":
        return replace(self, fraction=f)

    @terminal
    def optimal_fraction(self) -> float:
        """Kelly fraction at the configured ``win_probability`` and ``odds``.

        Raises:
            ValueError: required field unset; ``win_probability`` not in
                ``[0, 1]``; ``odds`` not positive.
        """
        p = required(self.win_probability, "optimal_fraction", "win_probability")
        b = required(self.odds, "optimal_fraction", "odds")
        return engine.binary_optimal_fraction(p, b)

    @terminal
    def implied_win_probability(self) -> float:
        """Win probability implied by the configured ``fraction`` and ``odds``.

        Raises:
            ValueError: required field unset; ``odds`` not positive;
                ``fraction`` outside the feasible band ``[−1/odds, 1]``
                (the implied ``p`` would fall outside ``[0, 1]``).
        """
        f = required(self.fraction, "implied_win_probability", "fraction")
        b = required(self.odds, "implied_win_probability", "odds")
        return engine.binary_implied_win_probability(f, b)

    @terminal
    def implied_odds(self) -> float:
        """Net odds implied by the configured ``fraction`` and ``win_probability``.

        Raises:
            ValueError: required field unset; ``win_probability`` not in
                ``[0, 1]``; ``win_probability ≤ fraction`` (the implied bet
                would require shorting).
        """
        f = required(self.fraction, "implied_odds", "fraction")
        p = required(self.win_probability, "implied_odds", "win_probability")
        return engine.binary_implied_odds(f, p)


# ---------- discrete ----------


@dataclass(frozen=True)
class DiscreteQuery(_QueryMixin):
    """A multi-outcome Kelly query — N possible returns with N probabilities.

    Probabilities and returns are independently optional, so an inverse query
    that knows only the returns can be expressed without dummy probabilities.
    ``.with_*`` setters store values verbatim; validation runs at the terminal.

    See: ``/kelly`` §Discrete.
    """

    returns: tuple[float, ...] = field(default_factory=tuple)
    probabilities: tuple[float, ...] = field(default_factory=tuple)
    fraction: float | None = None

    def with_returns(self, returns: Sequence[float] | np.ndarray) -> "DiscreteQuery":
        return replace(self, returns=tuple(float(r) for r in returns))

    def with_probabilities(
        self, probabilities: Sequence[float] | np.ndarray
    ) -> "DiscreteQuery":
        return replace(self, probabilities=tuple(float(p) for p in probabilities))

    def with_fraction(self, f: float) -> "DiscreteQuery":
        return replace(self, fraction=f)

    @terminal
    def optimal_fraction(self) -> float:
        """Kelly fraction at the configured ``probabilities`` and ``returns``.

        Computed numerically (no closed form for ``N > 2``); the symbolic
        Hessian guarantees a unique interior maximum on the feasible band.

        Raises:
            ValueError: ``returns`` or ``probabilities`` unset or unequal
                lengths; probabilities don't sum to 1 or have a negative
                entry; returns all share a sign (Kelly fraction unbounded).
        """
        if not self.returns or not self.probabilities:
            raise ValueError("optimal_fraction() requires probabilities and returns")
        if len(self.returns) != len(self.probabilities):
            raise ValueError("probabilities and returns must be the same length")
        return engine.discrete_optimal_fraction(self.probabilities, self.returns)

    @terminal
    def implied_probabilities(self) -> np.ndarray:
        """Maximum-entropy probability vector consistent with ``fraction``
        being Kelly-optimal for the configured ``returns``.

        The inverse problem is underdetermined for ``N > 2``; maximum entropy
        is the least-committed selection rule on the ``(N−2)``-dimensional
        solution manifold.

        Returns:
            Length-N ndarray on the simplex (entries strictly positive,
            summing to 1).

        Raises:
            ValueError: ``returns`` or ``fraction`` unset;
                ``1 + fraction · r_i ≤ 0`` for some ``i``; every outcome's
                marginal contribution shares a sign (no probability vector
                can zero the Kelly first-order condition).
        """
        if not self.returns:
            raise ValueError("implied_probabilities() requires returns")
        if self.fraction is None:
            raise ValueError("implied_probabilities() requires fraction")
        return engine.discrete_implied_probabilities_maxent(self.returns, self.fraction)


# ---------- continuous ----------


@dataclass(frozen=True)
class ContinuousQuery(_QueryMixin):
    """Continuous-return Kelly under one-period lognormal returns.

    Model: ``1 + R = exp(X)`` with ``X ~ Normal(log_mean, log_std²)``. The
    wealth multiplier is strictly positive on ``fraction ∈ [0, 1]`` — no
    small-returns approximation. The Kelly objective ``E[log(1 + f·R)]``
    has no closed form; terminals integrate it numerically.

    ``.with_*`` setters store values verbatim; validation runs at the terminal.

    See: ``/kelly`` §Continuous for the interior-vs-corner regime and the
    feasibility rules on the inverse terminals.
    """

    log_mean: float | None = None
    log_std: float | None = None
    fraction: float | None = None

    def with_log_mean(self, log_mean: float) -> "ContinuousQuery":
        return replace(self, log_mean=log_mean)

    def with_log_std(self, log_std: float) -> "ContinuousQuery":
        return replace(self, log_std=log_std)

    def with_fraction(self, f: float) -> "ContinuousQuery":
        return replace(self, fraction=f)

    @terminal
    def optimal_fraction(self) -> float:
        """Kelly fraction at the configured ``log_mean`` and ``log_std``.

        Returns a corner value (``0`` or ``1``) when ``|log_mean| ≥ log_std²/2``
        (asset is unprofitable or dominant), and an interior value in
        ``(0, 1)`` otherwise.

        Raises:
            ValueError: required field unset; ``log_std`` not positive.
        """
        m = required(self.log_mean, "optimal_fraction", "log_mean")
        s = required(self.log_std, "optimal_fraction", "log_std")
        return engine.continuous_lognormal_optimal_fraction(m, s)

    @terminal
    def implied_log_mean(self) -> float:
        """Log-mean ``m`` such that ``fraction`` is Kelly-optimal at the
        configured ``log_std``.

        The Kelly FOC is strictly increasing in ``m`` (symbolic), so the
        inverse is unique whenever ``fraction ∈ (0, 1)``.

        Raises:
            ValueError: required field unset; ``log_std`` not positive;
                ``fraction`` not in ``(0, 1)``.
        """
        f = required(self.fraction, "implied_log_mean", "fraction")
        s = required(self.log_std, "implied_log_mean", "log_std")
        return engine.continuous_lognormal_implied_log_mean(f, s)

    @terminal
    def implied_log_std(self) -> float:
        """Log-volatility ``s`` such that ``fraction`` is Kelly-optimal at
        the configured ``log_mean``.

        Searched numerically over ``[1e-3, 1e2]``; raises on no-root and on
        multi-root (the Kelly FOC is not globally monotone in ``s``).

        Raises:
            ValueError: required field unset; ``fraction`` not in ``(0, 1)``;
                ``log_mean = 0`` (every ``s`` gives ``fraction = 0.5`` —
                degenerate); ``sign(fraction − 0.5) ≠ sign(log_mean)``
                (Kelly fraction lies on the same side of ``0.5`` as
                ``log_mean``); no root or multiple roots in the search range.
        """
        f = required(self.fraction, "implied_log_std", "fraction")
        m = required(self.log_mean, "implied_log_std", "log_mean")
        return engine.continuous_lognormal_implied_log_std(f, m)
