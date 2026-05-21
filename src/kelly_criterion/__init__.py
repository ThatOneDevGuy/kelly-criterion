"""Forward and inverse Kelly queries via a fluent builder.

Authoring surface: the three factories below, the query types they return,
and the ``Shift`` result type. Anything under ``kelly_criterion._internal``
is implementation detail and may change without notice.

See ``/kelly`` for the mental model, the builder lifecycle, and per-domain
feasibility rules.
"""

from kelly_criterion.queries import BinaryQuery, ContinuousQuery, DiscreteQuery
from kelly_criterion.results import Shift


def binary() -> BinaryQuery:
    """Start a binary (win-or-lose) Kelly query."""
    return BinaryQuery()


def discrete() -> DiscreteQuery:
    """Start a discrete multi-outcome Kelly query."""
    return DiscreteQuery()


def continuous() -> ContinuousQuery:
    """Start a continuous-return Kelly query (one-period lognormal model)."""
    return ContinuousQuery()


__all__ = [
    "binary",
    "discrete",
    "continuous",
    "BinaryQuery",
    "DiscreteQuery",
    "ContinuousQuery",
    "Shift",
]
