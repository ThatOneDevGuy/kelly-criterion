"""Result types returned by query terminals."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np


class Shift(NamedTuple):
    """``(before, after, delta)`` triple from a ``.shift(...)`` call.

    Field types are homogeneous across the triple: all three are ``float`` for
    scalar terminals, all three are ``np.ndarray`` of the same shape for vector
    terminals (e.g. ``implied_probabilities``). ``from_pair`` enforces this.
    """

    before: float | np.ndarray
    after: float | np.ndarray
    delta: float | np.ndarray

    @classmethod
    def from_pair(cls, before: float | np.ndarray, after: float | np.ndarray) -> "Shift":
        """Build a Shift from the two terminal results, computing delta and
        coercing to a homogeneous (float, float, float) or (array, array, array)
        triple based on the scalar-vs-vector shape of the inputs."""
        b = np.asarray(before)
        a = np.asarray(after)
        d = a - b
        if b.ndim == 0:
            return cls(float(b), float(a), float(d))
        return cls(b, a, d)
