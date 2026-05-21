"""Dispatch machinery: the `_QueryMixin` and the `_Shift` / `_Sweep` / `_Grid`
wrapper classes returned by `.shift()`, `.sweep()`, and `.grid()`.

Nothing here is part of the public API. Query classes inherit `_QueryMixin`
to pick up the higher-level idioms; the three wrapper classes are returned
from those methods and dispatch terminal calls back to copies of the base
query with different field values.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np

from kelly_criterion._internal.helpers import is_terminal
from kelly_criterion.results import Shift

if TYPE_CHECKING:
    from dataclasses import Field


# ---------- shared mixin ---------------------------------------------------


class _QueryMixin:
    """Adds the ``.shift``, ``.sweep``, ``.grid``, and ``.is_feasible`` methods
    to every public query type.

    The mixin only makes sense on a ``@dataclass(frozen=True)`` query — the
    ``TYPE_CHECKING`` declaration below tells pyright that subclasses carry
    ``__dataclass_fields__`` without affecting runtime.
    """

    if TYPE_CHECKING:
        __dataclass_fields__: ClassVar[dict[str, "Field[Any]"]]

    def shift(self, **kwargs: Any) -> "_Shift":
        """Build a hypothetical shift of one field, for downstream terminal dispatch.

        Call with exactly one ``from_<field>=`` and one matching ``to_<field>=``,
        e.g. ``q.shift(from_fraction=0.20, to_fraction=0.15)``. The returned
        wrapper, when a terminal is invoked on it, runs that terminal at both
        endpoints and packages the results into a ``Shift``.

        Raises:
            ValueError: wrong kwarg count, missing ``from_``/``to_``, or
                axis names don't match.
            TypeError: the named field doesn't exist on this query type.

        See: ``/kelly`` §Builder lifecycle.
        """
        if len(kwargs) != 2:
            raise ValueError(
                "shift() takes exactly two kwargs: from_<field>= and to_<field>="
            )
        from_kw = next((k for k in kwargs if k.startswith("from_")), None)
        to_kw = next((k for k in kwargs if k.startswith("to_")), None)
        if from_kw is None or to_kw is None:
            raise ValueError(
                "shift() requires one from_<field>= and one to_<field>= kwarg"
            )
        axis = from_kw[len("from_"):]
        if to_kw[len("to_"):] != axis:
            raise ValueError(
                f"shift() axes must match: got {from_kw} and {to_kw}"
            )
        if axis not in self.__dataclass_fields__:
            raise TypeError(
                f"{type(self).__name__} has no '{axis}' field to shift over"
            )
        return _Shift(self, axis, kwargs[from_kw], kwargs[to_kw])

    def sweep(self, **axes: Any) -> "_Sweep":
        """Zip-sweep across one or more 1-D axes (all the same length).

        A terminal called on the returned wrapper produces a 1-D ndarray
        whose length matches the axes'. Each axis overrides any prior
        ``.with_<axis>(...)`` on this query.

        Raises:
            ValueError: no axes given; an axis is not 1-D; axes have
                differing lengths.

        See: ``/kelly`` §Builder lifecycle.
        """
        if not axes:
            raise ValueError("sweep() requires at least one axis kwarg")
        normalized: dict[str, np.ndarray] = {}
        length: int | None = None
        for name, values in axes.items():
            arr = np.asarray(values)
            if arr.ndim != 1:
                raise ValueError(f"sweep axis '{name}' must be 1-D")
            if length is None:
                length = arr.size
            elif arr.size != length:
                raise ValueError(
                    f"sweep axes must share length; got {length} and {arr.size} for '{name}'"
                )
            normalized[name] = arr
        return _Sweep(self, normalized)

    def grid(self, **axes: Any) -> "_Grid":
        """Cartesian-product sweep across one or more 1-D axes.

        A terminal called on the returned wrapper produces an N-D ndarray
        whose shape is ``(len(axis_1), len(axis_2), ...)``, indexed in kwarg
        insertion order. A single-axis grid produces a 1-D array equivalent
        to ``.sweep`` on that axis. Each axis overrides any prior
        ``.with_<axis>(...)`` on this query.

        Raises:
            ValueError: no axes given; an axis is not 1-D.

        See: ``/kelly`` §Builder lifecycle.
        """
        if not axes:
            raise ValueError("grid() requires at least one axis kwarg")
        normalized: dict[str, np.ndarray] = {}
        for name, values in axes.items():
            arr = np.asarray(values)
            if arr.ndim != 1:
                raise ValueError(f"grid axis '{name}' must be 1-D")
            normalized[name] = arr
        return _Grid(self, normalized)

    def is_feasible(self, terminal_name: str) -> bool:
        """Whether the named terminal can be computed on this query without
        raising ``ValueError``.

        Invokes the terminal under a ``ValueError`` guard; other exceptions
        propagate (they indicate bugs, not infeasibility). Costs as much as
        calling the terminal — meant for analysis flows, not as a cheap probe.

        Raises:
            ValueError: ``terminal_name`` is not a ``@terminal`` method on
                this query type.
        """
        method = getattr(type(self), terminal_name, None)
        if not is_terminal(method):
            raise ValueError(
                f"'{terminal_name}' is not a @terminal method on {type(self).__name__}"
            )
        try:
            method(self)
        except ValueError:
            return False
        return True


# ---------- shift wrapper --------------------------------------------------


class _Shift:
    """Runs the same inverse terminal at two field values and reports the delta."""

    def __init__(self, base: Any, axis: str, from_value: Any, to_value: Any) -> None:
        self._base = base
        self._axis = axis
        self._from_value = from_value
        self._to_value = to_value

    def _query_at(self, value: Any) -> Any:
        return replace(self._base, **{self._axis: value})

    def __repr__(self) -> str:
        return (
            f"_Shift({type(self._base).__name__}, "
            f"{self._axis}: {self._from_value} -> {self._to_value})"
        )

    def __getattr__(self, name: str) -> Callable[[], Shift]:
        if name.startswith("_"):
            raise AttributeError(name)
        method = getattr(type(self._base), name, None)
        if not is_terminal(method):
            raise AttributeError(
                f"{type(self).__name__} can only dispatch @terminal methods on "
                f"{type(self._base).__name__}; '{name}' is not one"
            )

        def shifted() -> Shift:
            before = getattr(self._query_at(self._from_value), name)()
            after = getattr(self._query_at(self._to_value), name)()
            return Shift.from_pair(before, after)

        shifted.__name__ = name
        return shifted


# ---------- sweep wrapper --------------------------------------------------


class _Sweep:
    """Vectorizes terminal calls over one or more 1-D input arrays (zipped)."""

    def __init__(self, base: Any, axes: dict[str, np.ndarray]) -> None:
        self._base = base
        self._axes = axes
        self._length = len(next(iter(axes.values())))

    @property
    def values(self) -> dict[str, np.ndarray]:
        return dict(self._axes)

    def __len__(self) -> int:
        return self._length

    def _query_at(self, i: int) -> Any:
        return replace(self._base, **{name: vals[i] for name, vals in self._axes.items()})

    def __repr__(self) -> str:
        axes = ", ".join(f"{k}[{len(v)}]" for k, v in self._axes.items())
        return f"_Sweep({type(self._base).__name__}, {axes})"

    def __getattr__(self, name: str) -> Callable[[], np.ndarray]:
        if name.startswith("_"):
            raise AttributeError(name)
        method = getattr(type(self._base), name, None)
        if not is_terminal(method):
            raise AttributeError(
                f"{type(self).__name__} can only dispatch @terminal methods on "
                f"{type(self._base).__name__}; '{name}' is not one"
            )

        def vectorized() -> np.ndarray:
            results = [getattr(self._query_at(i), name)() for i in range(self._length)]
            return np.asarray(results)

        vectorized.__name__ = name
        return vectorized


# ---------- grid wrapper ---------------------------------------------------


class _Grid:
    """Vectorizes terminal calls over a Cartesian product of axis values.

    For a grid with axes (a: N values, b: M values), a scalar terminal returns
    an array of shape (N, M); a vector-valued terminal of length K returns
    shape (N, M, K). Axis order follows kwarg insertion order.
    """

    def __init__(self, base: Any, axes: dict[str, np.ndarray]) -> None:
        self._base = base
        self._axes = axes
        self._shape = tuple(len(v) for v in axes.values())

    @property
    def values(self) -> dict[str, np.ndarray]:
        return dict(self._axes)

    @property
    def shape(self) -> tuple[int, ...]:
        return self._shape

    def _query_at(self, idx: tuple[int, ...]) -> Any:
        kwargs = {name: vals[i] for (name, vals), i in zip(self._axes.items(), idx)}
        return replace(self._base, **kwargs)

    def __repr__(self) -> str:
        axes = ", ".join(f"{k}[{len(v)}]" for k, v in self._axes.items())
        return f"_Grid({type(self._base).__name__}, {axes})"

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(name)
        method = getattr(type(self._base), name, None)
        if not is_terminal(method):
            raise AttributeError(
                f"{type(self).__name__} can only dispatch @terminal methods on "
                f"{type(self._base).__name__}; '{name}' is not one"
            )

        def vectorized() -> np.ndarray:
            results = [
                getattr(self._query_at(idx), name)()
                for idx in np.ndindex(*self._shape)
            ]
            arr = np.asarray(results)
            if arr.ndim == 1:
                return arr.reshape(self._shape)
            return arr.reshape(self._shape + arr.shape[1:])

        vectorized.__name__ = name
        return vectorized
