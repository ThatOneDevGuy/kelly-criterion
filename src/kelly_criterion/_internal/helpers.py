"""Small dispatch-time helpers: terminal marker, optional-narrowing.

These are used by `queries.py` (to mark terminals and validate fields) and by
`dispatch.py` (to gate `_Shift` / `_Sweep` / `_Grid` against non-terminal
methods). Keeping them isolated avoids cycles between queries and dispatch.
"""

from __future__ import annotations

from typing import Any, Callable, ParamSpec, TypeIs, TypeVar

T = TypeVar("T")
P = ParamSpec("P")
R = TypeVar("R")

_TERMINAL_MARKER = "_is_kelly_terminal"


def required(value: T | None, terminal: str, field_name: str) -> T:
    """Narrow `T | None` to `T`, raising if missing. Used by every terminal
    that pulls optional fields off a frozen-dataclass query."""
    if value is None:
        raise ValueError(f"{terminal}() requires '{field_name}' to be set")
    return value


def terminal(func: Callable[P, R]) -> Callable[P, R]:
    """Mark a query method as a *terminal* — a dispatchable result-producer
    that `_Shift`, `_Sweep`, and `_Grid` are allowed to forward calls to.

    The decorator is signature-preserving (ParamSpec keeps pyright's view of
    the wrapped function intact). It sets a runtime marker attribute so the
    wrapper classes can validate intent, not just callability: a non-terminal
    helper method on a query (say, `def describe(self) -> str`) won't be
    silently dispatched and turned into a Sweep result.
    """
    func._is_kelly_terminal = True  # type: ignore[attr-defined]
    return func


def is_terminal(method: Any) -> TypeIs[Callable[..., Any]]:
    """True iff `method` was decorated with `@terminal`.

    Declared as `TypeIs[Callable]` so a `not is_terminal(x)` guard narrows
    `x` to a callable in subsequent code (without needing an `assert`)."""
    return callable(method) and getattr(method, _TERMINAL_MARKER, False) is True
