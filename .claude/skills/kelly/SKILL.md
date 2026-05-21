---
name: kelly
description: Mental model, surface map, and per-domain feasibility rules for the kelly-criterion library
---

# kelly-criterion

## Premise

The Kelly criterion is one equation linking *information* (beliefs about a bet) to a *decision* (the fraction of bankroll to stake). Forward use: beliefs in → optimal stake out. **Inverse use: stake in → implied beliefs out.**

This library treats the inverse direction as load-bearing. Outside institutional finance, most decision-relevant information people carry is subconscious and not directly elicitable; inverse Kelly lets the user sweep candidate stakes and observe which one "feels right," using the felt-rightness as a probe for those beliefs. The authoring surface is a fluent builder optimized for that flow.

## Surface map

```python
import kelly_criterion as kc

kc.binary()      # → BinaryQuery     — one bet, win-or-lose
kc.discrete()    # → DiscreteQuery   — N-outcome bet
kc.continuous()  # → ContinuousQuery — lognormal one-period returns

kc.Shift         # ``(before, after, delta)`` namedtuple returned by ``.shift(...)``
```

Each query type is a `@dataclass(frozen=True)` with three or so optional fields. Build by chaining `.with_<field>(value)` (returns a new instance, no mutation); finish by calling a terminal method (e.g. `.optimal_fraction()`) or by wrapping with `.shift / .sweep / .grid`.

IMPORTANT: Read `demo.py` at the repo root for worked examples.

Internals live under `kelly_criterion._internal` and are not part of the API surface; they may change without notice.

## Builder lifecycle

Two call patterns:

```python
# Direct terminal
kc.binary().with_win_probability(0.6).with_odds(2.0).optimal_fraction()
# → float

# Composed via wrapper
kc.binary().with_odds(2.0).sweep(fraction=[0.1, 0.2, 0.3]).implied_win_probability()
# → np.ndarray of length 3
```

Wrappers dispatch the named terminal across multiple field values:

| Wrapper | Inputs | Output |
|---|---|---|
| `.shift(from_X=a, to_X=b)` | two values on one axis | `Shift(before, after, delta)` |
| `.sweep(X=[...], Y=[...])` | zipped 1-D arrays (same length) | 1-D ndarray |
| `.grid(X=[...], Y=[...])` | Cartesian product | N-D ndarray (kwarg insertion order) |

A wrapper axis overrides any prior `.with_X(...)` setting on the same field.

`q.is_feasible("terminal_name")` probes whether the terminal can be computed without raising. It costs at least as much as calling the terminal itself — meant for analysis flows, not as a cheap guard.

## Binary

| Field | Symbol | Meaning |
|---|---|---|
| `win_probability` | `p` | win probability, in [0, 1] |
| `odds` | `b` | net odds: win pays `b` on a unit stake; loss costs 1 |
| `fraction` | `f` | Kelly stake fraction |

Linked by the Kelly identity:

```
f  =  p − (1 − p) / b
```

All three terminals are closed-form (sympy-derived in `_internal/derivations.py`):

| Terminal | Direction | Formula |
|---|---|---|
| `optimal_fraction` | forward | `f = p − (1−p)/b` |
| `implied_win_probability` | inverse | `p = (b·f + 1) / (b + 1)` |
| `implied_odds` | inverse | `b = (1 − p) / (p − f)` |

Feasibility:

- `optimal_fraction` requires `p ∈ [0, 1]` and `b > 0`.
- `implied_win_probability` requires `b > 0` and `f ∈ [−1/b, 1]` (else the implied `p` falls outside [0, 1]).
- `implied_odds` requires `p > f` (else the implied bet would require shorting).

## Discrete

| Field | Meaning |
|---|---|
| `returns` | length-N tuple of net returns per outcome (`r_i = -1` means losing the stake) |
| `probabilities` | length-N simplex |
| `fraction` | Kelly stake |

Forward terminal `optimal_fraction` maximizes `Σ p_i · log(1 + f·r_i)` numerically (no closed form for `N > 2`). The engine uses `brentq` on the symbolic gradient over the feasible band `(−1/r_max, −1/r_min)`; strict concavity (sympy-derived Hessian) guarantees a unique root.

Inverse terminal `implied_probabilities` returns the **maximum-entropy** probability vector on the `(N−2)`-dimensional manifold of simplex points that satisfy the Kelly FOC `Σ p_i · w_i = 0` (where `w_i = r_i / (1 + f·r_i)`). Maxent is the least-committed default; the Lagrangian derivation gives `p_i ∝ exp(μ · w_i)` and the engine root-finds `μ` via brentq.

Feasibility:

- `1 + f · r_i > 0` for every `i` (else the wealth multiplier goes non-positive).
- Forward rejects same-sign returns (Kelly is unbounded; not a Kelly-derived choice).
- Inverse rejects same-sign `w` (`Σ p · w` cannot be zero on the simplex).

## Continuous (one-period lognormal)

| Field | Meaning |
|---|---|
| `log_mean` | `m`: mean of `X = log(1 + R)` |
| `log_std` | `s`: standard deviation of `X`; must be > 0 |
| `fraction` | Kelly stake; must lie in `[0, 1]` for the objective to be finite |

Returns model: `1 + R = exp(X)`, `X ~ Normal(m, s²)`. The wealth multiplier `M = (1−f) + f · exp(X)` is strictly positive on `f ∈ [0, 1]`, so no small-returns approximation is needed. The Kelly objective `E[log M]` has no closed form; the engine integrates it via `scipy.integrate.quad` against a sympy-derived numerically-stable piecewise integrand (in `_internal/derivations.py`).

Feasibility / corner conditions (derived in `_internal/derivations.py`):

| Regime | Forward result |
|---|---|
| `m ≤ −s²/2` | corner: `optimal_fraction = 0` (asset unprofitable) |
| `m ≥ s²/2` | corner: `optimal_fraction = 1` (asset dominant) |
| `|m| < s²/2` | interior optimum in `(0, 1)` |

Inverse terminals (`implied_log_mean`, `implied_log_std`) require `fraction ∈ (0, 1)` strictly. `implied_log_std` additionally requires:

- `log_mean ≠ 0` — at `log_mean = 0` the Kelly fraction is exactly `0.5` for every `s` (symmetry), so the inverse is degenerate.
- `sign(fraction − 0.5) = sign(log_mean)` — the Kelly fraction lies on the same side of `0.5` as `log_mean`; a fraction on the wrong side has no consistent `s`.

**Ergonomic asymmetry.** `implied_log_mean(fraction, log_std)` resolves for any `fraction ∈ (0, 1)`; `implied_log_std(fraction, log_mean)` only resolves on the matching side of `0.5` (the sign-match rule above). For sweeps that vary `fraction`, fix `log_std` and read `implied_log_mean`.

The `log_std` search scans a log-spaced grid `s ∈ [1e-3, 1e2]`; outside that range the engine raises rather than silently truncating.

## Conventions

- **Frozen builders.** Queries are `@dataclass(frozen=True)`. Every `.with_*` returns a new instance.
- **No setter-time validation.** `with_*` setters store values verbatim; validation runs at the terminal. Invalid input surfaces as a `ValueError` at the terminal call site, not at the setter.
- **Wrappers override `with_*`.** A `.shift / .sweep / .grid` axis overrides any prior `.with_X(...)` on the same field.
- **Terminals are dispatchable.** They carry the `@terminal` marker (defined in `_internal/helpers.py`); the wrapper classes check that marker before dispatching, so non-terminal helper methods on a query are not silently vectorized.

## What is NOT in the authoring surface

- Anything under `src/kelly_criterion/_internal/`. Names and signatures there can change without notice.
- The engine functions (`engine.binary_optimal_fraction`, etc.). Use the builder.
- The dispatch wrapper classes (`_Shift`, `_Sweep`, `_Grid`). Use the `.shift / .sweep / .grid` methods on queries.
- The symbolic-derivations module. Useful for tests and for verifying claims in the engine, but not for end users.
