# kelly-criterion

A fluent builder for forward and inverse Kelly criterion queries — given beliefs about a bet, the optimal stake; given a stake, the beliefs that justify it.

```python
import kelly_criterion as kc

kc.binary().with_win_probability(0.6).with_odds(2.0).optimal_fraction()
# → 0.4

kc.binary().with_odds(2.0).with_fraction(0.15).implied_win_probability()
# → 0.383...
```

## Install

```sh
python -m venv .venv
source .venv/bin/activate
pip install -e '.[dev]'
```

Requires Python ≥ 3.10. Runtime: `numpy`, `scipy`, `sympy`. Dev extras add `pytest`, `hypothesis`, `pyright`.

## Run

```sh
python demo.py        # worked examples across the full surface
pytest -q             # 107 property-based tests
pyright src tests     # type-check; zero errors expected
```

## Where to read next

- `demo.py` — every public-surface idiom, end to end.
- `.claude/skills/kelly/SKILL.md` — mental model, per-domain feasibility rules, the inverse-Kelly framing the library is designed around.
