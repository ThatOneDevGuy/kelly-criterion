"""A taste of the fluent builder.

Run after `pip install -e .`:
    python demo.py
"""

import numpy as np

import kelly_criterion as kc


def section(title: str) -> None:
    print(f"\n--- {title} ---")


def main() -> None:
    section("Forward binary: belief -> decision")
    f = kc.binary().with_win_probability(0.6).with_odds(2.0).optimal_fraction()
    print(f"p=0.60, odds=2.0  ->  Kelly fraction = {f:.4f}")

    section("Inverse binary: decision -> implied belief")
    template = kc.binary().with_odds(2.0)
    for fraction in [0.05, 0.10, 0.25, 0.40]:
        p = template.with_fraction(fraction).implied_win_probability()
        print(f"  staking {fraction:>5.0%} at 2:1  =>  implies p = {p:.3f}")

    section("Sweep: stake vs implied win probability (binary)")
    fractions = np.linspace(-0.20, 0.60, 9)
    ys = template.sweep(fraction=fractions).implied_win_probability()
    for f, p in zip(fractions, ys):
        print(f"  stake={f:+.2f}  =>  implied p = {p:.3f}")

    section("Sweep: stake vs implied log_std (continuous, log_mean=5%)")
    # log_mean > 0 ⇒ feasible stakes are f > 0.5 (Kelly favors the asset).
    fractions = np.array([0.55, 0.65, 0.75, 0.85, 0.95])
    stds = kc.continuous().with_log_mean(0.05).sweep(fraction=fractions).implied_log_std()
    for f, s in zip(fractions, stds):
        print(f"  stake={f:.2f}  =>  implied log_std = {s:.4f}")

    section("Shift (sell): 'I'm trimming this position from 20% to 15%'")
    s = kc.binary().with_odds(2.0).shift(from_fraction=0.20, to_fraction=0.15).implied_win_probability()
    print(f"  binary @ odds=2:1     p: {s.before:.3f} -> {s.after:.3f}  (delta = {s.delta:+.4f})")
    s = kc.continuous().with_log_std(0.15).shift(from_fraction=0.20, to_fraction=0.15).implied_log_mean()
    print(f"  continuous @ s=15%   m: {s.before:.5f} -> {s.after:.5f}  (delta = {s.delta:+.5f})")

    section("Discrete inverse: 3-outcome bet (max-entropy implied probabilities)")
    # 'I'd put 15% on a bet with payoffs {+400%, +50%, -100%}. What beliefs justify that?'
    returns = [4.0, 0.5, -1.0]
    p = kc.discrete().with_returns(returns).with_fraction(0.15).implied_probabilities()
    for r, pr in zip(returns, p):
        sign = "+" if r >= 0 else ""
        print(f"  return {sign}{r * 100:>4.0f}%  =>  implied p = {pr:.3f}")
    print(f"  (sum = {p.sum():.4f})")

    section("Shift over odds: 'What if the bookmaker offered different odds?'")
    s = (
        kc.binary()
        .with_win_probability(0.55)
        .with_fraction(0.10)
        .shift(from_odds=1.5, to_odds=2.5)
        .implied_win_probability()
    )
    print(f"  p=0.55, stake=10%   implied p (sanity): {s.before:.3f} -> {s.after:.3f}")

    section("Grid: implied p as a function of BOTH stake and odds (binary)")
    fractions = np.array([0.05, 0.10, 0.20, 0.30])
    odds = np.array([1.5, 2.0, 3.0, 5.0])
    grid = kc.binary().grid(fraction=fractions, odds=odds).implied_win_probability()
    header = "         " + "  ".join(f"odds={b:>3}" for b in odds)
    print(header)
    for f, row in zip(fractions, grid):
        print(f"  f={f:>4.2f}   " + "  ".join(f"{p:.3f}  " for p in row))

    section("Discrete inverse + shift: how do my beliefs shift if I trim 15% -> 10%?")
    s = (
        kc.discrete()
        .with_returns(returns)
        .shift(from_fraction=0.15, to_fraction=0.10)
        .implied_probabilities()
    )
    # Discrete shift fields are ndarrays; narrow for pyright.
    assert isinstance(s.before, np.ndarray)
    assert isinstance(s.after, np.ndarray)
    assert isinstance(s.delta, np.ndarray)
    for r, b, a, d in zip(returns, s.before, s.after, s.delta):
        sign = "+" if r >= 0 else ""
        print(f"  return {sign}{r * 100:>4.0f}%  =>  p: {b:.3f} -> {a:.3f}  (delta = {d:+.4f})")

    section("Compose with normal Python: things the library deliberately leaves to you")

    # Fractional Kelly is multiplication on the result. No library helper needed.
    f_full = kc.binary().with_win_probability(0.6).with_odds(2.0).optimal_fraction()
    print(
        f"  half-Kelly: full={f_full:.4f}  half={f_full * 0.5:.4f}  quarter={f_full * 0.25:.4f}"
    )

    # Multi-asset Kelly belongs in user code. Single-asset is recoverable for the
    # common 'fit alongside a baseline portfolio' question: feed the EXCESS
    # log-mean over your baseline as `log_mean`, the new bet's own volatility as
    # `log_std`. (A full correlation-aware version would be a scipy.optimize
    # wrapper over the joint log-utility.)
    portfolio_log_mean = 0.06  # e.g. existing position in the S&P 500
    bet_log_mean, bet_log_std = 0.12, 0.40
    excess = bet_log_mean - portfolio_log_mean
    f = kc.continuous().with_log_mean(excess).with_log_std(bet_log_std).optimal_fraction()
    print(f"  excess-return Kelly: log_mean={excess:.2f}  =>  stake={f:.4f}")

    # `continuous()` is one-period lognormal — unimodal. For bimodal or
    # fat-tailed beliefs (e.g. 'crash regime OR normal year'), bin them
    # explicitly into a discrete distribution.
    bimodal_returns = [-0.30, -0.25, -0.20,  0.05, 0.10, 0.15]
    bimodal_probs   = [ 0.05,  0.10,  0.05,  0.27, 0.27, 0.26]  # 20% crash / 80% normal
    f = (
        kc.discrete()
        .with_returns(bimodal_returns)
        .with_probabilities(bimodal_probs)
        .optimal_fraction()
    )
    print(f"  bimodal Kelly (via discrete bins): {f:.4f}")


if __name__ == "__main__":
    main()
