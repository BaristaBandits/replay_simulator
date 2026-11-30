"""
Strategy interface for the Model B execution simulator.

A strategy sees one Observation per decision (information available at that time only) and
returns an integer number of shares to sell. The runner calls `reset` before every trajectory,
so strategies may keep state between decisions of one trajectory but never across trajectories.

Adding your own algorithm: copy ExampleTemplate, give it a new name, decorate it with
@register("my_name"), and refer to it in the experiment config as {"name": "my_name", ...params}.
No change to the execution engine or runner is needed.
"""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Observation:
    time: float                 # decision time (seconds after midnight)
    decision_index: int         # k = 0 .. n_decisions-1
    n_decisions: int
    elapsed: float              # time - start_time
    time_remaining: float       # start_time + T - time
    parent_quantity: int
    remaining: int              # unsold parent inventory before this decision
    bid_prices: np.ndarray      # simulated executable bid book S (dollars, descending)
    bid_sizes: np.ndarray       # shares at each simulated bid price
    ask_prices: np.ndarray      # historical ask side (dollars, ascending)
    ask_sizes: np.ndarray
    best_bid: float             # simulated best bid (nan if the simulated bid side is empty)
    best_bid_size: float
    best_ask: float             # historical best ask
    mid: float                  # (simulated best bid + historical best ask) / 2
    spread: float               # historical best ask - simulated best bid
    depth5: float               # simulated shares at the top 5 bid prices
    depth10: float              # simulated shares at the top 10 bid prices
    last_execution: dict = None  # previous child: requested, filled, avg_price, levels_touched (None at k=0)


class Strategy:
    """Base class: override `decide`; override `reset` if the strategy keeps state."""

    def reset(self, parent_quantity, n_decisions):
        self.parent_quantity = int(parent_quantity)
        self.n_decisions = int(n_decisions)

    def decide(self, obs: Observation) -> int:
        raise NotImplementedError


STRATEGIES = {}


def register(name):
    def wrap(cls):
        STRATEGIES[name] = cls
        cls.name = name
        return cls
    return wrap


def make_strategy(spec):
    """spec: {"name": ..., **params} -> strategy instance."""
    params = {k: v for k, v in spec.items() if k != "name"}
    return STRATEGIES[spec["name"]](**params)


def twap_schedule(parent_quantity, n_decisions):
    """Equal integer slices summing exactly to the parent quantity; the remainder goes to the first slices."""
    base, rem = divmod(int(parent_quantity), int(n_decisions))
    return [base + (1 if k < rem else 0) for k in range(int(n_decisions))]


@register("twap")
class TWAP(Strategy):
    """Fixed-schedule TWAP: submits the scheduled slice; unfilled shares are NOT carried forward."""

    def reset(self, parent_quantity, n_decisions):
        super().reset(parent_quantity, n_decisions)
        self.schedule = twap_schedule(parent_quantity, n_decisions)

    def decide(self, obs):
        return min(self.schedule[obs.decision_index], obs.remaining)


@register("immediate")
class ImmediateLiquidation(Strategy):
    """Sell all remaining inventory at every decision (everything at k=0 if the book allows)."""

    def decide(self, obs):
        return obs.remaining


@register("example_template")
class ExampleTemplate(Strategy):
    """
    Copy this class to write a new algorithm.

    Example rule: follow the TWAP schedule, but never sell more than the current simulated
    best-bid quantity (avoid walking the book), and sell everything left at the last decision.
    """

    def __init__(self, cap_at_best_bid=True):           # parameters come from the JSON config
        self.cap_at_best_bid = cap_at_best_bid

    def reset(self, parent_quantity, n_decisions):       # called before every trajectory
        super().reset(parent_quantity, n_decisions)
        self.schedule = twap_schedule(parent_quantity, n_decisions)
        self.backlog = 0                                 # example of per-trajectory state

    def decide(self, obs):
        k = obs.decision_index
        if k == obs.n_decisions - 1:
            return obs.remaining
        want = self.schedule[k] + self.backlog
        if self.cap_at_best_bid and np.isfinite(obs.best_bid_size):
            want = min(want, int(obs.best_bid_size))
        q = min(want, obs.remaining)
        self.backlog = self.schedule[k] + self.backlog - q
        return int(q)
