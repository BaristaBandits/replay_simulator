"""
Impact-persistence model on historical LOBSTER bid books (snapshot-difference approximation).

Prices are absolute integer keys (LOBSTER price x 10_000), never level indices.

Model
  f_0(p)  fills of one hypothetical marketable sell of Q against the initial bid book H_0.
  P_0(p)  = max(0, H_0(p) - f_0(p))                       immediate post-trade book (all rho)
  P_k(p)  = max(0, P_{k-1}(p) + H_k(p) - H_{k-1}(p))       fully persistent shadow book, k >= 1
  S_k^rho = (1 - rho) H_k + rho P_k                         for k >= 1; S_0^rho = P_0 for every rho
rho is a fixed convex-combination weight (not a per-step decay).

Observability (10-level window)
  A full snapshot lists the 10 highest occupied bid prices, so every price >= the 10th listed
  price is observed (absent -> genuinely 0); prices below it are unobserved. With fewer than 10
  occupied levels the whole bid side is observed.
  * net changes are applied only where p is observed at both k-1 and k;
  * a price entering the observed range (or reappearing after being unobserved) is initialized
    unaffected: P_k(p) = H_k(p);
  * a carried price that leaves the observed range is censored: its shadow quantity and deficit
    are recorded and excluded from visible depth.
"""
from dataclasses import dataclass, field

import numpy as np

PRICE_SCALE = 10_000
N_LEVELS = 10


def bid_side(row):
    """(prices desc, sizes, window_full) for the occupied bid levels of one raw orderbook row."""
    row = np.asarray(row)
    p, s = row[2::4].astype(np.int64), row[3::4].astype(np.int64)
    occ = (s > 0) & (p > 0)
    return p[occ], s[occ], bool(occ.sum() == len(p))


def ask_best(row):
    row = np.asarray(row)
    p, s = row[0::4].astype(np.int64), row[1::4].astype(np.int64)
    occ = (s > 0) & (p > 0) & (p < 9_999_999_999)
    return int(p[occ][0]) if occ.any() else None


def fills_by_price(prices, sizes, quantity):
    """Price-priority sweep of a market sell; returns ({price: filled}, unfilled). Never exceeds sizes."""
    if quantity < 0 or int(quantity) != quantity:
        raise ValueError("quantity must be a non-negative integer")
    rem, fills = int(quantity), {}
    for p, s in zip(prices, sizes):
        if rem == 0:
            break
        f = min(rem, int(s))
        if f > 0:
            fills[int(p)] = f
            rem -= f
    return fills, rem


def sell_cost(prices, sizes, quantity):
    """(filled, unfilled, proceeds in raw price units) of a hypothetical market sell against a
    possibly fractional simulated book (prices desc). Never fills beyond displayed sizes."""
    rem, proceeds = float(quantity), 0.0
    for p, s in zip(prices, sizes):
        if rem <= 0:
            break
        f = min(rem, float(s))
        proceeds += f * float(p)
        rem -= f
    rem = max(rem, 0.0)
    return float(quantity) - rem, rem, proceeds


@dataclass
class ShadowBook:
    """Fully persistent shadow book P_k over the currently observed bid prices."""
    P: dict                      # price -> shadow quantity (observed prices with H > 0)
    H: dict                      # price -> historical quantity at the current snapshot
    floor: int                   # lowest observed price (None = whole side observed)
    k: int = 0                   # number of subsequent snapshots applied
    censored: dict = field(default_factory=dict)    # price -> (shadow, hist, deficit) when censored
    n_enter: int = 0
    n_reappear: int = 0
    n_leave: int = 0
    n_leave_with_deficit: int = 0
    censored_deficit_total: int = 0

    @classmethod
    def after_sell(cls, prices, sizes, window_full, quantity):
        fills, unfilled = fills_by_price(prices, sizes, quantity)
        H = {int(p): int(s) for p, s in zip(prices, sizes)}
        P = {p: max(0, h - fills.get(p, 0)) for p, h in H.items()}
        sb = cls(P=P, H=H, floor=int(prices[-1]) if window_full else None)
        return sb, fills, unfilled

    @staticmethod
    def _observed(p, floor):
        return floor is None or p >= floor

    def step(self, prices, sizes, window_full):
        H_new = {int(p): int(s) for p, s in zip(prices, sizes)}
        floor_new = int(prices[-1]) if window_full else None
        P_new = {}
        for p, h in H_new.items():
            if self._observed(p, self.floor):          # observed at k-1 and k: apply net change
                P_new[p] = max(0, self.P.get(p, 0) + h - self.H.get(p, 0))
            else:                                       # entered the observed range: unaffected
                P_new[p] = h
                self.n_enter += 1
                if p in self.censored:
                    self.n_reappear += 1
                    del self.censored[p]
        for p, ps in self.P.items():                    # carried prices that left the observed range
            if not self._observed(p, floor_new):
                d = self.H[p] - ps
                self.censored[p] = (ps, self.H[p], d)
                self.n_leave += 1
                if d > 0:
                    self.n_leave_with_deficit += 1
                    self.censored_deficit_total += d
        self.P, self.H, self.floor = P_new, H_new, floor_new
        self.k += 1

    def deficit(self):
        return {p: self.H[p] - self.P[p] for p in self.H if self.H[p] - self.P[p] > 0}

    def book(self, rho):
        """Visible simulated book (prices desc, quantities) for weight rho; zero levels dropped."""
        if not 0 <= rho <= 1:
            raise ValueError("rho must lie in [0, 1]")
        items = sorted(self.H.items(), reverse=True)
        if self.k == 0:                                  # immediate post-trade book, same for all rho
            q = [self.P[p] for p, _ in items]
        else:
            q = [(1 - rho) * h + rho * self.P[p] for p, h in items]
        out = [(p, x) for (p, _), x in zip(items, q) if x > 0]
        return np.array([p for p, _ in out], dtype=np.int64), np.array([x for _, x in out], dtype=float)
