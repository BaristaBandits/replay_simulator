"""
Model B: the execution simulator. Child orders sell into a rho-mixed historical/persistent book.

  H_k   latest historical LOBSTER bid book (all snapshots with time <= decision time applied)
  P_k   persistent shadow book (impact.ShadowBook): evolves with history by
        P_k = max(0, P_{k-1} + H_k - H_{k-1}), with the 10-level censoring / re-entry rules
  S_k   = (1 - rho) H_k + rho P_k      executable book, rebuilt from H and P at EVERY decision

After a child executes against S, its fills are subtracted from P only (clipped at 0); H is
never modified by our trades. If no historical snapshot arrives before the next decision, H
and P are unchanged except for that subtraction.
  rho = 0  full replenishment: every child sees the untouched latest historical book.
  rho = 1  full persistence: every child sees the persistent shadow book P.
"""
import numpy as np

from .impact import ShadowBook


class RhoChildBook:
    def __init__(self, prices, sizes, window_full, rho):
        self.rho = float(rho)
        H = {int(p): int(s) for p, s in zip(prices, sizes)}
        self.sb = ShadowBook(P=dict(H), H=H, floor=int(prices[-1]) if window_full else None, k=1)

    def step(self, prices, sizes, window_full):
        """Apply one historical snapshot to H and P (impact.ShadowBook rule)."""
        self.sb.step(prices, sizes, window_full)

    def current(self):
        """Executable book S = (1 - rho) H + rho P, prices descending, empty levels dropped."""
        r, P = self.rho, self.sb.P
        items = [(p, (1 - r) * h + r * P[p]) for p, h in sorted(self.sb.H.items(), reverse=True)]
        return [(p, x) for p, x in items if x > 1e-12]

    def trade(self, q):
        """Sell q into S by price priority, then subtract the fills from P only.
        Returns (fills [(price, shares)], unfilled, book used)."""
        book = self.current()
        rem, fills = float(q), []
        for p, x in book:
            if rem <= 1e-12:
                break
            f = min(rem, x)
            fills.append((p, f))
            rem -= f
        P = self.sb.P
        for p, f in fills:
            P[p] = max(0.0, P[p] - f)
        return fills, max(rem, 0.0), book


def run_child_orders(orderbook, times, decision_times, quantities, rho):
    """
    Model B driver over historical snapshots: apply
    every historical snapshot up to each decision time (last row with time <= t), then sell the
    child quantity into the rho-mixed book. `orderbook` is the raw LOBSTER orderbook array
    (n, 40); `quantities` is a scalar or one quantity per decision. Returns one
    (fills, unfilled, book_used, snapshot_index) tuple per decision.
    """
    from .impact import bid_side
    rows = np.searchsorted(times, decision_times, side="right") - 1
    qs = np.broadcast_to(np.asarray(quantities, dtype=float), rows.shape)
    j = int(rows[0])
    if j < 0:
        raise ValueError("no historical snapshot before the first decision time")
    bk = RhoChildBook(*bid_side(orderbook[j]), rho)
    out = []
    for jt, q in zip(rows, qs):
        while j < jt:                                     # apply history up to the decision
            j += 1
            bk.step(*bid_side(orderbook[j]))
        fills, unfilled, book = bk.trade(q)
        out.append((fills, unfilled, book, j))
    return out
