"""
Child-order books for a TWAP child stream under Model A and Model B-rho.

Model A   snapshot reset: every child sells into the untouched historical book H_k (the
          assumption of simulation.simulate_twap).
Model B-rho  impact persistence for a stream of children (extends impact.py):
          * the fully persistent book P evolves with history exactly as impact.ShadowBook
            (surviving-book-first rule, 10-level censoring / re-entry rules);
          * at a decision the child sells into S = (1 - rho) H + rho P (S = H before any trade);
          * its fills are removed from P (clipped at 0); the post-trade book S - f is what the
            market sees until the next historical snapshot, after which the rho mixing resumes.
          For a single child this is exactly the impact-study model; rho = 0 reproduces Model A.
"""
import numpy as np

from .impact import ShadowBook


class RhoChildBook:
    def __init__(self, prices, sizes, window_full, rho):
        self.rho = float(rho)
        H = {int(p): int(s) for p, s in zip(prices, sizes)}
        self.sb = ShadowBook(P=dict(H), H=H, floor=int(prices[-1]) if window_full else None, k=1)
        self.imm = None                                   # post-trade book until the next snapshot

    def step(self, prices, sizes, window_full):
        self.sb.step(prices, sizes, window_full)
        self.imm = None

    def current(self):
        if self.imm is not None:
            items = sorted(self.imm.items(), reverse=True)
        else:
            r, P = self.rho, self.sb.P
            items = [(p, (1 - r) * h + r * P[p]) for p, h in sorted(self.sb.H.items(), reverse=True)]
        return [(p, x) for p, x in items if x > 1e-12]

    def trade(self, q):
        """Sell q into the current book; returns (fills list [(price, shares)], unfilled, book used)."""
        book = self.current()
        rem, fills = float(q), []
        for p, x in book:
            if rem <= 1e-12:
                break
            f = min(rem, x)
            fills.append((p, f))
            rem -= f
        fd = dict(fills)
        P = self.sb.P
        for p, f in fills:
            P[p] = max(0.0, P[p] - f)
        self.imm = {p: x - fd.get(p, 0.0) for p, x in book}
        return fills, max(rem, 0.0), book


def run_child_orders(orderbook, times, decision_times, quantities, rho):
    """
    Model B driver over historical snapshots (the loop of the former child-sweep runner): apply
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
