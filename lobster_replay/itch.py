"""Rebuild LOBSTER-format message/orderbook files from Nasdaq TotalView-ITCH 5.0.

LOBSTER itself is reconstructed from Nasdaq's Historical TotalView-ITCH files; this module
replays the same raw messages for one stock and writes the same two files:

* message rows ``time, type, order_id, size, price, direction`` with LOBSTER's event types
  (1 submission, 2 partial cancel, 3 deletion, 4 visible execution, 5 hidden execution,
  7 trading halt), and
* orderbook rows ``ask_p1, ask_s1, bid_p1, bid_s1, ...`` for ``levels`` occupied levels,
  padded with 9999999999 / -9999999999 and size 0.

As in LOBSTER's level-``L`` files, a message is written only if it changes the visible
``L``-level book (types 1-4), plus every hidden execution (5) and halt indicator (7); for
those the orderbook row repeats the previous state. An order replace (ITCH ``U``) becomes a
deletion of the old order followed by a submission of the new one. Prices are ITCH's
integer dollars x 10,000, which is LOBSTER's price unit. Crosses (ITCH ``Q``) are not
written: the orders they fill are reported by ITCH as ordinary executions.

The book is built from the start of the ITCH day (pre-market orders included); only
messages with ``start_ns <= time <= end_ns`` are written.
"""
from bisect import bisect_left
import struct

EMPTY_ASK = 9999999999
EMPTY_BID = -9999999999

_ADD = struct.Struct(">QcI8sI")        # A/F at offset 11: ref, side, shares, stock, price
_EXEC = struct.Struct(">QI")           # E (and X) at 11: ref, shares
_EXEC_PX = struct.Struct(">QIQcI")     # C at 11: ref, shares, match, printable, price
_DEL = struct.Struct(">Q")             # D at 11: ref
_REPL = struct.Struct(">QQII")         # U at 11: old ref, new ref, shares, price
_TRADE = struct.Struct(">QcI8sI")      # P at 11: ref, side, shares, stock, price

_HALT_PRICE = {b"H": -1, b"P": -1, b"Q": 0, b"T": 1}


def _ts(m):
    return int.from_bytes(m[5:11], "big")


class _Side:
    """Price levels of one side, kept sorted best-first via a signed key."""

    def __init__(self, sign):
        self.sign = sign            # bids: -1 (key = -price), asks: +1
        self.keys = []
        self.size = {}

    def add(self, price, qty, levels):
        if price in self.size:
            self.size[price] += qty
            return bisect_left(self.keys, self.sign * price) < levels
        k = self.sign * price
        i = bisect_left(self.keys, k)
        self.keys.insert(i, k)
        self.size[price] = qty
        return i < levels

    def remove(self, price, qty, levels):
        i = bisect_left(self.keys, self.sign * price)
        left = self.size[price] - qty
        if left < 0:
            raise ValueError(f"level {price} would go negative")
        if left:
            self.size[price] = left
        else:
            del self.size[price]
            del self.keys[i]
        return i < levels

    def top(self, levels):
        return [(self.sign * k, self.size[self.sign * k]) for k in self.keys[:levels]]


class ItchToLobster:
    """Feed ITCH 5.0 messages for one stock (one at a time, without the length prefix)."""

    def __init__(self, write_message, write_book, start_ns, end_ns, levels=10):
        self.write_message = write_message      # callable(str line)
        self.write_book = write_book            # callable(str line)
        self.start_ns, self.end_ns, self.levels = start_ns, end_ns, levels
        self.bid, self.ask = _Side(-1), _Side(1)
        self.orders = {}                        # ref -> [side, direction, price, shares]
        self._row = None                        # cached orderbook line (None = rebuild)
        self.end_of_messages = False
        self.n_written = 0
        self.unknown_refs = 0

    # -- book output ------------------------------------------------------------------
    def book_line(self):
        if self._row is None:
            a, b, L = self.ask.top(self.levels), self.bid.top(self.levels), self.levels
            a += [(EMPTY_ASK, 0)] * (L - len(a))
            b += [(EMPTY_BID, 0)] * (L - len(b))
            self._row = ",".join(f"{ap},{as_},{bp},{bs}" for (ap, as_), (bp, bs) in zip(a, b))
        return self._row

    def _emit(self, ts, etype, ref, size, price, direction):
        if self.start_ns <= ts <= self.end_ns:
            self.write_message(f"{ts // 1_000_000_000}.{ts % 1_000_000_000:09d},{etype},{ref},{size},{price},{direction}\n")
            self.write_book(self.book_line() + "\n")
            self.n_written += 1

    def _change(self, visible):
        if visible:
            self._row = None
        return visible

    # -- order events -----------------------------------------------------------------
    def _add(self, ts, ref, side_byte, shares, price):
        side, d = (self.bid, 1) if side_byte == b"B" else (self.ask, -1)
        self.orders[ref] = [side, d, price, shares]
        if self._change(side.add(price, shares, self.levels)):
            self._emit(ts, 1, ref, shares, price, d)

    def _reduce(self, ts, ref, qty, etype):
        o = self.orders.get(ref)
        if o is None:
            self.unknown_refs += 1
            return
        side, d, price, shares = o
        if qty > shares:
            raise ValueError(f"order {ref}: reducing {qty} of {shares} shares")
        visible = self._change(side.remove(price, qty, self.levels))
        if qty == shares:
            del self.orders[ref]
        else:
            o[3] = shares - qty
        if visible:
            self._emit(ts, etype, ref, qty, price, d)

    def feed(self, m):
        t = m[0:1]
        if t == b"A" or t == b"F":
            ref, side, shares, _, price = _ADD.unpack_from(m, 11)
            self._add(_ts(m), ref, side, shares, price)
        elif t == b"E":
            ref, q = _EXEC.unpack_from(m, 11)
            self._reduce(_ts(m), ref, q, 4)
        elif t == b"C":
            ref, q, _, _, _ = _EXEC_PX.unpack_from(m, 11)
            self._reduce(_ts(m), ref, q, 4)        # book price of the resting order
        elif t == b"X":
            ref, q = _EXEC.unpack_from(m, 11)
            self._reduce(_ts(m), ref, q, 2)
        elif t == b"D":
            (ref,) = _DEL.unpack_from(m, 11)
            o = self.orders.get(ref)
            if o is None:
                self.unknown_refs += 1
            else:
                self._reduce(_ts(m), ref, o[3], 3)
        elif t == b"U":
            old, new, shares, price = _REPL.unpack_from(m, 11)
            o = self.orders.get(old)
            if o is None:
                self.unknown_refs += 1
                return
            ts, side_byte = _ts(m), (b"B" if o[1] == 1 else b"S")
            self._reduce(ts, old, o[3], 3)
            self._add(ts, new, side_byte, shares, price)
        elif t == b"P":
            ref, side, shares, _, price = _TRADE.unpack_from(m, 11)
            self._emit(_ts(m), 5, ref, shares, price, 1 if side == b"B" else -1)
        elif t == b"H":
            p = _HALT_PRICE.get(m[19:20])
            if p is not None:
                self._emit(_ts(m), 7, 0, 0, p, -1)
        elif t == b"S":
            if m[11:12] == b"C":
                self.end_of_messages = True


def iter_messages(stream, chunk=1 << 22):
    """Yield ITCH messages (bytes, without the 2-byte length) from a BinaryFILE stream."""
    buf = b""
    while True:
        data = stream.read(chunk)
        if not data:
            break
        buf = buf + data if buf else data
        pos, n = 0, len(buf)
        while pos + 2 <= n:
            ln = (buf[pos] << 8) | buf[pos + 1]
            if pos + 2 + ln > n:
                break
            yield buf[pos + 2:pos + 2 + ln]
            pos += 2 + ln
        buf = buf[pos:]
    if buf:
        raise ValueError(f"stream ended inside a message ({len(buf)} trailing bytes)")
