import io
import struct

from lobster_replay.itch import EMPTY_ASK, EMPTY_BID, ItchToLobster, iter_messages


def _hdr(t, ts):
    return t + struct.pack(">HH", 1, 0) + ts.to_bytes(6, "big")


def add(ts, ref, side, shares, price):
    return _hdr(b"A", ts) + struct.pack(">QcI8sI", ref, side, shares, b"AAPL    ", price)


def run(msgs, levels=2):
    out_m, out_b = [], []
    c = ItchToLobster(out_m.append, out_b.append, 0, 10**15, levels)
    for m in msgs:
        c.feed(m)
    return c, [l.strip().split(",") for l in out_m], [list(map(int, l.split(","))) for l in out_b]


def test_add_execute_cancel_replace_and_invisible_levels():
    msgs = [
        add(1, 1, b"B", 100, 1000000),
        add(2, 2, b"S", 50, 1001000),
        add(3, 3, b"B", 10, 999000),
        add(4, 4, b"B", 7, 998000),                                   # 3rd bid level: invisible at L=2
        _hdr(b"E", 5) + struct.pack(">QIQ", 1, 40, 9),                # partial execution
        _hdr(b"X", 6) + struct.pack(">QI", 4, 7),                     # cancel invisible order
        _hdr(b"U", 7) + struct.pack(">QQII", 2, 20, 30, 1002000),     # replace ask
        _hdr(b"P", 8) + struct.pack(">QcI8sIQ", 0, b"S", 5, b"AAPL    ", 1000500, 1),
        _hdr(b"D", 9) + struct.pack(">Q", 1),
        _hdr(b"S", 10) + b"C",
    ]
    c, m, b = run(msgs)
    assert [r[1] for r in m] == ["1", "1", "1", "4", "3", "1", "5", "3"]
    assert m[3][2:] == ["1", "40", "1000000", "1"]
    assert b[3] == [1001000, 50, 1000000, 60, EMPTY_ASK, 0, 999000, 10]
    assert b[5] == [1002000, 30, 1000000, 60, EMPTY_ASK, 0, 999000, 10]   # after replace
    assert b[6] == b[5]                                                     # hidden trade: book unchanged
    assert b[7] == [1002000, 30, 999000, 10, EMPTY_ASK, 0, EMPTY_BID, 0]
    assert m[0][0] == "0.000000001"
    assert c.end_of_messages and c.unknown_refs == 0 and not c.orders.keys() - {3, 20}


def test_iter_messages_framing():
    raw = b"".join(struct.pack(">H", len(x)) + x for x in [b"abc", b"de"])
    assert list(iter_messages(io.BytesIO(raw), chunk=1)) == [b"abc", b"de"]
