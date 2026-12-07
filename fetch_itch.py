"""Stream Nasdaq TotalView-ITCH 5.0 days and save LOBSTER-format files for one stock.

Nothing raw is stored: each day is piped  curl | gzip -dc | itch_filter SYMBOL  into the
book rebuilder (lobster_replay.itch), and only the gzipped LOBSTER CSVs are written:

    <out>/<SYMBOL>_<YYYY-MM-DD>_34200000_57600000_{message,orderbook}_10.csv.gz

A full day is a 3.5-5.6 GB download (about 6 minutes at 12 MB/s). Outputs are written to
*.part files and renamed only after the stream reached ITCH's end-of-messages event, so an
interrupted day is never mistaken for a complete one; it is retried and existing complete
days are skipped.

    python fetch_itch.py --dates 2019-01-30 2019-03-27 2019-07-30 2019-10-30 2020-01-30

Free files: https://emi.nasdaq.com/ITCH/Nasdaq%20ITCH/ (subject to Nasdaq's terms).
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import gzip
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time

from lobster_replay.itch import ItchToLobster, iter_messages

ROOT = Path(__file__).resolve().parent
FILTER_SRC = ROOT / "tools/itch/itch_filter.c"
FILTER_BIN = ROOT / "tools/itch/build/itch_filter"
BASE_URL = "https://emi.nasdaq.com/ITCH/Nasdaq%20ITCH/"


def build_filter():
    if FILTER_BIN.exists() and FILTER_BIN.stat().st_mtime >= FILTER_SRC.stat().st_mtime:
        return
    FILTER_BIN.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["cc", "-O2", "-o", str(FILTER_BIN), str(FILTER_SRC)], check=True)


class _GzLines:
    """Buffered text-line writer into a gzip file."""

    def __init__(self, path):
        self.f = gzip.open(path, "wb", compresslevel=6)
        self.buf = []

    def __call__(self, line):
        self.buf.append(line)
        if len(self.buf) >= 50_000:
            self.flush()

    def flush(self):
        if self.buf:
            self.f.write("".join(self.buf).encode())
            self.buf = []

    def close(self):
        self.flush()
        self.f.close()


def convert_day(date, symbol, out, start_ms, end_ms, levels, max_bytes=None, log=print):
    ymd = date.replace("-", "")
    url = f"{BASE_URL}{ymd[4:6]}{ymd[6:8]}{ymd[0:4]}.NASDAQ_ITCH50.gz"
    stem = f"{symbol}_{date}_{start_ms}_{end_ms}"
    msg_path = out / f"{stem}_message_{levels}.csv.gz"
    ob_path = out / f"{stem}_orderbook_{levels}.csv.gz"
    if msg_path.exists() and ob_path.exists():
        log(f"[{date}] already done, skipping")
        return msg_path, ob_path

    rng = f"-r 0-{max_bytes - 1} " if max_bytes else ""
    cmd = (f"set -o pipefail; curl -fsSL --retry 5 --retry-delay 10 {rng}{shlex.quote(url)} "
           f"| gzip -dc 2>/dev/null | {shlex.quote(str(FILTER_BIN))} {shlex.quote(symbol)}")
    tmp_msg, tmp_ob = msg_path.with_suffix(".part"), ob_path.with_suffix(".part")
    wm, wb = _GzLines(tmp_msg), _GzLines(tmp_ob)
    conv = ItchToLobster(wm, wb, start_ms * 1_000_000, end_ms * 1_000_000, levels)
    t0 = time.time()
    proc = subprocess.Popen(["bash", "-c", cmd], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        for m in iter_messages(proc.stdout):
            conv.feed(m)
    finally:
        rc = proc.wait()
        wm.close()
        wb.close()
    err = proc.stderr.read().decode().strip()
    ok = conv.end_of_messages and (rc == 0 or max_bytes)
    log(f"[{date}] {err} | rows={conv.n_written} unknown_refs={conv.unknown_refs} "
        f"end_of_messages={conv.end_of_messages} rc={rc} {time.time() - t0:.0f}s")
    if not ok and not max_bytes:
        tmp_msg.unlink(missing_ok=True)
        tmp_ob.unlink(missing_ok=True)
        raise RuntimeError(f"[{date}] incomplete stream (rc={rc})")
    os.replace(tmp_msg, msg_path)
    os.replace(tmp_ob, ob_path)
    return msg_path, ob_path


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dates", nargs="+", required=True, help="YYYY-MM-DD")
    ap.add_argument("--symbol", default="AAPL")
    ap.add_argument("--out", default=None, help="default data/raw/itch/<symbol lower>")
    ap.add_argument("--levels", type=int, default=10)
    ap.add_argument("--start-ms", type=int, default=34_200_000, help="09:30 = 34200000")
    ap.add_argument("--end-ms", type=int, default=57_600_000, help="16:00 = 57600000")
    ap.add_argument("--jobs", type=int, default=2, help="days streamed in parallel")
    ap.add_argument("--attempts", type=int, default=3)
    ap.add_argument("--max-bytes", type=int, default=None, help="test only: first bytes of each file")
    a = ap.parse_args(argv)

    out = Path(a.out or ROOT / "data/raw/itch" / a.symbol.lower())
    out.mkdir(parents=True, exist_ok=True)
    build_filter()

    def run(date):
        for attempt in range(1, a.attempts + 1):
            try:
                return convert_day(date, a.symbol, out, a.start_ms, a.end_ms, a.levels, a.max_bytes)
            except Exception as e:  # noqa: BLE001 - retry any stream failure
                print(f"[{date}] attempt {attempt} failed: {e}", file=sys.stderr, flush=True)
        return None

    with ThreadPoolExecutor(max_workers=a.jobs) as ex:
        results = dict(zip(a.dates, ex.map(run, a.dates)))
    failed = [d for d, r in results.items() if r is None]
    for d, r in results.items():
        print(d, "FAILED" if r is None else f"{r[0].name}, {r[1].name}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
