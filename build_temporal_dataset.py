"""Build the per-second event aggregates used by the temporal proceeds forecasters.

Reads one raw day at a time (only the 4 message columns and the 4 level-1 book columns that
are needed) and writes data/processed/aapl_events_1s/AAPL_<date>_events_1s.parquet (~0.3 MB).
Book snapshots and Phase-1 curves are reused from build_forecast_dataset.py.

    python build_forecast_dataset.py      # if not done yet
    python build_temporal_dataset.py      # development days only; test days are not touched
"""
import argparse
import time

from lobster_replay import targets as T
from lobster_replay import temporal_features as TF


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--days", nargs="+", default=list(T.DEV_DAYS))
    ap.add_argument("--rebuild", action="store_true")
    a = ap.parse_args(argv)
    for date in a.days:
        if not a.rebuild and TF.event_path(date).exists():
            print(f"{date}: exists")
            continue
        t0 = time.perf_counter()
        path, info = TF.build_event_seconds(date)
        print(f"{date}: {info['messages']:,} messages {info['types']}, {time.perf_counter() - t0:.1f}s, "
              f"{path.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
