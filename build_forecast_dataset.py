"""Build the compact inputs of the proceeds forecaster for the development days.

Writes, per day, the raw 10-level book at each grid second (data/processed/aapl_book_1s/,
~3 MB zstd Parquet) and makes sure the Phase-1 execution curves exist. Training examples
are NOT written: train_proceeds_forecaster.py gathers (snapshot, h, q) rows on the fly.
Also writes outputs/proceeds_forecaster/exclusions.csv (partial-fill exclusions per h, q).

    python build_forecast_dataset.py            # development days only
    python build_forecast_dataset.py --days 2019-10-30 2020-01-30   # ONLY at final test time
"""
import argparse
from pathlib import Path
import time

import numpy as np
import pandas as pd

from lobster_replay import proceeds_forecaster as PF
from lobster_replay import targets as T


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--days", nargs="+", default=list(T.DEV_DAYS))
    ap.add_argument("--rebuild", action="store_true")
    a = ap.parse_args(argv)
    out = Path("outputs/proceeds_forecaster")
    out.mkdir(parents=True, exist_ok=True)
    tables = []
    for date in a.days:
        t0 = time.perf_counter()
        if a.rebuild or not PF.book_path(date).exists():
            PF.build_book_snapshots(date)
        if a.rebuild or not T.curves_path(date).exists():
            d = T.load_day(date)
            T.save_curves(T.build_curves(d.times, d.orderbook.to_numpy(np.int64)), date)
        day = PF.make_day(date)
        tables.append(PF.exclusion_table(day))
        print(f"{date}: {day.n} snapshots x {day.X.shape[1]} features, labelled examples "
              f"{int(day.fut_full.sum()):,} / {day.n * 150:,}, {time.perf_counter() - t0:.1f}s, "
              f"book file {PF.book_path(date).stat().st_size / 1e6:.1f} MB")
    if set(a.days) <= set(T.DEV_DAYS):
        pd.concat(tables).to_csv(out / "exclusions.csv", index=False)


if __name__ == "__main__":
    main()
