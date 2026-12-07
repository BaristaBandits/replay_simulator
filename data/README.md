# data/

Historical order-book data are **not distributed** with this repository (licensing and size).
This directory is git-ignored except for this file. Create the following layout locally
(see the top-level README for download and rebuild commands):

```
data/raw/itch/aapl/AAPL_<date>_34200000_57600000_{message,orderbook}_10.csv.gz   # rebuilt from Nasdaq ITCH (fetch_itch.py)
data/raw/lobster/aapl_2012-06-21/AAPL_2012-06-21_34200000_57600000_{message,orderbook}_10.csv   # LOBSTER sample
data/processed/aapl_book_1s/        # build_forecast_dataset.py   (per-second book snapshots)
data/processed/aapl_curves/         # build_forecast_dataset.py / run_phase1.py (execution curves)
data/processed/aapl_events_1s/      # build_temporal_dataset.py   (per-second event aggregates)
```

ITCH dates: development 2019-01-30, 2019-03-27, 2019-07-30; held-out test 2019-10-30, 2020-01-30.
