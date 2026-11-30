"""Timestamp alignment and starting-window utilities shared by the simulator."""
import numpy as np


# Starting window: once per minute 10:00-15:30 (seconds after midnight), excluding the
# first and last 30 minutes of regular trading (09:30-16:00).
START_FIRST, START_LAST, START_EVERY = 36000.0, 55800.0, 60.0


def starting_times(first=START_FIRST, last=START_LAST, every=START_EVERY):
    return np.arange(first, last + 1e-9, every)


def latest_snapshot_index(times, decision_time):

    idx = np.searchsorted(
        times,
        decision_time,
        side="right",
    ) - 1

    if idx < 0:
        raise ValueError(
            f"No historical snapshot available at {decision_time}"
        )

    return int(idx)
