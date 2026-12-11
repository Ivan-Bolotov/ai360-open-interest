"""Use the same rows to distinguish ratio, long-side and short-side changes."""
from pathlib import Path

import numpy as np
import pandas as pd

from oi_feature_audit import START_EVALUATION, bins_from_prior, contrast, holm, weights_for_blocks


ROOT = Path(__file__).parent
RATIO = "fiz_people_delta_5m"
SHORT = "fiz_people_log_denom_delta_5m"
LONG = "fiz_people_log_numerator_delta_5m"
TARGET = "target_5m_bps"


def run():
    fields = ["ticker", "entry", "session_date", "month", RATIO, SHORT, TARGET]
    all_rows = pd.read_parquet(ROOT / "results/oi_prepared_features.parquet", columns=fields)
    all_rows[LONG] = all_rows[RATIO] + all_rows[SHORT]
    contrasts, details = [], []
    for ticker, frame in all_rows.groupby("ticker", sort=False):
        test = frame[frame.entry.ge(START_EVALUATION)].dropna(subset=[RATIO, LONG, SHORT, TARGET])
        days = pd.DatetimeIndex(test.session_date.unique())
        weights = weights_for_blocks(len(days), np.random.default_rng(42), block_size=5, repetitions=7999)
        for column in (RATIO, LONG, SHORT):
            assigned = bins_from_prior(frame[column], frame.month, [.2, .4, .6, .8]).loc[test.index]
            hi, lo = (assigned.eq(k).fillna(False) for k in (5, 1))
            summary = contrast(test, [(hi, 1), (lo, -1)], TARGET, weights, days)
            contrasts.append({"ticker": ticker, "factor": column, **summary})
            for name, mask in [("low", lo), ("high", hi)]:
                details.append({"ticker": ticker, "factor": column, "group": name,
                                "median_log_change": test.loc[mask, column].median(),
                                "mean_target_bps": test.loc[mask, TARGET].mean(), "n": int(mask.sum())})
    holm(pd.DataFrame(contrasts)).to_csv(ROOT / "independent_counter_decomposition.csv", index=False)
    pd.DataFrame(details).to_csv(ROOT / "independent_counter_levels.csv", index=False)


if __name__ == "__main__":
    run()
