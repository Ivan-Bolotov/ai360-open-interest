"""Recheck the 5-minute OI result with 2025-only cutoffs and alternative matching."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from oi_feature_audit import START_EVALUATION, bins_from_prior, contrast, load_minutes, weights_for_blocks
from oi_timing_audit import bar_return


FEATURE = "fiz_people_delta_5m"
TARGET = "target_5m_bps"


def effects_by_day(frame, groups, minimum=3):
    observed = frame.assign(quintile=groups)
    observed = observed[observed.quintile.isin([1, 5])]
    day = observed.groupby(["session_date", "quintile"])[TARGET].agg(["mean", "size"]).unstack()
    valid = day["size"][[1, 5]].min(axis=1).ge(minimum) & day["size"].notna().all(axis=1)
    paired = day.loc[valid, "mean"][5] - day.loc[valid, "mean"][1]
    weights = weights_for_blocks(len(paired), np.random.default_rng(42), block_size=5, repetitions=7999)
    lo, hi = np.quantile(weights @ paired.to_numpy() / len(paired), [0.025, 0.975])
    return {"effect_bps": paired.mean(), "ci_lo_bps": lo, "ci_hi_bps": hi, "number_of_days": len(paired)}


def reweighted_effect(frame, groups, reference):
    cuts = {}
    for field in ("during_bps", "past_rv_15m"):
        cuts[field] = reference[field].dropna().quantile([.2, .4, .6, .8]).to_numpy()
    rows = frame.assign(quintile=groups)
    for field, cut in cuts.items():
        rows[field + "_bin"] = np.where(rows[field].notna(), np.searchsorted(cut, rows[field]), np.nan)
    rows["time_band"] = pd.cut(rows.hour_msk, [-1, 11, 16, 23], labels=["early", "mid", "late"])
    rows = rows[rows.quintile.isin([1, 5])]
    by = ["month", "time_band", "during_bps_bin", "past_rv_15m_bin", "quintile"]
    strata = rows.groupby(by, observed=True)[TARGET].agg(["mean", "size"]).unstack()
    valid = strata["size"][[1, 5]].min(axis=1).ge(8) & strata["size"].notna().all(axis=1)
    paired = strata.loc[valid, "mean"][5] - strata.loc[valid, "mean"][1]
    weights = strata.loc[valid, "size"][[1, 5]].min(axis=1)
    return {"effect_bps": np.average(paired, weights=weights), "number_of_strata": len(paired),
            "matched_effective_n": int(2 * weights.sum())}


def run(project, cache, out):
    cols = ["ticker", "entry", "snapshot", "secid", "session_date", "month", "hour_msk", "past_rv_15m", FEATURE, TARGET]
    snapshots = pd.read_parquet(out / "oi_prepared_features.parquet", columns=cols)
    minutes, _, _ = load_minutes(project, cache, set(snapshots.secid))
    timing, profile = [], []
    for ticker, frame in snapshots.groupby("ticker", sort=False):
        frame = frame.reset_index(drop=True)
        five_min = pd.Timedelta(minutes=5)
        start = frame.snapshot - five_min
        frame["during_bps"] = bar_return(minutes, frame, start, frame.snapshot)
        previous = bar_return(minutes, frame, start - five_min, start)
        reference = frame[frame.entry.lt(START_EVALUATION)]
        test = frame[frame.entry.ge(START_EVALUATION) & previous.notna() &
                     frame.during_bps.notna() & frame[TARGET].notna()]
        fixed_cuts = reference[FEATURE].dropna().quantile([.2, .4, .6, .8]).to_numpy()
        fixed = pd.Series(np.searchsorted(fixed_cuts, test[FEATURE], side="right") + 1,
                          dtype="Int8", index=test.index).where(test[FEATURE].notna())
        adaptive = bins_from_prior(frame[FEATURE], frame.month, [.2, .4, .6, .8]).loc[test.index]
        for label, groups in [("2025_only", fixed), ("expanding_month", adaptive)]:
            for name, subset in [("all", test), ("jan_may", test[test.month.le("2026-05")]),
                                 ("jun_oct", test[test.month.ge("2026-06")])]:
                days = pd.DatetimeIndex(subset.session_date.unique())
                w = weights_for_blocks(len(days), np.random.default_rng(42), block_size=10, repetitions=7999)
                aligned = groups.reindex(subset.index)
                hi = aligned.eq(5).fillna(False)
                lo = aligned.eq(1).fillna(False)
                res = contrast(subset, [(hi, 1), (lo, -1)], TARGET, w, days)
                timing.append({"ticker": ticker, "cutoffs": label, "sample": name,
                               "check": "pooled_10day_bootstrap", **res})
            candidate = test.assign(quintile=groups)
            for q, block in candidate.groupby("quintile"):
                profile.append({"ticker": ticker, "cutoffs": label, "quintile": int(q), "n": len(block),
                                "mean_bps": block[TARGET].mean(), "median_bps": block[TARGET].median(),
                                "positive_fraction": block[TARGET].gt(0).mean()})
            for name, res in [("equal_weight_paired_days", effects_by_day(test, groups)),
                              ("fine_strata", reweighted_effect(test, groups, reference))]:
                timing.append({"ticker": ticker, "cutoffs": label, "sample": "all", "check": name, **res})
    pd.DataFrame(timing).to_csv(out.parent / "independent_timing_checks.csv", index=False)
    pd.DataFrame(profile).to_csv(out.parent / "independent_quintile_profile.csv", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project", type=Path, required=True)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    run(args.project, args.cache, args.output)
