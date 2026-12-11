"""Compare price moves before, during and after a measured OI change."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from oi_feature_audit import START_EVALUATION, bins_from_prior, contrast, holm, load_minutes, minute_lookup, weights_for_blocks

HORIZONS = (5, 15, 30, 60)
OI_FEATURES = ('fiz_people_delta_5m', 'yur_contracts_delta_5m', 'oi_log_total_delta_5m')


def bar_return(minutes, frame, start_time, end_time):
    start = minute_lookup(minutes, frame, start_time, ('open', 'minute_segment'))
    end = minute_lookup(minutes, frame, end_time, ('open', 'minute_segment'))
    valid = start.minute_segment.notna() & end.minute_segment.eq(start.minute_segment)
    ratio = end.open.where(valid & end.open.gt(0)) / start.open.where(start.open.gt(0))
    return np.log(ratio) * 10_000


def stratified_sensitivity(frame, strata, high, low, target):
    keep = frame[target].notna() & strata.notna() & (high | low)
    rows = frame.loc[keep, [target]].assign(stratum=strata[keep], high=high[keep].astype(bool))
    means = rows.groupby(['stratum', 'high'], observed=True)[target].mean().unstack()
    count = rows.groupby(['stratum', 'high'], observed=True)[target].size().unstack(fill_value=0)
    if False not in count.columns or True not in count.columns:
        return np.nan, 0, 0
    eligible = count.reindex(columns=[False, True]).min(axis=1).ge(15)
    weight = count.loc[eligible].reindex(columns=[False, True]).min(axis=1)
    if not len(weight):
        return np.nan, 0, 0
    estimate = np.average((means[True] - means[False]).loc[eligible], weights=weight)
    return estimate, int(eligible.sum()), int(2 * weight.sum())


def run_timing(project, cache, output):
    cols = ['ticker', 'entry', 'snapshot', 'secid', 'session_date', 'month', 'hour_msk',
            'past_rv_15m', *OI_FEATURES]
    all_rows = pd.read_parquet(output / 'oi_prepared_features.parquet', columns=cols)
    minutes, _, _ = load_minutes(project, cache, set(all_rows.secid))
    direction, monthly = [], []
    for ticker, frame in all_rows.groupby('ticker', sort=False):
        print(f'{ticker}: forward / reverse timing', flush=True)
        frame = frame.reset_index(drop=True)
        oi_start = frame.snapshot - pd.Timedelta(minutes=5)
        frame['during_oi_bps'] = bar_return(minutes, frame, oi_start, frame.snapshot)
        for h in HORIZONS:
            delta = pd.Timedelta(minutes=h)
            frame[f'before_{h}m_bps'] = bar_return(minutes, frame, oi_start - delta, oi_start)
            frame[f'after_{h}m_bps'] = bar_return(minutes, frame, frame.entry, frame.entry + delta)
        test = frame[frame.entry.ge(START_EVALUATION)]
        days = pd.DatetimeIndex(test.session_date.unique())
        weights = weights_for_blocks(len(days), np.random.default_rng(42))
        past_vol = bins_from_prior(frame.past_rv_15m, frame.month, [1/3, 2/3])
        during = bins_from_prior(frame.during_oi_bps, frame.month, [1/3, 2/3])
        time_band = pd.cut(frame.hour_msk, [-1, 11, 16, 23], labels=['early', 'mid', 'late'])
        strata = (frame.month.astype('string') + ':' + time_band.astype('string') + ':' +
                  past_vol.astype('string') + ':' + during.astype('string')).loc[test.index]
        for feature in OI_FEATURES:
            q = bins_from_prior(frame[feature], frame.month, [.20, .40, .60, .80]).loc[test.index]
            for h in HORIZONS:
                before, after = f'before_{h}m_bps', f'after_{h}m_bps'
                shared = test[before].notna() & test.during_oi_bps.notna() & test[after].notna()
                high, low = (q.eq(k).fillna(False) & shared for k in (5, 1))
                for window, target in [('before', before), ('during', 'during_oi_bps'), ('after', after)]:
                    result = contrast(test, [(high, 1), (low, -1)], target, weights, days)
                    if not result:
                        continue
                    conditioned = (np.nan, 0, 0)
                    if window == 'after':
                        conditioned = stratified_sensitivity(test, strata, high, low, target)
                    direction.append({'ticker': ticker, 'feature': feature, 'horizon_mins': h,
                                      'window': window, **result,
                                      'stratified_effect_bps': conditioned[0],
                                      'matched_strata': conditioned[1], 'matched_effective_n': conditioned[2]})
                    for month, rows in test.groupby('month', sort=True):
                        hi, lo = rows.loc[high, target], rows.loc[low, target]
                        if min(len(hi), len(lo)) >= 30:
                            monthly.append({'ticker': ticker, 'feature': feature, 'horizon_mins': h,
                                            'window': window, 'month': month,
                                            'effect_bps': hi.mean() - lo.mean(), 'n': len(hi) + len(lo)})
    holm(pd.DataFrame(direction)).to_csv(output / 'timing_effects.csv', index=False)
    pd.DataFrame(monthly).to_csv(output / 'timing_monthly.csv', index=False)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project', type=Path, required=True)
    p.add_argument('--cache', type=Path, required=True)
    p.add_argument('--output', type=Path, default=Path('results'))
    a = p.parse_args()
    run_timing(a.project, a.cache, a.output)
