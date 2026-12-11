"""Compare raw volume to a point-in-time same-clock volume surprise, as OI moderators."""
from pathlib import Path

import numpy as np
import pandas as pd

from oi_feature_audit import START_EVALUATION, bins_from_prior, contrast, holm, weights_for_blocks

FEATURES = ('fiz_people_delta_5m', 'yur_contracts_delta_5m')
CONTEXTS = ('past_log_volume_15m', 'same_clock_volume_surprise')
TARGETS = ('target_bps', 'abs_target_bps')
REQUIRED = ('ticker', 'entry', 'session_date', 'month', *FEATURES, CONTEXTS[0], *TARGETS)


def same_clock_volume_surprise(rows):
    clock = rows.entry.dt.hour * 4 + rows.entry.dt.minute // 15
    current = rows.assign(clock_bucket=clock)
    typical_window = (
        current.groupby(['clock_bucket', 'session_date'], sort=True).past_log_volume_15m.median()
        .rename('daily_clock_volume').reset_index().sort_values(['clock_bucket', 'session_date'])
    )
    typical_window['prior_typical'] = typical_window.groupby('clock_bucket').daily_clock_volume.transform(
        lambda x: x.shift().rolling(20, min_periods=5).median()
    )
    baseline = typical_window.set_index(['clock_bucket', 'session_date']).prior_typical
    typical = baseline.reindex(pd.MultiIndex.from_frame(current[['clock_bucket', 'session_date']]))
    return rows.past_log_volume_15m - typical.set_axis(rows.index)


def run(folder):
    frame = pd.read_parquet(folder / 'oi_prepared_features.parquet', columns=REQUIRED)
    results, monthly = [], []
    for ticker, raw in frame.groupby('ticker', sort=False):
        data = raw.reset_index(drop=True).copy()
        data['same_clock_volume_surprise'] = same_clock_volume_surprise(data)
        # Compare both context definitions only on common observations.
        paired = data.same_clock_volume_surprise.notna() & data.past_log_volume_15m.notna()
        test = data.loc[data.entry.ge(START_EVALUATION) & paired]
        days = pd.DatetimeIndex(test.session_date.unique())
        weights = weights_for_blocks(len(days), np.random.default_rng(42))
        terciles = [1/3, 2/3]
        fractions = {name: bins_from_prior(data[name].where(paired), data.month, terciles).loc[test.index]
                     for name in (*FEATURES, *CONTEXTS)}
        for feature in FEATURES:
            oi_group = fractions[feature]
            for context in CONTEXTS:
                volume_group = fractions[context]
                cells = [((oi_group.eq(i) & volume_group.eq(j)).fillna(False), sign)
                         for i, j, sign in ((3, 3, 1), (1, 3, -1), (3, 1, -1), (1, 1, 1))]
                for target in TARGETS:
                    out = contrast(test, cells, target, weights, days)
                    if out:
                        results.append({'ticker': ticker, 'oi_feature': feature, 'context': context,
                                        'target': target, **out})
                    for month, rows in test.groupby('month', sort=True):
                        samples = [rows.loc[flag.loc[rows.index], target].dropna() for flag, _ in cells]
                        if min(map(len, samples)) >= 30:
                            monthly.append({'ticker': ticker, 'oi_feature': feature, 'context': context,
                                            'target': target, 'month': month,
                                            'effect_bps': sum(s.mean()*sgn for s, (_, sgn) in zip(samples,cells)),
                                            'min_cell_n': min(map(len, samples))})
    holm(pd.DataFrame(results)).to_csv(folder / 'volume_surprise_sensitivity.csv', index=False)
    pd.DataFrame(monthly).to_csv(folder / 'volume_surprise_monthly.csv', index=False)


if __name__ == '__main__':
    run(Path(__file__).parent / 'results')
