"""Sensitivity checks on selected effects and a feature/label manifest."""
from pathlib import Path

import numpy as np
import pandas as pd

from oi_feature_audit import START_EVALUATION, bins_from_prior, contrast, weights_for_blocks
from oi_timing_audit import bar_return, load_minutes


CASES = (
    ('NG', 'fiz_people_delta_5m', None, 'future_5m'),
    ('NR', 'fiz_people_delta_5m', None, 'future_5m'),
    ('NG', 'fiz_people_delta_5m', 'past_return_15m', 'abs_target_bps'),
    ('NR', 'fiz_people_delta_5m', 'past_return_15m', 'abs_target_bps'),
    ('NR', 'fiz_people_robust_z', 'past_return_15m', 'abs_target_bps'),
    ('BR', 'yur_contracts_delta_5m', 'past_log_volume_15m', 'abs_target_bps'),
)
LABELS = {'target_bps', 'abs_target_bps', 'target_5m_bps', 'target_60m_bps', 'exit', 'exit_open', 'entry_open'}
META = {'ticker', 'entry', 'published', 'session_date', 'snapshot', 'secid', 'sess_id', 'month'}


def run_sensitivity(project, cache, out):
    x = pd.read_parquet(out / 'oi_prepared_features.parquet')
    manifest = []
    for name in x:
        role = 'label_or_execution_price' if name in LABELS else 'key' if name in META else 'feature'
        manifest.append({'column': name, 'role': role, 'dtype': str(x[name].dtype)})
    pd.DataFrame(manifest).to_csv(out / 'column_roles.csv', index=False)
    minutes, _, _ = load_minutes(project, cache, set(x.secid))
    results, monthly = [], []
    for ticker, oi, context, target in CASES:
        frame = x[x.ticker.eq(ticker)].reset_index(drop=True)
        oi_bins = bins_from_prior(frame[oi], frame.month, [.20, .40, .60, .80] if context is None else [1/3, 2/3])
        if context is None:
            h = pd.Timedelta(minutes=5)
            oi_start = frame.snapshot - h
            pre = bar_return(minutes, frame, oi_start - h, oi_start)
            during = bar_return(minutes, frame, oi_start, frame.snapshot)
            frame[target] = frame.target_5m_bps.where(pre.notna() & during.notna())
            flags = [(oi_bins.eq(5).fillna(False), 1), (oi_bins.eq(1).fillna(False), -1)]
        else:
            ctx_bins = bins_from_prior(frame[context], frame.month, [1/3, 2/3])
            flags = [((oi_bins.eq(a) & ctx_bins.eq(b)).fillna(False), sign)
                     for a, b, sign in ((3, 3, 1), (1, 3, -1), (3, 1, -1), (1, 1, 1))]
        ref = frame.loc[frame.entry.lt(START_EVALUATION), target].dropna()
        lo, hi = ref.quantile([.01, .99])
        frame['label_clipped'] = frame[target].clip(lo, hi)
        test = frame[frame.entry.ge(START_EVALUATION)]
        for month, m in test.groupby('month', sort=True):
            samples = [m.loc[mask, target].dropna() for mask, _ in flags]
            if min(map(len, samples)) >= 30:
                monthly.append({'ticker': ticker, 'feature': oi, 'context': context, 'target': target,
                                'month': month, 'min_n': min(map(len, samples)),
                                'effect_bps': sum(s.mean() * sign for s, (_, sign) in zip(samples, flags))})
        for label, rows in [('all', test), ('jan_may', test[test.month.le('2026-05')]),
                            ('jun_oct', test[test.month.ge('2026-06')])]:
            days = pd.DatetimeIndex(rows.session_date.unique())
            for block in (1, 5, 10):
                boot = weights_for_blocks(len(days), np.random.default_rng(42), block_size=block, repetitions=3999)
                for name in (target, 'label_clipped'):
                    r = contrast(rows, flags, name, boot, days)
                    if r:
                        results.append({'ticker': ticker, 'feature': oi, 'context': context,
                                        'target': target, 'sample': label, 'block_days': block,
                                        'clipped_label': name == 'label_clipped', **r})
    pd.DataFrame(results).to_csv(out / 'selected_sensitivity.csv', index=False)
    pd.DataFrame(monthly).to_csv(out / 'selected_monthly.csv', index=False)
    future = x[x.entry.ge(START_EVALUATION)].pivot(index='entry', columns='ticker', values='target_5m_bps')
    pair = future[['NG','NR']].dropna()
    print('Gas dependency',len(pair),pair.corr().iloc[0,1],flush=True)
    pd.DataFrame([{'market_1':'NG', 'market_2':'NR', 'horizon_mins':5, 'shared_times':len(pair),
                   'pearson':pair.NG.corr(pair.NR), 'spearman':pair.NG.corr(pair.NR, method='spearman')}]).to_csv(
                       out / 'market_dependence.csv', index=False)
    extremes = x.assign(magnitude=x.target_bps.abs()).sort_values('magnitude', ascending=False)
    cols = ['ticker','entry','exit','secid','entry_open','exit_open','target_bps','past_rv_15m','past_log_volume_15m']
    extremes.groupby('ticker', sort=False).head(20)[cols].to_csv(out / 'extreme_returns.csv', index=False)


if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project', type=Path, required=True)
    p.add_argument('--cache', type=Path, required=True)
    p.add_argument('--output', type=Path, default=Path('results'))
    a = p.parse_args()
    run_sensitivity(a.project, a.cache, a.output)
