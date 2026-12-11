"""Check whether reversals are concentrated in simple price regimes."""
from pathlib import Path

import numpy as np
import pandas as pd

from level_analysis import PRIMARY

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'level_analysis'
OUT = ROOT / 'results'
SEASONS = {1:'winter',2:'winter',3:'spring',4:'spring',5:'spring',6:'summer',
           7:'summer',8:'summer',9:'autumn',10:'autumn',11:'autumn',12:'winter'}


def describe(panel):
    p = panel.loc[panel.publication_verified].sort_values('snapshot').copy()
    same_series = p.secid.eq(p.secid.shift())
    exact_5min = p.snapshot.diff().eq(pd.Timedelta(minutes=5))
    p['move'] = np.log(p.p0 / p.p0.shift()).where(same_series & exact_5min) * 1e4
    for period, group in p.groupby('week'):
        move = group.move.dropna()
        if len(move) < 70 or not move.abs().sum():
            continue
        yield {'period': period, 'n_moves': len(move), 'contracts_in_panel': group.secid.nunique(),
               'directionality': abs(move.sum()) / move.abs().sum(),
               'rms_5m_bps': np.sqrt(np.mean(move ** 2)),
               'max_5m_bps': move.abs().max(),
               'p15_fraction': group.p15.notna().mean()}


def main():
    w = pd.read_csv(BASE / 'results/correlations.csv')
    w = w[w.scope.eq('verified_2025_26') & w.frequency.eq('week') & w['transform'].eq('raw') & w.feature.isin(PRIMARY)].copy()
    price_diagnostics = []
    for ticker in ('NG','NR','BR'):
        panel = pd.read_parquet(BASE / f'data/{ticker}_panel.parquet', columns=['publication_verified','snapshot','secid','p0','p15','week'])
        price_diagnostics.extend(dict(ticker=ticker, **row) for row in describe(panel))
    q = pd.DataFrame(price_diagnostics)
    # Tertiles describe the available sample. Boundaries are fixed across both features of each instrument.
    for name in ('directionality','rms_5m_bps','max_5m_bps'):
        q[f'{name}_tertile'] = q.groupby('ticker')[name].transform(lambda x: pd.qcut(x, 3, labels=['low','mid','high']).astype(str))
    data = w.merge(q, on=['ticker','period'], how='left', validate='many_to_one')
    start = pd.to_datetime(data.period.str[:10])
    data['season'] = (start + pd.Timedelta(days=3)).dt.month.map(SEASONS)
    data['opposite_sign'] = data.pearson_price15.mul(data.feature.map(PRIMARY)).lt(0)
    data.to_csv(OUT / 'weekly_regime_diagnostics.csv', index=False)
    rows = []
    for key in ('season','directionality_tertile','rms_5m_bps_tertile','max_5m_bps_tertile','contracts_in_panel'):
        g = data.groupby(['ticker','feature',key]).agg(weeks=('opposite_sign','size'), reverse=('opposite_sign','sum'),
                  median_r=('pearson_price15','median')).reset_index().rename(columns={key:'bucket'})
        g['reverse_fraction'] = g.reverse / g.weeks
        rows.append(g.assign(regime=key))
    pd.concat(rows, ignore_index=True).to_csv(OUT / 'regime_counts.csv',index=False)
    pivot = data.pivot(index=['ticker','period'],columns='feature', values='pearson_price15').reset_index()
    flip = pivot[pivot.fiz_people.gt(0) & pivot.yur_contracts.lt(0)].merge(q,on=['ticker','period'],how='left')
    flip.to_csv(OUT / 'joint_reversals.csv',index=False)
    print(f'{len(data)} weekly estimates, {len(flip)} simultaneous sign reversals')


if __name__ == '__main__':
    main()
