"""Frozen five-minute NG check. Compare recent price context with/without OI."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FIT_END = pd.Timestamp('2026-01-01')
OLD_END = pd.Timestamp('2026-11-01')
FRESH_END = pd.Timestamp('2026-12-01')
HORIZON = pd.Timedelta(minutes=5)
OI = 'fiz_people_delta_5m'
Y = 'target_5m_bps'
BASE = ['return_last_minute', 'return_previous_minute', 'past_return_15m',
        'past_rv_15m', 'past_log_volume_15m', 'price_during_oi_bps', 'clock_sin', 'clock_cos']
SOURCE = [c for c in BASE if c not in ('clock_sin', 'clock_cos', 'price_during_oi_bps')]
KEYS = ['ticker', 'entry', 'published', 'snapshot', 'secid', 'session_date']
MODELS = {'ridge': lambda: make_pipeline(StandardScaler(), Ridge(alpha=100)),
          'hist': lambda: HistGradientBoostingRegressor(max_iter=100, learning_rate=.05, max_leaf_nodes=15,
                                                         min_samples_leaf=200, l2_regularization=10,
                                                         early_stopping=False, random_state=42)}


def candle_frame(frames):
    p = pd.concat(frames, ignore_index=True).drop_duplicates()
    p['begin'] = pd.to_datetime(p.begin)
    if p.duplicated(['secid','begin']).any():
        raise ValueError('Conflicting candles at an identical SECID/minute.')
    p = p.sort_values(['secid','begin']).reset_index(drop=True)
    gaps = (p.secid.ne(p.secid.shift()) | p.begin.diff().ne(pd.Timedelta(minutes=1))
            | p.begin.dt.normalize().ne(p.begin.shift().dt.normalize()))
    p['segment'] = gaps.cumsum()
    return p.set_index(['secid','begin'])


def state_from_cache(path, contracts):
    frames = []
    with ZipFile(path) as z:
        manifest = pd.read_csv(z.open('data/moex_modern_requests.csv'))
        for r in manifest.itertuples():
            route = r.url.partition('?')[0].split('/')
            if route[-1] != 'candles.json' or route[-2] not in contracts:
                continue
            raw = z.read(r.file)
            if hashlib.sha256(raw).hexdigest() != r.sha256_saved_json:
                raise ValueError(f'Raw candle checksum mismatch: {r.file}')
            block = json.loads(raw)['response']['candles']
            p = pd.DataFrame(block['data'], columns=block['columns'])
            if not p.empty:
                frames.append(p[['begin','open']].assign(secid=route[-2]))
    return candle_frame(frames)


def prepare(panel, minutes):
    panel = panel.sort_values('entry').reset_index(drop=True).copy()
    if not panel.published.lt(panel.entry).all() or not panel.snapshot.le(panel.published).all():
        raise ValueError('Publication ordering violation.')
    if panel.duplicated(['ticker','entry']).any():
        raise ValueError('Repeated decision timestamps within one market.')
    if not panel.entry.eq(panel.published.dt.floor('min') + pd.Timedelta(minutes=1)).all():
        raise ValueError('Unexpected entry minute.')
    def prices_at(times):
        ix = pd.MultiIndex.from_arrays([panel.secid,times],names=['secid','begin'])
        return minutes.reindex(ix).set_axis(panel.index)
    lo, hi = prices_at(panel.snapshot-HORIZON), prices_at(panel.snapshot)
    cont = hi.segment.notna() & lo.segment.eq(hi.segment) & lo.open.gt(0) & hi.open.gt(0)
    panel['price_during_oi_bps'] = 1e4*np.log(hi.open.where(cont)/lo.open.where(cont))
    p0, p1 = prices_at(panel.entry), prices_at(panel.entry+HORIZON)
    same = p0.segment.notna() & p0.segment.eq(p1.segment) & p0.open.gt(0) & p1.open.gt(0)
    real_y = 1e4*np.log(p1.open.where(same)/p0.open.where(same))
    valid = panel[Y].notna()
    # Audit disallows cross-date targets as well as gaps. Compare every labelled row.
    if not np.allclose(real_y[valid], panel.loc[valid,Y], rtol=1e-8, atol=1e-8):
        raise ValueError('The supplied labels disagree with the original minute opens.')
    angle = 2*np.pi*(panel.entry.dt.hour*60 + panel.entry.dt.minute)/1440
    panel['clock_sin'],panel['clock_cos']=np.sin(angle),np.cos(angle)
    return panel.replace([np.inf,-np.inf],np.nan)


def block_interval(daily, block=5):
    values=daily.dropna().to_numpy()
    if len(values)<10:
        return [None,None]
    rng=np.random.default_rng(42)
    n=len(values)
    start=rng.integers(n,size=(7999,(n+block-1)//block))
    ids=((start[...,None]+np.arange(block))%n).reshape(-1,((n+block-1)//block)*block)[:,:n]
    return np.quantile(values[ids].mean(axis=1),[.025,.975]).tolist()


def cutoffs(train):
    return train[OI].quantile([.2,.8]).to_list()


def test_rows(test, cuts, models):
    rows=test[[*KEYS,Y,*BASE,OI]].copy()
    rows['group']=np.select([rows[OI].le(cuts[0]),rows[OI].ge(cuts[1])],['low','high'],default='middle')
    for key,fit in models.items():
        cols=BASE if key.endswith('_base') else BASE+[OI]
        rows[key]=fit.predict(test[cols])
    rows['zero']=0.
    rows['residual']=rows[Y]-rows.ridge_base
    return rows


def fit_model_set(train):
    result={}
    for name,new in MODELS.items():
        for tag,features in [('base',BASE),('oi',BASE+[OI])]:
            result[f'{name}_{tag}']=new().fit(train[features],train[Y])
    return result


def summarize(rows):
    by_day=rows.groupby('session_date')
    metrics=[]
    for field in ['zero','ridge_base','ridge_oi','hist_base','hist_oi']:
        err=rows[field]-rows[Y]
        valid=rows[Y].ne(0)&rows[field].ne(0)
        metrics.append(dict(model=field,n=len(rows),mae_bps=float(err.abs().mean()),rmse_bps=float(np.sqrt((err**2).mean())),
                  direction_pct=float(100*np.mean(np.sign(rows[field][valid])==np.sign(rows[Y][valid]))) if valid.any() else None))
    comparisons=[]
    for name in MODELS:
        delta=(rows[f'{name}_base']-rows[Y]).abs() - (rows[f'{name}_oi']-rows[Y]).abs()
        by=delta.groupby(rows.session_date).mean()
        comparisons.append(dict(model=name,pooled_mae_gain_bps=float(delta.mean()),daily_mae_gain_bps=float(by.mean()),ci_95_bps=block_interval(by)))
    effects=[]
    tails=rows[rows.group.ne('middle')]
    for field in [Y,'residual']:
        by_group=tails.groupby(['session_date','group'])[field].agg(['mean','size']).unstack().reindex(columns=pd.MultiIndex.from_product([['mean','size'],['low','high']]))
        eligible=by_group['size'].min(axis=1,skipna=False).ge(3)
        contrast=(by_group['mean']['high']-by_group['mean']['low']).where(eligible).dropna()
        means=tails.groupby('group')[field].mean()
        effects.append(dict(target=field,n_paired_days=len(contrast),
                            daily_high_minus_low_bps=float(contrast.mean()) if len(contrast) else None,
                            pooled_high_minus_low_bps=float(means.get('high')-means.get('low')) if len(means)==2 else None,
                            ci_95_bps=block_interval(contrast)))
    return dict(n=len(rows),calendar_days=by_day.ngroups,groups={str(k):int(v) for k,v in rows.group.value_counts().items()},
                metrics=metrics,incremental_mae=comparisons,tail_effects=effects)


def run(panel, cache, out, fresh=None, fresh_minutes=None):
    out.mkdir(parents=True,exist_ok=True)
    all_old=pd.read_parquet(panel,columns=[*KEYS,*SOURCE,OI,Y])
    if all_old.entry.ge(OLD_END).any():
        raise ValueError('Archive must stop before November.')
    old=prepare(all_old,state_from_cache(cache,set(all_old.secid)))
    complete=old.dropna(subset=[Y,OI,*BASE])
    checks={}
    frozen={}
    for ticker,market in complete.groupby('ticker'):
        train=market[market.entry+HORIZON<FIT_END]
        hold=market[market.entry.ge(FIT_END)&(market.entry+HORIZON<OLD_END)]
        cuts=cutoffs(train)
        models=fit_model_set(train)
        rows=test_rows(hold,cuts,models)
        tally=summarize(rows)
        tally['train_n']=len(train)
        tally['retained_archive_rows_fraction']=len(market)/sum(old.ticker.eq(ticker))
        checks[ticker]=tally
        frozen[ticker]=(cuts,models)
        rows[['entry','session_date','secid','group',Y,'ridge_base','ridge_oi','hist_base','hist_oi','residual']].to_csv(out/f'{ticker}_archive_predictions.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    coverage={'status':'no_fresh_data'}
    if fresh:
        if not fresh_minutes:
            raise ValueError('--fresh-minutes is required with --fresh')
        panel2=pd.read_parquet(fresh,columns=[*KEYS,*SOURCE,OI,Y])
        if set(panel2.ticker)!={'NG'} or not panel2.entry.ge(OLD_END).all() or not (panel2.entry+HORIZON<FRESH_END).all():
            raise ValueError('The frozen confirmation window is NG, November 2026 only.')
        mins=pd.read_parquet(fresh_minutes,columns=['secid','begin','open'])
        prepared=prepare(panel2,candle_frame([mins])).dropna(subset=[Y,OI,*BASE])
        if len(prepared):
            rows=test_rows(prepared,*frozen['NG'])
            evaluation=summarize(rows)
            low=evaluation['groups'].get('low',0)
            high=evaluation['groups'].get('high',0)
            enough=(evaluation['calendar_days']>=18 and min(low,high)>=300 and evaluation['tail_effects'][0]['n_paired_days']>=15)
            coverage={'status':'scored' if enough else 'insufficient_coverage', 'result':evaluation if enough else None,
                      'days':evaluation['calendar_days'],'low':low,'high':high}
            if enough:
                upper=evaluation['tail_effects'][0]['ci_95_bps'][1]
                coverage['primary_supported']=upper is not None and upper<0
    report={'protocol':'NG holdout v1', 'calibration_end_exclusive':str(FIT_END), 'historical_end_exclusive':str(OLD_END),
            'fresh_window':['2026-11-01','2026-12-01'], 'primary':'NG equal-day high-minus-low raw five-minute return',
            'primary_direction':'negative', 'cutoffs_by_ticker':{t:v[0] for t,v in frozen.items()},
            'price_context':BASE,'oi_feature':OI,'historical':checks,'fresh':coverage}
    (out/'results.json').write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n')
    print(json.dumps({key:data['tail_effects'] for key,data in checks.items()},indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--panel',type=Path,required=True)
    parser.add_argument('--cache',type=Path,required=True)
    parser.add_argument('--out',type=Path,default=Path('output'))
    parser.add_argument('--fresh',type=Path)
    parser.add_argument('--fresh-minutes',type=Path)
    args=parser.parse_args()
    run(args.panel,args.cache,args.out,args.fresh,args.fresh_minutes)
