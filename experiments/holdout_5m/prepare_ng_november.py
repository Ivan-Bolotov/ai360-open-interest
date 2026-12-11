"""Download public ISS blocks and prepare the frozen November NG input."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time
from zipfile import ZipFile

import httpx
import numpy as np
import pandas as pd

FROM, UNTIL = '2026-11-01', '2026-11-30'
SERIES = ('NGX6', 'NGZ6', 'NGF7')
ISS = 'https://iss.moex.com/iss'
ROUTE = '/engines/futures/markets/forts/securities/'
MINUTE = pd.Timedelta(minutes=1)


class ISSReader:
    def __init__(self, path):
        self.path = Path(path)
        self.path.mkdir(exist_ok=True, parents=True)
        self.client = httpx.Client(timeout=14, follow_redirects=True)

    def block(self, route, kind, page_limit, **params):
        seen, parts, offset = set(), [], 0
        for _ in range(500):
            url = str(httpx.URL(ISS + route, params={**params, 'start':offset, 'iss.meta':'off'}))
            cache = self.path / (hashlib.sha256(url.encode()).hexdigest()+'.json')
            if cache.exists():
                saved=json.loads(cache.read_text())
                if saved['url']!=url:raise ValueError(cache)
                data=saved['response']
            else:
                res=self.client.get(url)
                res.raise_for_status()
                data=res.json()
                if kind not in data:raise ValueError(f'No {kind} block in {url}')
                cache.write_text(json.dumps({'url':url,'response':data},ensure_ascii=False))
                time.sleep(.45)
            item=data[kind]
            rows=item['data']
            key=hashlib.sha256(json.dumps(rows).encode()).hexdigest()
            if rows and key in seen:raise ValueError(f'Repeated ISS page: {url}')
            seen.add(key)
            parts.append(pd.DataFrame(rows,columns=item['columns']))
            if len(rows)<page_limit:return pd.concat(parts,ignore_index=True)
            offset+=len(rows)
        raise ValueError(f'Page limit exceeded: {route}')


def prices_and_context(candles):
    p=candles[['secid','begin','open','close','volume']].drop_duplicates().copy()
    p['begin']=pd.to_datetime(p.begin)
    if p.duplicated(['secid','begin']).any():raise ValueError('Conflicting candles')
    p=p.sort_values(['secid','begin']).reset_index(drop=True)
    split=(p.secid.ne(p.secid.shift())|p.begin.dt.normalize().ne(p.begin.shift().dt.normalize())|p.begin.diff().ne(MINUTE))
    p['segment']=split.cumsum()
    log=np.log(p.close.where(p.close.gt(0)))
    by=log.groupby(p.segment)
    changes=by.diff()*1e4
    p['past_return_15m']=by.diff(15)*1e4
    p['past_rv_15m']=changes.pow(2).groupby(p.segment).rolling(15,min_periods=15).sum().reset_index(level=0,drop=True).pow(.5)
    p['past_log_volume_15m']=np.log1p(p.volume.where(p.volume.ge(0)).groupby(p.segment).rolling(15,min_periods=15).sum().reset_index(level=0,drop=True))
    return p.set_index(['secid','begin'])


def build(oi, candles, daily):
    p=prices_and_context(candles)
    key=['sess_id','seqnum','clgroup']
    cols=key+['tradedate','tradetime','systime','pos','pos_long','pos_long_num','pos_short_num','pos_short']
    oi=oi[cols].drop_duplicates().copy()
    oi['clgroup']=oi.clgroup.str.lower()
    if oi.duplicated(key).any():raise ValueError('Conflicting groups in FUTOI packet')
    oi['snapshot']=pd.to_datetime(oi.tradedate+' '+oi.tradetime).dt.floor('min')
    oi['published']=pd.to_datetime(oi.systime)
    wide=oi.pivot(index=key[:2],columns='clgroup',values=['pos','pos_long','pos_long_num','pos_short_num','pos_short'])
    wide.columns=[f'{group}_{field}' for field,group in wide.columns]
    wide=wide.join(oi.groupby(key[:2])[['snapshot','published']].max()).dropna().reset_index()
    total=wide.fiz_pos_long+wide.yur_pos_long
    balanced=(wide.fiz_pos+wide.yur_pos).abs()/total.clip(lower=1)<=.005
    wide=wide[balanced].sort_values(['snapshot','published','seqnum']).drop_duplicates('snapshot',keep='last').copy()
    wide=wide.loc[(wide.published-wide.snapshot).dt.total_seconds().between(0,60)].copy()
    wide['session_date']=wide.snapshot.dt.normalize()
    wide['entry']=wide.published.dt.floor('min')+MINUTE
    wide=wide[wide.entry.dt.normalize().eq(wide.session_date)].copy()
    dates=daily.copy()
    dates['TRADEDATE']=pd.to_datetime(dates.TRADEDATE)
    dates=dates.groupby(['TRADEDATE','SECID']).VOLUME.sum().reset_index()
    lead=dates.sort_values(['TRADEDATE','VOLUME','SECID'],ascending=[True,False,True]).drop_duplicates('TRADEDATE')
    lead=lead[lead.VOLUME.gt(0)].rename(columns={'TRADEDATE':'selection_date','SECID':'secid'})
    wide=pd.merge_asof(wide.sort_values('session_date'),lead[['selection_date','secid']].sort_values('selection_date'),left_on='session_date',right_on='selection_date',allow_exact_matches=False)
    wide=wide.dropna(subset=['secid']).sort_values('entry').reset_index(drop=True)
    if not wide.selection_date.lt(wide.session_date).all():raise ValueError('Using volume from the day of decision')
    def at(mins,field):
        ix=pd.MultiIndex.from_arrays([wide.secid,wide.entry+mins*MINUTE],names=p.index.names)
        return p[field].reindex(ix).to_numpy()
    start,end=at(0,'open'),at(5,'open')
    eligible=wide.entry.sub(3*MINUTE).dt.normalize().eq((wide.entry+15*MINUTE).dt.normalize())
    # Match the older audit panel's common support, including availability of the 15-minute label.
    support=np.column_stack([start,at(15,'open'),at(-1,'close'),at(-2,'close'),at(-3,'close')])
    a,b,c=support[:,2:].T
    with np.errstate(divide='ignore',invalid='ignore'):
        wide['return_last_minute']=1e4*np.log(a/b)
        wide['return_previous_minute']=1e4*np.log(b/c)
        r5=1e4*np.log(end/start)
    wide['target_5m_bps']=np.where((at(0,'segment')==at(5,'segment'))&(end>0),r5,np.nan)
    for name in ['past_return_15m','past_rv_15m','past_log_volume_15m']:
        wide[name]=at(-1,name)
    good_ratios=wide.fiz_pos_short_num.abs().gt(0)&wide.yur_pos_short.abs().gt(0)
    log=np.log(wide.fiz_pos_long_num.abs().where(wide.fiz_pos_long_num.ne(0))/wide.fiz_pos_short_num.abs().where(good_ratios))
    wide['raw_log_fiz']=log
    previous=wide.set_index('snapshot').reindex(wide.snapshot-5*MINUTE).reset_index(drop=True)
    same=previous.secid.eq(wide.secid)&previous.sess_id.eq(wide.sess_id)&previous.published.lt(wide.entry)
    wide=wide.assign(fiz_people_delta_5m=(wide.raw_log_fiz-previous.raw_log_fiz).where(same))
    wide=wide[eligible & (support>0).all(axis=1)&good_ratios&wide.fiz_people_delta_5m.notna()].drop_duplicates('entry',keep='last').copy()
    breaks=wide.snapshot.diff().ne(5*MINUTE)|wide.secid.ne(wide.secid.shift())|wide.sess_id.ne(wide.sess_id.shift())|wide.session_date.ne(wide.session_date.shift())
    wide['fiz_people_delta_5m']=wide.raw_log_fiz.diff().where(~breaks)
    keep=['ticker','entry','published','snapshot','secid','session_date','return_last_minute','return_previous_minute','past_return_15m','past_rv_15m','past_log_volume_15m','fiz_people_delta_5m','target_5m_bps']
    return wide.assign(ticker='NG')[keep].replace([np.inf,-np.inf],np.nan)


def run(path):
    iss=ISSReader(path/'requests')
    try:
        history=pd.concat([iss.block('/history'+ROUTE+s+'.json','history',100,**{'from':'2026-10-19','till':UNTIL}) for s in SERIES])
        dates=pd.date_range(FROM,UNTIL).strftime('%Y-%m-%d')
        interest=pd.concat([iss.block('/analyticalproducts/futoi/securities/NG.json','futoi',1000,**{'from':d,'till':d}) for d in dates])
        quotes=pd.concat([iss.block(ROUTE+s+'/candles.json','candles',500,**{'from':FROM,'till':UNTIL,'interval':1}).assign(secid=s) for s in SERIES])
    finally:
        iss.client.close()
    if interest.empty or quotes.empty or history.empty:raise ValueError('One of the required ISS datasets is empty.')
    samples=build(interest,quotes,history)
    if samples.empty:raise ValueError('No matching NG observations after availability and series checks.')
    samples.to_parquet(path/'ng_november.parquet',index=False)
    quotes[['secid','begin','open']].drop_duplicates().to_parquet(path/'ng_november_minutes.parquet',index=False)
    print(len(samples),'rows',samples.session_date.nunique(),'dates',sorted(samples.secid.unique()))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=Path('november'))
    run(parser.parse_args().out)
