"""Exercise the November input builder using original, already available ISS data."""
from pathlib import Path
import json
from zipfile import ZipFile

import numpy as np
import pandas as pd
from prepare_ng_november import build


def run(cache, audit, output):
    start,end='2026-10-19','2026-10-30'
    series={'NGV6','NGX6','NGZ6','NGF7'}
    all_rows={'futoi':[], 'candles':[], 'history':[]}
    with ZipFile(cache) as z:
        m=pd.read_csv(z.open('data/moex_modern_requests.csv'))
        for row in m.itertuples():
            route=row.url.partition('?')[0]
            secid=route.split('/')[-2] if route.endswith('/candles.json') else route.split('/')[-1].removesuffix('.json')
            if '/futoi/' in route and secid=='NG' and 'from=2026-10-' in row.url:
                kind='futoi'
            elif route.endswith('/candles.json') and secid in series:
                kind='candles'
            elif '/history/' in route and secid in series:
                kind='history'
            else:continue
            response=json.loads(z.read(row.file))['response'][kind]
            tab=pd.DataFrame(response['data'],columns=response['columns'])
            if not tab.empty:
                all_rows[kind].append(tab.assign(secid=secid) if kind=='candles' else tab)
    frames={k:pd.concat(v,ignore_index=True) for k,v in all_rows.items()}
    frames['futoi']=frames['futoi'][frames['futoi'].tradedate.between(start,end)]
    samples=build(frames['futoi'],frames['candles'],frames['history'])
    cols=['ticker','entry','secid','target_5m_bps','fiz_people_delta_5m','past_return_15m','past_rv_15m','past_log_volume_15m']
    ref=pd.read_parquet(audit,columns=cols).query("ticker == 'NG'")
    joined=samples.merge(ref,on=['entry','secid'],suffixes=('_new','_audit'))
    check={}
    for key in cols[3:]:
        known=joined[[key+'_new',key+'_audit']].dropna()
        error=np.abs(known.iloc[:,0]-known.iloc[:,1])
        if len(known)<100 or error.max()>1e-8:raise ValueError((key,len(known),error.max()))
        check[key]={'compared':len(known),'max_abs_difference':float(error.max())}
    result={'sample':'Already seen October dates only','built_rows':len(samples),'matched_keys':len(joined),'checks':check}
    (output/'builder_verification.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))


if __name__=='__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--panel', type=Path, required=True)
    parser.add_argument('--out', type=Path, default=Path('results'))
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    run(args.cache, args.panel, args.out)
