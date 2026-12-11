"""Rebuild November NG features with the same transforms as the archived audit."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from urllib.parse import urlparse
from zipfile import ZipFile

import numpy as np
import pandas as pd

from oi_event_magnitude import FIELDS

SERIES = ('NGX6', 'NGZ6', 'NGF7')
CACHE_SERIES = ('NGV6', *SERIES)
START, END = '2026-11-01', '2026-11-30'


def archived_responses(path, start, end):
    rows = {kind: [] for kind in ('futoi', 'candles', 'history')}
    with ZipFile(path) as archive:
        manifest = pd.read_csv(archive.open('data/moex_modern_requests.csv'))
        for request in manifest.itertuples():
            url = urlparse(request.url)
            route = url.path
            security = route.split('/')[-1].removesuffix('.json')
            if '/futoi/' in route and security == 'NG' and 'from=2026-10-' in url.query:
                kind = 'futoi'
            elif route.endswith('/candles.json') and route.split('/')[-2] in CACHE_SERIES:
                kind = 'candles'
                security = route.split('/')[-2]
            elif '/history/' in route and security in CACHE_SERIES:
                kind = 'history'
            else:
                continue
            block = json.loads(archive.read(request.file))['response'][kind]
            if block['data']:
                data = pd.DataFrame(block['data'], columns=block['columns'])
                rows[kind].append(data.assign(secid=security) if kind == 'candles' else data)
    frames = {name: pd.concat(parts, ignore_index=True) for name, parts in rows.items()}
    frames['futoi'] = frames['futoi'][frames['futoi'].tradedate.between(start, end)]
    return frames


def fresh_responses(reader, route, start, end):
    warmup = (pd.Timestamp(start) - pd.Timedelta(days=21)).strftime('%Y-%m-%d')
    daily = pd.concat([reader.block('/history' + route + s + '.json', 'history', 100,
                                    **{'from': warmup, 'till': end}) for s in SERIES])
    interest = pd.concat([reader.block('/analyticalproducts/futoi/securities/NG.json',
                                       'futoi', 1000, **{'from': day, 'till': day})
                          for day in pd.date_range(start, end).strftime('%Y-%m-%d')])
    candles = pd.concat([reader.block(route + s + '/candles.json', 'candles', 500,
                                      **{'from': start, 'till': end, 'interval': 1}).assign(secid=s)
                         for s in SERIES])
    return dict(history=daily, futoi=interest, candles=candles)


def verify(prepared, reference):
    archived = pd.read_parquet(reference, columns=['secid', *FIELDS]).query("ticker == 'NG'")
    keys = ['ticker', 'entry', 'secid']
    expected = archived[archived.entry.between(prepared.entry.min(), prepared.entry.max())]
    merged = prepared.merge(expected, on=keys, suffixes=('_fresh', '_archive'), validate='one_to_one')
    if len(merged) < 100 or len(merged) / len(expected) < .99:
        raise ValueError(f'October overlap insufficient: {len(merged)} of {len(expected)}')
    checks = {}
    for field in sorted(set(FIELDS) - set(keys)):
        fresh, old = merged[f'{field}_fresh'], merged[f'{field}_archive']
        if field == 'exit':
            passed = fresh.eq(old).all()
        else:
            passed = np.allclose(fresh, old, rtol=0, atol=1e-8, equal_nan=True)
        if not passed:
            raise ValueError(f'October comparison differs for {field}')
        checks[field] = int(fresh.notna().sum())
    return dict(built_rows=len(prepared), reference_rows=len(expected), matched_rows=len(merged),
                matching_nonempty_values=checks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--submission-root', type=Path, required=True)
    parser.add_argument('--audit-root', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--cache-check', type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    sys.path[:0] = [str(args.submission_root.resolve() / 'src'),
                    str(args.submission_root.resolve() / 'experiments/holdout_5m'),
                    str(args.audit_root.resolve())]

    from contract_study import select_series
    from cross_group_oi import forecast_input, ratios_from_counts
    from level_analysis import make_panel
    from oi_feature_audit import prepare_market
    from prepare_ng_november import ISSReader, ROUTE, prices_and_context

    if args.cache_check:
        start, end = '2026-10-19', '2026-10-30'
        frames = archived_responses(args.cache_check, start, end)
    else:
        start, end = START, END
        iss = ISSReader(args.out / 'requests')
        try:
            frames = fresh_responses(iss, ROUTE, start, end)
        finally:
            iss.client.close()
    if any(frame.empty for frame in frames.values()):
        raise ValueError('Missing FUTOI, minute candles or daily contract volume.')
    schedule = select_series('NG', frames['history'], pd.Timestamp(start), pd.Timestamp(end))
    quotes = frames['candles'].copy()
    quotes['begin'] = pd.to_datetime(quotes.begin)
    panel, _ = make_panel('NG', frames['futoi'], quotes, schedule)
    _, common = forecast_input(panel, quotes, ratios_from_counts(panel))
    minutes = prices_and_context(quotes).rename(columns={'segment': 'minute_segment'})
    prepared = prepare_market(common, 'NG', minutes)
    if prepared.empty:
        raise ValueError('No NG observations after availability and alignment checks.')
    fields = ['secid', 'snapshot', 'published', *FIELDS]
    if args.cache_check:
        stats = verify(prepared[fields], args.audit_root / 'results/oi_prepared_features.parquet')
        (args.out / 'october_builder_verification.json').write_text(json.dumps(stats, indent=2) + '\n')
        print(json.dumps(stats))
    else:
        prepared[fields].to_parquet(args.out / 'ng_november_15m.parquet', index=False)
        print(f'{len(prepared):,} rows on {prepared.entry.dt.normalize().nunique()} dates')


if __name__ == '__main__':
    main()
