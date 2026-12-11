"""Prepare point-in-time OI features and run descriptive screens without fitting a price model."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from urllib.parse import urlparse
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy import stats

MARKETS = ('NG', 'NR', 'BR')
START_EVALUATION = pd.Timestamp('2026-01-01')
RATIOS = {
    'fiz_people': ('fiz_pos_long_num', 'fiz_pos_short_num'),
    'yur_contracts': ('yur_pos_long', 'yur_pos_short'),
    'short_cross_contracts': ('fiz_pos_short', 'yur_pos_short'),
    'long_cross_contracts': ('fiz_pos_long', 'yur_pos_short'),
}
CONTEXT = ('past_rv_15m', 'past_log_volume_15m', 'past_return_15m')
INTERACTION_OI = ('fiz_people_delta_5m', 'yur_contracts_delta_5m', 'fiz_people_robust_z')
CANDIDATES = tuple(
    f'{name}_{transform}' for name in RATIOS
    for transform in ('raw', 'log', 'delta_5m', 'delta_15m', 'robust_z', 'ewma_innovation')
) + (*CONTEXT, 'oi_log_total_delta_5m', 'fiz_people_log_denom_delta_5m')
TARGETS = ('target_bps', 'abs_target_bps')


def load_minutes(project, cache, contracts):
    rows = []
    with (project / 'data/moex_modern_requests.csv').open() as manifest, ZipFile(cache) as archive:
        for item in csv.DictReader(manifest):
            parts = urlparse(item['url']).path.split('/')
            if parts[-1] != 'candles.json' or parts[-2] not in contracts:
                continue
            payload = json.loads(archive.read(item['file']))['response']['candles']
            minute = pd.DataFrame(payload['data'], columns=payload['columns'])
            if not minute.empty:
                rows.append(minute[['begin', 'open', 'close', 'volume']].assign(secid=parts[-2]))
    minutes = pd.concat(rows, ignore_index=True)
    minutes['begin'] = pd.to_datetime(minutes.begin)
    distinct = minutes.drop_duplicates()
    conflicts = distinct.duplicated(['secid', 'begin'], keep=False)
    if conflicts.any():
        raise ValueError(f'Conflicting cached minute bars: {int(conflicts.sum())}')
    minutes = distinct.sort_values(['secid', 'begin']).reset_index(drop=True)
    cut = (minutes.secid.ne(minutes.secid.shift())
           | minutes.begin.dt.normalize().ne(minutes.begin.shift().dt.normalize())
           | minutes.begin.diff().ne(pd.Timedelta(minutes=1)))
    minutes['minute_segment'] = cut.cumsum()
    segment = minutes.minute_segment
    valid_close = minutes.close.where(minutes.close.gt(0))
    close_log = np.log(valid_close)
    returns = close_log.groupby(segment).diff().mul(10_000)
    minutes['past_return_15m'] = close_log.groupby(segment).diff(15).mul(10_000)
    minutes['past_rv_15m'] = (
        returns.pow(2).groupby(segment).rolling(15, min_periods=15).sum()
        .reset_index(level=0, drop=True).pow(.5)
    )
    volume = minutes.volume.where(minutes.volume.ge(0))
    volume15 = volume.groupby(segment).rolling(15, min_periods=15).sum().reset_index(level=0, drop=True)
    minutes['past_log_volume_15m'] = np.log1p(volume15)
    return minutes.set_index(['secid', 'begin']), len(rows), int(len(minutes) - len(rows))


def minute_lookup(minutes, frame, time, columns):
    keys = pd.MultiIndex.from_arrays([frame.secid, time], names=['secid', 'begin'])
    return minutes[list(columns)].reindex(keys).set_axis(frame.index)


def exact_segments(frame):
    return (frame.secid.ne(frame.secid.shift()) | frame.sess_id.ne(frame.sess_id.shift())
            | frame.snapshot.dt.normalize().ne(frame.snapshot.shift().dt.normalize())
            | frame.snapshot.diff().ne(pd.Timedelta(minutes=5))).cumsum()


def previous_month_features(values, months, index):
    rank = pd.Series(np.nan, index=index)
    clipped = rank.copy()
    for month in months.unique():
        historical = values[months.lt(month)].dropna().to_numpy()
        if len(historical) < 500:
            continue
        historical.sort()
        current = months.eq(month) & values.notna()
        x = values[current].to_numpy()
        left = np.searchsorted(historical, x, side='left')
        right = np.searchsorted(historical, x, side='right')
        rank.loc[current] = (left + right + 1) / (2 * (len(historical) + 1))
        lo, hi = np.quantile(historical, [.01, .99])
        clipped.loc[current] = x.clip(lo, hi)
    return rank, clipped


def prepare_market(base, ticker, minutes):
    f = base.sort_values('snapshot').reset_index(drop=True)
    for label, valid in {
        'unique snapshot': f.snapshot.is_unique,
        'unique entry': f.entry.is_unique,
        'chronological entry': f.entry.is_monotonic_increasing,
        'verified publication': f.publication_verified.all(),
        'published before entry': f.published.lt(f.entry).all(),
        'strict next minute': f.entry.eq(f.published.dt.floor('min') + pd.Timedelta(minutes=1)).all(),
        'same minute horizon': (f.exit - f.entry).eq(pd.Timedelta(minutes=15)).all(),
        'prior contract selection': pd.to_datetime(f.selection_date).lt(f.snapshot.dt.normalize()).all(),
    }.items():
        if not valid:
            raise ValueError(f'{ticker}: {label}')
    x = f[['snapshot', 'published', 'entry', 'exit', 'secid', 'sess_id', 'entry_open',
           'exit_open', 'target_bps', 'return_last_minute', 'return_previous_minute']].copy()
    x['ticker'] = ticker
    x['session_date'] = f.entry.dt.normalize()
    x['month'] = f.entry.dt.to_period('M').astype(str)
    x['abs_target_bps'] = x.target_bps.abs()
    x['hour_msk'] = x.published.dt.hour
    x['publication_delay_s'] = (x.published - x.snapshot).dt.total_seconds()
    contiguous = exact_segments(f)
    history = f.entry - pd.Timedelta(minutes=1)
    x[list(CONTEXT)] = minute_lookup(minutes, f, history, CONTEXT)
    start = minute_lookup(minutes, f, f.entry, ('open', 'minute_segment'))
    end15 = minute_lookup(minutes, f, f.exit, ('open',))
    if not (np.allclose(start.open, x.entry_open) and np.allclose(end15.open, x.exit_open)
            and np.allclose(10_000 * np.log(x.exit_open / x.entry_open), x.target_bps)):
        raise ValueError(f'{ticker}: existing labels disagree with cached minute bars')
    for horizon in (5, 60):
        end = minute_lookup(minutes, f, f.entry + pd.Timedelta(minutes=horizon), ('open', 'minute_segment'))
        exact = end.minute_segment.eq(start.minute_segment) & end.open.gt(0)
        x[f'target_{horizon}m_bps'] = 1e4 * np.log(end.open.where(exact) / start.open)
    denom_total = f.fiz_pos_long.abs() + f.yur_pos_long.abs()
    x['oi_log_total'] = np.log(denom_total.where(denom_total.gt(0)))
    x['oi_log_total_delta_5m'] = x.oi_log_total.groupby(contiguous).diff()
    for name, (num, den) in RATIOS.items():
        a, b = f[num].abs(), f[den].abs()
        x[f'{name}_num'] = a
        x[f'{name}_denom'] = b
        raw = a / b.where(b.gt(0))
        log = np.log(raw.where(raw.gt(0)))
        expected = f[f'raw_{name}' if name in ('fiz_people', 'yur_contracts') else (
            'raw_fiz_short_yur_short_contracts' if name == 'short_cross_contracts'
            else 'raw_fiz_long_yur_short_contracts')]
        if not np.allclose(raw, expected, equal_nan=True):
            raise ValueError(f'{ticker}: {name} differs from previous calculations')
        x[f'{name}_raw'] = raw
        x[f'{name}_log'] = log
        x[f'{name}_imbalance'] = (a - b) / (a + b).where((a + b).gt(0))
        normalized_rank, clipped = previous_month_features(log, x.month, x.index)
        x[f'{name}_prior_rank'] = normalized_rank
        x[f'{name}_prior_winsor_log'] = clipped
        for lag in (1, 3, 6):
            x[f'{name}_delta_{5*lag}m'] = log.groupby(contiguous).diff(lag)
        lagged = log.groupby(contiguous).shift()
        rolling = lagged.groupby(contiguous).rolling(12, min_periods=6)
        median = rolling.median().reset_index(level=0, drop=True)
        iqr = (rolling.quantile(.75) - rolling.quantile(.25)).reset_index(level=0, drop=True)
        x[f'{name}_robust_z'] = (log - median) / iqr.where(iqr.gt(1e-8))
        prior_smoothed = lagged.groupby(contiguous).transform(
            lambda s: s.ewm(span=3, adjust=False, min_periods=3).mean())
        x[f'{name}_ewma_innovation'] = log - prior_smoothed
    den = x.fiz_people_denom
    x['fiz_people_log_denom_delta_5m'] = np.log(den.where(den.gt(0))).groupby(contiguous).diff()
    for column in (*CONTEXT, *INTERACTION_OI):
        rank, _ = previous_month_features(x[column], x.month, x.index)
        x[f'{column}_prior_rank'] = rank
    for first in INTERACTION_OI:
        for second in CONTEXT:
            x[f'interaction__{first}__{second}'] = (
                (2 * x[f'{first}_prior_rank'] - 1) * (2 * x[f'{second}_prior_rank'] - 1))
    return x


def bins_from_prior(values, months, quantiles):
    result = pd.Series(pd.NA, index=values.index, dtype='Int8')
    for month in months[months.ge('2026-01')].unique():
        observed = values[months.lt(month)].dropna().to_numpy()
        if len(observed) < 500:
            continue
        cuts = np.quantile(observed, quantiles)
        if np.unique(cuts).size != len(quantiles):
            continue
        current = months.eq(month) & values.notna()
        result.loc[current] = np.searchsorted(cuts, values[current], side='right') + 1
    return result


def weights_for_blocks(days, rng, block_size=5, repetitions=7999):
    starts = rng.integers(0, days, size=(repetitions, int(np.ceil(days / block_size))))
    indices = ((starts[:, :, None] + np.arange(block_size)) % days).reshape(repetitions, -1)[:, :days]
    offsets = np.arange(repetitions)[:, None] * days
    return np.bincount((indices + offsets).ravel(), minlength=repetitions * days).reshape(repetitions, days).astype(float)


def contrast(frame, samples, target, weights, days):
    day_cols, count_cols, observed = [], [], []
    for mask, sign in samples:
        included = mask.reindex(frame.index, fill_value=False).fillna(False)
        part = frame.loc[included & frame[target].notna(), ['session_date', target]]
        groups = part.groupby('session_date')[target].agg(['sum', 'count']).reindex(days, fill_value=0)
        total = groups['count'].sum()
        if total < 100:
            return {}
        day_cols.append(groups['sum'].to_numpy())
        count_cols.append(groups['count'].to_numpy())
        observed.append(groups['sum'].sum() / total * sign)
    day_sums, day_counts = np.column_stack(day_cols), np.column_stack(count_cols)
    signs = np.array([sign for _, sign in samples])
    effect = sum(observed)
    n = day_counts.sum(axis=0).astype(int)
    support = (day_counts > 0).sum(axis=0)
    usable = weights is not None and min(support) >= 30
    lo = hi = p = np.nan
    if usable:
        boot_n = weights @ day_counts
        valid = (boot_n > 0).all(axis=1)
        boot = ((weights[valid] @ day_sums) / boot_n[valid]) @ signs
        lo, hi = np.quantile(boot, [.025, .975])
        p = (1 + np.sum(np.abs(boot - effect) >= abs(effect))) / (len(boot) + 1)
    return {'effect_bps': effect, 'ci_lo_bps': lo, 'ci_hi_bps': hi, 'p': p,
            'min_cell_n': min(n), 'min_support_days': min(support), 'n': sum(n)}


def distribution_summary(frame, ticker):
    rows = []
    chosen = ['target_bps', 'past_rv_15m', 'past_log_volume_15m',
              *[f'{name}_{t}' for name in RATIOS for t in
                ('raw', 'log', 'imbalance', 'delta_5m', 'robust_z', 'prior_winsor_log')]]
    for c in chosen:
        train = frame.loc[frame.entry.lt(START_EVALUATION), c].dropna().to_numpy()
        if not len(train):
            continue
        scale = np.subtract(*np.quantile(train, [.75, .25]))
        for label, part in [('2025', frame[frame.entry.lt(START_EVALUATION)]),
                            ('2026', frame[frame.entry.ge(START_EVALUATION)]),
                            *frame[frame.entry.ge(START_EVALUATION)].groupby('month', sort=True)]:
            a = part[c].dropna().to_numpy()
            if len(a) < 30:
                continue
            q01, q25, q50, q75, q99 = np.quantile(a, [.01, .25, .50, .75, .99])
            rows.append({'ticker': ticker, 'feature': c, 'period': label, 'n': len(a),
                         'missing_pct': 100 * (1 - len(a) / len(part)), 'zero_pct': 100 * np.mean(a == 0),
                         'p01': q01, 'p25': q25, 'median': q50, 'p75': q75, 'p99': q99,
                         'std': np.std(a, ddof=1), 'skew': stats.skew(a),
                         'excess_kurtosis': stats.kurtosis(a),
                         'wasserstein_in_2025_iqr': stats.wasserstein_distance(train, a) / scale
                         if scale > 1e-10 else np.nan})
    return rows


def contrast_table(frame, ticker):
    test = frame[frame.entry.ge(START_EVALUATION)].copy()
    days = pd.DatetimeIndex(test.session_date.unique())
    weights = weights_for_blocks(len(days), np.random.default_rng(42))
    bucket = {name: bins_from_prior(frame[name], frame.month, [.20, .40, .60, .80]).loc[test.index]
              for name in CANDIDATES}
    terciles = {name: bins_from_prior(frame[name], frame.month, [1/3, 2/3]).loc[test.index]
                for name in (*INTERACTION_OI, *CONTEXT)}
    main, monthly, interactions, cells = [], [], [], []
    nonoverlap = test.snapshot.dt.minute.mod(15).eq(0)
    for name, groups in bucket.items():
        hi, lo = groups.eq(5).fillna(False), groups.eq(1).fillna(False)
        for y in TARGETS:
            res = contrast(test, [(hi, 1), (lo, -1)], y, weights, days)
            if not res:
                continue
            sensitivity = contrast(test, [(hi & nonoverlap, 1), (lo & nonoverlap, -1)], y, None, days)
            main.append({'ticker': ticker, 'feature': name, 'target': y, **res,
                         'effect_15min_grid_bps': sensitivity.get('effect_bps', np.nan),
                         'n_15min_grid': sensitivity.get('n', 0)})
            for month, rows in test.groupby('month', sort=True):
                if hi.reindex(rows.index).sum() < 30 or lo.reindex(rows.index).sum() < 30:
                    continue
                high_y, low_y = rows.loc[hi, y], rows.loc[lo, y]
                monthly.append({'ticker': ticker, 'feature': name, 'target': y, 'month': month,
                                'effect_bps': high_y.mean() - low_y.mean(), 'n': len(high_y) + len(low_y)})
    for name in INTERACTION_OI:
        for context in CONTEXT:
            u, v = terciles[name], terciles[context]
            masks = {(i, j): (u.eq(i) & v.eq(j)).fillna(False) for i in range(1, 4) for j in range(1, 4)}
            corners = [((3, 3), 1), ((1, 3), -1), ((3, 1), -1), ((1, 1), 1)]
            for y in TARGETS:
                samples = [(masks[cell], sign) for cell, sign in corners]
                res = contrast(test, samples, y, weights, days)
                if not res:
                    continue
                sensitivity = contrast(test, [(flag & nonoverlap, sign) for flag, sign in samples], y, None, days)
                interactions.append({'ticker': ticker, 'oi_feature': name, 'context': context,
                                     'target': y, **res,
                                     'effect_15min_grid_bps': sensitivity.get('effect_bps', np.nan),
                                     'n_15min_grid': sensitivity.get('n', 0)})
                for (i, j), mask in masks.items():
                    for month, group in [('all', test), *test.groupby('month', sort=True)]:
                        values = group.loc[mask, y]
                        cells.append({'ticker': ticker, 'oi_feature': name, 'context': context,
                                      'target': y, 'month': month, 'oi_tercile': i, 'context_tercile': j,
                                      'n': len(values), 'mean_bps': values.mean(), 'median_bps': values.median()})
    return main, monthly, interactions, cells


def holm(frame):
    p = frame.p.dropna().sort_values()
    corrected = ((len(p) - np.arange(len(p))) * p).cummax().clip(upper=1)
    return frame.assign(p_holm=corrected.reindex(frame.index))


def audit_details(frame, ticker):
    year = frame[frame.entry.ge(START_EVALUATION)]
    tail = []
    for name in RATIOS:
        cut = year[f'{name}_raw'].quantile(.95)
        for group, part in [('top5_percent', year[year[f'{name}_raw'].ge(cut)]),
                            ('remainder', year[year[f'{name}_raw'].lt(cut)])]:
            tail.append({'ticker': ticker, 'feature': name, 'group': group, 'n': len(part),
                         'numerator_median': part[f'{name}_num'].median(),
                         'denominator_median': part[f'{name}_denom'].median(),
                         'ratio_median': part[f'{name}_raw'].median()})
    n = len(frame)
    coverage = [{'ticker': ticker, 'field': field, 'n': n, 'valid': int(frame[field].notna().sum()),
                 'missing_pct': 100 * frame[field].isna().mean()}
                for field in frame.select_dtypes(include='number').columns]
    return tail, coverage


def run(project, cache, output):
    output.mkdir(parents=True, exist_ok=True)
    panels = {ticker: pd.read_parquet(project / f'data/snapshots/{ticker}_cross_forecast_input.parquet')
              for ticker in MARKETS}
    contracts = set().union(*(set(f.secid) for f in panels.values()))
    minutes, pages, cache_rows = load_minutes(project, cache, contracts)
    print(f'{len(minutes):,} minute bars from {pages} pages', flush=True)
    prepared, ds, main, monthly, interactions, cells, tails, coverage = ([] for _ in range(8))
    for ticker, frame in panels.items():
        x = prepare_market(frame, ticker, minutes)
        prepared.append(x)
        print(f'{ticker} {len(x):,} prepared observations', flush=True)
        ds.extend(distribution_summary(x, ticker))
        tables = contrast_table(x, ticker)
        for target, chunk in zip((main, monthly, interactions, cells), tables):
            target.extend(chunk)
        d, c = audit_details(x, ticker)
        tails.extend(d)
        coverage.extend(c)
    for name, table in [('distributions', ds), ('main_effects', main), ('monthly_effects', monthly),
                        ('interactions', interactions), ('interaction_cells', cells),
                        ('ratio_tails', tails), ('feature_coverage', coverage)]:
        out = pd.DataFrame(table)
        if name in ('main_effects', 'interactions'):
            out = holm(out)
        out.to_csv(output / f'{name}.csv', index=False)
    full = pd.concat(prepared, ignore_index=True)
    full.to_parquet(output / 'oi_prepared_features.parquet', index=False, compression='zstd')
    return full


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project', type=Path, required=True)
    p.add_argument('--cache', type=Path, required=True)
    p.add_argument('--output', type=Path, default=Path('results'))
    a = p.parse_args()
    run(a.project, a.cache, a.output)
