"""Screen cross-group open-interest ratios and compare forecasts on common rows."""
from pathlib import Path
import argparse

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler
from threadpoolctl import threadpool_limits

from forecast_ablation import (
    ALPHA, FEATURES, MARKETS, OI, PAIRINGS, PRICE, build_features, fit_months,
    metrics, paired_differences,
)

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'research' / 'in_progress' / 'cross_group_oi' / 'results'
SNAPSHOTS = ROOT / 'data' / 'snapshots'
RATIOS = {
    'fiz_people': ('fiz_pos_long_num', 'fiz_pos_short_num'),
    'yur_people': ('yur_pos_long_num', 'yur_pos_short_num'),
    'fiz_contracts': ('fiz_pos_long', 'fiz_pos_short'),
    'yur_contracts': ('yur_pos_long', 'yur_pos_short'),
    'fiz_long_yur_short_people': ('fiz_pos_long_num', 'yur_pos_short_num'),
    'yur_long_fiz_short_people': ('yur_pos_long_num', 'fiz_pos_short_num'),
    'fiz_long_yur_short_contracts': ('fiz_pos_long', 'yur_pos_short'),
    'yur_long_fiz_short_contracts': ('yur_pos_long', 'fiz_pos_short'),
    'fiz_long_yur_long_people': ('fiz_pos_long_num', 'yur_pos_long_num'),
    'fiz_short_yur_short_people': ('fiz_pos_short_num', 'yur_pos_short_num'),
    'fiz_long_yur_long_contracts': ('fiz_pos_long', 'yur_pos_long'),
    'fiz_short_yur_short_contracts': ('fiz_pos_short', 'yur_pos_short'),
}
WITHIN, CROSS, SAME_SIDE = [
    [f'raw_{name}' for name in names]
    for names in (list(RATIOS)[:4], list(RATIOS)[4:8], list(RATIOS)[8:])
]
RELATIVE = ['raw_relative_ls_people', 'raw_relative_ls_contracts']
PAIR_INDEX = ['raw_pair_product', 'raw_pair_quotient', 'pair_log_product', 'pair_log_quotient']
PAIR_LOGS = ['pair_log_fiz_people', 'pair_log_yur_contracts']
CROSS_DIFF = [f'delta5_{name.removeprefix("raw_")}' for name in CROSS]
SPLINE_MODELS = {
    'oi_spline_original_pair': OI,
    'oi_spline_cross_four': CROSS,
    'oi_spline_within_and_cross': WITHIN + CROSS,
}
FORECASTS = {
    **FEATURES,
    'oi_within_four': WITHIN,
    **{f'oi_{ratio.removeprefix("raw_")}': [ratio] for ratio in CROSS},
    'oi_cross_people': CROSS[:2],
    'oi_cross_contracts': CROSS[2:],
    'oi_cross_four': CROSS,
    'oi_cross_four_changes': CROSS + CROSS_DIFF,
    'oi_same_side_four': SAME_SIDE,
    'oi_relative_ls': RELATIVE,
    'oi_within_and_cross': WITHIN + CROSS,
    'oi_pair_product': [PAIR_INDEX[0]],
    'oi_pair_quotient': [PAIR_INDEX[1]],
    'oi_pair_log_product': [PAIR_INDEX[2]],
    'oi_pair_log_quotient': [PAIR_INDEX[3]],
    'oi_pair_learned_log_weights': PAIR_LOGS,
    **SPLINE_MODELS,
    'price_oi_within_four': PRICE + WITHIN,
    'price_oi_within_and_cross': PRICE + WITHIN + CROSS,
}
COMPARISONS = [
    *PAIRINGS,
    *((name, 'unchanged') for name in FORECASTS
      if name.startswith('oi_') and name != 'oi_levels'),
    ('oi_within_and_cross', 'oi_within_four'),
    *((name, 'oi_levels') for name in (
        'oi_pair_product', 'oi_pair_quotient', 'oi_pair_log_product',
        'oi_pair_log_quotient', 'oi_pair_learned_log_weights')),
    ('price_oi_within_four', 'price_lags'),
    ('price_oi_within_and_cross', 'price_lags'),
    ('price_oi_within_and_cross', 'price_oi_within_four'),
]


def ratios_from_counts(panel):
    ratios = {}
    for name, (numerator, denominator) in RATIOS.items():
        long = panel[numerator].abs()
        short = panel[denominator].abs()
        ratios[f'raw_{name}'] = long / short.where(short.gt(0))
    frame = pd.DataFrame(ratios, index=panel.index)
    for kind in ('people', 'contracts'):
        legal = frame[f'raw_yur_{kind}']
        frame[f'raw_relative_ls_{kind}'] = frame[f'raw_fiz_{kind}'] / legal.where(legal.gt(0))
    a, b = (frame[ratio] for ratio in OI)
    frame['raw_pair_product'] = a * b
    frame['raw_pair_quotient'] = a / b.where(b.gt(0))
    for column, ratio in zip(PAIR_LOGS, OI):
        frame[column] = np.log(frame[ratio].where(frame[ratio].gt(0)))
    frame['pair_log_product'] = frame[PAIR_LOGS[0]] + frame[PAIR_LOGS[1]]
    frame['pair_log_quotient'] = frame[PAIR_LOGS[0]] - frame[PAIR_LOGS[1]]
    return frame


def forecast_input(panel, prices, ratios):
    base = build_features(panel, prices)
    counters = sorted({field for fields in RATIOS.values() for field in fields})
    extra = panel[['snapshot', *counters]].join(ratios.drop(columns=OI))
    joined = base.merge(extra, on='snapshot', validate='one_to_one')
    known_ratios = panel.loc[panel.publication_verified, ['snapshot']].join(ratios[CROSS])
    previous = known_ratios.set_index('snapshot').reindex(
        joined.snapshot - pd.Timedelta(minutes=5)).set_axis(joined.index)
    for ratio, change in zip(CROSS, CROSS_DIFF):
        joined[change] = np.log(joined[ratio].where(joined[ratio].gt(0)) /
                                previous[ratio].where(previous[ratio].gt(0)))
    # build_features already requires the previous verified snapshot to be
    # known by entry and to match the futures series and trading session.
    required = WITHIN + CROSS + SAME_SIDE + RELATIVE + CROSS_DIFF + PAIR_LOGS + PAIR_INDEX
    return joined, joined.dropna(subset=required).copy()


def weekly_correlations(panel, ratios, ticker, scope):
    for horizon in (15, 60):
        price = f'p{horizon}'
        target = f'r{horizon}'
        data = panel[['week', 'p0', price, target]].join(ratios).dropna()
        for week, rows in data.groupby('week'):
            if len(rows) < 30:
                continue
            for name in ratios.columns:
                if rows[name].nunique() < 5:
                    continue
                yield {
                    'ticker': ticker, 'scope': scope, 'week': week,
                    'horizon_minutes': horizon, 'feature': name.removeprefix('raw_'),
                    'n': len(rows),
                    'pearson_price': rows[name].corr(rows[price]),
                    'spearman_price': rows[name].corr(rows[price], method='spearman'),
                    'pearson_return': rows[name].corr(rows[target]),
                    'spearman_return': rows[name].corr(rows[target], method='spearman'),
                }


def summarize_correlations(weekly):
    keys = ['ticker', 'scope', 'horizon_minutes', 'feature']
    return weekly.groupby(keys, as_index=False).agg(
        weeks=('week', 'size'),
        median_pearson_price=('pearson_price', 'median'),
        median_abs_pearson_price=('pearson_price', lambda x: x.abs().median()),
        median_spearman_price=('spearman_price', 'median'),
        median_pearson_return=('pearson_return', 'median'),
        median_abs_pearson_return=('pearson_return', lambda x: x.abs().median()),
        median_spearman_return=('spearman_return', 'median'),
    )


def summarize_forecasts(ticker, frame):
    spline = make_pipeline(
        SplineTransformer(n_knots=5, degree=3, knots='quantile', include_bias=False),
        StandardScaler(), Ridge(alpha=ALPHA),
    )
    predictions = fit_months(frame, FORECASTS, dict.fromkeys(SPLINE_MODELS, spline))
    overall = pd.DataFrame(metrics(predictions, FORECASTS)).assign(ticker=ticker)
    paired = pd.DataFrame(paired_differences(predictions, COMPARISONS)).assign(ticker=ticker)
    monthly = pd.concat([
        pd.DataFrame(metrics(rows, FORECASTS)).assign(
            ticker=ticker, month=month, train_n=int(rows.train_n.iloc[0]))
        for month, rows in predictions.groupby('month')
    ], ignore_index=True)
    return overall, paired, monthly


def rebuild_inputs(data_root):
    panels = data_root / 'level_analysis' / 'data'
    prices = pd.read_parquet(
        data_root / 'data' / 'processed' / 'minute_prices.parquet',
        columns=['begin', 'secid', 'open', 'close'],
    )
    prices['begin'] = pd.to_datetime(prices.begin)
    coverage, correlations = [], []
    SNAPSHOTS.mkdir(parents=True, exist_ok=True)
    for ticker in MARKETS:
        panel = pd.read_parquet(panels / f'{ticker}_panel.parquet')
        ratios = ratios_from_counts(panel)
        base, common = forecast_input(panel, prices[prices.secid.str.startswith(ticker)], ratios)
        for scope, part in [('archive_2025_26', panel),
                            ('verified_2025_26', panel[panel.publication_verified])]:
            correlations.extend(weekly_correlations(part, ratios.loc[part.index], ticker, scope))
        for month in sorted(base.month.unique()):
            coverage.append({
                'ticker': ticker, 'month': month,
                'base_rows': int(base.month.eq(month).sum()),
                'common_rows': int(common.month.eq(month).sum()),
            })
        common.to_parquet(
            SNAPSHOTS / f'{ticker}_cross_forecast_input.parquet',
            index=False, compression='zstd',
        )
        print(f'{ticker}: {len(common):,}/{len(base):,} common forecast rows', flush=True)
    historical = pd.read_parquet(panels / 'historical_panel.parquet')
    correlations.extend(weekly_correlations(
        historical, ratios_from_counts(historical), 'NG', 'historical_quarter_weeks'))
    weekly = pd.DataFrame(correlations)
    weekly.to_csv(RESULTS / 'weekly_correlations.csv', index=False)
    summarize_correlations(weekly).to_csv(RESULTS / 'correlation_summary.csv', index=False)
    pd.DataFrame(coverage).to_csv(RESULTS / 'coverage_by_month.csv', index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument('--snapshots-only', action='store_true',
                        help='Rerun the models on the supplied forecast inputs.')
    source.add_argument('--data-root', type=Path, default=ROOT,
                        help='Root of the rebuilt MOEX panels and prices.')
    args = parser.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)
    if not args.snapshots_only:
        rebuild_inputs(args.data_root)
    with threadpool_limits(limits=1):
        tables = [
            summarize_forecasts(ticker, pd.read_parquet(SNAPSHOTS / f'{ticker}_cross_forecast_input.parquet'))
            for ticker in MARKETS
        ]
    for filename, rows in zip(['metrics.csv', 'paired.csv', 'monthly.csv'], zip(*tables)):
        pd.concat(rows, ignore_index=True).to_csv(RESULTS / filename, index=False)


if __name__ == '__main__':
    main()
