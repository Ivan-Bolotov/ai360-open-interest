"""Measure the incremental forecast value of OI jumps for absolute 15m returns."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FACTORS = ('fiz_people', 'yur_contracts')
OI = [f'{factor}_{kind}' for factor in FACTORS for kind in ('log', 'delta_5m', 'delta_15m')]
GATE = [f'{factor}_delta_15m' for factor in FACTORS]
PRICE = ['return_last_minute', 'return_previous_minute',
         'past_return_15m', 'past_rv_15m', 'past_log_volume_15m', 'hour_msk']
FIELDS = ['ticker', 'entry', 'exit', 'target_bps', *PRICE, *OI]
ARCHIVE_SPLIT = pd.Timestamp('2026-01-01')
FRESH_SPLIT = pd.Timestamp('2026-11-01')
FRESH_END = pd.Timestamp('2026-12-01')
PARAMS = dict(max_iter=110, learning_rate=.06, max_leaf_nodes=15, min_samples_leaf=120,
              l2_regularization=1.0, early_stopping=False, random_state=42)


def read_panel(path):
    frame = pd.read_parquet(path, columns=FIELDS).dropna(subset=['ticker', 'entry', 'exit']).copy()
    frame = frame.dropna(subset=['target_bps', *GATE])
    if not (frame.exit - frame.entry).eq(pd.Timedelta(minutes=15)).all():
        raise ValueError(f'Expected an exact 15-minute horizon in {path}')
    if frame.duplicated(['ticker', 'entry']).any():
        raise ValueError(f'Duplicate ticker and entry in {path}')
    if not np.isfinite(frame[['target_bps', *GATE]]).all().all():
        raise ValueError(f'Non-finite targets or event inputs in {path}')
    frame['absolute'] = frame.target_bps.abs()
    frame['date'] = frame.entry.dt.normalize()
    return frame.sort_values('entry').reset_index(drop=True)


def calibrate(frame):
    scale = frame[GATE].abs().quantile(.90)
    if (scale <= 0).any():
        raise ValueError('Historical OI changes have zero scale')
    score = frame[GATE].abs().div(scale).max(axis=1)
    return dict(scale=scale.to_dict(), event_threshold=float(score.quantile(.90)),
                large_move_bps=float(frame.absolute.quantile(.90)))


def mark(frame, calibration):
    score = frame[GATE].abs().div(pd.Series(calibration['scale'])).max(axis=1)
    return frame.assign(event=score.ge(calibration['event_threshold']),
                        large=frame.absolute.ge(calibration['large_move_bps']))


def spaced(frame):
    positions = []
    next_entry = pd.Timestamp.min
    for row in frame.itertuples():
        if row.entry >= next_entry:
            positions.append(row.Index)
            next_entry = row.exit
    return frame.loc[positions]


def fit_predict(train, test):
    result = test[['ticker', 'entry', 'exit', 'date', 'target_bps', 'absolute', 'event', 'large']].copy()
    result['historical_median'] = train.absolute.median()
    result['historical_probability'] = train.large.mean()
    for name, columns in [('price', PRICE), ('oi', OI), ('both', [*PRICE, *OI])]:
        model = HistGradientBoostingRegressor(loss='squared_error', **PARAMS)
        model.fit(train[columns], train.absolute)
        result[name] = np.maximum(0, model.predict(test[columns]))
        classifier = HistGradientBoostingClassifier(**PARAMS)
        classifier.fit(train[columns], train.large)
        result[f'{name}_probability'] = classifier.predict_proba(test[columns])[:, 1]
    result['price_residual'] = result.absolute - result.price
    result['mae_gain'] = (result.absolute - result.price).abs() - (result.absolute - result.both).abs()
    result['brier_gain'] = ((result.large - result.price_probability)**2
                            - (result.large - result.both_probability)**2)
    train_moved = train[train.event & train.target_bps.ne(0)]
    up = train_moved.target_bps.gt(0)
    result['historical_direction'] = up.mean() >= .5
    for name, columns in [('price', PRICE), ('oi', OI), ('both', [*PRICE, *OI])]:
        direction = make_pipeline(StandardScaler(), LogisticRegression(C=.1, max_iter=500))
        direction.fit(train_moved[columns].fillna(0), up)
        result[f'{name}_direction'] = direction.predict(test[columns].fillna(0))
    nonflat = result.target_bps.ne(0)
    for name in ('historical', 'price', 'oi', 'both'):
        result[f'{name}_correct'] = result[f'{name}_direction'].eq(result.target_bps.gt(0)).where(nonflat)
    result['oi_direction_gain'] = (result.oi_correct.astype(float)
                                   - result.historical_correct.astype(float))
    return result


def summarize(frame, groups):
    days = pd.DatetimeIndex(frame.date.unique()).sort_values()
    rng = np.random.default_rng(42)
    heads = rng.integers(0, len(days), size=(4999, int(np.ceil(len(days) / 5))))
    loc = ((heads[..., None] + np.arange(5)) % len(days)).reshape(len(heads), -1)[:, :len(days)]

    def bootstrap(column, group):
        sums = group.groupby('date')[column].agg(['sum', 'count']).reindex(days, fill_value=0)
        totals = sums.to_numpy()[loc].sum(axis=1)
        means = np.divide(totals[:, 0], totals[:, 1], out=np.full(len(totals), np.nan),
                          where=totals[:, 1] > 0)
        return means

    def interval(samples):
        return np.nanquantile(samples, [.025, .975]).tolist()

    rows = []
    for group_name, group in groups:
        if group.empty:
            continue
        row = dict(group=group_name, n=len(group), days=group.date.nunique(),
                   absolute_bps=group.absolute.mean(), large_share=group.large.mean(),
                   mae_gain_bps=group.mae_gain.mean(), brier_gain=group.brier_gain.mean(),
                   residual_bps=group.price_residual.mean())
        for name in ('historical_median', 'price', 'oi', 'both'):
            row[f'{name}_mae_bps'] = (group[name] - group.absolute).abs().mean()
            row[f'{name}_rmse_bps'] = np.sqrt(((group[name] - group.absolute)**2).mean())
        for name in ('historical', 'price', 'oi', 'both'):
            row[f'{name}_brier'] = ((group[f'{name}_probability'] - group.large)**2).mean()
            row[f'{name}_direction_accuracy'] = group[f'{name}_correct'].mean()
        for name in ('mae_gain', 'brier_gain', 'price_residual', 'oi_direction_gain'):
            row[f'{name}_ci'] = interval(bootstrap(name, group))
        row['oi_direction_gain'] = group.oi_direction_gain.mean()
        rows.append(row)
    events = frame[frame.event]
    quiet = frame[~frame.event]
    if not events.empty and not quiet.empty:
        for name in ('absolute', 'price_residual'):
            samples = bootstrap(name, events) - bootstrap(name, quiet)
            rows.append(dict(group='event_minus_quiet', metric=name,
                             gap_bps=events[name].mean()-quiet[name].mean(),
                             gap_ci=interval(samples)))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--fresh', type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    original = read_panel(args.archive)
    fresh = read_panel(args.fresh) if args.fresh else None
    if fresh is not None and not (fresh.entry.ge(FRESH_SPLIT) & fresh.exit.lt(FRESH_END)).all():
        raise ValueError('The fresh file must contain only completed November 2026 observations.')
    calibrations, summary, forecasts = {}, [], []
    for ticker, raw in original.groupby('ticker'):
        history = raw[raw.exit.lt(ARCHIVE_SPLIT)]
        calibration = calibrate(history)
        calibrations[ticker] = calibration
        archive = raw[raw.entry.ge(ARCHIVE_SPLIT) & raw.exit.lt(FRESH_SPLIT)]
        cohorts = [('archive_2026_Jan_Oct', history, archive)]
        if fresh is not None and fresh.ticker.eq(ticker).any():
            cohorts.append(('holdout_2026_Nov', raw[raw.exit.lt(FRESH_SPLIT)], fresh[fresh.ticker.eq(ticker)]))
        for cohort, training, testing in cohorts:
            training = mark(training, calibration)
            testing = mark(testing, calibration)
            result_all = fit_predict(training, testing)
            result = spaced(result_all)
            if not (result.entry.iloc[1:].to_numpy() >= result.exit.iloc[:-1].to_numpy()).all():
                raise AssertionError('Prediction windows overlap')
            groups = [('all', result), ('events', result[result.event]), ('quiet', result[~result.event])]
            if cohort == 'holdout_2026_Nov' and (result.date.nunique() < 18 or result.event.sum() < 60):
                raise ValueError(f'{ticker}: fewer than 18 dates or 60 independent event windows.')
            summary.extend(dict(ticker=ticker, cohort=cohort, **row) for row in summarize(result, groups))
            forecasts.append(result.assign(cohort=cohort))
    pd.concat(forecasts).to_csv(args.out / 'predictions.csv.gz', index=False)
    (args.out / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
    (args.out / 'calibration_2025.json').write_text(json.dumps(calibrations, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
