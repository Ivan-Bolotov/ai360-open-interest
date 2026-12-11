"""Paired historical ablation: does open interest add to recent futures prices?"""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.base import clone
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
MARKETS = ('NG', 'NR', 'BR')
PRICE = ['return_last_minute', 'return_previous_minute']
OI = ['raw_fiz_people', 'raw_yur_contracts']
OI_DIFF = ['delta5_fiz_people', 'delta5_yur_contracts']
FEATURES = {
    'unchanged': [],
    'oi_levels': OI,
    'price_lags': PRICE,
    'price_oi': PRICE + OI,
    'price_oi_changes': PRICE + OI + OI_DIFF,
}
PAIRINGS = [('oi_levels', 'unchanged'), ('price_lags', 'unchanged'),
            ('price_oi', 'price_lags'), ('price_oi_changes', 'price_lags')]
FIRST_TEST = '2026-01'
LAST_TEST = '2026-10'
HORIZON = 15
ALPHA = 100.0


def build_features(panel, prices):
    columns = ['snapshot', 'published', 'publication_verified', 'sess_id', 'secid', 'selection_date', *OI]
    frame = panel.loc[panel.publication_verified, columns].sort_values('snapshot').reset_index(drop=True)
    # next minute after the recorded publication, including when exactly on a minute
    frame['entry'] = (frame.published + pd.Timedelta(seconds=1)).dt.ceil('min')
    frame['exit'] = frame.entry + pd.Timedelta(minutes=HORIZON)
    lookup = prices.drop_duplicates(['secid', 'begin']).set_index(['secid', 'begin'])
    for key, times, column in [('entry_open', frame.entry, 'open'),
                               ('exit_open', frame.exit, 'open'),
                               *[(f'close_m{i}', frame.entry - pd.Timedelta(minutes=i), 'close')
                                 for i in (1, 2, 3)]]:
        frame[key] = lookup[column].reindex(pd.MultiIndex.from_arrays([frame.secid, times])).to_numpy()
    same_date = (frame.entry - pd.Timedelta(minutes=3)).dt.normalize().eq(frame.exit.dt.normalize())
    prev = frame.set_index('snapshot').reindex(frame.snapshot - pd.Timedelta(minutes=5)).reset_index(drop=True)
    available = prev.published.lt(frame.entry) & prev.secid.eq(frame.secid) & prev.sess_id.eq(frame.sess_id)
    for raw, diff in zip(OI, OI_DIFF):
        frame[diff] = np.log(frame[raw].where(frame[raw].gt(0)) / prev[raw].where(prev[raw].gt(0))).where(available)
    price_columns = ['entry_open', 'exit_open', 'close_m1', 'close_m2', 'close_m3']
    complete = frame[price_columns].gt(0).all(axis=1) & frame[OI + OI_DIFF].notna().all(axis=1)
    frame = frame[same_date & complete].drop_duplicates('entry', keep='last').copy()
    frame['return_last_minute'] = 1e4 * np.log(frame.close_m1 / frame.close_m2)
    frame['return_previous_minute'] = 1e4 * np.log(frame.close_m2 / frame.close_m3)
    frame['target_bps'] = 1e4 * np.log(frame.exit_open / frame.entry_open)
    frame['month'] = frame.entry.dt.to_period('M').astype(str)
    assert frame.published.lt(frame.entry).all()
    assert pd.to_datetime(frame.selection_date).lt(frame.snapshot.dt.normalize()).all()
    assert frame.entry.is_unique and np.isfinite(frame[list(dict.fromkeys(PRICE + OI + OI_DIFF)) + ['target_bps']]).all().all()
    return frame


def fit_months(frame, feature_sets=FEATURES, estimators=None):
    outputs = []
    for period in pd.period_range(FIRST_TEST, LAST_TEST, freq='M'):
        start = period.start_time
        # Purge targets straddling a boundary. Later months may use earlier months as training.
        train = frame[frame.exit.lt(start)]
        test = frame[frame.entry.ge(start) & frame.exit.lt((period + 1).start_time)]
        if len(train) < 1000 or len(test) < 100:
            raise ValueError(f'{period}: {len(train)} train and {len(test)} test rows')
        out = test[['entry', 'exit', 'secid', 'month', 'target_bps']].copy()
        out['train_n'] = len(train)
        for name, features in feature_sets.items():
            if not features:
                out[name] = 0.0
                continue
            estimator = (estimators or {}).get(name)
            fit = clone(estimator) if estimator is not None else make_pipeline(
                StandardScaler(), Ridge(alpha=ALPHA))
            fit.fit(train[features], train.target_bps)
            out[name] = fit.predict(test[features])
        outputs.append(out)
    return pd.concat(outputs, ignore_index=True)


def metrics(predictions, feature_sets=FEATURES):
    y = predictions.target_bps.to_numpy()
    for name in feature_sets:
        pred = predictions[name].to_numpy()
        loss = pred - y
        changed = y != 0
        guessed = changed & (pred != 0)
        yield {'model': name, 'n': len(y), 'nonzero_target': int(changed.sum()),
               'mae_bps': np.abs(loss).mean(), 'rmse_bps': np.sqrt(np.mean(loss**2)),
               'r2_vs_unchanged': 1 - np.mean(loss**2) / np.mean(y**2),
               'direction_accuracy': np.mean(np.sign(pred[guessed]) == np.sign(y[guessed])) if guessed.any() else np.nan}


def paired_differences(predictions, pairings=PAIRINGS):
    y = predictions.target_bps
    week = predictions.entry.dt.to_period('W-SUN')
    rng = np.random.default_rng(42)
    for model, baseline in pairings:
        baseline_loss = (predictions[baseline] - y).abs()
        improvement = baseline_loss - (predictions[model] - y).abs()
        week_blocks = improvement.groupby(week).agg(['sum', 'size'])
        sums, counts = week_blocks['sum'].to_numpy(), week_blocks['size'].to_numpy()
        n = len(sums)
        # Resample runs of four adjacent observed weeks. Weight by their actual number of rows.
        starts = rng.integers(0, n, size=(3000, (n + 3)//4))
        indices = ((starts[..., None] + np.arange(4)) % n).reshape(3000, -1)[:, :n]
        boot = sums[indices].sum(axis=1) / counts[indices].sum(axis=1)
        lo, hi = np.quantile(boot, [.025, .975])
        month_improvement = improvement.groupby(predictions.month).mean()
        yield {'model': model, 'baseline': baseline, 'n': len(y), 'weeks': n,
               'mae_gain_bps': improvement.mean(), 'mae_gain_pct': 100 * improvement.mean()/baseline_loss.mean(),
               'ci_low_bps': lo, 'ci_high_bps': hi,
               'months_better': int(month_improvement.gt(0).sum()), 'months': len(month_improvement)}


def plot_months(monthly, output):
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8), sharey=True)
    palette = {'price_oi':'#19595f', 'price_oi_changes':'#9a552b'}
    for ax, ticker in zip(axes, MARKETS):
        data = monthly[monthly.ticker.eq(ticker)].pivot(index='month', columns='model', values='mae_bps')
        for name, legend in [('price_oi', 'Цена + уровни OI'), ('price_oi_changes', 'Цена + уровни и изменения OI')]:
            ax.plot(data.index.str[5:], data.price_lags-data[name], 'o-', color=palette[name], ms=4, label=legend)
        ax.axhline(0, color='#5d5d5d', linewidth=.8)
        ax.set_title(ticker, loc='left', fontweight='bold')
        ax.set_xlabel('Месяц 2026 г.')
        ax.grid(axis='y', alpha=.2)
        ax.spines[['top', 'right']].set_visible(False)
    axes[0].set_ylabel('Снижение MAE, базисные пункты')
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper left', bbox_to_anchor=(0.075, .99), ncol=2, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, .87))
    fig.savefig(output, dpi=170, facecolor='white')
    plt.close(fig)


def main():
    out = ROOT / 'results' / 'forecast_ablation'
    out.mkdir(parents=True, exist_ok=True)
    prices = pd.read_parquet(ROOT / 'data/processed/minute_prices.parquet', columns=['begin','secid','open','close'])
    prices['begin'] = pd.to_datetime(prices.begin)
    metric_rows, month_rows, paired_rows, examples = [], [], [], []
    for ticker in MARKETS:
        panel = pd.read_parquet(ROOT / 'level_analysis/data' / f'{ticker}_panel.parquet')
        frame = build_features(panel, prices[prices.secid.str.startswith(ticker)])
        if ticker == 'NG':
            snapshots = ROOT / 'data/snapshots'
            snapshots.mkdir(parents=True, exist_ok=True)
            frame.to_parquet(snapshots / 'NG_forecast_input.parquet', index=False)
        preds = fit_months(frame)
        preds.to_csv(out / f'predictions_{ticker}.csv.gz', index=False, compression={'method':'gzip','mtime':0})
        metric_rows.extend(dict(ticker=ticker, **row) for row in metrics(preds))
        paired_rows.extend(dict(ticker=ticker, **row) for row in paired_differences(preds))
        for month, rows in preds.groupby('month'):
            month_rows.extend(dict(ticker=ticker, month=month, train_n=int(rows.train_n.iloc[0]), **row) for row in metrics(rows))
        keep = ['snapshot','published','entry','exit','secid','close_m3','close_m2','close_m1','entry_open','exit_open','target_bps',*OI]
        examples.append(frame[frame.month.eq(FIRST_TEST)].head(3)[keep].assign(ticker=ticker))
        print(ticker, len(frame), len(preds), flush=True)
    pd.DataFrame(metric_rows).to_csv(out/'metrics.csv', index=False)
    monthly = pd.DataFrame(month_rows)
    monthly.to_csv(out/'monthly.csv', index=False)
    pd.DataFrame(paired_rows).to_csv(out/'paired.csv', index=False)
    pd.concat(examples, ignore_index=True).to_csv(out/'examples.csv', index=False)
    plot_months(monthly, out/'monthly_gain.png')


if __name__ == '__main__':
    main()
