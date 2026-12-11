"""One entry point for MOEX futures with grouped OI and contract minute prices."""
from dataclasses import dataclass
from pathlib import Path
import argparse
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import kendalltau, spearmanr

import download
from level_analysis import FEATURES, HORIZONS, corr, make_panel, residual


PERIODS = {'day': 'D', 'week': 'W-SUN', 'month': 'M'}
FEATURE_LABELS = {
    'fiz_people': 'Число физлиц',
    'yur_people': 'Число юрлиц',
    'fiz_contracts': 'Контракты физлиц',
    'yur_contracts': 'Контракты юрлиц',
}
EXPECTED_SIGNS = {'fiz_people': -1, 'yur_contracts': 1}


def select_series(ticker, daily, start, end):
    """Previous trading day's leader, with a deterministic tie break."""
    volume = daily.pivot_table(index='TRADEDATE', columns='SECID', values='VOLUME', aggfunc='sum')
    volume = volume.sort_index().sort_index(axis=1).fillna(0)
    dates = pd.to_datetime(volume.index)
    previous_volume = volume.shift(fill_value=0)
    winners = previous_volume.idxmax(axis=1)
    active = previous_volume.max(axis=1).gt(0) & dates.to_series(index=volume.index).between(start, end)
    schedule = pd.DataFrame({
        'ticker': ticker,
        'date': dates.strftime('%Y-%m-%d'),
        'secid': winners.to_numpy(),
        'selection_date': dates.to_series(index=volume.index).shift().dt.strftime('%Y-%m-%d').to_numpy(),
    })
    return schedule.loc[active.to_numpy()].reset_index(drop=True)


def median_interval(values, block):
    """Resample contiguous calendar positions; missing periods stay gaps."""
    values = np.asarray(values, dtype=float)
    if np.isfinite(values).sum() < 12:
        return np.nan, np.nan
    rng = np.random.default_rng(42)
    n = len(values)
    length = max(1, min(block, n))
    starts = rng.integers(0, n, size=(1999, (n + length - 1) // length))
    seq = ((starts[..., None] + np.arange(length)) % n).reshape(len(starts), -1)[:, :n]
    samples = values[seq]
    samples = samples[np.isfinite(samples).any(axis=1)]
    return np.quantile(np.nanmedian(samples, axis=1), [.025, .975])


@dataclass
class ContractStudy:
    """An instrument code in FUTOI plus a panel of prices for dated series."""

    ticker: str
    panel: pd.DataFrame

    def __post_init__(self):
        essential = {'ticker', 'snapshot', 'secid', 'publication_verified', 'p0'}
        if missing := essential.difference(self.panel):
            raise ValueError(f'Missing panel columns: {sorted(missing)}')
        if self.panel.empty or set(self.panel.ticker.unique()) != {self.ticker}:
            raise ValueError(f'Expected a nonempty panel for only {self.ticker}.')
        if not pd.api.types.is_datetime64_any_dtype(self.panel.snapshot):
            raise ValueError('snapshot must be a datetime column.')
        if self.panel.snapshot.isna().any() or self.panel.snapshot.duplicated().any():
            raise ValueError('Missing or repeated snapshot timestamps.')
        if not pd.api.types.is_bool_dtype(self.panel.publication_verified) or self.panel.publication_verified.isna().any():
            raise ValueError('publication_verified must have nonmissing Boolean values.')
        self.panel = self.panel.sort_values('snapshot').reset_index(drop=True)

    @classmethod
    def from_panel(cls, ticker, path):
        return cls(ticker, pd.read_parquet(path))

    @classmethod
    def from_frames(cls, ticker, oi, prices, schedule):
        """Build the same panel used online from original FUTOI and minute candles."""
        if oi.empty or not {'fiz', 'yur'}.issubset(set(oi.clgroup.str.lower())):
            raise ValueError(f'{ticker}: no comparable FIZ/YUR observations.')
        # Some responses include rows for other participant categories.
        oi = oi[oi.clgroup.str.lower().isin(('fiz','yur'))]
        prices = prices[['secid','begin','open']].drop_duplicates()
        if prices.empty or prices.assign(begin=pd.to_datetime(prices.begin)).duplicated(['secid','begin']).any():
            raise ValueError('Expected nonempty, unambiguous minute prices.')
        if schedule.empty or schedule.date.duplicated().any() or not schedule.ticker.eq(ticker).all():
            raise ValueError(f'{ticker}: expected one selected price series per date.')
        if 'selection_date' in schedule and not pd.to_datetime(schedule.selection_date).lt(pd.to_datetime(schedule.date)).all():
            raise ValueError('A series must be selected using an earlier date.')
        panel, _ = make_panel(ticker, oi, prices, schedule)
        if panel.empty or panel.p0.notna().sum() == 0:
            raise ValueError(f'{ticker}: no FUTOI snapshots align with minute prices.')
        return cls(ticker, panel)

    @classmethod
    def from_iss(cls, ticker, secids, start, end):
        """Load exactly the provided series. A family code alone cannot define a roll rule."""
        start, end = pd.Timestamp(start), pd.Timestamp(end)
        if end < start or not secids:
            raise ValueError('Specify an ordered date range and at least one series SECID.')
        days = pd.date_range(start, end).strftime('%Y-%m-%d')
        start, end = days[0], days[-1]
        before = (pd.Timestamp(start) - pd.Timedelta(days=21)).strftime('%Y-%m-%d')
        daily_path = '/history/engines/futures/markets/forts/securities/'

        def load_history(secid):
            return download.table(daily_path + secid + '.json', {'from': before, 'till': end}, 'history', 100)

        daily = pd.concat(download.parallel([(s,) for s in sorted(set(secids))], load_history, 'daily history'))
        if daily.empty:
            raise ValueError('ISS returned no daily prices for the supplied series.')
        schedule = select_series(ticker, daily, start, end)
        if schedule.empty:
            raise ValueError('No trading dates have an eligible series from the previous day.')
        oi = download.parallel([(ticker, d) for d in days], download.futoi_day, 'FUTOI')
        oi = pd.concat([frame for frame in oi if not frame.empty], ignore_index=True) if any(len(x) for x in oi) else pd.DataFrame()
        if oi.empty or not {'fiz', 'yur'}.issubset(set(oi.clgroup.str.lower())):
            raise ValueError(f'{ticker}: no comparable FIZ/YUR observations in this date range.')
        tasks = [(secid, g.date.min(), g.date.max()) for secid, g in schedule.groupby('secid')]
        prices = pd.concat(download.parallel(tasks, download.candles_for_contract, 'minute candles'), ignore_index=True)
        return cls.from_frames(ticker, oi, prices, schedule)

    def summarize(self, frequency='week', horizons=(0, 15, 60), *, verified=True):
        if frequency not in PERIODS or not horizons or not set(horizons).issubset(HORIZONS):
            raise ValueError('Use day/week/month and a horizon available in make_panel.')
        horizons = tuple(dict.fromkeys(horizons))
        required = {f'raw_{feature}' for feature in FEATURES} | {f'{prefix}{h}' for prefix in ('p','r') for h in horizons}
        if missing := required.difference(self.panel):
            raise ValueError(f'Missing metric columns: {sorted(missing)}')
        frame = self.panel
        if verified:
            frame = frame[frame.publication_verified]
        key = frame.snapshot.dt.to_period(PERIODS[frequency])
        rows = []
        for period, group in frame.groupby(key):
            for feature in FEATURES:
                for horizon in horizons:
                    price = f'p{horizon}'
                    # p0 is also used to ensure every metric has identical support in this row.
                    fields = list(dict.fromkeys([f'raw_{feature}', 'p0', price, f'r{horizon}']))
                    pairs = group[fields].dropna()
                    if len(pairs) < 30:
                        continue
                    x, y = pairs[f'raw_{feature}'], pairs[price]
                    if x.nunique() < 5 or y.nunique() < 2:
                        continue
                    rows.append(dict(ticker=self.ticker, period=str(period), feature=feature, horizon=horizon,
                                     n=len(x), pearson_level=corr(x, y), spearman_level=spearmanr(x, y).statistic,
                                     kendall_tau_b=kendalltau(x, y).statistic,
                                     pearson_return=corr(x, pairs[f'r{horizon}']) if horizon else np.nan,
                                     partial_current_price=corr(residual(x.to_numpy(), pairs.p0),
                                                                residual(y.to_numpy(), pairs.p0)) if horizon else np.nan))
        return pd.DataFrame(rows, columns=['ticker','period','feature','horizon','n','pearson_level','spearman_level',
                                           'kendall_tau_b','pearson_return','partial_current_price'])

    def describe(self, metrics, frequency):
        """Report medians and block intervals over periods, not over quote rows."""
        rows = []
        for (feature, horizon), group in metrics.groupby(['feature','horizon']):
            keys = pd.PeriodIndex(group.period, freq=PERIODS[frequency])
            all_keys = pd.period_range(keys.min(), keys.max(), freq=keys.freq)
            values = pd.Series(group.pearson_level.to_numpy(), index=keys).reindex(all_keys)
            block = {'day': 5, 'week': 4, 'month': 2}[frequency]
            ci_low, ci_high = median_interval(values, block)
            sign = EXPECTED_SIGNS.get(feature)
            rows.append(dict(ticker=self.ticker, frequency=frequency, feature=feature, horizon=horizon,
                             n_periods=values.count(), n_obs=group.n.sum(), median_pearson=values.median(),
                             ci_low=ci_low, ci_high=ci_high,
                             expected_sign_share=float((values.dropna()*sign>0).mean()) if sign else np.nan,
                             median_spearman=group.spearman_level.median(),
                             median_kendall=group.kendall_tau_b.median(),
                             median_return=group.pearson_return.dropna().median() if horizon else np.nan,
                             median_partial_price=group.partial_current_price.dropna().median() if horizon else np.nan))
        return rows

    def export(self, out, *, verified=True, horizons=tuple(HORIZONS)):
        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        selected = self.panel[self.panel.publication_verified] if verified else self.panel
        if selected.empty:
            raise ValueError(f'{self.ticker}: no snapshots meet the requested clock filter.')
        matched = selected[['p0','p15']].notna().all(axis=1)
        coverage = {'ticker': self.ticker, 'snapshots': len(selected), 'all_snapshots': len(self.panel),
                    'min_snapshot': str(selected.snapshot.min()), 'max_snapshot': str(selected.snapshot.max()),
                    'series': sorted(selected.secid.unique().tolist()),
                    'p0_and_p15_fraction': float(matched.mean()), 'matched_p0_and_p15': int(matched.sum()),
                    'filter_publication_0_to_60s': verified}
        summaries = []
        for frequency in PERIODS:
            metrics = self.summarize(frequency, horizons, verified=verified)
            metrics.to_csv(out / f'{frequency}.csv', index=False)
            summaries.extend(self.describe(metrics, frequency))
            if frequency == 'week':
                self.plot_weekly(metrics, out / 'weekly.png')
        pd.DataFrame(summaries, columns=[
            'ticker','frequency','feature','horizon','n_periods','n_obs','median_pearson','ci_low','ci_high',
            'expected_sign_share','median_spearman','median_kendall','median_return','median_partial_price',
        ]).to_csv(out / 'metric_summary.csv', index=False)
        (out / 'coverage.json').write_text(json.dumps(coverage, indent=2)+'\n', encoding='utf-8')
        return coverage

    def plot_weekly(self, metrics, path):
        if metrics.empty:
            return
        horizon = 15 if metrics.horizon.eq(15).any() else metrics.horizon.min()
        plot = metrics[metrics.horizon.eq(horizon)].copy()
        plot['start'] = pd.to_datetime(plot.period.str[:10])
        chart = plot.pivot(index='start', columns='feature', values='pearson_level').asfreq('W-MON')
        chart = chart.rename(columns=FEATURE_LABELS)
        colors = ['#18736b', '#a65432', '#567b8d', '#918254']
        fig, ax = plt.subplots(figsize=(10, 4))
        for (label, values), color in zip(chart.items(), colors):
            ax.plot(chart.index, values, label=label, color=color, marker='o' if len(chart) == 1 else None)
        if len(chart) == 1:
            padding = pd.Timedelta(days=4)
            ax.set_xlim(chart.index[0]-padding, chart.index[0]+padding)
        ax.set_ylim(-1.05,1.05)
        ax.set(title=f'{self.ticker}. Недельная корреляция с ценой через {horizon} мин',
               ylabel='Pearson r', xlabel='Начало недели')
        ax.axhline(0, color='#7a7a7a', lw=.8)
        ax.grid(axis='y', alpha=.2)
        ax.legend(ncol=2, frameon=False, loc='upper left', bbox_to_anchor=(0, -.2))
        ax.figure.tight_layout()
        ax.figure.savefig(path, dpi=160)
        plt.close(ax.figure)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('ticker', help='FUTOI family code, e.g. NG, NR, BR')
    p.add_argument('--panel', type=Path, help='Run offline on a prepared panel.')
    p.add_argument('--secid', nargs='+', help='Exact dated series, e.g. NGV6 NGX6 NGZ6.')
    p.add_argument('--start')
    p.add_argument('--end')
    p.add_argument('--archive-clock', action='store_true', help='Use snapshots with unverified publication times as well.')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--horizons', nargs='+', type=int, default=HORIZONS)
    args = p.parse_args()
    if args.panel:
        study = ContractStudy.from_panel(args.ticker, args.panel)
    else:
        if not (args.secid and args.start and args.end):
            p.error('Online mode requires --secid, --start, --end.')
        study = ContractStudy.from_iss(args.ticker, args.secid, args.start, args.end)
    print(study.export(args.out, verified=not args.archive_clock, horizons=args.horizons))


if __name__ == '__main__':
    main()
