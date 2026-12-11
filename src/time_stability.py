"""Describe the stability of long/short ratios on archived MOEX observations."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from level_analysis import FEATURES, PRIMARY, corr, residual

ROOT = Path(__file__).resolve().parents[1]
PANELS = ROOT / 'level_analysis/data'
OUT = ROOT / 'results'
FIG = ROOT / 'figures'
LABELS = {'fiz_people': 'Физлица, участники', 'yur_contracts': 'Юрлица, контракты'}
COLORS = {'fiz_people': '#2563a8', 'yur_contracts': '#b95427'}
MARKETS = ['NG', 'NR', 'BR']


def pairs(panel, feature):
    """Use the same observations for the level, return and price-control comparisons."""
    columns = ['snapshot', 'secid', f'raw_{feature}', 'p0', 'p15', 'r15']
    return panel[columns].dropna().rename(columns={f'raw_{feature}': 'ratio'}).copy()


def centered(values, groups):
    return values - values.groupby(groups).transform('mean')


def window_stats(frame):
    x, p, p0 = frame.ratio, frame.p15, frame.p0
    l, h = x.quantile([.01, .99])
    a, b = p.quantile([.01, .99])
    contract = frame.secid
    day = frame.snapshot.dt.normalize()
    return {
        'n_pairs': len(frame),
        'days': day.nunique(),
        'contracts': contract.nunique(),
        'r_level': corr(x, p),
        'r_level_now': corr(x, p0),
        'r_weekly_style_return': corr(x, frame.r15),
        'r_partial_current_price': corr(residual(x.to_numpy(), p0), residual(p.to_numpy(), p0)),
        'r_within_contract': corr(centered(x, contract), centered(p, contract)),
        'r_within_day': corr(centered(x, day), centered(p, day)),
        'r_winsor': corr(x.clip(l, h), p.clip(a, b)),
        'rho_spearman': corr(x.rank(), p.rank()),
    }


def month_windows(panel, scope):
    for feature in FEATURES:
        frame = pairs(panel, feature)
        month = frame.snapshot.dt.to_period('M')
        # Put both timestamps inside the displayed window.
        valid = month.eq((frame.snapshot + pd.Timedelta(minutes=15)).dt.to_period('M'))
        for period, group in frame[valid].groupby(month[valid]):
            if len(group) < 300 or group.snapshot.dt.normalize().nunique() < 8 or group.ratio.nunique() < 5:
                continue
            yield dict(ticker=panel.ticker.iloc[0], scope=scope, feature=feature,
                       month=str(period), **window_stats(group))


def time_blocks(weekly):
    """Summarize fixed, disjoint slices of an already explored dataset."""
    blocks = [('2025-H2', '2025-07-01', '2026-01-01'),
              ('2026-H1', '2026-01-01', '2026-07-01'),
              ('2026-07–10', '2026-07-01', '2026-11-01')]
    for name, lo, hi in blocks:
        g = weekly[(weekly.start >= lo) & (weekly.start + pd.Timedelta(days=7) <= hi)]
        for (ticker, feature), part in g.groupby(['ticker', 'feature']):
            yield dict(block=name, ticker=ticker, feature=feature, weeks=len(part),
                       median_r=part.pearson_price15.median(),
                       expected_sign_fraction=(part.pearson_price15.mul(PRIMARY[feature])>0).mean(),
                       median_return_r=part.pearson_return15.median())


def rolling_weeks(weekly):
    output = []
    for (ticker, feature), frame in weekly.groupby(['ticker', 'feature']):
        values = frame.set_index('start').pearson_price15.asfreq('W-MON')
        window = values.rolling(13, min_periods=8)
        output.append(pd.DataFrame({'ticker': ticker, 'feature': feature, 'start': values.index,
                                    'n_13w': values.rolling(13, min_periods=1).count().to_numpy(),
                                    'median_13w': window.median().to_numpy(),
                                    'expected_fraction_13w': values.mul(PRIMARY[feature]).gt(0).where(values.notna())
                                    .rolling(13, min_periods=8).mean().to_numpy()}))
    return pd.concat(output, ignore_index=True)


def explain_week(panel, period, feature, scope):
    frame = pairs(panel[panel.week.eq(period)], feature)
    if len(frame) < 30:
        return None, []
    base = window_stats(frame)
    day = frame.snapshot.dt.normalize()
    cx = frame.ratio - frame.ratio.mean()
    cy = frame.p15 - frame.p15.mean()
    denominator = np.linalg.norm(cx) * np.linalg.norm(cy)
    within_x = centered(frame.ratio, day)
    within_y = centered(frame.p15, day)
    within = float(np.dot(within_x, within_y) / denominator) if denominator else np.nan
    between = float(np.dot(cx - within_x, cy - within_y) / denominator) if denominator else np.nan
    if denominator:
        assert np.isclose(within + between, base['r_level'])
    daily = []
    for date, part in frame.groupby(day):
        rest = frame[day.ne(date)]
        daily.append(dict(scope=scope, week=period, feature=feature, day=str(date.date()), n=len(part),
                          daily_r=corr(part.ratio, part.p15),
                          contribution_to_r=float(np.dot(cx.loc[part.index], cy.loc[part.index]) / denominator) if denominator else np.nan,
                          r_without_day=corr(rest.ratio, rest.p15)))
    finite = [r['r_without_day'] for r in daily if np.isfinite(r['r_without_day'])]
    # Decompose covariance of log(L/S) with log price by the numerator and denominator.
    prefix = 'yur_pos' if feature == 'yur_contracts' else 'fiz_pos'
    suffix = '' if feature == 'yur_contracts' else '_num'
    parts = panel.loc[frame.index, [f'{prefix}_long{suffix}', f'{prefix}_short{suffix}']].abs()
    ok = parts.gt(0).all(axis=1) & frame.p15.gt(0)
    log_l, log_s = np.log(parts[ok]).to_numpy().T
    log_p = np.log(frame.loc[ok, 'p15'])
    cov = np.cov(np.stack([log_l, log_s, log_l-log_s, log_p]), ddof=0) if len(log_p)>2 else np.full((4,4), np.nan)
    row = dict(scope=scope, week=period, feature=feature, **base,
               r_within_day_contribution=within, r_between_days_contribution=between,
               leave_day_min=min(finite, default=np.nan), leave_day_max=max(finite, default=np.nan),
               cov_log_long=cov[0,3], cov_log_short=cov[1,3], cov_log_ratio=cov[2,3])
    return row, daily


def plot_months(monthly):
    fig, axes = plt.subplots(3, 1, figsize=(10, 7.3), sharex=True, sharey=True)
    for ax, ticker in zip(axes, MARKETS):
        part = monthly[(monthly.ticker.eq(ticker)) & monthly.scope.eq('verified_2025_26')]
        for feature in PRIMARY:
            g = part[part.feature.eq(feature)].copy()
            x = pd.to_datetime(g.month)
            ax.plot(x, g.r_level, 'o-', color=COLORS[feature], label=LABELS[feature], lw=1.6, ms=4)
            ax.plot(x, g.r_within_contract, '--', color=COLORS[feature], alpha=.52, lw=1)
        ax.set_title(ticker, loc='left', fontweight='bold', color='#192d43')
        ax.set_ylim(-1.04, 1.04)
        ax.axhline(0, color='#7c8692', lw=.8)
        ax.grid(axis='y', alpha=.22)
        ax.spines[['top', 'right']].set_visible(False)
        ax.set_ylabel('Pearson r')
    axes[-1].xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter('%m.%Y'))
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper left', bbox_to_anchor=(.08, .930), ncol=2, frameon=False)
    fig.subplots_adjust(left=.085, right=.985, bottom=.08, top=.84, hspace=.36)
    fig.text(.085, .975, 'Корреляции внутри календарных месяцев', va='top', fontsize=17, weight='bold')
    fig.text(.085, .015, 'Сплошная линия — исходные уровни. Пунктир — после вычитания средних по контракту.', fontsize=9)
    fig.savefig(FIG / 'monthly_levels.png', dpi=180, facecolor='white')
    plt.close(fig)


def plot_case(panel, period):
    g = pairs(panel[panel.week.eq(period)], 'yur_contracts')
    fig, axes = plt.subplots(2, 1, figsize=(10, 5.2), sharex=True)
    x = np.arange(len(g))
    axes[0].plot(x, g.p15, color='#283e59', lw=1.3)
    axes[1].plot(x, g.ratio, color=COLORS['yur_contracts'], lw=1.3)
    ticks = np.where(g.snapshot.dt.normalize().ne(g.snapshot.dt.normalize().shift()))[0]
    for ax in axes:
        for t in ticks[1:]:
            ax.axvline(t, color='#a0a9b5', alpha=.55, lw=.8)
        ax.grid(axis='y', alpha=.2)
        ax.spines[['top', 'right']].set_visible(False)
    axes[-1].set_xticks(ticks, g.snapshot.iloc[ticks].dt.strftime('%d.%m'))
    axes[0].set_ylabel('P(t+15), USD/MMBtu')
    axes[1].set_ylabel('Контракты юрлиц L/S')
    axes[-1].set_xlabel('Порядок доступных наблюдений, границы календарных дней')
    axes[0].set_title('NG, 6–12 ноября 2023 года', loc='left', fontweight='bold')
    fig.tight_layout()
    fig.savefig(FIG / 'ng_reversal_nov2023.png', dpi=180, facecolor='white')
    plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True)
    FIG.mkdir(exist_ok=True)
    old = pd.read_parquet(PANELS / 'historical_panel.parquet')
    table = pd.read_csv(ROOT / 'level_analysis/results/correlations.csv')
    primary = table[table.scope.eq('verified_2025_26') & table.frequency.eq('week') &
                    table['transform'].eq('raw') & table.feature.isin(PRIMARY)].copy()
    primary['start'] = pd.to_datetime(primary.period.str[:10])
    monthly_rows, weeks, days = [], [], []
    for ticker in MARKETS:
        panel = pd.read_parquet(PANELS / f'{ticker}_panel.parquet')
        verified = panel[panel.publication_verified]
        monthly_rows.extend(month_windows(verified, 'verified_2025_26'))
        monthly_rows.extend(month_windows(panel, 'archive_2025_26'))
        cases = primary[primary.ticker.eq(ticker)].assign(
            signed=lambda s: s.pearson_price15 * s.feature.map(PRIMARY))
        for feature, g in cases.groupby('feature'):
            for row in g.nsmallest(2, 'signed').itertuples():
                fit, daily = explain_week(verified, row.period, feature, 'verified_2025_26')
                if fit:
                    weeks.append(dict(ticker=ticker, **fit))
                    days.extend(dict(ticker=ticker, **d) for d in daily)
    for period in ('2023-02-06/2023-02-12', '2023-05-01/2023-05-07', '2023-08-07/2023-08-13', '2023-11-06/2023-11-12'):
        for feature in PRIMARY:
            fit, daily = explain_week(old, period, feature, 'historical_quarter_weeks')
            if fit:
                weeks.append(dict(ticker='NG', **fit))
                days.extend(dict(ticker='NG', **d) for d in daily)
    monthly = pd.DataFrame(monthly_rows)
    monthly.to_csv(OUT / 'monthly_correlations.csv', index=False)
    pd.DataFrame(time_blocks(primary)).to_csv(OUT / 'time_blocks.csv', index=False)
    rolling_weeks(primary).to_csv(OUT / 'rolling_weeks.csv', index=False)
    pd.DataFrame(weeks).to_csv(OUT / 'sign_cases.csv', index=False)
    pd.DataFrame(days).to_csv(OUT / 'sign_case_days.csv', index=False)
    plot_months(monthly)
    plot_case(old, '2023-11-06/2023-11-12')
    print(f'{len(monthly)} monthly estimates and {len(weeks)} sign-case diagnostics')


if __name__ == '__main__':
    main()
