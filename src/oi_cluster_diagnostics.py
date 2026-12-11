"""Reproduce the NG scatterplot and diagnose its two separated clouds."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN

from cross_group_oi import ROOT, SNAPSHOTS

OUTPUT = ROOT / 'research' / 'in_progress' / 'ng_ratio_clusters' / 'results'
RATIO = 'raw_fiz_people'
LONG = 'fiz_pos_long_num'
SHORT = 'fiz_pos_short_num'
EPISODE = pd.Timestamp('2026-01-12')
WEEK = EPISODE.to_period('W-SUN')
BANDS = {'2–3': (2, 3), '5–7': (5, 7), '6–7': (6, 7)}


def band_rows(frame, bounds):
    return frame[frame[RATIO].between(*bounds, inclusive='left')]


def plot_week(week, monday, output):
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False,
                         'axes.spines.right': False, 'axes.grid': True, 'grid.alpha': .19})
    palette = ['#9d4228', '#245963', '#567e8c', '#849eaa', '#577457']
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 7.0), layout='constrained')
    for ax, target, label in [
        (axes[0, 0], 'exit_open', 'Уровень цены через 15 минут'),
        (axes[0, 1], 'target_bps', 'Движение за 15 минут, б.п.'),
    ]:
        for color, (date, rows) in zip(palette, week.groupby('date')):
            ax.scatter(rows[RATIO], rows[target], s=11, alpha=.62, c=color,
                       label=date.strftime('%d.%m'))
        ax.axvspan(3.38, 5.57, color='#dad7c7', alpha=.38, lw=0)
        ax.set(title=f'{label}  ·  r = {week[RATIO].corr(week[target]):+.3f}',
               xlabel='Число физлиц в лонге / в шорте')
    axes[0, 1].legend(ncol=5, frameon=False, loc='upper center', fontsize=9,
                      columnspacing=.9, handletextpad=.3)
    axes[0, 1].axhline(0, color='#747474', lw=.8)
    ax = axes[1, 0]
    ax.plot(monday.snapshot, monday[RATIO], color=palette[0], lw=1.5)
    ax.set(title='Как менялось отношение 12 января', ylabel='Физлица long / short')
    ax = axes[1, 1]
    ax.plot(monday.snapshot, monday[LONG], label='Физлица в лонге', color=palette[1], lw=1.6)
    ax.plot(monday.snapshot, monday[SHORT], label='Физлица в шорте', color=palette[0], lw=1.6)
    ax.legend(frameon=False, loc='center right')
    ax.set(title='Из чего складывалось отношение', ylabel='Число участников')
    for ax in axes[1]:
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%H:%M'))
        ax.axvline(EPISODE + pd.Timedelta(hours=12, minutes=25), color='#76716a', ls='--', lw=1)
        ax.set_xlabel('Время снимка, Москва')
    fig.suptitle('NGF6 · 12–18 января 2026 года', x=.04, ha='left', fontsize=17)
    fig.savefig(output, dpi=185, facecolor='white')
    plt.close(fig)


def cluster_sensitivity(week):
    x = np.log(week[[RATIO]].to_numpy())
    for eps in (.02, .035, .055):
        for minimum in (5, 10):
            labels = DBSCAN(eps=eps, min_samples=minimum).fit_predict(x)
            for label, rows in week.groupby(labels):
                yield {'eps_log_ratio': eps, 'min_samples': minimum,
                       'cluster': label, 'n': len(rows), 'days': rows.date.nunique(),
                       'min_ratio': rows[RATIO].min(), 'max_ratio': rows[RATIO].max()}


def weekly_scatter_controls(week):
    monday = week[week.date.eq(EPISODE)]
    rest = week[week.date.ne(EPISODE)]
    columns = [RATIO, 'exit_open', 'target_bps']
    centered = week[columns] - week.groupby('date')[columns].transform('mean')
    for label, rows in [('whole_week', week), ('monday', monday), ('other_days', rest),
                        ('within_day_centered', centered)]:
        yield {'sample': label, 'n': len(rows),
               'pearson_exit_open': rows[RATIO].corr(rows.exit_open),
               'pearson_target_bps': rows[RATIO].corr(rows.target_bps)}


def paired_days(frame):
    low = band_rows(frame, BANDS['2–3']).groupby('date').target_bps.mean()
    high = band_rows(frame, BANDS['5–7']).groupby('date').target_bps.mean()
    days = pd.concat([low.rename('low'), high.rename('high')], axis=1).dropna()
    days['high_minus_low_bps'] = days.high - days.low
    return days


def diagnose(data_file=SNAPSHOTS / 'NG_cross_forecast_input.parquet', output=OUTPUT):
    output.mkdir(parents=True, exist_ok=True)
    frame = pd.read_parquet(data_file)
    frame['date'] = frame.entry.dt.normalize()
    frame['week'] = frame.entry.dt.to_period('W-SUN')
    week = frame[frame.week.eq(WEEK)]
    monday = week[week.date.eq(EPISODE)]
    test = frame[frame.entry.dt.year.eq(2026)]
    week.to_csv(output / 'example_week.csv', index=False)
    pd.DataFrame(cluster_sensitivity(week)).to_csv(output / 'dbscan_sensitivity.csv', index=False)
    pd.DataFrame(weekly_scatter_controls(week)).to_csv(output / 'scatter_controls.csv', index=False)
    band_summary = []
    for period, group in [('example_week', week), ('test_2026', test)]:
        for band, limits in BANDS.items():
            rows = band_rows(group, limits)
            band_summary.append({
                'sample': period, 'band': band, 'n': len(rows),
                'days': rows.date.nunique(), 'weeks': rows.week.nunique(),
                'median_long_count': rows[LONG].median(), 'median_short_count': rows[SHORT].median(),
                'mean_target_bps': rows.target_bps.mean(), 'median_target_bps': rows.target_bps.median(),
                'first_entry': rows.entry.min(), 'last_entry': rows.entry.max(),
            })
    pd.DataFrame(band_summary).to_csv(output / 'band_summary.csv', index=False)
    paired_days(test).to_csv(output / 'matched_day_returns.csv')
    plot_week(week, monday[monday.snapshot.dt.hour.lt(15)], output / 'ng_jan12_clusters.png')


if __name__ == '__main__':
    diagnose()
