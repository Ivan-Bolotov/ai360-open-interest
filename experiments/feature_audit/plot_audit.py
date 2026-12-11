"""Render scientific figures from the tabular OI feature-engineering audit."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, MaxNLocator
import numpy as np
import pandas as pd


MARKETS = ('NG', 'NR', 'BR')
COLORS = {'NG': '#2664ae', 'NR': '#12746d', 'BR': '#b45c2b'}
INK = '#182637'
MUTED = '#4f6173'
GRID = '#e2e8ee'
FACECOLOR = '#f9fbfd'
ROOT = Path(__file__).resolve().parent


def number(value, digits=1):
    return f'{value:.{digits}f}'.replace('.', ',').replace('-', '−')


def whole(value, _position=None):
    return number(value, digits=0)


def panel(ax, xlabel=None):
    ax.set_facecolor(FACECOLOR)
    ax.set_axisbelow(True)
    ax.spines[['left', 'right', 'top']].set_visible(False)
    ax.spines['bottom'].set_color(GRID)
    ax.tick_params(length=0, pad=5, labelsize=10, colors=MUTED)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.yaxis.set_major_formatter(FuncFormatter(whole))
    ax.grid(axis='y', color=GRID, linewidth=.8)
    if xlabel:
        ax.set_xlabel(xlabel, color=MUTED, fontsize=11, labelpad=8)


def heading(fig, title, summary):
    fig.text(.055, .954, title, ha='left', va='top', fontsize=23, fontweight='bold', color=INK)
    fig.text(.055, .888, summary, ha='left', va='top', fontsize=12, color=MUTED)


def save(fig, path):
    fig.savefig(path, dpi=185, facecolor='white')
    plt.close(fig)


def timing_points(ax, rows, xpositions):
    for i, ticker in enumerate(MARKETS):
        data = rows.loc[rows.ticker.eq(ticker)]
        for (x, row) in zip(xpositions, data.itertuples(index=False), strict=True):
            value = row.effect_bps
            lo, hi = value - row.ci_lo_bps, row.ci_hi_bps - value
            significant = row.p_holm < .05
            ax.errorbar(x + (i - 1) * .19, value, yerr=[[lo], [hi]], color=COLORS[ticker],
                        marker='o', markerfacecolor=COLORS[ticker] if significant else 'white',
                        markersize=7, markeredgewidth=1.6, linewidth=1.5, capsize=3, zorder=3)


def plot_timing(results, output):
    table = pd.read_csv(results / 'timing_effects.csv')
    table = table[table.feature.eq('fiz_people_delta_5m')]
    fig, (around, horizons) = plt.subplots(1, 2, figsize=(12, 6.25))
    fig.subplots_adjust(left=.085, right=.965, bottom=.22, top=.765, wspace=.23)
    heading(fig, 'Изменение отношения лонгов к шортам и цена',
            'Физлица · пятиминутное изменение логарифма отношения · январь–октябрь 2026')
    for ax in (around, horizons):
        panel(ax)
        ax.axhline(0, color='#718296', linewidth=1.0, zorder=2)
        ax.set_ylabel('Разность доходностей, б.п.', fontsize=11, color=MUTED)
    around.set_title('До, во время и после изменения OI', loc='left', fontsize=15, color=INK, fontweight='bold', pad=12)
    order = {'before': 0, 'during': 1, 'after': 2}
    near = table[table.horizon_mins.eq(5)].copy()
    near['order'] = near.window.map(order)
    timing_points(around, near.sort_values('order'), range(3))
    around.set_xticks(range(3), ['До окна\nOI · 5 мин', 'Окно обновления\nOI · 5 мин', 'После входа\n· 5 мин'])
    around.set_xlim(-.48, 2.48)
    horizons.set_title('Доходность после входа', loc='left', fontsize=15, color=INK, fontweight='bold', pad=12)
    timing_points(horizons, table[table.window.eq('after')].sort_values('horizon_mins'), range(4))
    horizons.set_xticks(range(4), ['5 мин', '15 мин', '30 мин', '60 мин'])
    horizons.set_xlim(-.46, 3.46)
    handles = [Line2D([], [], marker='o', color=color, linestyle='none', markersize=6, label=t)
               for t, color in COLORS.items()]
    fig.legend(handles=handles, loc='center right', bbox_to_anchor=(.975, .855), ncol=3, frameon=False,
               labelspacing=.5, handletextpad=.1, columnspacing=.7, fontsize=11, labelcolor=INK)
    fig.text(.055, .113, 'Верхний квинтиль изменения OI минус нижний. В каждом окне цена одной и той же серии.',
             color=MUTED, fontsize=10.4)
    fig.text(.055, .074, 'Усы — точечные 95% интервалы бутстрэпа блоками по 5 торговых дней. Закрашено при p после Holm < 0,05.',
             color=MUTED, fontsize=10.4)
    save(fig, output / 'oi_timing.png')


def plot_interactions(results, output):
    cells = pd.read_csv(results / 'interaction_cells.csv')
    tests = pd.read_csv(results / 'interactions.csv')
    settings = [
        ('NR', 'fiz_people_delta_5m', 'past_return_15m', 'NR · физлица × прошлая доходность',
         'Прошлая доходность за 15 мин', 'Изменение лонг/шорт физлиц'),
        ('BR', 'yur_contracts_delta_5m', 'past_log_volume_15m', 'BR · юрлица × прошлый объём',
         'Прошлый объём за 15 мин', 'Изменение лонг/шорт юрлиц'),
    ]
    selected = []
    for ticker, oi, context, *labels in settings:
        subset = cells[(cells.ticker == ticker) & (cells.oi_feature == oi) & (cells.context == context)
                       & cells.target.eq('abs_target_bps') & cells.month.eq('all')]
        tests_one = tests[(tests.ticker == ticker) & (tests.oi_feature == oi) & (tests.context == context)
                          & tests.target.eq('abs_target_bps')].iloc[0]
        selected.append((subset, tests_one, labels))
    fig, axes = plt.subplots(1, 2, figsize=(12, 6.4))
    fig.subplots_adjust(left=.115, right=.885, bottom=.265, top=.745, wspace=.44)
    heading(fig, 'Сочетания признаков и величина движения',
            'Средний модуль доходности за 15 минут после входа · январь–октябрь 2026')
    values = np.concatenate([sub.mean_bps.to_numpy() for sub, _, _ in selected])
    vmin, vmax = 5 * np.floor(values.min() / 5), 5 * np.ceil(values.max() / 5)
    for ax, (subset, test, (title, xlabel, ylabel)) in zip(axes, selected, strict=True):
        ax.set_title(title, fontsize=15, color=INK, fontweight='bold', loc='center', pad=15)
        mat = subset.pivot(index='oi_tercile', columns='context_tercile', values='mean_bps').reindex(
            index=[3, 2, 1], columns=[1, 2, 3])
        n = subset.pivot(index='oi_tercile', columns='context_tercile', values='n').reindex(
            index=[3, 2, 1], columns=[1, 2, 3])
        image = ax.imshow(mat, vmin=vmin, vmax=vmax, cmap='cividis', aspect='auto')
        for y in range(3):
            for x in range(3):
                value = mat.iloc[y, x]
                fontcolor = 'white' if value < (vmin + vmax) / 2 else '#17202a'
                count = f'{n.iloc[y, x]:,}'.replace(',', ' ')
                ax.text(x, y - .12, number(value), ha='center', va='center', color=fontcolor,
                        fontsize=16, fontweight='bold')
                ax.text(x, y + .19, f'n = {count}', ha='center', va='center', color=fontcolor, fontsize=10)
        ax.set_xticks(range(3), ['Низкая', 'Средняя', 'Высокая'] if test.ticker == 'NR' else ['Низкий', 'Средний', 'Высокий'])
        ax.set_yticks(range(3), ['Верхняя', 'Средняя', 'Нижняя'])
        ax.tick_params(length=0, labelsize=10, pad=6, colors=MUTED)
        ax.spines[:].set_visible(False)
        ax.set_xticks(np.arange(-.5, 3, 1), minor=True)
        ax.set_yticks(np.arange(-.5, 3, 1), minor=True)
        ax.tick_params(which='minor', bottom=False, left=False)
        ax.grid(which='minor', color='white', linewidth=1.5)
        ax.set_xlabel(xlabel, fontsize=11, color=MUTED, labelpad=8)
        ax.set_ylabel(ylabel, fontsize=11, color=MUTED, labelpad=8)
        ax.text(.5, -.235, f'Контраст {number(test.effect_bps, 2)} б.п. · p Holm {number(test.p_holm, 5).rstrip("0")}',
                ha='center', va='top', transform=ax.transAxes, fontsize=11, color=INK, fontweight='bold')
    bar = fig.colorbar(image, cax=fig.add_axes([.92, .265, .018, .48]), format=FuncFormatter(whole))
    bar.ax.tick_params(length=0, labelsize=10, colors=MUTED)
    bar.outline.set_visible(False)
    bar.set_label('Среднее |доходности|, б.п.', color=MUTED, fontsize=11, labelpad=6)
    fig.text(.055, .094, 'OI — пятиминутное изменение логарифма отношения. Границы групп рассчитаны по прошлым месяцам.',
             color=MUTED, fontsize=10.4)
    fig.text(.055, .054, 'Контраст — верхняя минус нижняя группа OI при высоком контексте минус та же разность при низком контексте.',
             color=MUTED, fontsize=10.4)
    save(fig, output / 'oi_interactions.png')


def plot_distributions(results, output):
    table = pd.read_csv(results / 'distributions.csv')
    subset = table[table.feature.eq('target_bps') & table.period.str.fullmatch(r'2026-\d\d')].copy()
    subset['month'] = subset.period.str[-2:].astype(int)
    fig, axes = plt.subplots(1, 3, figsize=(12, 6.05), sharey=True)
    fig.subplots_adjust(left=.075, right=.968, bottom=.175, top=.755, wspace=.23)
    heading(fig, 'Распределение 15-минутных доходностей',
            'Динамика центральной половины и хвостов по месяцам · январь–октябрь 2026')
    for ticker, ax in zip(MARKETS, axes, strict=True):
        panel(ax)
        d = subset[subset.ticker.eq(ticker)].sort_values('month')
        color = COLORS[ticker]
        ax.fill_between(d.month, d.p01, d.p99, color=color, alpha=.16)
        ax.fill_between(d.month, d.p25, d.p75, color=color, alpha=.36)
        ax.plot(d.month, d['median'], color=color, linewidth=2)
        ax.axhline(0, color='#718296', linewidth=.8, zorder=2)
        ax.set_title(ticker, fontsize=15, color=INK, fontweight='bold', loc='left', pad=12)
        ax.set_xlim(.7, 10.3)
        ax.xaxis.set_major_locator(FixedLocator([1, 3, 5, 7, 9]))
        ax.set_xticklabels(['янв', 'мар', 'май', 'июл', 'сен'])
    axes[0].set_ylabel('Доходность, б.п.', fontsize=11, color=MUTED)
    fig.text(.055, .082, 'Линия — медиана. Тёмная полоса — 25–75-й процентили, светлая — 1–99-й процентили.',
             fontsize=10.4, color=MUTED)
    save(fig, output / 'oi_distributions.png')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, default=ROOT / 'results')
    parser.add_argument('--output', type=Path, default=ROOT / 'figures')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'figure.facecolor': 'white'})
    for render in (plot_timing, plot_interactions, plot_distributions):
        render(args.results, args.output)


if __name__ == '__main__':
    main()
