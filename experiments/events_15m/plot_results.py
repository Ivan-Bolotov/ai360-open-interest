"""Render a compact comparison of raw differences and paired forecast gains."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def main():
    directory = Path(__file__).parent / 'results'
    results = json.loads((directory / 'summary.json').read_text())
    rows = [r for r in results if r['cohort'] == 'archive_2026_Jan_Oct']
    tickers = ['NG', 'NR', 'BR']
    by_group = {(row['ticker'], row['group']): row for row in rows if 'n' in row}
    labels = np.arange(len(tickers))
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4.3), layout='constrained')
    blue, grey = '#176B84', '#BECAD4'
    left.barh(labels - .18, [by_group[m,'events']['absolute_bps'] for m in tickers],
              height=.32, label='Резкий сдвиг OI', color=blue)
    left.barh(labels + .18, [by_group[m,'quiet']['absolute_bps'] for m in tickers],
              height=.32, label='Другие окна', color=grey)
    left.legend(loc='lower right', frameon=False, fontsize=9)
    left.set_title('Средний размер движения после снимка', loc='left', fontsize=11, weight='bold')
    left.set_xlabel('Абсолютная 15-минутная доходность, б.п.')
    gains = np.array([by_group[m,'events']['mae_gain_bps'] for m in tickers])
    ci = np.array([by_group[m,'events']['mae_gain_ci'] for m in tickers])
    right.axvline(0, color='#8B9298', linewidth=1)
    right.errorbar(gains, labels, xerr=[gains-ci[:,0], ci[:,1]-gains], fmt='o', color=blue, capsize=4)
    right.set_title('Прибавка к прогнозу на событиях', loc='left', fontsize=11, weight='bold')
    right.set_xlabel('Снижение MAE после добавления OI, б.п.')
    for axis in (left,right):
        axis.set_yticks(labels, tickers)
        axis.invert_yaxis()
        axis.grid(axis='x', alpha=.22)
        axis.spines[['top','right','left']].set_visible(False)
        axis.set_axisbelow(True)
    fig.suptitle('Резкие изменения открытого интереса', fontsize=16, x=.01, ha='left', weight='bold')
    fig.savefig(directory / 'oi_events_15m.png', dpi=180, facecolor='white')


if __name__ == '__main__':
    main()
