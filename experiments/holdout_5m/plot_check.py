from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

root=Path(__file__).resolve().parent
report=json.loads((root/'results/results.json').read_text())
fig,axes=plt.subplots(1,2,figsize=(10.2,3.8))
order=['NG','NR','BR']; ys=np.arange(len(order))
colors=['#225d65','#a15433']
for j,(name,color) in enumerate(zip(['Исходная доходность','Остаток после учёта рыночных признаков'],colors)):
    rows=[report['historical'][k]['tail_effects'][j] for k in order]
    x=np.array([r['daily_high_minus_low_bps'] for r in rows]);bounds=np.array([r['ci_95_bps'] for r in rows]).T
    axes[0].errorbar(x,ys+(j-.5)*.24,xerr=[x-bounds[0],bounds[1]-x],color=color,fmt='o',ms=5,capsize=3,label=name)
for j,(name,color) in enumerate(zip(['Ridge','Градиентный бустинг'],colors)):
    rows=[report['historical'][k]['incremental_mae'][j] for k in order]
    x=np.array([r['daily_mae_gain_bps'] for r in rows]);bounds=np.array([r['ci_95_bps'] for r in rows]).T
    axes[1].errorbar(x,ys+(j-.5)*.24,xerr=[x-bounds[0],bounds[1]-x],color=color,fmt='o',ms=5,capsize=3,label=name)
for ax in axes:
    ax.axvline(0,color='#777777',lw=.8)
    ax.set_yticks(ys,order)
    ax.invert_yaxis()
    ax.spines[['top','right']].set_visible(False)
    ax.set_ylim(2.6,-.6)
    ax.grid(axis='x',alpha=.18)
    ax.legend(loc='lower left',bbox_to_anchor=(0,1.005),frameon=False,fontsize=9)
axes[0].set_xlabel('Контраст доходности, б.п.')
axes[1].set_xlabel('Снижение ошибки MAE от OI, б.п.')
fig.suptitle('Пять минут после публикации OI · январь–октябрь 2026',x=.05,ha='left',fontweight='bold',fontsize=15)
fig.tight_layout(rect=(0,0,1,.95))
fig.savefig(root/'NG_5m_OI_conditional_check.png',dpi=180)
