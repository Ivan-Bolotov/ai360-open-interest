from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT=Path(__file__).resolve().parents[1]/"level_analysis";R=OUT/"results"
NAMES={"fiz_people":"Число физлиц L/S","yur_people":"Число юрлиц L/S","fiz_contracts":"Контракты физлиц L/S","yur_contracts":"Контракты юрлиц L/S"}
COLORS={"fiz_people":"#bd5264","yur_contracts":"#138b83"}
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.spines.top":False,"axes.spines.right":False})

def save(fig,name):fig.tight_layout();fig.savefig(OUT/f"figures/{name}.png",dpi=180,bbox_inches="tight");plt.close(fig)

def main():
    allc=pd.read_csv(R/"correlations.csv")
    c=allc[allc.scope.eq("verified_2025_26")&allc["transform"].eq("raw")]
    w=c[c.frequency.eq("week")];daily=c[c.frequency.eq("day")]
    ng=w[w.ticker.eq("NG")]
    fig,ax=plt.subplots(figsize=(7.2,3.8))
    for f in COLORS:
        p=ng[ng.feature.eq(f)].sort_values("period");t=pd.to_datetime(p.period.str.split("/").str[0])
        ax.plot(t,p.pearson_price15,".-",lw=1,label=NAMES[f],color=COLORS[f])
    ax.axhline(0,color="gray",lw=.7);ax.set_ylim(-1.02,1.02);ax.set_ylabel("Недельная корреляция с P(t+15)")
    ax.set_title("Газ NG: недельные корреляции");ax.legend(fontsize=8);ax.grid(alpha=.15);fig.autofmt_xdate();save(fig,"weekly_ng")
    fig,axes=plt.subplots(2,1,figsize=(7.2,5.1),sharex=True)
    labels=[]
    for ax,f in zip(axes,COLORS):
        arrays=[];positions=[]
        for j,ticker in enumerate(["NG","BR","NR"]):
            for k,(frame,label) in enumerate([(daily,"день"),(w,"неделя")]):
                p=frame[frame.ticker.eq(ticker)&frame.feature.eq(f)].pearson_price15.dropna()
                arrays.append(p);positions.append(j*3+k)
                if ax is axes[-1]:labels.append(ticker+"\n"+label)
        bp=ax.boxplot(arrays,positions=positions,patch_artist=True,showfliers=False,widths=.65)
        for i,b in enumerate(bp["boxes"]):b.set_facecolor("#a5c5d8" if i%2==0 else "#80c9b5")
        ax.axhline(0,color="gray",lw=.7);ax.set_ylabel("Pearson r");ax.set_title(NAMES[f]);ax.set_ylim(-1,1)
    axes[-1].set_xticks(positions,labels);save(fig,"daily_weekly")
    fig,ax=plt.subplots(figsize=(7.2,3.5));b=pd.read_csv(R/"block_summary.csv");b=b[b.scope.eq("verified_2025_26")&b.block_weeks.eq(4)]
    for i,r in enumerate(b.itertuples()):
        ax.errorbar(r.mean_r,i,xerr=[[r.mean_r-r.mean_ci_low],[r.mean_ci_high-r.mean_r]],fmt="o",color=COLORS[r.feature],capsize=3)
    ax.set_yticks(range(len(b)),[r.ticker+": "+NAMES[r.feature] for r in b.itertuples()]);ax.axvline(0,color="gray",lw=.7)
    ax.set_xlabel("Средняя недельная корреляция и 95% CI");ax.set_title("Блочная оценка: сохраняем зависимость соседних недель");save(fig,"block_intervals")
    fig,ax=plt.subplots(figsize=(7.2,3.8));measures=["pearson_price15","spearman_price15","detrended_time","partial_price0"]
    x=np.arange(4)
    for f in COLORS:
        med=ng[ng.feature.eq(f)][measures].median();ax.plot(x,med,"o-",color=COLORS[f],label=NAMES[f])
    ax.axhline(0,color="gray",lw=.7);ax.set_xticks(x,["Pearson","Spearman","Без линейного\nтренда недели","После учёта\nтекущей цены"])
    ax.set_ylabel("Медиана недельных корреляций");ax.set_title("Сильная совместная динамика и роль текущей цены");ax.legend(fontsize=8);save(fig,"controls_ng")
    lag=pd.read_csv(R/"lead_lag.csv");lag=lag[lag.ticker.eq("NG")]
    fig,axes=plt.subplots(2,1,figsize=(7.2,5.4),sharex=True)
    for ax,f in zip(axes,COLORS):
        p=lag[lag.feature.eq(f)].groupby("lag")[["rho_changes","rho_changes_winsor"]].median()
        ax.plot(p.index,p.rho_changes,"o-",label="Исходные изменения",color=COLORS[f]);ax.plot(p.index,p.rho_changes_winsor,".--",label="Хвосты ограничены 1–99%",color="#3e5970")
        ax.axvline(0,color="gray",lw=.8);ax.axhline(0,color="gray",lw=.7);ax.axvspan(0,60,color="#b8dfca",alpha=.18)
        ax.set_title(NAMES[f]);ax.set_ylabel("Корреляция изменений");ax.legend(fontsize=8)
    axes[-1].set_xlabel("Сдвиг цены, мин: слева прошлое, справа будущее относительно OI");save(fig,"lag_changes")
    h=pd.read_csv(R/"time_scales.csv");h=h[h.ticker.eq("NG")&h.scope.eq("verified_2025_26")&h.horizon.gt(0)]
    fig,axes=plt.subplots(2,1,figsize=(7.2,4.8),sharex=True)
    for f in COLORS:
        p=h[h.feature.eq(f)].groupby("horizon")[["rho_price","rho_return"]].median()
        axes[0].plot(p.index,p.rho_price,"o-",label=NAMES[f],color=COLORS[f]);axes[1].plot(p.index,p.rho_return,"o-",color=COLORS[f])
    axes[0].set_ylabel("Корреляция с P(t+h)");axes[0].legend(fontsize=8);axes[1].set_ylabel("Корреляция с r(t,t+h)");axes[1].set_xlabel("Горизонт h, мин")
    for ax in axes:ax.axhline(0,color="gray",lw=.7);ax.set_xscale("log");ax.set_xticks([15,30,60,120,600],[15,30,60,120,600])
    fig.suptitle("NG: изменение горизонта 15 минут — 10 часов");save(fig,"horizons")
    d=pd.read_parquet(OUT/"data/NG_panel.parquet");fig,axes=plt.subplots(2,1,figsize=(7.2,5.4))
    for ax,week in zip(axes,["2025-07-21/2025-07-27","2026-04-13/2026-04-19"]):
        p=d[d.week.eq(week)].dropna(subset=["p15","log_fiz_people","log_yur_contracts"])
        for col,sign,label,color in [("p15",1,"Цена через 15 мин","#253e51"),("log_fiz_people",-1,"−log(L/S) физлиц",COLORS["fiz_people"]),("log_yur_contracts",1,"log(L/S) контрактов юрлиц",COLORS["yur_contracts"])]:
            value=p[col];z=(value-value.mean())/value.std();ax.plot(np.arange(len(p)),sign*z,label=label,color=color,lw=1)
        ax.set_title(week);ax.set_ylabel("z-score внутри недели");ax.set_xlabel("Номер наблюдения; разрывы торгов сжаты");ax.legend(fontsize=7,loc="lower left")
    save(fig,"week_examples")
    historic=allc[allc.scope.eq("historical_quarter_weeks")&allc.frequency.eq("week")&allc["transform"].eq("raw")]
    if len(historic):
        fig,axes=plt.subplots(2,1,figsize=(7.2,5.0))
        for ax,f in zip(axes,COLORS):
            own=historic[historic.feature.eq(f)].copy();own["year"]=pd.to_datetime(own.period.str.split("/").str[0]).dt.year;own["month"]=pd.to_datetime(own.period.str.split("/").str[0]).dt.month
            matrix=own.pivot(index="year",columns="month",values="pearson_price15").reindex(index=range(2020,2025),columns=[2,5,8,11]);n=own.pivot(index="year",columns="month",values="n").reindex_like(matrix)
            ax.imshow(matrix,cmap="RdBu_r",vmin=-1,vmax=1,aspect="auto");ax.set_yticks(range(5),range(2020,2025));ax.set_xticks(range(4),["Февраль","Май","Август","Ноябрь"]);ax.set_title(NAMES[f])
            for i in range(5):
                for j in range(4):
                    if pd.notna(matrix.iloc[i,j]):ax.text(j,i,f"{matrix.iloc[i,j]:.2f}; n={int(n.iloc[i,j])}",ha="center",va="center",fontsize=8,color="white" if abs(matrix.iloc[i,j])>.65 else "black")
        save(fig,"historical_quarters")

if __name__=="__main__":main()
