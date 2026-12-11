"""Descriptive open interest study: L/S ratios, price levels and time structure."""
from pathlib import Path
import json,warnings
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests
from statsmodels.tsa.stattools import adfuller,kpss,coint

ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/"level_analysis"
FEATURES=["fiz_people","yur_people","fiz_contracts","yur_contracts"]
PRIMARY={"fiz_people":-1,"yur_contracts":1}
HORIZONS=[0,15,20,30,60,120,600]
LAGS=[-60,-30,-15,-10,-5,0,5,10,15,30,60]
for n in ["data","results","figures"]:(OUT/n).mkdir(parents=True,exist_ok=True)

def corr(a,b):
    a=np.asarray(a,float);b=np.asarray(b,float)
    if len(a)<3 or np.std(a)<1e-12 or np.std(b)<1e-12:return np.nan
    return float(np.corrcoef(a,b)[0,1])

def residual(y,x):
    x=np.asarray(x,float)
    if x.ndim==1:x=x[:,None]
    x=(x-x.mean(0))/np.maximum(x.std(0),1e-12)
    x=np.c_[np.ones(len(x)),x]
    return y-x@np.linalg.lstsq(x,y,rcond=None)[0]

def make_panel(ticker,raw,prices,schedule,historical=False):
    raw=raw.copy();raw.clgroup=raw.clgroup.str.lower()
    raw["snapshot"]=pd.to_datetime(raw.tradedate+" "+raw.tradetime).dt.floor("min")
    raw["published"]=pd.to_datetime(raw.systime)
    keys=["sess_id","seqnum"]
    raw=raw.drop_duplicates()
    assert not raw.duplicated(keys+["clgroup"]).any()
    values=["pos","pos_long","pos_short","pos_long_num","pos_short_num"]
    d=raw.pivot(index=keys,columns="clgroup",values=values)
    d.columns=[f"{group}_{value}" for value,group in d.columns]
    d=d.join(raw.groupby(keys)[["snapshot","published"]].max()).dropna().reset_index()
    all_rows=len(d);oi=d.fiz_pos_long+d.yur_pos_long
    balance=(d.fiz_pos+d.yur_pos).abs()/oi.clip(lower=1)
    d=d[balance.le(.005)].copy()
    d=d.sort_values(["snapshot","published","seqnum"]).drop_duplicates("snapshot",keep="last")
    d["date"]=d.snapshot.dt.strftime("%Y-%m-%d");d["week"]=d.snapshot.dt.to_period("W-SUN").astype(str)
    d["publication_verified"]=(d.published-d.snapshot).dt.total_seconds().between(0,60)
    d=d.merge(schedule[schedule.ticker.eq(ticker)],on="date",how="inner",suffixes=("","_schedule"))
    d=d.sort_values("snapshot").reset_index(drop=True);d["ticker"]=ticker;d["historical_sample"]=historical
    prices=prices.copy();prices["begin"]=pd.to_datetime(prices.begin)
    px=prices.drop_duplicates(["secid","begin"]).set_index(["secid","begin"]).open
    def at(minutes):return px.reindex(pd.MultiIndex.from_arrays([d.secid,d.snapshot+pd.Timedelta(minutes=minutes)])).to_numpy(float)
    for h in sorted(set(HORIZONS+LAGS+[h-5 for h in LAGS])):d[f"p{h}"]=at(h)
    for h in HORIZONS:
        d[f"r{h}"]=np.log(d[f"p{h}"]/d.p0)*10000
    d["past15"]=np.log(d.p0/d["p-15"])*10000
    for f in FEATURES:
        group,kind=f.split("_")
        a,b=("pos_long_num","pos_short_num") if kind=="people" else ("pos_long","pos_short")
        long=d[f"{group}_{a}"].abs();short=d[f"{group}_{b}"].abs()
        d[f"raw_{f}"]=long/short.where(short.gt(0))
        d[f"log_{f}"]=np.log(d[f"raw_{f}"].where(d[f"raw_{f}"].gt(0)))
        d[f"net_{f}"]=(long-short)/(long+short).where((long+short).gt(0))
        s=pd.Series(d[f"log_{f}"].to_numpy(),index=d.snapshot)
        d[f"change_{f}"]=s.to_numpy()-s.reindex(pd.DatetimeIndex(d.snapshot-pd.Timedelta(minutes=5))).to_numpy()
    d=d.replace([np.inf,-np.inf],np.nan)
    quality={"ticker":ticker,"historical_sample":historical,"raw_snapshots":all_rows,"scheduled_snapshots":len(d),
             "snapshot_start":str(d.snapshot.min()),"snapshot_end":str(d.snapshot.max()),
             "verified_publication_snapshots":int(d.publication_verified.sum()),"p0_available":int(d.p0.notna().sum()),"p15_available":int(d.p15.notna().sum()),
             "p0_and_p15_available":int(d[["p0","p15"]].notna().all(axis=1).sum()),
             "zero_short_people_fiz":int(d.fiz_pos_short_num.eq(0).sum()),"zero_short_people_yur":int(d.yur_pos_short_num.eq(0).sum())}
    return d,quality

def correlations(d,scope):
    rows=[]
    for frequency,key,transforms in [("week","week",["raw","log","net"]),("day","date",["raw"])]:
        for period,g in d.groupby(key):
            for f in FEATURES:
                for transform in transforms:
                    col=f"{transform}_{f}";v=g[[col,"p0","p15","r15","snapshot"]].dropna()
                    if len(v)<30 or v[col].nunique()<5:continue
                    x=v[col].to_numpy();y=v.p15.to_numpy();p0=v.p0.to_numpy()
                    time=(v.snapshot-v.snapshot.min()).dt.total_seconds().to_numpy()
                    rows.append({"ticker":d.ticker.iloc[0],"scope":scope,"frequency":frequency,"period":period,"feature":f,"transform":transform,
                                 "n":len(v),"contracts":g.secid.nunique(),"pearson_price15":corr(x,y),"spearman_price15":stats.spearmanr(x,y).statistic,
                                 "pearson_return15":corr(x,v.r15),"partial_price0":corr(residual(x,p0),residual(y,p0)),
                                 "detrended_time":corr(residual(x,time),residual(y,time))})
    return rows

def block_summary(table):
    rng=np.random.default_rng(360);rows=[]
    for (ticker,scope,feature),g in table[table.frequency.eq("week")&table["transform"].eq("raw")&table.feature.isin(PRIMARY)].groupby(["ticker","scope","feature"]):
        if scope=="historical_quarter_weeks":continue
        values=g.sort_values("period").pearson_price15.to_numpy();n=len(values)
        for block in [2,4,8]:
            start=rng.integers(0,n,size=(3999,int(np.ceil(n/block))))
            indices=((start[:,:,None]+np.arange(block))%n).reshape(3999,-1)[:,:n]
            boot=values[indices];bmean=boot.mean(1);bmedian=np.median(boot,axis=1)
            sign=PRIMARY[feature];signed=(values*sign>0).mean();bsign=(boot*sign>0).mean(1)
            p=(1+np.sum(np.abs(bmean-values.mean())>=abs(values.mean())))/4000
            rows.append({"ticker":ticker,"scope":scope,"feature":feature,"block_weeks":block,"weeks":n,
                         "mean_r":values.mean(),"mean_ci_low":np.quantile(bmean,.025),"mean_ci_high":np.quantile(bmean,.975),
                         "median_r":np.median(values),"median_ci_low":np.quantile(bmedian,.025),"median_ci_high":np.quantile(bmedian,.975),
                         "expected_sign_fraction":signed,"sign_ci_low":np.quantile(bsign,.025),"sign_ci_high":np.quantile(bsign,.975),
                         "abs_r_ge_07":int((np.abs(values)>=.7).sum()),"centered_block_p":p})
    out=pd.DataFrame(rows)
    out["bh_q"]=out.groupby(["scope","block_weeks"]).centered_block_p.transform(lambda p:multipletests(p,method="fdr_bh")[1])
    return out

def time_scales(d,scope):
    rows=[]
    for week,g in d.groupby("week"):
        for f in PRIMARY:
            for h in HORIZONS:
                v=g[[f"raw_{f}",f"p{h}",f"r{h}"]].dropna()
                if len(v)<30:continue
                rows.append({"ticker":d.ticker.iloc[0],"scope":scope,"week":week,"feature":f,"horizon":h,"n":len(v),
                             "rho_price":corr(v.iloc[:,0],v.iloc[:,1]),"rho_return":corr(v.iloc[:,0],v.iloc[:,2]) if h else np.nan})
    return rows

def lags(d):
    rows=[]
    for f in PRIMARY:
        columns=[f"change_{f}",f"log_{f}"]+[f"p{h}" for h in sorted(set(LAGS+[h-5 for h in LAGS]))]
        common=d.dropna(subset=columns)
        for week,g in common.groupby("week"):
            if len(g)<100:continue
            for lag in LAGS:
                ret=np.log(g[f"p{lag}"]/g[f"p{lag-5}"])*10000
                x=g[f"change_{f}"].to_numpy();y=ret.to_numpy()
                lo,hi=np.quantile(x,[.01,.99]);a,b=np.quantile(y,[.01,.99])
                rows.append({"ticker":d.ticker.iloc[0],"week":week,"feature":f,"lag":lag,"n":len(g),
                             "rho_changes":corr(x,y),"rho_changes_winsor":corr(np.clip(x,lo,hi),np.clip(y,a,b)),
                             "rho_levels":corr(g[f"log_{f}"],g[f"p{lag}"])})
    return rows

def explanatory(d):
    rows=[]
    for week,g in d.groupby("week"):
        v=g[["p0","p15","log_fiz_people","log_yur_contracts","snapshot"]].dropna()
        if len(v)<100:continue
        y=np.log(v.p15.to_numpy());y=y-y.mean();total=np.sum(y*y)
        inputs={"fiz_only":v[["log_fiz_people"]],"yur_only":v[["log_yur_contracts"]],"both_groups":v[["log_fiz_people","log_yur_contracts"]],
                "current_price":np.log(v[["p0"]]),"current_price_and_groups":np.c_[np.log(v.p0),v[["log_fiz_people","log_yur_contracts"]]]}
        for name,x in inputs.items():
            r=residual(y,x)
            rows.append({"ticker":d.ticker.iloc[0],"week":week,"model":name,"n":len(v),"r_squared_in_sample":1-np.sum(r*r)/total})
    return rows

def regime_tests(table,panels):
    summaries=[];weekrows=[]
    for ticker,d in panels.items():
        old=None;gaps={}
        for week,g in d.dropna(subset=["p0"]).groupby("week",sort=True):
            first=g.iloc[0];last=g.iloc[-1]
            gaps[week]=10000*np.log(first.p0/old.p0) if old is not None and first.secid==old.secid else np.nan
            old=last
        own=table[table.ticker.eq(ticker)&table.scope.eq("verified_2025_26")&table.frequency.eq("week")&table["transform"].eq("raw")&table.feature.isin(PRIMARY)].copy()
        own["gap_proxy_bps"]=own.period.map(gaps)
        for f,g in own.groupby("feature"):
            expected=g.pearson_price15*PRIMARY[f]>0;valid=g.gap_proxy_bps.notna()
            good=g.loc[valid&expected,"gap_proxy_bps"].abs();bad=g.loc[valid&~expected,"gap_proxy_bps"].abs()
            p=stats.mannwhitneyu(good,bad,alternative="two-sided").pvalue if len(good)>=3 and len(bad)>=3 else np.nan
            summaries.append({"ticker":ticker,"feature":f,"expected_sign_n":len(good),"opposite_sign_n":len(bad),
                              "gap_expected_median":good.median(),"gap_opposite_median":bad.median(),"mann_whitney_p":p})
        weekrows.append(own)
    out=pd.DataFrame(summaries);mask=out.mann_whitney_p.notna();out.loc[mask,"bh_q"]=multipletests(out.loc[mask,"mann_whitney_p"],method="fdr_bh")[1]
    return out,pd.concat(weekrows,ignore_index=True)

def stationarity(d):
    rows=[]
    for week in ["2026-01-12/2026-01-18","2026-04-13/2026-04-19","2026-07-13/2026-07-19","2026-10-12/2026-10-18"]:
        g=d[d.week.eq(week)].dropna(subset=["p0","log_fiz_people","log_yur_contracts"])
        if g.empty:continue
        secid=g.secid.value_counts().index[0];g=g[g.secid.eq(secid)]
        if len(g)<100:continue
        series={"log_price":np.log(g.p0),"log_fiz_people":g.log_fiz_people,"log_yur_contracts":g.log_yur_contracts}
        eligibility={}
        for name,s in series.items():
            for transform,value in [("level",s),("difference",s.diff().dropna())]:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore");adf=adfuller(value,maxlag=12,autolag="AIC");kp=kpss(value,regression="c",nlags="auto")
                rows.append({"week":week,"secid":secid,"variable":name,"transform":transform,"n":len(value),"adf_p":adf[1],"kpss_p":kp[1]})
                if transform=="level":eligibility[name]=adf[1]>.05 and kp[1]<.05
        for f in PRIMARY:
            eligible=eligibility["log_price"] and eligibility[f"log_{f}"]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore");p=coint(series["log_price"],series[f"log_{f}"],maxlag=12,autolag="aic")[1] if eligible else np.nan
            rows.append({"week":week,"secid":secid,"variable":f,"transform":"engle_granger","n":len(g),"eligible_level_checks":eligible,"adf_p":p})
    return pd.DataFrame(rows)

def main():
    prices=pd.read_parquet(ROOT/"data/processed/minute_prices.parquet");schedule=pd.read_csv(ROOT/"data/processed/contract_schedule.csv")
    qualities=[];records=[];scales=[];lagrows=[];models=[];panels={}
    for ticker in ["NG","BR","NR"]:
        d,q=make_panel(ticker,pd.read_parquet(ROOT/f"data/processed/{ticker}_oi.parquet"),prices,schedule)
        d.to_parquet(OUT/f"data/{ticker}_panel.parquet",index=False,compression="zstd",use_dictionary=False);qualities.append(q)
        for scope,part in [("archive_2025_26",d),("verified_2025_26",d[d.publication_verified])]:
            records.extend(correlations(part,scope));scales.extend(time_scales(part,scope))
        strict=d[d.publication_verified];panels[ticker]=strict;lagrows.extend(lags(strict));models.extend(explanatory(strict))
        print("Level analysis",ticker,len(d),flush=True)
    hp=OUT/"data/historical_prices.parquet"
    if hp.exists():
        h,q=make_panel("NG",pd.read_parquet(OUT/"data/historical_oi.parquet"),pd.read_parquet(hp),pd.read_csv(OUT/"data/historical_schedule.csv"),True)
        h.to_parquet(OUT/"data/historical_panel.parquet",index=False,compression="zstd",use_dictionary=False);qualities.append(q)
        records.extend(correlations(h,"historical_quarter_weeks"));scales.extend(time_scales(h,"historical_quarter_weeks"))
        print("Historical level analysis",len(h),flush=True)
    table=pd.DataFrame(records);table.to_csv(OUT/"results/correlations.csv",index=False)
    block_summary(table).to_csv(OUT/"results/block_summary.csv",index=False)
    pd.DataFrame(scales).to_csv(OUT/"results/time_scales.csv",index=False);pd.DataFrame(lagrows).to_csv(OUT/"results/lead_lag.csv",index=False)
    pd.DataFrame(models).to_csv(OUT/"results/explanatory_ols.csv",index=False)
    a,b=regime_tests(table,panels);a.to_csv(OUT/"results/gap_tests.csv",index=False);b.to_csv(OUT/"results/weekly_regimes.csv",index=False)
    stationarity(panels["NG"]).to_csv(OUT/"results/stationarity.csv",index=False)
    (OUT/"results/quality.json").write_text(json.dumps(qualities,indent=2))
    print("Level analysis complete",flush=True)

if __name__=="__main__":main()
