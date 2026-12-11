"""Granger-type lag diagnostics on exact 5-minute changes; not trading models."""
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests

OUT=Path(__file__).resolve().parents[1]/"level_analysis"

def main():
    rows=[];coefficients=[]
    for ticker in ["NG","BR","NR"]:
        d=pd.read_parquet(OUT/f"data/{ticker}_panel.parquet")
        d=d[d.publication_verified].copy().set_index("snapshot").sort_index()
        d["price5"]=10000*np.log(d.p0/d["p-5"])
        for feature in ["fiz_people","yur_contracts"]:
            pair=d[["price5",f"change_{feature}","week","secid"]].rename(columns={f"change_{feature}":"oi5"})
            for lag in [1,2,3]:
                earlier=pair.reindex(pair.index-pd.Timedelta(minutes=5*lag))
                same=earlier.secid.to_numpy()==pair.secid.to_numpy()
                for col in ["price5","oi5"]:pair[f"{col}_lag{lag}"]=np.where(same,earlier[col].to_numpy(),np.nan)
            pair=pair.dropna()
            controls=["price5_lag1","price5_lag2","price5_lag3","oi5_lag1","oi5_lag2","oi5_lag3"]
            x=pair[controls];x=(x-x.mean())/x.std().replace(0,1)
            hour=pair.index.hour+pair.index.minute/60
            x=x.assign(hour_sin=np.sin(hour/24*2*np.pi),hour_cos=np.cos(hour/24*2*np.pi))
            for target,causes in [("oi5",["price5_lag1","price5_lag2","price5_lag3"]),("price5",["oi5_lag1","oi5_lag2","oi5_lag3"])]:
                y=pair[target];y=(y-y.mean())/y.std()
                fit=sm.OLS(y,sm.add_constant(x)).fit(cov_type="cluster",cov_kwds={"groups":pair.week})
                restriction=np.zeros((3,len(fit.params)))
                for i,c in enumerate(causes):restriction[i,list(fit.params.index).index(c)]=1
                test=fit.wald_test(restriction,scalar=True)
                reduced=sm.OLS(y,sm.add_constant(x.drop(columns=causes))).fit()
                rows.append({"ticker":ticker,"feature":feature,"direction":"past_price_to_oi_change" if target=="oi5" else "past_oi_to_price_change", "n":len(pair),"weeks":pair.week.nunique(),"r_squared":fit.rsquared,"baseline_r_squared":reduced.rsquared,"incremental_r_squared":fit.rsquared-reduced.rsquared,"joint_p":float(test.pvalue)})
                for c in causes:
                    ci=fit.conf_int().loc[c]
                    coefficients.append({"ticker":ticker,"feature":feature,"target":target,"lag":c,"coefficient_std":fit.params[c],"ci_low":ci.iloc[0],"ci_high":ci.iloc[1],"p_week_cluster":fit.pvalues[c]})
        print("direction diagnostics",ticker,flush=True)
    r=pd.DataFrame(rows);r["bh_q"]=multipletests(r.joint_p,method="fdr_bh")[1]
    r.to_csv(OUT/"results/direction_tests.csv",index=False)
    pd.DataFrame(coefficients).to_csv(OUT/"results/direction_coefficients.csv",index=False)

if __name__=="__main__":main()
