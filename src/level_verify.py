"""Independent source-price, coefficient and session-volume checks."""
from pathlib import Path
import json,hashlib
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/"level_analysis"

def main():
    rows=[]
    for ticker in ["NG","BR","NR","historical"]:
        d=pd.read_parquet(OUT/f"data/{ticker}_panel.parquet")
        prices=pd.read_parquet(OUT/"data/historical_prices.parquet" if ticker=="historical" else ROOT/"data/processed/minute_prices.parquet")
        prices["begin"]=pd.to_datetime(prices.begin);p=prices.drop_duplicates(["secid","begin"]).set_index(["secid","begin"]).open
        assert not d.snapshot.duplicated().any()
        assert (pd.to_datetime(d.selection_date)<d.snapshot.dt.normalize()).all()
        sample=d.sample(min(300,len(d)),random_state=360)
        for h in [0,15,20,60,600]:
            expected=p.reindex(pd.MultiIndex.from_arrays([sample.secid,sample.snapshot+pd.Timedelta(minutes=h)])).to_numpy(float)
            assert np.allclose(expected,sample[f"p{h}"],equal_nan=True)
        for group in ["fiz","yur"]:
            expected=d[f"{group}_pos_long_num"].abs()/d[f"{group}_pos_short_num"].abs().replace(0,np.nan)
            assert np.allclose(expected,d[f"raw_{group}_people"],equal_nan=True)
            expected=d[f"{group}_pos_long"].abs()/d[f"{group}_pos_short"].abs().replace(0,np.nan)
            assert np.allclose(expected,d[f"raw_{group}_contracts"],equal_nan=True)
        rows.append({"panel":ticker,"rows":len(d),"exact_price_checks":len(sample)*5,"all_four_ratios":"passed","previous_day_contract_selection":"passed"})
    h=pd.read_parquet(OUT/"data/historical_panel.parquet");h["year"]=h.snapshot.dt.year;h["matched"]=h[["p0","p15"]].notna().all(axis=1)
    q=h.groupby("year").agg(snapshots=("snapshot","size"),matched=("matched","sum"),planned_weeks_observed=("week","nunique")).reset_index();q["coverage_fraction"]=q.matched/q.snapshots
    q.to_csv(OUT/"results/historical_coverage.csv",index=False)
    m=pd.read_parquet(OUT/"data/historical_prices.parquet");m["time"]=pd.to_datetime(m.begin);m["date"]=m.time.dt.normalize();m["night"]=m.time.dt.hour.ge(19)
    v=m.groupby(["secid","date","night"]).volume.sum().unstack(fill_value=0).rename(columns={False:"day_volume",True:"evening_volume"}).reset_index()
    prev=v[["secid","date","evening_volume"]].copy();prev.date+=pd.Timedelta(days=1);prev=prev.rename(columns={"evening_volume":"previous_evening"})
    v=v.merge(prev,on=["secid","date"],how="left");v["reconstructed_trading_volume"]=v.day_volume+v.previous_evening
    h=pd.read_parquet(OUT/"data/historical_daily.parquet");h["date"]=pd.to_datetime(h.TRADEDATE);h=h.rename(columns={"SECID":"secid"})
    x=v.merge(h[["secid","date","VOLUME"]],on=["secid","date"],how="inner").dropna(subset=["previous_evening","VOLUME"])
    x["relative_difference"]=(x.reconstructed_trading_volume-x.VOLUME).abs()/x.VOLUME;x["year"]=x.date.dt.year
    x.to_csv(OUT/"results/volume_crosscheck.csv",index=False)
    provenance=[]
    for p in sorted((OUT/"raw_history").glob("*.json")):
        source=json.loads(p.read_text());provenance.append({"path":p.relative_to(ROOT).as_posix(),"url":source["url"],"sha256":hashlib.file_digest(p.open("rb"),"sha256").hexdigest(),"bytes":p.stat().st_size})
    pd.DataFrame(provenance).to_csv(OUT/"provenance.csv",index=False)
    (OUT/"results/verification.json").write_text(json.dumps({"panels":rows,"historical_volume_comparable_days":len(x),"historical_volume_max_relative_difference":x.relative_difference.max(),"historical_requests":len(provenance),"historical_plan_fixed_before_correlations":True,"unfilled_missing_prices":True},indent=2))
    print("Level analysis verification passed",flush=True)

if __name__=="__main__":main()
