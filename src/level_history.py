"""Predeclared quarterly NG weeks from 2020–2024; no result-driven date choice."""
from pathlib import Path
import json
import pandas as pd
import download as dl

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"level_analysis"
for n in ["data","results","figures","raw_history"]:(OUT/n).mkdir(parents=True,exist_ok=True)
dl.RAW=OUT/"raw_history"

def history(secid,start,end):
    f=dl.table(f"/history/engines/futures/markets/forts/securities/{secid}.json",{"from":start,"till":end},"history",100)
    return f

def oi(start,end):
    return dl.table("/analyticalproducts/futoi/securities/NG.json",{"from":start,"till":end},"futoi",1000)

def main():
    plan=[]
    for year in range(2020,2025):
        for month in [2,5,8,11]:
            start=pd.Timestamp(year=year,month=month,day=1)
            start+=pd.Timedelta(days=(-start.weekday())%7)
            candidates=[]
            for k in range(3):
                contract=start+pd.DateOffset(months=k)
                candidates.append(f"NG{dl.MONTH_CODES[contract.month-1]}{contract.year%10}")
            plan.append({"start":str(start.date()),"end":str((start+pd.Timedelta(days=4)).date()),"candidates":candidates})
    (OUT/"historical_sampling_plan.json").write_text(json.dumps({"rule":"First Monday–Friday of February/May/August/November in each year 2020–2024; declared before correlations; exact observed prices only", "weeks":plan},indent=2))
    if (OUT/"data/historical_oi.parquet").exists() and (OUT/"data/historical_prices.parquet").exists():return
    tasks=[(s,(pd.Timestamp(p["start"])-pd.Timedelta(days=15)).strftime("%Y-%m-%d"),p["end"]) for p in plan for s in p["candidates"]]
    hist=pd.concat(dl.parallel(tasks,history,"historical daily selection"),ignore_index=True)
    hist=hist.drop_duplicates(["TRADEDATE","SECID"])
    hist.to_parquet(OUT/"data/historical_daily.parquet",index=False)
    choices=[]
    for p in plan:
        own=hist[hist.SECID.isin(p["candidates"])].copy()
        own["day"]=pd.to_datetime(own.TRADEDATE)
        for day in pd.date_range(p["start"],p["end"],freq="D"):
            before=own[own.day<day]
            if before.empty:continue
            previous=before.day.max();part=before[before.day.eq(previous)&before.VOLUME.gt(0)]
            if part.empty:continue
            chosen=part.sort_values(["VOLUME","SECID"],ascending=[False,True]).iloc[0]
            choices.append({"ticker":"NG","date":str(day.date()),"secid":chosen.SECID,"selection_date":str(previous.date()),"planned_week":p["start"]})
    schedule=pd.DataFrame(choices);schedule.to_csv(OUT/"data/historical_schedule.csv",index=False)
    ois=dl.parallel([("NG",str(day.date())) for p in plan for day in pd.date_range(p["start"],p["end"])],dl.futoi_day,"historical OI by day")
    pd.concat(ois,ignore_index=True).drop_duplicates().to_parquet(OUT/"data/historical_oi.parquet",index=False)
    tasks=[]
    for p in plan:
        part=schedule[schedule.date.between(p["start"],p["end"])]
        for secid,g in part.groupby("secid"):tasks.append((secid,g.date.min(),g.date.max()))
    frames=dl.parallel(tasks,dl.candles_for_contract,"historical minute prices")
    prices=pd.concat(frames,ignore_index=True).drop_duplicates(["secid","begin"])
    prices.to_parquet(OUT/"data/historical_prices.parquet",index=False)
    print("historical panel ready",len(prices),"minute bars",flush=True)

if __name__=="__main__":main()
