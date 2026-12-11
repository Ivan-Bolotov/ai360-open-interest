from pathlib import Path
import numpy as np
import pandas as pd

OUT=Path(__file__).resolve().parents[1]/"level_analysis"

def main():
    rows=[]
    for ticker in ["NG","BR","NR"]:
        d=pd.read_parquet(OUT/f"data/{ticker}_panel.parquet");d=d[d.publication_verified]
        for grid in [5,15,30,60]:
            sample=d[(d.snapshot.dt.hour*60+d.snapshot.dt.minute)%grid==0]
            for week,g in sample.groupby("week"):
                for feature in ["fiz_people","yur_contracts"]:
                    v=g[[f"raw_{feature}","p15"]].dropna()
                    if len(v)<30 or v.iloc[:,0].nunique()<5:continue
                    rows.append({"ticker":ticker,"feature":feature,"week":week,"grid_minutes":grid,"n":len(v),"rho":v.iloc[:,0].corr(v.p15)})
    pd.DataFrame(rows).to_csv(OUT/"results/grid_sensitivity.csv",index=False)

if __name__=="__main__":main()
