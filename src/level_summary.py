from pathlib import Path
import json
import pandas as pd

OUT=Path(__file__).resolve().parents[1]/"level_analysis"

def main():
    c=pd.read_csv(OUT/"results/correlations.csv")
    w=c[c.frequency.eq("week")&c["transform"].eq("raw")&c.feature.isin(["fiz_people","yur_contracts"])]
    rows=[]
    for keys,g in w.groupby(["ticker","scope","feature"]):
        ticker,scope,feature=keys;direction=-1 if feature=="fiz_people" else 1
        no_roll=g[g.contracts.eq(1)]
        rows.append({"ticker":ticker,"scope":scope,"feature":feature,"weeks":len(g),"median_r":g.pearson_price15.median(),"mean_r":g.pearson_price15.mean(),
                     "expected_sign_weeks":int((g.pearson_price15*direction>0).sum()),"abs_r_ge_07":int(g.pearson_price15.abs().ge(.7).sum()),
                     "without_roll_weeks":len(no_roll),"without_roll_median_r":no_roll.pearson_price15.median()})
    blocks=pd.read_csv(OUT/"results/block_summary.csv");b=blocks[blocks.scope.eq("verified_2025_26")]
    separated=((b.mean_ci_low>0)|(b.mean_ci_high<0)).all()
    output={"date":"2026-11-19","primary_task":"Within-day/week correlation of raw L/S ratios with same-contract price at snapshot+15 minutes",
            "correlation_price_level_is_not_future_return_correlation":True,"descriptive_only":True,"scope_summaries":rows,
            "all_primary_mean_intervals_exclude_zero_for_blocks_2_4_8":bool(separated),"primary_family_size":6,
            "historical_sample":"20 fixed quarterly weeks; exact-pair coverage and available correlations reported separately",
            "btc_moex_tested":False,"actual_trading_model_built_in_this_stage":False}
    (OUT/"results/summary.json").write_text(json.dumps(output,ensure_ascii=False,indent=2))

if __name__=="__main__":main()
