"""FanGraphsが403でブロックされるため、公表されているSIERAの公式(Matt Swartz, 2010)を
Statcastの生データから自前で再現し、ERAとの乖離をランキングする。
SIERA = 6.145 - 16.986*(K/PA) + 11.434*(BB/PA) - 1.858*((GB-FB-PU)/PA)
        + 7.653*(K/PA)^2 - 6.664*((GB-FB-PU)/PA)^2
        + 10.130*(K/PA)*((GB-FB-PU)/PA) - 5.195*(BB/PA)*((GB-FB-PU)/PA)"""
import sys
sys.stdout.reconfigure(encoding="utf-8")
import pandas as pd, numpy as np
pd.set_option("display.width", 240)
SUG=608372

def load(p,yr):
    d=pd.read_parquet(p); d=d[d["game_type"]=="R"].copy(); d["year"]=yr
    return d
raw=pd.concat([load("../data/statcast_2025.parquet",2025),
               load("../data/statcast_2026.parquet",2026)], ignore_index=True)
pa=raw[raw.events.notna()&(raw.events!="")].copy()
pa["is_k"]=pa.events.isin(["strikeout","strikeout_double_play"])
pa["is_bb"]=pa.events.isin(["walk","intent_walk"])
pa["is_gb"]=pa.bb_type.eq("ground_ball")
pa["is_fb"]=pa.bb_type.eq("fly_ball")
pa["is_pu"]=pa.bb_type.eq("popup")

g = pa.groupby(["pitcher","year"]).agg(
    name=("player_name","first"), PA=("events","size"),
    K=("is_k","sum"), BB=("is_bb","sum"), GB=("is_gb","sum"), FB=("is_fb","sum"), PU=("is_pu","sum"))
g = g[g.PA>=150].copy()
g["kpa"]=g.K/g.PA; g["bbpa"]=g.BB/g.PA; g["net"]=(g.GB-g.FB-g.PU)/g.PA
g["SIERA"] = (6.145 - 16.986*g.kpa + 11.434*g.bbpa - 1.858*g.net
              + 7.653*g.kpa**2 - 6.664*g.net**2
              + 10.130*g.kpa*g.net - 5.195*g.bbpa*g.net)

era_panel = pd.read_parquet("../data/era_xera_panel.parquet")
era_panel = era_panel[era_panel.year.isin([2025,2026])][["player_id","year","era","xera","pa"]]
g = g.reset_index().merge(era_panel, left_on=["pitcher","year"], right_on=["player_id","year"], how="inner")
g["gap"] = g.era - g.SIERA   # 負=ERAがSIERAより良い(菅野型)
g = g[g.pa>=150]
print(f"対象: {len(g)}投手シーズン(2025-2026、150PA以上)")

sug = g[g.pitcher==SUG]
print("\n検算(菅野、FanGraphs公表値: SIERA=4.87との比較):")
print(sug[["year","PA","era","SIERA","gap","kpa","bbpa","net"]].round(3).to_string(index=False))

print("\n"+"="*90); print("(A) ERAがSIERAを最も上回る(悪い)投手トップ15"); print("="*90)
print(g.sort_values("gap", ascending=False).head(15)[["year","name","PA","era","SIERA","gap"]].round(2).to_string(index=False))

print("\n"+"="*90); print("(B) ERAがSIERAを最も下回る(良い、菅野型)投手トップ25"); print("="*90)
top=g.sort_values("gap").head(25)
print(top[["year","name","PA","era","SIERA","gap"]].round(2).to_string(index=False))

print("\n"+"="*90); print("(C) 菅野の順位(2026年)"); print("="*90)
d26=g[g.year==2026].sort_values("gap").reset_index(drop=True)
rank=d26[d26.pitcher==SUG].index[0]+1
print(f"2026年 {len(d26)}投手中 {rank}位")
print(d26.iloc[max(0,rank-4):rank+3][["name","era","SIERA","gap"]].round(2).to_string(index=False))

print(f"\nリーグ全体のgap平均: {g.gap.mean():+.3f}  SD: {g.gap.std():.3f}")
