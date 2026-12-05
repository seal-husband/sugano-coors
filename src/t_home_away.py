"""ホーム-アウェイ防御率差(-0.46)を、他の全投手の同じ split と比較して評価する。
これも『半分の標本を2つに割って比較する』という、今まで何度もやった検定と構造的に同じ。"""
import sys
sys.stdout.reconfigure(encoding="utf-8")
import pandas as pd, numpy as np
from scipy import stats
pd.set_option("display.width", 240)
SUG=608372
AB={"single","double","triple","home_run","strikeout","strikeout_double_play","field_out","force_out",
    "grounded_into_double_play","double_play","triple_play","fielders_choice","fielders_choice_out","field_error","other_out"}

def load(p,yr):
    d=pd.read_parquet(p); d=d[d["game_type"]=="R"].copy(); d["year"]=yr
    d["home_pitch"]=np.where(d["inning_topbot"]=="Top", d["home_team"], d["away_team"])
    d["is_home"]=(d["home_pitch"]==d["home_team"])  # 投手のチームがホームか
    return d
raw=pd.concat([load("../data/statcast_2025.parquet",2025),
               load("../data/statcast_2026.parquet",2026)], ignore_index=True)

pa=raw[raw["events"].notna()&(raw["events"]!="")].copy()
pa["is_ab"]=pa["events"].isin(AB)
pa["earned_proxy"]=pa["events"].isin(["single","double","triple","home_run","walk","intent_walk","hit_by_pitch"]).astype(float)
pa["xw"]=pa["estimated_woba_using_speedangle"]
pa["woba_num"]=pa["woba_value"]; pa["den"]=pa["woba_denom"]

g=pa.groupby(["pitcher","year","is_home"]).agg(
    PA=("events","size"),
    woba_num=("woba_num","sum"), den=("den","sum"),
    xw=("xw","mean"), xw_n=("xw","size")
).reset_index()
w=g.pivot_table(index=["pitcher","year"], columns="is_home", values=["PA","woba_num","den","xw"])
w.columns=[f"{a}|{'H' if b else 'A'}" for a,b in w.columns]
w=w.dropna(); w=w[(w["PA|H"]>=150)&(w["PA|A"]>=150)]
w["wOBA_H"]=w["woba_num|H"]/w["den|H"]; w["wOBA_A"]=w["woba_num|A"]/w["den|A"]
w["gap"]=w["wOBA_A"]-w["wOBA_H"]      # 正=ホームの方が良い(菅野のERAパターンと同じ向き)
w["xgap"]=w["xw|A"]-w["xw|H"]

print(f"対象 投手シーズン: {len(w)}  (150PA以上/両方)")
print(f"\nリーグ全体の分布: ホーム-アウェイ wOBA差(A-H)  平均={w['gap'].mean():+.4f}  SD={w['gap'].std():.4f}")
print(f"                  期待値ベース(xwOBA)          平均={w['xgap'].mean():+.4f}  SD={w['xgap'].std():.4f}")

sg=w[w.index.get_level_values("pitcher")==SUG]
print("\n菅野:"); print(sg[["PA|H","PA|A","wOBA_H","wOBA_A","gap","xw|H","xw|A","xgap"]].round(4).to_string())
for yr in [2025,2026]:
    if (SUG,yr) not in w.index: continue
    v=w.loc[(SUG,yr),"gap"]; xv=w.loc[(SUG,yr),"xgap"]
    print(f"  {yr}: wOBA差 百分位 {100*(w['gap']<v).mean():.1f}%  /  xwOBA差 百分位 {100*(w['xgap']<xv).mean():.1f}%")

# 分割半信頼性(同じ選手内で2025→2026の再現性)
both=w.reset_index().pivot_table(index="pitcher", columns="year", values=["gap","xgap"])
both.columns=[f"{a}_{b}" for a,b in both.columns]; both=both.dropna()
r1=stats.pearsonr(both["gap_2025"],both["gap_2026"])
r2=stats.pearsonr(both["xgap_2025"],both["xgap_2026"])
print(f"\n年またぎ再現性(2025年の値→2026年の値, n={len(both)}投手):")
print(f"  wOBA差:  r={r1[0]:+.3f}  p={r1[1]:.3f}")
print(f"  xwOBA差: r={r2[0]:+.3f}  p={r2[1]:.3f}")

# 二項誤差だけで説明できるSDとの比較(ERA相当なのでwOBAで代用)
p_bar=pa["woba_num"].sum()/pa["den"].sum()
typical_n=w[["den|H","den|A"]].median()
err_sd=np.sqrt((p_bar*(1-p_bar))*(1/typical_n["den|H"]+1/typical_n["den|A"]))  # 大雑把な近似ではなくwOBA分散で
v=pa.loc[pa["den"]>0,"woba_num"].var()
err_sd2=np.sqrt(v*(1/typical_n["den|H"]+1/typical_n["den|A"]))
print(f"\n中央値の標本サイズ(H={typical_n['den|H']:.0f}, A={typical_n['den|A']:.0f})でのサンプリング誤差SD(近似) = {err_sd2:.4f}")
print(f"実測の投手間SD = {w['gap'].std():.4f}  →  比 = {w['gap'].std()/err_sd2:.2f}倍")

print(f"\n菅野の観測gap = {sg['gap'].mean():+.4f}  (誤差SDの {sg['gap'].mean().mean()/err_sd2:.2f}倍相当)")
w.to_csv("../output/home_away_gap.csv")
