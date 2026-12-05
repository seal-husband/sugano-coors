"""同じ分割半テストを、本レポートが使っている他の主要統計量にも当てる。
どの主張がノイズに寄りかかっているかを一覧にする。"""
import sys
sys.stdout.reconfigure(encoding="utf-8")
import pandas as pd, numpy as np
from scipy import stats
pd.set_option("display.width", 240)
SUG=608372
AB={"single","double","triple","home_run","strikeout","strikeout_double_play","field_out","force_out",
    "grounded_into_double_play","double_play","triple_play","fielders_choice","fielders_choice_out","field_error","other_out"}
TB={"single":1,"double":2,"triple":3,"home_run":4}

df=pd.read_parquet("../data/statcast_2026.parquet")
df=df[df["game_type"]=="R"].copy()
p=df[df["events"].notna()&(df["events"]!="")].copy()
p["n_on"]=p[["on_1b","on_2b","on_3b"]].notna().sum(axis=1); p["on"]=p["n_on"]>0
p["date"]=pd.to_datetime(p["game_date"]); mid=p["date"].quantile(0.5)
p["half"]=np.where(p["date"]<=mid,"A","B")
p["gap"]=p["woba_value"]-p["estimated_woba_using_speedangle"]
p["is_ab"]=p["events"].isin(AB); p["tb"]=p["events"].map(TB).fillna(0.0)
p["is_k"]=p["events"].isin(["strikeout","strikeout_double_play"])
p["xiso"]=p["estimated_slg_using_speedangle"].fillna(0.0)-p["estimated_ba_using_speedangle"].fillna(0.0)
p["iso"]=p["tb"]-p["events"].isin(TB).astype(float)

def rel(fn, minn, label):
    a=p[p.half=="A"].groupby("pitcher").apply(fn, include_groups=False).dropna()
    b=p[p.half=="B"].groupby("pitcher").apply(fn, include_groups=False).dropna()
    i=a.index.intersection(b.index)
    if len(i)<30: print(f"  {label:<34} 対象不足 (n={len(i)})"); return
    r=stats.pearsonr(a[i],b[i]); sb=2*r[0]/(1+r[0])
    tag = "技能" if sb>0.35 else ("弱い" if sb>0.15 else "ノイズ")
    mark = " ←菅野の主張が依存" if label.startswith(("走者","実wOBA")) else ""
    print(f"  {label:<34} n={len(i):>3}  r={r[0]:+.3f}  SB補正={sb:+.3f}  [{tag}]{mark}")

def f_bb(t):  return t["events"].isin(["walk","intent_walk"]).mean() if len(t)>=60 else np.nan
def f_k(t):   return t["is_k"].mean() if len(t)>=60 else np.nan
def f_gap(t):
    g=t[t["estimated_woba_using_speedangle"].notna()]
    return g["gap"].mean() if len(g)>=60 else np.nan
def f_xiso(t):
    g=t[t.is_ab & (t["estimated_slg_using_speedangle"].notna()|t.is_k)]
    return g["xiso"].mean() if len(g)>=60 else np.nan
def f_dxiso(t):
    g=t[t.is_ab & (t["estimated_slg_using_speedangle"].notna()|t.is_k)]
    o,e=g[g.on],g[~g.on]
    return o["xiso"].mean()-e["xiso"].mean() if (len(o)>=15 and len(e)>=25) else np.nan
def f_diso(t):
    g=t[t.is_ab & (t["estimated_slg_using_speedangle"].notna()|t.is_k)]
    o,e=g[g.on],g[~g.on]
    return o["iso"].mean()-e["iso"].mean() if (len(o)>=15 and len(e)>=25) else np.nan
def f_dwoba(t):
    g=t[t["woba_denom"]>0]; o,e=g[g.on],g[~g.on]
    return (o["woba_value"].mean()-e["woba_value"].mean()) if (len(o)>=15 and len(e)>=25) else np.nan
def f_dgap(t):
    g=t[t["estimated_woba_using_speedangle"].notna()]; o,e=g[g.on],g[~g.on]
    return (o["gap"].mean()-e["gap"].mean()) if (len(o)>=15 and len(e)>=25) else np.nan

print("=== 2026年前半 vs 後半の分割半信頼性 (Spearman-Brown補正) ===")
print("  較正用の既知の技能:")
rel(f_bb,60,"BB%")
rel(f_k,60,"K%")
rel(f_xiso,60,"被xISO (全状況)")
print("  本レポートが使っている統計量:")
rel(f_gap,60,"実wOBA − xwOBA (§5の中心量)")
rel(f_dxiso,0,"走者あり−なし の xISO差")
rel(f_diso,0,"走者あり−なし の ISO差")
rel(f_dwoba,0,"走者あり−なし の wOBA差")
rel(f_dgap,0,"走者あり−なし の gap差")
