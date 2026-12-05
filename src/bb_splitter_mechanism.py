"""スプリット仮説を2方向から検証する。
(1) ロッキーズ投手陣でFS使用率が高いのは菅野だけか
(2) 菅野のGB%増加(+7.2pt)は球種別に見てFSに集中しているか
(3) リーグ全体で、FS使用率がGB%のCoors効果を予測するか(投手内対応)"""
import sys
sys.stdout.reconfigure(encoding="utf-8")
import pandas as pd, numpy as np
from scipy import stats
pd.set_option("display.width", 240)
SUG=608372

def load(p,yr):
    d=pd.read_parquet(p); d=d[d["game_type"]=="R"].copy(); d["year"]=yr
    d["is_home"]=np.where(d["inning_topbot"]=="Top", d["home_team"], d["away_team"])==d["home_team"]
    d["team"]=np.where(d["is_home"], d["home_team"], d["away_team"])
    d["coors"]=d["home_team"].eq("COL")
    return d
raw=pd.concat([load("../data/statcast_2025.parquet",2025),
               load("../data/statcast_2026.parquet",2026)], ignore_index=True)
names=raw.drop_duplicates("pitcher").set_index("pitcher")["player_name"]

print("="*100); print("(1) ロッキーズ投手陣のFS使用率 (2025+2026, 300球以上)"); print("="*100)
col=raw[(raw.team=="COL")&raw.pitch_type.notna()]
mix=col.groupby("pitcher").agg(n=("pitch_type","size"), FSpct=("pitch_type", lambda s:100*(s=="FS").mean()))
mix=mix[mix.n>=300].sort_values("FSpct",ascending=False)
mix["name"]=mix.index.map(names)
print(mix[["name","n","FSpct"]].round(1).to_string(index=False))

print("\n"+"="*100); print("(2) 菅野: 球種別GB% (2026年、Coors vs Away)"); print("="*100)
bb=raw[raw.bb_type.notna()].copy(); bb["gb"]=bb.bb_type.eq("ground_ball")
s=bb[(bb.pitcher==SUG)&(bb.year==2026)]
rows=[]
for pt,g in s.groupby("pitch_type"):
    c,o=g[g.coors],g[~g.coors]
    if len(c)<8 or len(o)<8: continue
    rows.append(dict(球種=pt, n_C=len(c), n_O=len(o), GB_C=100*c.gb.mean(), GB_O=100*o.gb.mean(), Δ=100*(c.gb.mean()-o.gb.mean())))
r=pd.DataFrame(rows).sort_values("Δ",ascending=False)
print(r.round(1).to_string(index=False))
allc,allo=s[s.coors],s[~s.coors]
print(f"\n全球種計: Coors GB%={100*allc.gb.mean():.1f} (n={len(allc)})  Away GB%={100*allo.gb.mean():.1f} (n={len(allo)})  Δ={100*(allc.gb.mean()-allo.gb.mean()):+.1f}pt")
print(f"寄与分解(構成×球種内GB%): ")
we=s[~s.coors].pitch_type.value_counts(normalize=True); wc=s[s.coors].pitch_type.value_counts(normalize=True)
ve=s[~s.coors].groupby("pitch_type").gb.mean(); vc=s[s.coors].groupby("pitch_type").gb.mean()
idx=we.index.union(wc.index)
we=we.reindex(idx,fill_value=0); wc=wc.reindex(idx,fill_value=0); ve=ve.reindex(idx,fill_value=0); vc=vc.reindex(idx,fill_value=0)
actual_e=(we*ve).sum(); actual_c=(wc*vc).sum()
mix_only=(wc*ve).sum(); within_only=(we*vc).sum()
print(f"  実際: Away GB%={100*actual_e:.1f} → Coors GB%={100*actual_c:.1f} (差{100*(actual_c-actual_e):+.1f}pt)")
print(f"  構成変化だけの寄与: {100*(mix_only-actual_e):+.1f}pt ({100*(mix_only-actual_e)/(actual_c-actual_e):.0f}%)")
print(f"  球種内GB%変化だけの寄与: {100*(within_only-actual_e):+.1f}pt ({100*(within_only-actual_e)/(actual_c-actual_e):.0f}%)")

print("\n"+"="*100); print("(3) リーグ全体: FS使用率はGB%のCoors効果を予測するか(投手内対応)"); print("="*100)
g=bb.groupby(["pitcher","year","coors"]).agg(n=("gb","size"), v=("gb","mean")).reset_index()
w=g.pivot_table(index=["pitcher","year"], columns="coors", values=["n","v"])
w.columns=[f"{a}|{'C' if b else 'O'}" for a,b in w.columns]; w=w.dropna()
w=w[(w["n|C"]>=15)&(w["n|O"]>=15)]
w["dGB"]=w["v|C"]-w["v|O"]
fs=raw[raw.pitch_type.notna()].groupby(["pitcher","year"]).agg(n=("pitch_type","size"), FSpct=("pitch_type", lambda s:(s=="FS").mean()))
fs=fs[fs.n>=100]
j=w.join(fs[["FSpct"]], how="inner")
print(f"対象: {len(j)}投手×年")
r=stats.pearsonr(j.FSpct, j.dGB)
print(f"FS使用率 vs ΔGB%(Coors-Away): r={r[0]:+.3f}  p={r[1]:.4f}  n={len(j)}")
# FS使用率10%以上の投手だけに絞る
j2=j[j.FSpct>=0.10]
print(f"\nFS使用率10%以上に限定: n={len(j2)}投手×年")
if len(j2)>=5:
    r2=stats.pearsonr(j2.FSpct, j2.dGB)
    print(f"  FS使用率 vs ΔGB%: r={r2[0]:+.3f}  p={r2[1]:.4f}")
    print(f"  ΔGB%平均={100*j2.dGB.mean():+.2f}pt (全体平均{100*j.dGB.mean():+.2f}ptとの比較)")
j.assign(name=j.index.get_level_values(0).map(names)).sort_values("FSpct",ascending=False).head(15)[["FSpct","dGB"]].to_csv("../output/fs_usage_vs_dgb.csv")
top=j.assign(name=j.index.get_level_values(0).map(names)).sort_values("FSpct",ascending=False)
print("\nFS使用率トップ15投手×年のΔGB%:")
print(top[["name","FSpct","n|C","n|O","dGB"]].head(15).assign(FSpct=lambda t:100*t.FSpct, dGB=lambda t:100*t.dGB).round(1).to_string(index=False))
