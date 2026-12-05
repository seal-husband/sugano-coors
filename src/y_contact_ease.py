"""『クアーズは変化量が減る→バットに当てやすい』という機構を、リーグ全体で直接検証する。
1) 投手内対応(同一投手×年): Coors vs 他球場 で GB%/HardHit%/EV/Barrel%/Whiff%/Zone内コンタクト率
2) 4群DiD: ロッキーズ投手 vs 他球団投手 で、Coors固有の効果を分離"""
import sys
sys.stdout.reconfigure(encoding="utf-8")
import pandas as pd, numpy as np
from scipy import stats
pd.set_option("display.width", 240)
SUG=608372
rng=np.random.default_rng(5)

def load(p,yr):
    d=pd.read_parquet(p); d=d[d["game_type"]=="R"].copy(); d["year"]=yr
    d["is_home"]=np.where(d["inning_topbot"]=="Top", d["home_team"], d["away_team"])==d["home_team"]
    d["team"]=np.where(d["is_home"], d["home_team"], d["away_team"])
    d["coors"]=d["home_team"].eq("COL")
    return d
raw=pd.concat([load("../data/statcast_2025.parquet",2025),
               load("../data/statcast_2026.parquet",2026)], ignore_index=True)
print(f"{len(raw):,}球")

SWM={"swinging_strike","swinging_strike_blocked","foul_tip","missed_bunt"}
SWALL=SWM|{"foul","hit_into_play","foul_bunt","bunt_foul_tip"}
raw["swing"]=raw["description"].isin(SWALL)
raw["whiff"]=raw["description"].isin(SWM)
raw["inzone"]=raw["zone"].between(1,9)

bb=raw[raw["bb_type"].notna()].copy()
bb["gb"]=bb["bb_type"].eq("ground_ball")
bb["hard"]=bb["launch_speed"]>=95
bb["barrel"]=(bb["launch_speed"]>=98)&(bb["launch_angle"].between(26,30))

print("\n"+"="*100)
print("【1. リーグ全体・投手内対応(同一投手×年、Coors vs 他球場)】")
print("="*100)
def paired_prop(frame, valcol, minn=15):
    g=frame.groupby(["pitcher","year","coors"]).agg(n=(valcol,"size"), v=(valcol,"mean")).reset_index()
    w=g.pivot_table(index=["pitcher","year"], columns="coors", values=["n","v"])
    w.columns=[f"{a}|{'C' if b else 'O'}" for a,b in w.columns]; w=w.dropna()
    w=w[(w["n|C"]>=minn)&(w["n|O"]>=minn)]
    d=w["v|C"]-w["v|O"]
    boot=np.array([rng.choice(d.values,len(d),replace=True).mean() for _ in range(4000)])
    return dict(n=len(w), other=w["v|O"].mean(), diff=d.mean(),
               lo=np.percentile(boot,2.5), hi=np.percentile(boot,97.5),
               p=2*min((boot>0).mean(),(boot<0).mean())), w

for valcol,lab,frame,minn in [("gb","GB%",bb,15),("hard","HardHit%",bb,15),("barrel","Barrel%",bb,15),
                               ("whiff","Whiff%(全スイング中)",raw[raw.swing],20)]:
    r,_=paired_prop(frame, valcol, minn)
    print(f"  {lab:<20} n(投手×年)={r['n']:>4}  他球場水準={100*r['other']:5.1f}%  "
        f"Δ(Coors-他)={100*r['diff']:+5.2f}pt  95%CI[{100*r['lo']:+.2f},{100*r['hi']:+.2f}]  p={r['p']:.4f}")

evd=bb.dropna(subset=["launch_speed"])
g=evd.groupby(["pitcher","year","coors"]).agg(n=("launch_speed","size"), v=("launch_speed","mean")).reset_index()
w=g.pivot_table(index=["pitcher","year"], columns="coors", values=["n","v"]); w.columns=[f"{a}|{'C' if b else 'O'}" for a,b in w.columns]
w=w.dropna(); w=w[(w["n|C"]>=15)&(w["n|O"]>=15)]
d=w["v|C"]-w["v|O"]; boot=np.array([rng.choice(d.values,len(d),replace=True).mean() for _ in range(4000)])
print(f"  {'平均EV':<20} n(投手×年)={len(w):>4}  他球場水準={w['v|O'].mean():5.2f}mph  "
      f"Δ={d.mean():+5.3f}mph  95%CI[{np.percentile(boot,2.5):+.3f},{np.percentile(boot,97.5):+.3f}]  p={2*min((boot>0).mean(),(boot<0).mean()):.4f}")

# ゾーン内コンタクト率(見逃し・ボール球を除き、ストライクゾーン内スイングだけに絞った「当てやすさ」)
z=raw[raw.inzone & raw.swing].copy()
r,_=paired_prop(z, "whiff", 25)
print(f"  {'Zone内Whiff%':<20} n(投手×年)={r['n']:>4}  他球場水準={100*r['other']:5.1f}%  "
      f"Δ={100*r['diff']:+5.2f}pt  95%CI[{100*r['lo']:+.2f},{100*r['hi']:+.2f}]  p={r['p']:.4f}")

print("\n"+"="*100)
print("【2. 4群DiD: ロッキーズ投手 vs 他球団投手でCoors固有の効果を分離】")
print("="*100)
def cell(mask, valcol):
    t=raw[mask] if valcol!="bb" else bb[mask.reindex(bb.index, fill_value=False)] if False else None
    return None

def prop_cell(frame, mask):
    t=frame[mask]
    g=t.groupby(["pitcher","year"]).agg(n=("pitcher","size"), s=("_v","sum"))
    return g

def did(frame, valcol, lab, minn=1):
    frame=frame.copy(); frame["_v"]=frame[valcol].astype(float)
    A=prop_cell(frame, (frame.team=="COL")&(frame.is_home))
    B=prop_cell(frame, (frame.team=="COL")&(~frame.is_home))
    C=prop_cell(frame, (frame.team!="COL")&(~frame.is_home)&(frame.home_team=="COL"))
    D=prop_cell(frame, (frame.team!="COL")&(~frame.is_home)&(frame.home_team!="COL"))
    def rate(g): return g["s"].sum()/g["n"].sum()
    print(f"\n  --- {lab} ---")
    print(f"    A ロッキーズ@Coors: {100*rate(A):.2f}% (n={A['n'].sum():.0f})   B ロッキーズ@Away: {100*rate(B):.2f}% (n={B['n'].sum():.0f})")
    print(f"    C 他球団@Coors:     {100*rate(C):.2f}% (n={C['n'].sum():.0f})   D 他球団@通常Away: {100*rate(D):.2f}% (n={D['n'].sum():.0f})")
    AmB=rate(A)-rate(B); CmD=rate(C)-rate(D)
    print(f"    A-B(ロッキーズ:Coors-Away)      = {100*AmB:+.2f}pt")
    print(f"    C-D(他球団:Coors-通常Away)      = {100*CmD:+.2f}pt   ← Coors固有の効果(ホーム利抜き)")
    print(f"    DiD = (A-B)-(C-D)               = {100*(AmB-CmD):+.2f}pt  ← ホームアドバンテージ分")
    # 投手内対応でC-Dをブートストラップ
    j=C[["n","s"]].join(D[["n","s"]], lsuffix="_C", rsuffix="_D", how="inner")
    j=j[(j.n_C>=8)&(j.n_D>=8)]
    v=j.s_C/j.n_C - j.s_D/j.n_D
    boot=np.array([rng.choice(v.values,len(v),replace=True).mean() for _ in range(4000)])
    print(f"    [投手内対応版] C-D: n={len(j)}  平均={100*v.mean():+.2f}pt  95%CI[{100*np.percentile(boot,2.5):+.2f},{100*np.percentile(boot,97.5):+.2f}]pt  p={2*min((boot>0).mean(),(boot<0).mean()):.4f}")

bb2=bb.copy()  # 打球データにteam/is_home/home_team/coorsは既にraw由来で入っている
did(bb2, "gb", "GB% (打球のうちゴロ)")
did(bb2, "hard", "HardHit% (EV>=95)")
did(bb2, "barrel", "Barrel%")
sw=raw[raw.swing].copy()
did(sw, "whiff", "Whiff%(全スイング)")
zc=raw[raw.inzone&raw.swing].copy()
did(zc, "whiff", "Zone内Whiff%")
