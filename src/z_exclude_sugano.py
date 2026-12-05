"""ロッキーズ投手のCoors-Away差(GB%等)から菅野を除いても残るか。
チーム合算版と、投手内対応版(投手ごとの寄与も出す)の両方で確認する。"""
import sys
sys.stdout.reconfigure(encoding="utf-8")
import pandas as pd, numpy as np
from scipy import stats
pd.set_option("display.width", 240)
SUG=608372
rng=np.random.default_rng(9)

def load(p,yr):
    d=pd.read_parquet(p); d=d[d["game_type"]=="R"].copy(); d["year"]=yr
    d["is_home"]=np.where(d["inning_topbot"]=="Top", d["home_team"], d["away_team"])==d["home_team"]
    d["team"]=np.where(d["is_home"], d["home_team"], d["away_team"])
    d["coors"]=d["home_team"].eq("COL")
    return d
raw=pd.concat([load("../data/statcast_2025.parquet",2025),
               load("../data/statcast_2026.parquet",2026)], ignore_index=True)
bb=raw[raw["bb_type"].notna()].copy()
bb["gb"]=bb["bb_type"].eq("ground_ball")
bb["hard"]=bb["launch_speed"]>=95

names=raw.drop_duplicates("pitcher").set_index("pitcher")["player_name"]

def cell(frame, mask):
    t=frame[mask]
    g=t.groupby(["pitcher","year"]).agg(n=("gb","size") if "gb" in frame.columns else ("hard","size"), s=("gb","sum") if "gb" in frame.columns else ("hard","sum"))
    return g

for valcol,lab in [("gb","GB%"),("hard","HardHit%")]:
    print("\n"+"="*100); print(f"【{lab}】ロッキーズ投手: Coors(A) vs Away(B)、菅野あり/なし"); print("="*100)
    t=bb.copy(); t["_v"]=t[valcol]
    A_all=t.groupby(["pitcher","year"]).apply(lambda x: pd.Series({"n":len(x[(x.team=='COL')&(x.is_home)]),
        "s":x[(x.team=='COL')&(x.is_home)]["_v"].sum()}), include_groups=False)
    # 直接マスクで作る方が速い
    A=t[(t.team=="COL")&(t.is_home)].groupby(["pitcher","year"]).agg(n=("_v","size"), s=("_v","sum"))
    B=t[(t.team=="COL")&(~t.is_home)].groupby(["pitcher","year"]).agg(n=("_v","size"), s=("_v","sum"))

    for excl,label in [(False,"菅野を含む"),(True,"菅野を除く")]:
        Ax = A[A.index.get_level_values(0)!=SUG] if excl else A
        Bx = B[B.index.get_level_values(0)!=SUG] if excl else B
        rateA=Ax.s.sum()/Ax.n.sum(); rateB=Bx.s.sum()/Bx.n.sum()
        print(f"\n  --- {label} ---")
        print(f"    A(Coors)={100*rateA:.2f}% n={Ax.n.sum():.0f}   B(Away)={100*rateB:.2f}% n={Bx.n.sum():.0f}   A-B={100*(rateA-rateB):+.2f}pt")
        # 投手内対応
        j=Ax[["n","s"]].join(Bx[["n","s"]], lsuffix="_A", rsuffix="_B", how="inner")
        j=j[(j.n_A>=8)&(j.n_B>=8)]
        v=j.s_A/j.n_A - j.s_B/j.n_B
        if len(v)>=2:
            boot=np.array([rng.choice(v.values,len(v),replace=True).mean() for _ in range(4000)])
            print(f"    [投手内対応] n(投手×年)={len(v)}  平均Δ={100*v.mean():+.2f}pt  "
                  f"95%CI[{100*np.percentile(boot,2.5):+.2f},{100*np.percentile(boot,97.5):+.2f}]  "
                  f"p={2*min((boot>0).mean(),(boot<0).mean()):.4f}")
            print("    個別投手の内訳:")
            det=j.assign(rateA=j.s_A/j.n_A, rateB=j.s_B/j.n_B, diff=v)
            det=det.reset_index()
            det["name"]=det["pitcher"].map(names)
            for _,r in det.sort_values("diff",ascending=False).iterrows():
                print(f"      {r['name']:<22} {int(r['year'])}  Coors={100*r['rateA']:5.1f}%(n={int(r['n_A'])})  "
                      f"Away={100*r['rateB']:5.1f}%(n={int(r['n_B'])})  Δ={100*r['diff']:+5.1f}pt")
        else:
            print(f"    [投手内対応] 対象投手不足 (n={len(v)})")
