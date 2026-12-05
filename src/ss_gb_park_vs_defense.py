"""同じ質のゴロが、クアーズでは他球場よりアウトになりやすいのか?
それとも菅野個人/ロッキーズ守備陣に限った話か?
4群設計: ロッキーズ投手@Coors(A) / @Away(B) / 他球団投手@Coors(C) / @通常Away(D)
の枠組みで、ゴロの安打率(実測)とEV(打球の質)を比較する。"""
import sys
sys.stdout.reconfigure(encoding="utf-8")
import pandas as pd, numpy as np
from scipy import stats
pd.set_option("display.width", 240)
SUG=608372
rng=np.random.default_rng(23)

def load(p,yr):
    d=pd.read_parquet(p); d=d[d["game_type"]=="R"].copy(); d["year"]=yr
    d["is_home"]=np.where(d["inning_topbot"]=="Top", d["home_team"], d["away_team"])==d["home_team"]
    d["team"]=np.where(d["is_home"], d["home_team"], d["away_team"])
    d["coors"]=d["home_team"].eq("COL")
    return d
raw=pd.concat([load("../data/statcast_2025.parquet",2025),
               load("../data/statcast_2026.parquet",2026)], ignore_index=True)
gb=raw[raw.bb_type=="ground_ball"].copy()
gb["is_hit"]=gb.events.isin(["single","double","triple","home_run"])

def cell(mask):
    t=gb[mask]
    return t.groupby(["pitcher","year"]).agg(n=("is_hit","size"), hits=("is_hit","sum"), ev=("launch_speed","mean"))

A=cell((gb.team=="COL")&(gb.is_home))                          # ロッキーズ@クアーズ
B=cell((gb.team=="COL")&(~gb.is_home))                          # ロッキーズ@アウェイ
C=cell((gb.team!="COL")&(~gb.is_home)&(gb.home_team=="COL"))    # 他球団@クアーズ(アウェイ)
D=cell((gb.team!="COL")&(~gb.is_home)&(gb.home_team!="COL"))    # 他球団@通常アウェイ

def rate(g): return g.hits.sum()/g.n.sum()
print("="*100); print("チーム合算(菅野含む)"); print("="*100)
for nm,g in [("A ロッキーズ@クアーズ",A),("B ロッキーズ@アウェイ",B),("C 他球団@クアーズ",C),("D 他球団@通常アウェイ",D)]:
    print(f"  {nm:<22} n={g.n.sum():>6}  ゴロ安打率={100*rate(g):5.1f}%  平均EV={((g.ev*g.n).sum()/g.n.sum()):5.1f}mph")
print(f"\n  A-B(ロッキーズ:Coors-Away)  = {100*(rate(A)-rate(B)):+.2f}pt")
print(f"  C-D(他球団:Coors-通常Away)  = {100*(rate(C)-rate(D)):+.2f}pt   ← Coors固有(球場そのもの)の効果")

def paired(g1,g2,minn=8):
    j=g1[["n","hits","ev"]].join(g2[["n","hits","ev"]], lsuffix="_1", rsuffix="_2", how="inner")
    j=j[(j.n_1>=minn)&(j.n_2>=minn)]
    r1=j.hits_1/j.n_1; r2=j.hits_2/j.n_2
    d=r1-r2
    boot=np.array([rng.choice(d.values,len(d),replace=True).mean() for _ in range(5000)])
    dev = j.ev_1-j.ev_2
    return dict(n=len(j), mean=d.mean(), lo=np.percentile(boot,2.5), hi=np.percentile(boot,97.5),
               p=2*min((boot>0).mean(),(boot<0).mean()), dev=dev.mean())

print("\n"+"="*100); print("投手内対応版(投手の質の交絡を落とす)"); print("="*100)
rAB=paired(A,B); rCD=paired(C,D)
print(f"  A-B(ロッキーズ, n={rAB['n']}): 安打率差={100*rAB['mean']:+.2f}pt  95%CI[{100*rAB['lo']:+.2f},{100*rAB['hi']:+.2f}]  "
      f"p={rAB['p']:.4f}  EV差={rAB['dev']:+.2f}mph")
print(f"  C-D(他球団, n={rCD['n']}):   安打率差={100*rCD['mean']:+.2f}pt  95%CI[{100*rCD['lo']:+.2f},{100*rCD['hi']:+.2f}]  "
      f"p={rCD['p']:.4f}  EV差={rCD['dev']:+.2f}mph")

print("\n"+"="*100); print("菅野を除いたロッキーズ投手だけで(A-B)再計算"); print("="*100)
A2=cell((gb.team=="COL")&(gb.is_home)&(gb.pitcher!=SUG))
B2=cell((gb.team=="COL")&(~gb.is_home)&(gb.pitcher!=SUG))
print(f"  A(Coors)安打率={100*rate(A2):.2f}%(n={A2.n.sum()})  B(Away)安打率={100*rate(B2):.2f}%(n={B2.n.sum()})  "
      f"差={100*(rate(A2)-rate(B2)):+.2f}pt")
rAB2=paired(A2,B2)
print(f"  投手内対応: n={rAB2['n']}  差={100*rAB2['mean']:+.2f}pt  95%CI[{100*rAB2['lo']:+.2f},{100*rAB2['hi']:+.2f}]  p={rAB2['p']:.4f}  EV差={rAB2['dev']:+.2f}mph")
