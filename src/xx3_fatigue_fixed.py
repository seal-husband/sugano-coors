"""pitch_numberは打席内カウントなのでゲーム内球数として使えない。
inning×at_bat_number×pitch_numberで正しく時系列に並べ直し、ゲーム内の通し球数を作る。"""
import sys
sys.stdout.reconfigure(encoding="utf-8")
import pandas as pd, numpy as np
from scipy import stats
pd.set_option("display.width", 240)
rng=np.random.default_rng(41)

def load(p,yr):
    d=pd.read_parquet(p); d=d[d["game_type"]=="R"].copy(); d["year"]=yr
    d["coors"]=d["home_team"].eq("COL")
    return d
raw=pd.concat([load("../data/statcast_2025.parquet",2025),
               load("../data/statcast_2026.parquet",2026)], ignore_index=True)

raw=raw.sort_values(["pitcher","game_pk","inning","at_bat_number","pitch_number"])
raw["game_idx"]=raw.groupby(["pitcher","game_pk"]).cumcount()+1
raw["game_total"]=raw.groupby(["pitcher","game_pk"])["game_idx"].transform("max")

p_=raw[(raw.release_speed.notna())&(raw.pitch_type=="FF")&(raw.game_total>=50)].copy()
print(f"対象試合(登板全体50球以上、FF球のみ抽出): 行数={len(p_)}")

rows=[]
for (pid,gpk,coors_val),t in p_.groupby(["pitcher","game_pk","coors"]):
    t=t.sort_values("game_idx")
    if len(t)<10: continue
    n=min(15, len(t)//2)
    f=t.release_speed.head(n).mean(); l=t.release_speed.tail(n).mean()
    rows.append(dict(pitcher=pid, game_pk=gpk, coors=coors_val, first=f, last=l, n=len(t), game_total=t.game_total.iloc[0]))
g=pd.DataFrame(rows)
g["decline"]=g["first"]-g["last"]
print(f"対象試合: 全体n={len(g)}  Coors={g.coors.sum()}  他={(~g.coors).sum()}")

for lab,coors_val in [("Coors",True),("他球場",False)]:
    d=g[g.coors==coors_val]
    print(f"  {lab}: 試合数={len(d)}  初球速={d['first'].mean():.2f}  終盤球速={d['last'].mean():.2f}  低下量={d.decline.mean():.3f}mph  SD={d.decline.std():.3f}  平均球数={d.game_total.mean():.1f}")
t=stats.ttest_ind(g[g.coors].decline.dropna(), g[~g.coors].decline.dropna(), equal_var=False)
print(f"  低下量の差(単純比較): p={t.pvalue:.4f}")

piv=g.groupby(["pitcher","coors"])["decline"].mean().unstack()
piv=piv.dropna()
d2=piv[True]-piv[False]
print(f"\n投手内対応: n={len(d2)}")
if len(d2)>=3:
    boot=np.array([rng.choice(d2.values,len(d2),replace=True).mean() for _ in range(4000)])
    print(f"  Δ低下量(Coors-他)={d2.mean():+.3f}mph  95%CI[{np.percentile(boot,2.5):+.3f},{np.percentile(boot,97.5):+.3f}]  "
          f"p={2*min((boot>0).mean(),(boot<0).mean()):.4f}")

sug=g[g.pitcher==608372]
print("\n菅野本人:")
if len(sug): print(sug.groupby("coors")[["first","last","decline","game_total"]].mean().round(2).to_string())
else: print("  該当試合なし(50球以上・FF10球以上)")
