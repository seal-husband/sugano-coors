"""菅野個人のGB%(Coors-Away)差を、2025年と2026年で比較し、
リーグの投手間分散から縮小推定値を出す。"""
import sys
sys.stdout.reconfigure(encoding="utf-8")
import pandas as pd, numpy as np
from scipy import stats
pd.set_option("display.width", 220)
SUG=608372

def load(p,yr):
    d=pd.read_parquet(p); d=d[d["game_type"]=="R"].copy(); d["year"]=yr
    d["coors"]=d["home_team"].eq("COL")
    return d
raw=pd.concat([load("../data/statcast_2025.parquet",2025),
               load("../data/statcast_2026.parquet",2026)], ignore_index=True)
bb=raw[raw.bb_type.notna()].copy()
bb["gb"]=bb.bb_type.eq("ground_ball").astype(float)

s=bb[bb.pitcher==SUG]
for yr in [2025,2026]:
    t=s[s.year==yr]
    for lab,g in [("Coors",t[t.coors]),("Away",t[~t.coors])]:
        print(f"  {yr} {lab}: n={len(g)}  GB%={100*g.gb.mean():.1f}")
    if len(t[t.coors])>0 and len(t[~t.coors])>0:
        print(f"    → Δ = {100*(t[t.coors].gb.mean()-t[~t.coors].gb.mean()):+.1f}pt")

# 投手間分散(リーグ、投手×年ペア、n>=15/15)
g=bb.groupby(["pitcher","year","coors"]).agg(n=("gb","size"), v=("gb","mean")).reset_index()
w=g.pivot_table(index=["pitcher","year"], columns="coors", values=["n","v"])
w.columns=[f"{a}|{'C' if b else 'O'}" for a,b in w.columns]; w=w.dropna()
w=w[(w["n|C"]>=15)&(w["n|O"]>=15)]
w["d"]=w["v|C"]-w["v|O"]
w["errvar"]=w["v|C"]*(1-w["v|C"])/w["n|C"] + w["v|O"]*(1-w["v|O"])/w["n|O"]
obs_var=w["d"].var(ddof=1); err_var=w["errvar"].mean()
true_var=max(obs_var-err_var,0)
print(f"\n投手×年 n={len(w)}")
print(f"観測分散={obs_var:.5f}(SD={np.sqrt(obs_var):.4f}) 誤差分散={err_var:.5f}(SD={np.sqrt(err_var):.4f}) 真の分散={true_var:+.5f}(SD={np.sqrt(true_var):.4f})")
print(f"誤差が占める割合={100*err_var/obs_var:.1f}%")

sg=w[w.index.get_level_values(0)==SUG]
print("\n菅野の各年:")
print(sg[["n|C","n|O","v|C","v|O","d","errvar"]].round(4).to_string())
for (pid,yr),row in sg.iterrows():
    k=true_var/(true_var+row["errvar"])
    print(f"  {yr}: 観測Δ={row['d']:+.4f}  縮小係数k={k:.3f}  真の能力推定={k*row['d']:+.4f}")

# 順列検定(投手内ラベルシャッフル)
rng=np.random.default_rng(21)
sub=bb[bb.groupby(["pitcher","year"])["pitcher"].transform("size")>=30].copy()
def dvec(frame, coorscol):
    r=[]
    for (pid,yr),t in frame.groupby(["pitcher","year"]):
        m=coorscol[t.index].values; v=t["gb"].values
        if m.sum()<15 or (~m).sum()<15: continue
        r.append(v[m].mean()-v[~m].mean())
    return np.array(r)
real=dvec(sub, sub["coors"])
print(f"\n実データのΔGB% 投手間SD={real.std(ddof=1):.4f} (n={len(real)})")
sims=[]
for _ in range(300):
    perm=sub.groupby(["pitcher","year"])["coors"].transform(lambda s: pd.Series(rng.permutation(s.values), index=s.index))
    sims.append(dvec(sub, perm.astype(bool)).std(ddof=1))
print(f"真の効果ゼロでの投手間SD={np.mean(sims):.4f} (95%範囲[{np.percentile(sims,2.5):.4f},{np.percentile(sims,97.5):.4f}])")
print(f"比 = {real.std(ddof=1)/np.mean(sims):.2f}倍")
