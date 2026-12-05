"""GB%のCoors効果を球種別(特にFF)に測り直す。全球種混合では相殺されていた可能性を検証する。
1) リーグ全体、投手内対応、球種別
2) ロッキーズ投手(菅野を除く)、球種別
3) §3の物理(FFの通過高さが2インチ低い)と整合するか"""
import sys
sys.stdout.reconfigure(encoding="utf-8")
import pandas as pd, numpy as np
from scipy import stats
pd.set_option("display.width", 240)
SUG=608372
rng=np.random.default_rng(13)

def load(p,yr):
    d=pd.read_parquet(p); d=d[d["game_type"]=="R"].copy(); d["year"]=yr
    d["is_home"]=np.where(d["inning_topbot"]=="Top", d["home_team"], d["away_team"])==d["home_team"]
    d["team"]=np.where(d["is_home"], d["home_team"], d["away_team"])
    d["coors"]=d["home_team"].eq("COL")
    return d
raw=pd.concat([load("../data/statcast_2025.parquet",2025),
               load("../data/statcast_2026.parquet",2026)], ignore_index=True)
bb=raw[raw.bb_type.notna()].copy(); bb["gb"]=bb.bb_type.eq("ground_ball").astype(float)

def paired(frame, minn=15, nboot=4000):
    g=frame.groupby(["pitcher","year","coors"]).agg(n=("gb","size"), v=("gb","mean")).reset_index()
    w=g.pivot_table(index=["pitcher","year"], columns="coors", values=["n","v"])
    w.columns=[f"{a}|{'C' if b else 'O'}" for a,b in w.columns]; w=w.dropna()
    w=w[(w["n|C"]>=minn)&(w["n|O"]>=minn)]
    d=w["v|C"]-w["v|O"]
    if len(d)<3: return None
    boot=np.array([rng.choice(d.values,len(d),replace=True).mean() for _ in range(nboot)])
    return dict(n=len(w), other=w["v|O"].mean()*100, diff=d.mean()*100,
               lo=np.percentile(boot,2.5)*100, hi=np.percentile(boot,97.5)*100,
               p=2*min((boot>0).mean(),(boot<0).mean()))

print("="*100); print("(1) リーグ全体・投手内対応、球種別GB%のCoors効果"); print("="*100)
for pt in ["FF","SI","FC","SL","ST","CH","FS","CU"]:
    r=paired(bb[bb.pitch_type==pt], minn=10)
    if r: print(f"  {pt:>2}  n={r['n']:>4}  他球場水準={r['other']:5.1f}%  Δ(Coors-他)={r['diff']:+5.2f}pt  "
                f"95%CI[{r['lo']:+.2f},{r['hi']:+.2f}]  p={r['p']:.4f}")

print("\n="*1); print("速球系(FF+SI)を合算した場合:")
r=paired(bb[bb.pitch_type.isin(["FF","SI"])], minn=15)
print(f"  FF+SI  n={r['n']:>4}  他球場水準={r['other']:5.1f}%  Δ={r['diff']:+5.2f}pt  95%CI[{r['lo']:+.2f},{r['hi']:+.2f}]  p={r['p']:.4f}")

print("\n"+"="*100); print("(2) ロッキーズ投手(菅野を除く)、球種別GB%のCoors-Away"); print("="*100)
col=bb[(bb.team=="COL")&(bb.pitcher!=SUG)].copy()
for pt in ["FF","SI","FC","SL","CU"]:
    t=col[col.pitch_type==pt]
    c,o=t[t.is_home], t[~t.is_home]
    if len(c)<20 or len(o)<20: continue
    print(f"  {pt:>2}  Coors: n={len(c):>4} GB%={100*c.gb.mean():5.1f}   Away: n={len(o):>4} GB%={100*o.gb.mean():5.1f}   Δ={100*(c.gb.mean()-o.gb.mean()):+5.2f}pt")
    # 投手内対応
    g=t.groupby(["pitcher","year","is_home"]).agg(n=("gb","size"), v=("gb","mean")).reset_index()
    w=g.pivot_table(index=["pitcher","year"], columns="is_home", values=["n","v"])
    w.columns=[f"{a}|{'H' if b else 'A'}" for a,b in w.columns]; w=w.dropna()
    w=w[(w["n|H"]>=10)&(w["n|A"]>=10)]
    if len(w)>=3:
        d=w["v|H"]-w["v|A"]
        boot=np.array([rng.choice(d.values,len(d),replace=True).mean() for _ in range(4000)])
        print(f"       [投手内対応] n={len(w)}  平均Δ={100*d.mean():+.2f}pt  95%CI[{100*np.percentile(boot,2.5):+.2f},{100*np.percentile(boot,97.5):+.2f}]  p={2*min((boot>0).mean(),(boot<0).mean()):.4f}")

print("\n"+"="*100); print("(3) ロッキーズ投手(菅野含む)、他球団投手との比較を球種別に再掲(参考)"); print("="*100)
for pt in ["FF","SI"]:
    for grp_name, mask in [("ロッキーズ全体", (bb.team=="COL")), ("他球団", (bb.team!="COL")&(bb.home_team=="COL")&(~bb.is_home))]:
        t=bb[mask & (bb.pitch_type==pt)]
        if grp_name=="ロッキーズ全体":
            c,o=t[t.is_home], t[~t.is_home]
        else:
            c=t; o=bb[(bb.team!="COL")&(~bb.is_home)&(bb.home_team!="COL")&(bb.pitch_type==pt)]
        if len(c)<15 or len(o)<15: continue
        print(f"  {pt} {grp_name}: Coors GB%={100*c.gb.mean():.1f}(n={len(c)})  比較先GB%={100*o.gb.mean():.1f}(n={len(o)})  Δ={100*(c.gb.mean()-o.gb.mean()):+.1f}pt")
