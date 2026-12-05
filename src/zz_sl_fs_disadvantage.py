"""(1) SLとFSを横並びで比較: 縦は両方守られるが、横はFSの方がむしろ大きく失う
(2) リーグ全体: SL自体の実際の成績(被wOBA/RV)はクアーズで悪化するか
(3) FS自体の実際の成績はクアーズで悪化するか
(4) SL中心の投手は総合成績でクアーズのハンデが大きいか(FSの有無で緩和されるか)"""
import sys
sys.stdout.reconfigure(encoding="utf-8")
import pandas as pd, numpy as np
from scipy import stats
pd.set_option("display.width", 240)
rng=np.random.default_rng(51)

def load(p,yr):
    d=pd.read_parquet(p); d=d[d["game_type"]=="R"].copy(); d["year"]=yr
    d["coors"]=d["home_team"].eq("COL")
    return d
raw=pd.concat([load("../data/statcast_2025.parquet",2025),
               load("../data/statcast_2026.parquet",2026)], ignore_index=True)

print("="*100); print("(1) 縦/横 損失の比較(再掲、確認用)"); print("="*100)
print("  SL: 縦(通過高さ差)=+0.06in(p=.544, 無風) / 横=-13.7%(p<.001)")
print("  FS: 縦(通過高さ差)=+0.49in(p=.156, 無風) / 横=-32.5%(p<.001, 全球種最悪)")

def paired_outcome(pt, valcol="delta_run_exp", agg="mean", minn=15):
    t=raw[(raw.pitch_type==pt)&raw[valcol].notna()]
    g=t.groupby(["pitcher","year","coors"]).agg(n=(valcol,"size"), v=(valcol,agg)).reset_index()
    w=g.pivot_table(index=["pitcher","year"], columns="coors", values=["n","v"])
    w.columns=[f"{a}|{'C' if b else 'O'}" for a,b in w.columns]; w=w.dropna()
    w=w[(w["n|C"]>=minn)&(w["n|O"]>=minn)]
    d=w["v|C"]-w["v|O"]
    boot=np.array([rng.choice(d.values,len(d),replace=True).mean() for _ in range(4000)])
    return dict(n=len(w), mean=d.mean(), lo=np.percentile(boot,2.5), hi=np.percentile(boot,97.5),
               p=2*min((boot>0).mean(),(boot<0).mean()))

print("\n"+"="*100); print("(2)(3) SL/FS自体の実際の成績(RV/100=100球あたりrun value、正=投手不利)"); print("="*100)
for pt in ["SL","FS","FF","CU","ST"]:
    r=paired_outcome(pt, "delta_run_exp", "mean")
    print(f"  {pt}: n(投手×年)={r['n']:>3}  Δ(100倍)={100*r['mean']:+.3f}  95%CI[{100*r['lo']:+.3f},{100*r['hi']:+.3f}]  p={r['p']:.4f}")

print("\n"+"="*100); print("(4) SL中心の投手(SL使用率>=20%)は、総合成績でクアーズのハンデが大きいか"); print("="*100)
pit=raw[raw.pitch_type.notna()].groupby(["pitcher","year"]).agg(n=("pitch_type","size"),
    SLpct=("pitch_type", lambda s:(s=="SL").mean()), FSpct=("pitch_type", lambda s:(s=="FS").mean()))
pit=pit[pit.n>=200]
heavy_sl=pit[pit.SLpct>=0.20].index
has_fs=pit[pit.FSpct>=0.08].index
print(f"  SL>=20%の投手×年: {len(heavy_sl)}  うちFS>=8%も持つ: {len(set(heavy_sl)&set(has_fs))}")

pa=raw[raw.events.notna()&(raw.events!="")].copy()
def overall_gap(idx_set, label):
    rows=[]
    for pid,yr in idx_set:
        t=pa[(pa.pitcher==pid)&(pa.year==yr)]
        c,o=t[t.coors],t[~t.coors]
        if c.woba_denom.sum()<30 or o.woba_denom.sum()<30: continue
        wc=c.woba_value.sum()/c.woba_denom.sum(); wo=o.woba_value.sum()/o.woba_denom.sum()
        rows.append(wc-wo)
    rows=pd.Series(rows).dropna()
    if len(rows)<3: print(f"  {label}: 対象不足(n={len(rows)})"); return
    boot=np.array([rng.choice(rows.values,len(rows),replace=True).mean() for _ in range(4000)])
    print(f"  {label}: n={len(rows)}  総合wOBA差(Coors-他, 正=投手不利)={rows.mean():+.4f}  "
          f"95%CI[{np.percentile(boot,2.5):+.4f},{np.percentile(boot,97.5):+.4f}]  p={2*min((boot>0).mean(),(boot<0).mean()):.4f}")

overall_gap(heavy_sl, "SL>=20%の投手")
overall_gap(set(heavy_sl)&set(has_fs), "SL>=20% かつ FS>=8%")
overall_gap(set(heavy_sl)-set(has_fs), "SL>=20% かつ FSなし")
overall_gap(pit[(pit.SLpct<0.20)].index, "SL<20%の投手(対照群)")
