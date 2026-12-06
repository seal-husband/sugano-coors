"""(A)(B)(C) クアーズのその他の効果。

注意: (C) 投手の疲労は誤りがあり、ここで止まる。pitch_number は打席内の球数なのに試合内の球数として
使っているため、「40球以上投げた試合」の条件に当てはまる行がなく、集計が空になって KeyError になる。
(C) は修正版の xx3_fatigue_fixed.py を使う。このファイルは (A)(B) の記録として残している。
"""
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

print("="*100); print("(A) HR率: EV/LAを揃えた場合、クアーズは何%多く本塁打になるか"); print("="*100)
b=raw[raw.launch_speed.notna()&raw.launch_angle.notna()&raw.events.notna()].copy()
b["hr"]=(b.events=="home_run").astype(float)
b=b[(b.launch_angle.between(15,45))&(b.launch_speed>=90)]
b["ev_bin"]=pd.cut(b.launch_speed,[90,95,100,105,130])
b["la_bin"]=pd.cut(b.launch_angle,[15,22,29,36,45])
piv=b.groupby(["ev_bin","la_bin"],observed=True).apply(lambda t: pd.Series({
    "n_C":t.coors.sum(),"n_O":(~t.coors).sum(),
    "hr_C":t.loc[t.coors,"hr"].mean(),"hr_O":t.loc[~t.coors,"hr"].mean()}), include_groups=False)
piv=piv.dropna(); piv=piv[piv.n_C>=20]
piv["差pt"]=100*(piv.hr_C-piv.hr_O)
print(piv.round(3).to_string())
w=piv.n_C
print(f"\n加重平均HR率差(Coors打球構成で加重): {100*(piv['差pt']*w).sum()/100/w.sum():+.2f}pt")
t=stats.ttest_1samp(piv["差pt"],0)
print(f"ビン間t検定: p={t.pvalue:.4f}")

print("\n"+"="*100); print("(B) 三塁打率: 標準的な広い外野の効果(標高と無関係)"); print("="*100)
pa=raw[raw.events.notna()&(raw.events!="")].copy()
bip=pa[pa.bb_type.notna()]
for lab,t in [("Coors",bip[bip.coors]),("他29球場",bip[~bip.coors])]:
    tri=(t.events=="triple").sum()
    print(f"  {lab}: 打球数={len(t):,}  三塁打={tri}  三塁打率={100*tri/len(t):.3f}%")
ct=np.array([[ (bip[bip.coors].events=="triple").sum(), len(bip[bip.coors])-(bip[bip.coors].events=="triple").sum()],
             [ (bip[~bip.coors].events=="triple").sum(), len(bip[~bip.coors])-(bip[~bip.coors].events=="triple").sum()]])
print(f"  Fisher検定 p={stats.fisher_exact(ct)[1]:.2e}")
print(f"  比(Coors/他): {((bip[bip.coors].events=='triple').mean()/(bip[~bip.coors].events=='triple').mean()):.2f}倍")

# 外野の深い当たり(EV>=95, LA15-30, 中堅寄りの打球)に限定した三塁打率
deep=bip[(bip.launch_speed>=95)&(bip.launch_angle.between(10,30))]
for lab,t in [("Coors",deep[deep.coors]),("他29球場",deep[~deep.coors])]:
    tri=(t.events=="triple").sum()
    print(f"  [強い打球限定] {lab}: n={len(t):,}  三塁打={tri}  率={100*tri/len(t):.3f}%")

# (C) は誤り（pitch_number は打席内の球数）。修正版は xx3_fatigue_fixed.py。冒頭の注記を参照
print("\n"+"="*100); print("(C) 投手の疲労: 球速はクアーズの方が試合後半で落ちやすいか"); print("="*100)
p_=raw[raw.release_speed.notna()&raw.pitch_type.isin(["FF"])].copy()  # フォーシーム限定で比較(球種混入を避ける)
p_=p_[p_.groupby(["pitcher","game_pk"])["pitch_number"].transform("max")>=40]  # ある程度長く投げた試合
def first_last(t, n=15):
    t=t.sort_values("pitch_number")
    return pd.Series({"first":t.release_speed.head(n).mean(), "last":t.release_speed.tail(n).mean(), "n":len(t)})
g=p_.groupby(["pitcher","game_pk","coors"]).apply(first_last, include_groups=False).reset_index()
g["decline"]=g["first"]-g["last"]
for lab,coors_val in [("Coors",True),("他球場",False)]:
    d=g[g.coors==coors_val]
    print(f"  {lab}: 試合数={len(d)}  初球速平均={d['first'].mean():.2f}  終盤球速平均={d['last'].mean():.2f}  低下量={d.decline.mean():.3f}mph")
t=stats.ttest_ind(g[g.coors].decline.dropna(), g[~g.coors].decline.dropna(), equal_var=False)
print(f"  低下量の差の検定: p={t.pvalue:.4f}")

# 投手内対応版
piv2=g.groupby(["pitcher","coors"])["decline"].mean().unstack()
piv2=piv2.dropna()
d2=piv2[True]-piv2[False]
boot=np.array([rng.choice(d2.values,len(d2),replace=True).mean() for _ in range(4000)])
print(f"\n  投手内対応(n={len(d2)}投手): Δ低下量(Coors-他)={d2.mean():+.3f}mph  "
      f"95%CI[{np.percentile(boot,2.5):+.3f},{np.percentile(boot,97.5):+.3f}]  p={2*min((boot>0).mean(),(boot<0).mean()):.4f}")
