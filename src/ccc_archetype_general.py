"""一般論として: GB%が高い投手・制球が良い投手は、クアーズでの成績悪化(ホーム利抜き)が小さいか。
ビジター投手限定(Coors vs 通常アウェイ、投手内対応)で、
各投手のアウェイでのGB%・BB%(=その投手の一般的な特性、Coors非依存)が、
Coorsでのwoba悪化幅を予測するかを検定する。"""
import sys
sys.stdout.reconfigure(encoding="utf-8")
import pandas as pd, numpy as np
from scipy import stats
pd.set_option("display.width", 240)

def load(p,yr):
    d=pd.read_parquet(p); d=d[d["game_type"]=="R"].copy(); d["year"]=yr
    d["is_home"]=np.where(d["inning_topbot"]=="Top", d["home_team"], d["away_team"])==d["home_team"]
    d["team"]=np.where(d["is_home"], d["home_team"], d["away_team"])
    d["coors"]=d["home_team"].eq("COL")
    return d
raw=pd.concat([load("../data/statcast_2025.parquet",2025),
               load("../data/statcast_2026.parquet",2026)], ignore_index=True)

# ビジター投手のみ(ロッキーズは除く。Coors=アウェイ試合として投げた投手)
vis = raw[raw.team!="COL"].copy()
D = vis[(~vis.is_home)&(vis.home_team!="COL")]   # 通常アウェイ(基準)
C = vis[(~vis.is_home)&(vis.home_team=="COL")]   # クアーズ(アウェイとして)

pa_D = D[D.events.notna()&(D.events!="")]
pa_C = C[C.events.notna()&(C.events!="")]

# 各投手の"通常アウェイでの"GB%とBB%(Coors非依存の一般的特性)
bb_D = D[D.bb_type.notna()]
gbpct = bb_D.groupby("pitcher").agg(n_bb=("bb_type","size"), gb=("bb_type", lambda s:(s=="ground_ball").mean()))
bbpct = pa_D.groupby("pitcher").agg(n_pa=("events","size"), bb=("events", lambda s: s.isin(["walk","intent_walk"]).mean()))

# 各投手のCoors wOBA差(C vs D, 投手内対応)
def wobastats(t):
    g=t.groupby("pitcher").agg(num=("woba_value","sum"), den=("woba_denom","sum"))
    return g[g.den>0]
gD=wobastats(pa_D); gC=wobastats(pa_C)
j=gD.join(gC, lsuffix="_D", rsuffix="_C", how="inner")
j["wobaD"]=j.num_D/j.den_D; j["wobaC"]=j.num_C/j.den_C
j=j.join(gbpct[["gb","n_bb"]]).join(bbpct[["bb","n_pa"]])
j=j[(j.den_D>=80)&(j.den_C>=15)&(j.n_bb>=20)&(j.n_pa>=80)]
j["gap"]=j.wobaC-j.wobaD   # 正=Coorsで悪化
print(f"対象投手: {len(j)}")

r1=stats.pearsonr(j.gb, j.gap)
r2=stats.pearsonr(j.bb, j.gap)
print(f"\nアウェイGB% vs Coors悪化幅: r={r1[0]:+.3f}  p={r1[1]:.4f}")
print(f"アウェイBB% vs Coors悪化幅: r={r2[0]:+.3f}  p={r2[1]:.4f}")

# GB%上位/下位で比較
med=j.gb.median()
hi,lo = j[j.gb>=med], j[j.gb<med]
print(f"\nGB%上位半分(n={len(hi)}, 中央値GB%={100*hi.gb.median():.1f}%): Coors悪化幅平均={hi.gap.mean():+.4f}")
print(f"GB%下位半分(n={len(lo)}, 中央値GB%={100*lo.gb.median():.1f}%): Coors悪化幅平均={lo.gap.mean():+.4f}")
t=stats.ttest_ind(hi.gap, lo.gap, equal_var=False)
print(f"  差の検定: p={t.pvalue:.4f}")

medb=j.bb.median()
hib,lob = j[j.bb<medb], j[j.bb>=medb]  # 低BB%=好走定
print(f"\nBB%が低い(制球が良い)半分(n={len(hib)}, 中央値BB%={100*hib.bb.median():.1f}%): Coors悪化幅平均={hib.gap.mean():+.4f}")
print(f"BB%が高い半分(n={len(lob)}, 中央値BB%={100*lob.bb.median():.1f}%): Coors悪化幅平均={lob.gap.mean():+.4f}")
t2=stats.ttest_ind(hib.gap, lob.gap, equal_var=False)
print(f"  差の検定: p={t2.pvalue:.4f}")

# 重回帰: gap ~ GB% + BB%
sub=j[["gb","bb","gap"]].dropna()
X=np.column_stack([np.ones(len(sub)), sub.gb, sub.bb]); y=sub.gap.values
beta,_,_,_=np.linalg.lstsq(X,y,rcond=None)
resid=y-X@beta; dof=len(sub)-3; s2=(resid**2).sum()/dof
se=np.sqrt(np.diag(s2*np.linalg.inv(X.T@X)))
print(f"\n重回帰 gap ~ GB% + BB%  (n={len(sub)})")
for i,nm in enumerate(["切片","GB%","BB%"]):
    tt=beta[i]/se[i]; pv=2*(1-stats.t.cdf(abs(tt),dof))
    print(f"  {nm}: beta={beta[i]:+.4f}  t={tt:+.2f}  p={pv:.4f}")
