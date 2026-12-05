"""SIERA-ERAの乖離(絶対値=ブレやすさ、符号付き=方向)を、
FB%・GB%・K%・BB%・打席数(標本サイズ)で予測できるか検定する。"""
import sys
sys.stdout.reconfigure(encoding="utf-8")
import pandas as pd, numpy as np
from scipy import stats
pd.set_option("display.width", 240)

def load(p,yr):
    d=pd.read_parquet(p); d=d[d["game_type"]=="R"].copy(); d["year"]=yr
    return d
raw=pd.concat([load("../data/statcast_2025.parquet",2025),
               load("../data/statcast_2026.parquet",2026)], ignore_index=True)
pa=raw[raw.events.notna()&(raw.events!="")].copy()
pa["is_k"]=pa.events.isin(["strikeout","strikeout_double_play"])
pa["is_bb"]=pa.events.isin(["walk","intent_walk"])
pa["is_gb"]=pa.bb_type.eq("ground_ball"); pa["is_fb"]=pa.bb_type.eq("fly_ball"); pa["is_pu"]=pa.bb_type.eq("popup")
g=pa.groupby(["pitcher","year"]).agg(name=("player_name","first"), PA=("events","size"),
    K=("is_k","sum"), BB=("is_bb","sum"), GB=("is_gb","sum"), FB=("is_fb","sum"), PU=("is_pu","sum"))
g=g[g.PA>=150].copy()
g["kpa"]=g.K/g.PA; g["bbpa"]=g.BB/g.PA; g["gbpa"]=g.GB/g.PA; g["fbpa"]=g.FB/g.PA
g["net"]=(g.GB-g.FB-g.PU)/g.PA
g["SIERA"]=(6.145-16.986*g.kpa+11.434*g.bbpa-1.858*g.net+7.653*g.kpa**2-6.664*g.net**2
            +10.130*g.kpa*g.net-5.195*g.bbpa*g.net)

era_panel=pd.read_parquet("../data/era_xera_panel.parquet")
era_panel=era_panel[era_panel.year.isin([2025,2026])][["player_id","year","era"]]
g=g.reset_index().merge(era_panel, left_on=["pitcher","year"], right_on=["player_id","year"], how="inner")
g["gap"]=g.era-g.SIERA
g["absgap"]=g.gap.abs()

print(f"対象: {len(g)}投手シーズン\n")
print("="*90); print("(1) |乖離|(ブレの大きさ)を予測する変数"); print("="*90)
for col,lab in [("fbpa","FB%"),("gbpa","GB%"),("kpa","K%"),("bbpa","BB%"),("PA","打席数(標本サイズ)")]:
    r=stats.pearsonr(g[col], g.absgap)
    print(f"  {lab:<14}: r={r[0]:+.3f}  p={r[1]:.2e}")

print("\n"+"="*90); print("(2) 符号付き乖離(方向)を予測する変数"); print("="*90)
for col,lab in [("fbpa","FB%"),("gbpa","GB%"),("kpa","K%"),("bbpa","BB%")]:
    r=stats.pearsonr(g[col], g.gap)
    print(f"  {lab:<14}: r={r[0]:+.3f}  p={r[1]:.2e}")

print("\n"+"="*90); print("(3) FB%上位・下位四分位で|乖離|を比較"); print("="*90)
q1,q3 = g.fbpa.quantile([0.25,0.75])
hi=g[g.fbpa>=q3]; lo=g[g.fbpa<=q1]
print(f"  FB%上位25%(平均{100*hi.fbpa.mean():.1f}%, n={len(hi)}): |乖離|平均={hi.absgap.mean():.3f}  gap平均={hi.gap.mean():+.3f}")
print(f"  FB%下位25%(平均{100*lo.fbpa.mean():.1f}%, n={len(lo)}): |乖離|平均={lo.absgap.mean():.3f}  gap平均={lo.gap.mean():+.3f}")
t=stats.ttest_ind(hi.absgap, lo.absgap, equal_var=False)
print(f"  |乖離|の差の検定: p={t.pvalue:.4f}")

print("\n"+"="*90); print("(4) 打席数(標本サイズ)十分位ごとの|乖離|(統計的ノイズの影響を直接見る)"); print("="*90)
g["pa_decile"]=pd.qcut(g.PA,10,labels=False)
print(g.groupby("pa_decile").agg(pa_range=("PA", lambda s: f"{s.min()}-{s.max()}"), n=("PA","size"), absgap_mean=("absgap","mean")).round(3).to_string())

print("\n"+"="*90); print("(5) 重回帰: |乖離| ~ FB% + K% + 1/√PA (標本ノイズを明示的に統制)"); print("="*90)
g["inv_sqrt_pa"]=1/np.sqrt(g.PA)
X=np.column_stack([np.ones(len(g)), g.fbpa, g.kpa, g.inv_sqrt_pa])
y=g.absgap.values
beta,_,_,_=np.linalg.lstsq(X,y,rcond=None)
resid=y-X@beta; dof=len(g)-4; s2=(resid**2).sum()/dof
se=np.sqrt(np.diag(s2*np.linalg.inv(X.T@X)))
for i,nm in enumerate(["切片","FB%","K%","1/√PA"]):
    t=beta[i]/se[i]; pv=2*(1-stats.t.cdf(abs(t),dof))
    print(f"  {nm:<8}: beta={beta[i]:+.4f}  t={t:+.2f}  p={pv:.4f}")
print(f"  n={len(g)}  R2={1-(resid**2).sum()/((y-y.mean())**2).sum():.4f}")
