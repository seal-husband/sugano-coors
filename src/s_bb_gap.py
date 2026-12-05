"""仮説1の精緻化を2つに分けて検定する。
主張A: BB%が低い投手ほど『実測 − 期待』の乖離が大きい(期待値指標の系統的バイアス)
主張B: 制球が良い投手ほど、走者の有無でロケーションを変え、走者ありで打球の質を落とせる
2025+2026 の投手シーズンで検定する。"""
import sys
sys.stdout.reconfigure(encoding="utf-8")
import pandas as pd, numpy as np
from scipy import stats
pd.set_option("display.width", 250)
SUG=608372
ABE={"single","double","triple","home_run","strikeout","strikeout_double_play","field_out","force_out",
     "grounded_into_double_play","double_play","triple_play","fielders_choice","fielders_choice_out","field_error","other_out"}
TB={"single":1,"double":2,"triple":3,"home_run":4}

def load(p,yr):
    d=pd.read_parquet(p); d=d[d["game_type"]=="R"].copy(); d["year"]=yr
    d["on"]=d[["on_1b","on_2b","on_3b"]].notna().sum(axis=1)>0
    return d
raw=pd.concat([load("../data/statcast_2025.parquet",2025),
               load("../data/statcast_2026.parquet",2026)], ignore_index=True)
print(f"{len(raw):,}球")

# --- 球単位のロケーション指標 ---
pit=raw.dropna(subset=["plate_x","plate_z","sz_top","sz_bot","zone"]).copy()
pit["inzone"]=pit["zone"].between(1,9)
zc=(pit["sz_top"]+pit["sz_bot"])/2
pit["dist"]=np.hypot(pit["plate_x"], (pit["plate_z"]-zc))          # ゾーン中心からの距離(ft)
loc=pit.groupby(["pitcher","year","on"]).agg(n=("dist","size"), zone=("inzone","mean"), dist=("dist","mean")).reset_index()
L=loc.pivot_table(index=["pitcher","year"], columns="on", values=["n","zone","dist"])
L.columns=[f"{a}|{'ON' if b else 'EM'}" for a,b in L.columns]; L=L.dropna()
L=L[(L["n|EM"]>=300)&(L["n|ON"]>=200)]
L["Δzone"]=(L["zone|ON"]-L["zone|EM"])*100        # 正=走者ありでゾーン内に多く投げる
L["Δdist"]=(L["dist|ON"]-L["dist|EM"])*12         # 正=走者ありで中心から遠い(inch)

# --- 打席単位の成績 ---
pa=raw[raw["events"].notna()&(raw["events"]!="")].copy()
pa["is_ab"]=pa["events"].isin(ABE); pa["tb"]=pa["events"].map(TB).fillna(0.0)
pa["hit"]=pa["events"].isin(TB).astype(float)
pa["is_k"]=pa["events"].isin(["strikeout","strikeout_double_play"])
pa["bb"]=pa["events"].isin(["walk","intent_walk"]).astype(float)
pa["xw"]=pa["estimated_woba_using_speedangle"]
ab=pa[pa["is_ab"]&(pa["estimated_slg_using_speedangle"].notna()|pa["is_k"])].copy()
ab["xtb"]=ab["estimated_slg_using_speedangle"].fillna(0.0); ab["xhit"]=ab["estimated_ba_using_speedangle"].fillna(0.0)
ab["iso"]=ab["tb"]-ab["hit"]; ab["xiso"]=ab["xtb"]-ab["xhit"]

def line(t):
    tt=ab[(ab.pitcher==t.name[0])&(ab.year==t.name[1])]
    return None
rows=[]
for (pid,yr),t in pa.groupby(["pitcher","year"]):
    if len(t)<300: continue
    A=ab[(ab.pitcher==pid)&(ab.year==yr)]
    if len(A)<200: continue
    bip=t[t["xw"].notna()]
    if len(bip)<150: continue
    e,o=A[~A.on],A[A.on]
    rows.append(dict(pitcher=pid, year=yr, PA=len(t),
        BBpct=100*t["bb"].mean(), Kpct=100*t["is_k"].mean(),
        velo=t["release_speed"].mean(),
        gap_woba=(t["woba_value"].sum()/t["woba_denom"].sum()) - (t["xw"].fillna(t["woba_value"]).sum()/t["woba_denom"].sum()),
        gap_slg=A["tb"].mean()-A["xtb"].mean(),
        xISO=A["xiso"].mean(),
        dxISO=(o["xiso"].mean()-e["xiso"].mean()) if (len(o)>=50 and len(e)>=80) else np.nan))
D=pd.DataFrame(rows).set_index(["pitcher","year"]).join(L[["Δzone","Δdist","zone|EM","zone|ON","dist|EM","dist|ON"]], how="inner")
print(f"対象 投手シーズン: {len(D)}  (2025 {(D.index.get_level_values('year')==2025).sum()} / 2026 {(D.index.get_level_values('year')==2026).sum()})")

def rep(x,y,lab,d=D):
    s=d[[x,y]].dropna()
    r=stats.pearsonr(s[x],s[y])
    print(f"  {lab:<46} r={r[0]:+.3f}  p={r[1]:.4f}  n={len(s)}")

print("\n"+"="*92); print("【主張A】BB%が低いほど『実測 − 期待』の乖離が大きいか"); print("="*92)
rep("BBpct","gap_woba","BB% vs 実wOBA−xwOBA")
rep("BBpct","gap_slg","BB% vs 実SLG−xSLG")
D["abs_gap"]=D["gap_woba"].abs()
rep("BBpct","abs_gap","BB% vs |実wOBA−xwOBA| (希釈効果の検証)")
def ols(dep, regs):
    sub=D[regs+[dep]].dropna()
    Xm=np.column_stack([np.ones(len(sub))]+[sub[c].values for c in regs]); ym=sub[dep].values
    beta,_,_,_=np.linalg.lstsq(Xm,ym,rcond=None)
    resid=ym-Xm@beta; dof=len(sub)-len(regs)-1; s2=(resid**2).sum()/dof
    se=np.sqrt(np.diag(s2*np.linalg.inv(Xm.T@Xm)))
    r2=1-(resid**2).sum()/((ym-ym.mean())**2).sum()
    print("\n  重回帰 " + dep + " ~ " + " + ".join(regs) + f"   (n={len(sub)}, R2={r2:.4f})")
    for i,k in enumerate(["切片"]+regs):
        t=beta[i]/se[i]; pv=2*(1-stats.t.cdf(abs(t),dof))
        print(f"    {k:>8}: beta={beta[i]:+.6f}  t={t:+.2f}  p={pv:.4f}")
ols("gap_woba",["BBpct","Kpct","velo"])
ols("gap_slg",["BBpct","Kpct","velo"])

print("\n"+"="*92); print("【主張B】制球が良い投手ほど走者の有無でロケーションを変えるか"); print("="*92)
print(f"  リーグ全体: 走者ありでZone%は {D['Δzone'].mean():+.2f}pt、中心からの距離は {D['Δdist'].mean():+.3f}inch 変化")
print(f"    (Zone%差の検定 p={stats.ttest_1samp(D['Δzone'].dropna(),0).pvalue:.4f} / 距離差 p={stats.ttest_1samp(D['Δdist'].dropna(),0).pvalue:.4f})")
rep("BBpct","Δzone","BB% vs Δ Zone%(走者あり−なし)")
rep("BBpct","Δdist","BB% vs Δ 中心からの距離")
rep("Δdist","dxISO","Δ距離 vs ΔxISO  ←機構が働くならここが負")
rep("Δzone","dxISO","Δ Zone% vs ΔxISO")
rep("BBpct","dxISO","BB% vs ΔxISO  ←主張Bの直接の予測")

print("\n"+"="*92); print("【菅野の位置】"); print("="*92)
for yr in [2025,2026]:
    if (SUG,yr) not in D.index: continue
    s=D.loc[(SUG,yr)]
    print(f"  {yr}: BB%={s.BBpct:.2f}  gap_wOBA={s.gap_woba:+.4f}  gap_SLG={s.gap_slg:+.4f}  "
          f"Δzone={s['Δzone']:+.2f}pt  Δdist={s['Δdist']:+.3f}in  ΔxISO={s.dxISO:+.4f}")
    for c in ["BBpct","gap_woba","gap_slg","Δzone","Δdist"]:
        print(f"      {c:>9}: 百分位 {100*(D[c]<s[c]).mean():5.1f}%")
D.to_csv("../output/bb_gap_location.csv")
