import sys
sys.stdout.reconfigure(encoding="utf-8")
import pandas as pd, numpy as np
from scipy import stats
pd.set_option("display.width", 240)
SUG=608372
df=pd.read_parquet("../data/statcast_2026.parquet")
df=df[(df.pitcher==SUG)&(df.game_type=="R")].copy()
df["coors"]=df.home_team.eq("COL")
bb=df[df.bb_type.notna()].copy()

fb=bb[bb.bb_type=="fly_ball"].copy()
fb["is_hit"]=fb.events.isin(["single","double","triple","home_run"])
fb["is_hr"]=fb.events.eq("home_run")

rows=[]
for lab,t in [("ホーム(クアーズ)",fb[fb.coors]),("アウェイ",fb[~fb.coors])]:
    rows.append(dict(
        区分=lab, フライ総数=len(t), 安打=int(t.is_hit.sum()), 安打率=100*t.is_hit.mean(),
        HR=int(t.is_hr.sum()), HR率=100*t.is_hr.mean(),
        平均EV=t.launch_speed.mean(), EV中央値=t.launch_speed.median(),
        HardHit_pct=100*(t.launch_speed>=95).mean(),
        平均LA=t.launch_angle.mean(),
        平均xwOBA=t["estimated_woba_using_speedangle"].mean(),
        実wOBA=t.woba_value.sum()/t.woba_denom.sum() if t.woba_denom.sum()>0 else np.nan,
        平均飛距離=t.hit_distance_sc.mean()))
R=pd.DataFrame(rows).set_index("区分")
print("="*120)
print("菅野のフライ(2026年)：ホーム vs アウェイ — 結果と打球の質")
print("="*120)
print(R.round(3).to_string())

h,a = fb[fb.coors], fb[~fb.coors]
for col,lab in [("launch_speed","EV"),("estimated_woba_using_speedangle","xwOBA"),("launch_angle","LA"),("hit_distance_sc","飛距離")]:
    t=stats.ttest_ind(h[col].dropna(), a[col].dropna(), equal_var=False)
    print(f"{lab}の差の検定: t={t.statistic:.2f} p={t.pvalue:.4f}  (Home平均={h[col].mean():.2f}, Away平均={a[col].mean():.2f})")

n_h, n_a = len(h), len(a)
hr_h, hr_a = int(h.is_hr.sum()), int(a.is_hr.sum())
ct = np.array([[hr_h, n_h-hr_h],[hr_a, n_a-hr_a]])
print(f"\nHR率の差: Fisher p={stats.fisher_exact(ct)[1]:.4f}")

print("\n=== EVビン別のHR率(打球の強さを揃えた比較) ===")
fb2 = fb.dropna(subset=["launch_speed"]).copy()
fb2["evbin"] = pd.cut(fb2.launch_speed, [0,90,98,105,130])
for lab,t in [("ホーム",fb2[fb2.coors]),("アウェイ",fb2[~fb2.coors])]:
    print(f"  {lab}:")
    for b,g in t.groupby("evbin", observed=True):
        if len(g)==0: continue
        print(f"    {b}: n={len(g):>3}  HR率={100*g.is_hr.mean():5.1f}%  平均飛距離={g.hit_distance_sc.mean():.0f}ft")

print("\n=== LAビン別のHR率 ===")
fb2["labin"] = pd.cut(fb2.launch_angle, [10,20,25,30,35,50])
for lab,t in [("ホーム",fb2[fb2.coors]),("アウェイ",fb2[~fb2.coors])]:
    print(f"  {lab}:")
    for b,g in t.groupby("labin", observed=True):
        if len(g)==0: continue
        print(f"    {b}: n={len(g):>3}  HR率={100*g.is_hr.mean():5.1f}%")

print("\n=== 全打球種を横並びで(参考、GBの表と同じ列) ===")
for bt in ["ground_ball","fly_ball","line_drive"]:
    t=bb[bb.bb_type==bt]
    for lab,g in [("ホーム",t[t.coors]),("アウェイ",t[~t.coors])]:
        print(f"  {bt:<12} {lab}: n={len(g):>3}  平均EV={g.launch_speed.mean():5.1f}  平均LA={g.launch_angle.mean():6.1f}  "
              f"平均xwOBA={g['estimated_woba_using_speedangle'].mean():.3f}  実wOBA={g.woba_value.sum()/g.woba_denom.sum() if g.woba_denom.sum()>0 else float('nan'):.3f}")
