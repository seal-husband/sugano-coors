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
bb["is_hit"]=bb.events.isin(["single","double","triple","home_run"])
bb["is_hr"]=bb.events.eq("home_run")

order=["ground_ball","fly_ball","line_drive","popup"]
jp={"ground_ball":"ゴロ","fly_ball":"フライ","line_drive":"ライナー","popup":"ポップ"}

n_h_total=len(bb[bb.coors]); n_a_total=len(bb[~bb.coors])
print(f"打球総数: ホーム={n_h_total}  アウェイ={n_a_total}\n")

rows=[]
for bt in order:
    for lab,coors_val in [("ホーム",True),("アウェイ",False)]:
        t=bb[(bb.bb_type==bt)&(bb.coors==coors_val)]
        n_total = n_h_total if coors_val else n_a_total
        rows.append(dict(
            打球種=jp[bt], 区分=lab, n=len(t), 構成比=100*len(t)/n_total,
            安打=int(t.is_hit.sum()), 安打率=100*t.is_hit.mean() if len(t) else np.nan,
            HR=int(t.is_hr.sum()), HR率=100*t.is_hr.mean() if len(t) else np.nan,
            平均EV=t.launch_speed.mean(), 平均LA=t.launch_angle.mean(),
            平均xwOBA=t["estimated_woba_using_speedangle"].mean(),
            実wOBA=(t.woba_value.sum()/t.woba_denom.sum()) if t.woba_denom.sum()>0 else np.nan,
            平均飛距離=t.hit_distance_sc.mean()))
R=pd.DataFrame(rows)
print("="*130)
print("菅野の全打球種(2026年)：ホーム vs アウェイ")
print("="*130)
print(R.round(3).to_string(index=False))

print("\n"+"="*80)
print("構成比の変化(ホーム-アウェイ、ポイント)")
print("="*80)
piv=R.pivot(index="打球種", columns="区分", values="構成比")
piv=piv.reindex([jp[b] for b in order])
piv["差(ホーム-アウェイ)"]=piv["ホーム"]-piv["アウェイ"]
print(piv.round(1).to_string())
print(f"\n差の合計(検算、0になるはず): {piv['差(ホーム-アウェイ)'].sum():+.1f}")

print("\n"+"="*80)
print("ライナー(LD)の差の検定")
print("="*80)
ld=bb[bb.bb_type=="line_drive"]
h,a=ld[ld.coors], ld[~ld.coors]
for col,lab in [("launch_speed","EV"),("estimated_woba_using_speedangle","xwOBA"),("launch_angle","LA")]:
    t=stats.ttest_ind(h[col].dropna(), a[col].dropna(), equal_var=False)
    print(f"  {lab}: t={t.statistic:.2f} p={t.pvalue:.4f}")
n_h,n_a=len(h),len(a); hit_h,hit_a=int(h.is_hit.sum()),int(a.is_hit.sum())
ct=np.array([[hit_h,n_h-hit_h],[hit_a,n_a-hit_a]])
print(f"  安打率 Fisher p={stats.fisher_exact(ct)[1]:.4f}")
