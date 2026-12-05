"""全体平均LA(ゴロ・フライ・ライナー・ポップ込み)が下がった件を、
フライ自体のLAが小さくなったのか(within)、ゴロが増えて全体平均を押し下げただけなのか(mix)、
wOBAと同じ枠組みで分解する。"""
import sys
sys.stdout.reconfigure(encoding="utf-8")
import pandas as pd, numpy as np
from scipy import stats
pd.set_option("display.width", 240)
SUG=608372
df=pd.read_parquet("../data/statcast_2026.parquet")
df=df[(df.pitcher==SUG)&(df.game_type=="R")].copy()
df["coors"]=df.home_team.eq("COL")
bb=df[df.bb_type.notna()&df.launch_angle.notna()].copy()

print(f"打球総数(LA有): ホーム={bb.coors.sum()}  アウェイ={(~bb.coors).sum()}")
print(f"全体平均LA: ホーム={bb[bb.coors].launch_angle.mean():.2f}°  アウェイ={bb[~bb.coors].launch_angle.mean():.2f}°  "
      f"(参考: FanGraphs記載値 12.6° / 17.5°)")

order=["ground_ball","fly_ball","line_drive","popup"]
jp={"ground_ball":"ゴロ","fly_ball":"フライ","line_drive":"ライナー","popup":"ポップ"}

def stats_by(coors_val):
    t=bb[bb.coors==coors_val]; n=len(t)
    g=t.groupby("bb_type").agg(n=("launch_angle","size"), v=("launch_angle","mean"))
    g["w"]=g["n"]/n
    return g.reindex(order).fillna(0), n
gh,nh=stats_by(True); ga,na=stats_by(False)

print("\nカテゴリ別 w(構成比)とv(平均LA):")
comp=pd.DataFrame({"w_home":gh.w,"v_home":gh.v,"w_away":ga.w,"v_away":ga.v})
comp.index=[jp[c] for c in comp.index]
print(comp.round(3).to_string())

LA_home=(gh.w*gh.v).sum(); LA_away=(ga.w*ga.v).sum()
print(f"\n算出した全体平均LA: ホーム={LA_home:.2f}°  アウェイ={LA_away:.2f}°  差={LA_home-LA_away:+.2f}°")

mix_a=((gh.w-ga.w)*ga.v).sum(); mix_h=((gh.w-ga.w)*gh.v).sum()
within_a=(ga.w*(gh.v-ga.v)).sum(); within_h=(gh.w*(gh.v-ga.v)).sum()
mix_sym=(mix_a+mix_h)/2; within_sym=(within_a+within_h)/2
print(f"\n=== 分解 ===")
print(f"  mix効果(構成比の変化だけ、ゴロが増えた分)    = {mix_sym:+.2f}°  ({100*mix_sym/(LA_home-LA_away):.1f}%)")
print(f"  within効果(各カテゴリ自身のLA変化だけ)       = {within_sym:+.2f}°  ({100*within_sym/(LA_home-LA_away):.1f}%)")
print(f"  合計 = {mix_sym+within_sym:+.2f}°")

print("\nカテゴリ別within内訳(構成比はHome固定):")
wb = gh.w*(gh.v-ga.v)
for c in order: print(f"  {jp[c]:<4}: {wb[c]:+.3f}°")

print("\n=== フライ自身のLA(カテゴリ内)の差の検定 ===")
fb=bb[bb.bb_type=="fly_ball"]
t=stats.ttest_ind(fb[fb.coors].launch_angle, fb[~fb.coors].launch_angle, equal_var=False)
print(f"  ホーム平均={fb[fb.coors].launch_angle.mean():.2f}°  アウェイ平均={fb[~fb.coors].launch_angle.mean():.2f}°  p={t.pvalue:.4f}")
