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

gb=bb[bb.bb_type=="ground_ball"].copy()
gb["is_hit"]=gb.events.isin(["single","double","triple","home_run"])

rows=[]
for lab,t in [("ホーム(クアーズ)",gb[gb.coors]),("アウェイ",gb[~gb.coors])]:
    rows.append(dict(
        区分=lab, ゴロ総数=len(t), 安打=int(t.is_hit.sum()), 安打率=100*t.is_hit.mean(),
        平均EV=t.launch_speed.mean(), EV中央値=t.launch_speed.median(),
        HardHit_pct=100*(t.launch_speed>=95).mean(),
        平均xwOBA=t["estimated_woba_using_speedangle"].mean(),
        実wOBA=t.woba_value.sum()/t.woba_denom.sum() if t.woba_denom.sum()>0 else np.nan,
        平均LA=t.launch_angle.mean()))
R=pd.DataFrame(rows).set_index("区分")
print("="*110)
print("菅野のゴロ(2026年)：ホーム vs アウェイ — 結果と打球の質")
print("="*110)
print(R.round(3).to_string())

h,a = gb[gb.coors], gb[~gb.coors]
tev = stats.ttest_ind(h.launch_speed.dropna(), a.launch_speed.dropna(), equal_var=False)
txw = stats.ttest_ind(h["estimated_woba_using_speedangle"].dropna(), a["estimated_woba_using_speedangle"].dropna(), equal_var=False)
tla = stats.ttest_ind(h.launch_angle.dropna(), a.launch_angle.dropna(), equal_var=False)
print(f"\nEVの差の検定: t={tev.statistic:.2f} p={tev.pvalue:.4f}")
print(f"xwOBAの差の検定: t={txw.statistic:.2f} p={txw.pvalue:.4f}")
print(f"LAの差の検定: t={tla.statistic:.2f} p={tla.pvalue:.4f}")

# 安打率の差が二項検定で有意か
n_h, n_a = len(h), len(a)
hit_h, hit_a = int(h.is_hit.sum()), int(a.is_hit.sum())
ct = np.array([[hit_h, n_h-hit_h],[hit_a, n_a-hit_a]])
chi = stats.chi2_contingency(ct)
fisher = stats.fisher_exact(ct)
print(f"\n安打率の差の検定: Fisher p={fisher[1]:.4f}  chi2 p={chi.pvalue:.4f}")

# EVビン別の安打率(同じ強さの打球でも結果が違うか)
print("\n=== EVビン別の安打率(打球の強さを揃えた比較) ===")
gb2 = gb.dropna(subset=["launch_speed"]).copy()
gb2["evbin"] = pd.cut(gb2.launch_speed, [0,70,85,95,130])
for lab,t in [("ホーム",gb2[gb2.coors]),("アウェイ",gb2[~gb2.coors])]:
    print(f"  {lab}:")
    for b,g in t.groupby("evbin", observed=True):
        if len(g)==0: continue
        print(f"    {b}: n={len(g):>3}  安打率={100*g.is_hit.mean():5.1f}%")
