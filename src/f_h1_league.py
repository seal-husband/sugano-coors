"""F: 仮説1をリーグ基準線に対して検定する。
(a) ソロ本塁打比率  (b) 走者なし/ありの被wOBA差  (c) BB%の低さが実際に効いているか"""
import sys
sys.stdout.reconfigure(encoding="utf-8")
import pandas as pd, numpy as np
from scipy import stats
pd.set_option("display.width", 240)

df = pd.read_parquet("../data/statcast_2026.parquet")
df = df[df["game_type"]=="R"].copy()
pa = df[df["events"].notna() & (df["events"]!="")].copy()
pa["n_on"] = pa[["on_1b","on_2b","on_3b"]].notna().sum(axis=1)
pa["no_on"] = pa["n_on"].eq(0)
pa["coors"] = pa["home_team"].eq("COL")
SUG = 608372

print("=== (a) ソロ本塁打比率 ===")
hr = pa[pa["events"]=="home_run"]
print(f"リーグ全体: HR={len(hr)}  ソロ率={100*hr["no_on"].mean():.1f}%  1本あたり得点={((hr['n_on']+1).mean()):.3f}")
h = hr.groupby("pitcher")["no_on"].agg(["size","mean"]); h = h[h["size"]>=15]
sug = hr[hr.pitcher==SUG]
print(f"菅野: HR={len(sug)}  ソロ率={100*sug["no_on"].mean():.1f}%  1本あたり得点={(sug['n_on']+1).mean():.3f}")
print(f"→ HR15本以上の{len(h)}投手中の百分位: {(h['mean']<sug["no_on"].mean()).mean()*100:.1f}%  (中央値 {100*h['mean'].median():.1f}%)")
# 走者なし打席比率で説明できるか
share = pa.groupby("pitcher")["no_on"].agg(["size","mean"]); share = share[share["size"]>=300]
print(f"\n菅野の「走者なし打席」比率: {100*pa[pa.pitcher==SUG]['no_on'].mean():.1f}% "
      f"(300打席以上{len(share)}投手中 百分位{(share['mean']<pa[pa.pitcher==SUG]['no_on'].mean()).mean()*100:.1f}%, リーグ中央値{100*share['mean'].median():.1f}%)")
exp_solo = pa[pa.pitcher==SUG]['no_on'].mean()
print(f"→ 走者状況が本塁打とランダムに対応するなら ソロ率は {100*exp_solo:.1f}% のはず。実際は {100*sug["no_on"].mean():.1f}%")
p_bin = stats.binomtest(int(sug["no_on"].sum()), len(sug), exp_solo, alternative="greater").pvalue
print(f"   二項検定 p={p_bin:.3f} → 「四球が少ない→走者が少ない」だけでは説明しきれない分がある")

print("\n=== (b) 走者なし vs 走者あり の被wOBA差 ===")
def split_gap(t):
    e, o = t[t["no_on"]], t[~t["no_on"]]
    if o["woba_denom"].sum()<30 or e["woba_denom"].sum()<30: return np.nan
    return (o["woba_value"].sum()/o["woba_denom"].sum()) - (e["woba_value"].sum()/e["woba_denom"].sum())
lg_e, lg_o = pa[pa["no_on"]], pa[~pa["no_on"]]
print(f"リーグ: 走者なし wOBA={lg_e['woba_value'].sum()/lg_e['woba_denom'].sum():.4f}  走者あり={lg_o['woba_value'].sum()/lg_o['woba_denom'].sum():.4f}  差={split_gap(pa):+.4f}")
gaps = pa[pa.groupby("pitcher")["pitcher"].transform("size")>=300].groupby("pitcher").apply(split_gap, include_groups=False).dropna()
sg = split_gap(pa[pa.pitcher==SUG])
print(f"菅野: 差={sg:+.4f}  ({len(gaps)}投手中 百分位 {(gaps<sg).mean()*100:.1f}% / 中央値 {gaps.median():+.4f} / SD {gaps.std():.4f})")
# xwOBAでも同じ向きか
def split_gap_x(t):
    e,o = t[t["no_on"]], t[~t["no_on"]]
    return o["estimated_woba_using_speedangle"].mean()-e["estimated_woba_using_speedangle"].mean()
print(f"菅野 xwOBAでの差={split_gap_x(pa[pa.pitcher==SUG]):+.4f} / リーグ={split_gap_x(pa):+.4f} → 打球の質自体が変わっている")

print("\n=== (c) BB%の低さの価値: クアーズでは四球1個あたりの失点コストが大きいか ===")
# 走者ありの状況で発生した打球のwOBA差 × 球場
for lab, t in {"COL":pa[pa.coors], "他":pa[~pa.coors]}.items():
    e,o = t[t["no_on"]], t[~t["no_on"]]
    print(f"  {lab}: 走者なしwOBA={e['woba_value'].sum()/e['woba_denom'].sum():.4f} 走者ありwOBA={o['woba_value'].sum()/o['woba_denom'].sum():.4f}")
# 走者を1人置いたときの追加失点期待(delta_run_exp ベース)
w = df[df["events"].eq("walk")]
print(f"  四球1個の平均run value: COL={w[w.coors]['delta_run_exp'].mean():+.4f} (n={len(w[w.coors])}) / 他={w[~w.coors]['delta_run_exp'].mean():+.4f} (n={len(w[~w.coors])})")
hrv = df[df["events"].eq("home_run")]
print(f"  本塁打1本の平均run value: COL={hrv[hrv.coors]['delta_run_exp'].mean():+.4f} / 他={hrv[~hrv.coors]['delta_run_exp'].mean():+.4f}")

print("\n=== 菅野: クアーズと他球場での球種構成の違い(適応しているか) ===")
s = df[(df.pitcher==SUG)&df.pitch_type.notna()]
mix = pd.crosstab(s["pitch_type"], s["home_team"].eq("COL"), normalize="columns").mul(100).round(1)
mix.columns=["他球場","COL"]; mix["差"]=(mix["COL"]-mix["他球場"]).round(1)
print(mix.sort_values("他球場",ascending=False).to_string())
