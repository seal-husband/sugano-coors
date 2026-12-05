"""xERA/ERA - 1 (相対的な乖離率)を計算し、
『継続的にERAがxERAを下回るのはエリート投手に限られるか』を直接検定する。"""
import sys
sys.stdout.reconfigure(encoding="utf-8")
import pandas as pd, numpy as np
from scipy import stats
pd.set_option("display.width", 240)
df = pd.read_parquet("../data/era_xera_panel.parquet")
df = df[df.pa>=150].copy()
df["ratio"] = df.xera/df.era - 1   # 正=xERAがERAをX%上回る(菅野型)

print(f"対象: {len(df)}投手シーズン")
print(f"\nERA(投手の実力の代理指標)とratio(相対乖離)の相関:")
r=stats.pearsonr(df.era, df.ratio)
print(f"  r={r[0]:+.3f}  p={r[1]:.2e}  (負ならERAが低い(良い)投手ほどratioが大きい=エリート説を支持)")

# ERA十分位でratioの分布を見る
df["era_decile"]=pd.qcut(df.era, 10, labels=False)
g=df.groupby("era_decile").agg(era_range=("era", lambda s: f"{s.min():.2f}-{s.max():.2f}"),
    era_mean=("era","mean"), ratio_mean=("ratio","mean"), ratio_median=("ratio","median"), n=("ratio","size"))
print("\nERA十分位ごとのratio(0=最良ERA層、9=最悪ERA層):")
print(g.round(3).to_string())

print("\n"+"="*100)
print("複数シーズン(4年以上)の『持続組』を、ratio基準で再ランキング")
print("="*100)
g2 = df.groupby("player_id").agg(name=("name","first"), n_seasons=("year","size"),
    mean_era=("era","mean"), mean_ratio=("ratio","mean"), n_neg=("ratio", lambda s:(s<0).sum()))
g2=g2[g2.n_seasons>=4]
cand=g2.sort_values("mean_ratio").head(20)
print(cand.assign(neg_rate=lambda t: 100*t.n_neg/t.n_seasons).round(3).to_string())

print(f"\n持続組(上位20)の平均ERA: {cand.mean_era.mean():.2f}")
print(f"リーグ全体(150PA以上、全シーズン平均)のERA: {df.era.mean():.2f}")

# 持続組がエリート(低ERA)層に偏っているか: 割合比較
elite = df[df.era <= df.era.quantile(0.2)]  # ERA下位20%=エリート層
print(f"\nエリート層(ERA下位20%、閾値={df.era.quantile(0.2):.2f})でのratio平均: {elite.ratio.mean():+.3f}")
nonelite = df[df.era > df.era.quantile(0.2)]
print(f"非エリート層でのratio平均: {nonelite.ratio.mean():+.3f}")
t=stats.ttest_ind(elite.ratio, nonelite.ratio, equal_var=False)
print(f"差の検定: p={t.pvalue:.4f}")

print(f"\n菅野: 2025 ratio={df[(df.name.str.contains('Sugano',na=False))&(df.year==2025)].ratio.values}")
print(f"菅野: 2026 ratio={df[(df.name.str.contains('Sugano',na=False))&(df.year==2026)].ratio.values}")
print(f"菅野のERA: {df[df.name.str.contains('Sugano',na=False)][['year','era']].to_string(index=False)}")
elite_thresh = df.era.quantile(0.2)
print(f"エリート層の閾値(ERA<={elite_thresh:.2f})に対し、菅野のERAは{df[df.name.str.contains('Sugano',na=False)].era.tolist()}")
