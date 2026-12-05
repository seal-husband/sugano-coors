import sys
sys.stdout.reconfigure(encoding="utf-8")
import pandas as pd, numpy as np
pd.set_option("display.width", 240)
df = pd.read_parquet("../data/era_xera_panel.parquet")
df = df[df.pa>=150].copy()
df["metric"] = 1 - df.xera/df.era   # 正=ERAがxERAより良い(菅野型)、負=ERAがxERAより悪い

print("="*90); print("(A) 単年ランキング: 1-xERA/ERA が高い順(全期間2018-2026、150PA以上)"); print("="*90)
top = df.sort_values("metric", ascending=False).head(25)
print(top[["year","name","pa","era","xera","metric"]].round(3).to_string(index=False))

print("\n"+"="*90); print("(B) 単年ランキング: 低い順(参考、ERAがxERAより著しく悪い)"); print("="*90)
bot = df.sort_values("metric").head(10)
print(bot[["year","name","pa","era","xera","metric"]].round(3).to_string(index=False))

print("\n"+"="*90); print("(C) 複数年(4シーズン以上)平均ランキング: 1-xERA/ERA が高い順"); print("="*90)
g = df.groupby("player_id").agg(name=("name","first"), n_seasons=("year","size"),
    mean_era=("era","mean"), mean_metric=("metric","mean"),
    years=("year", lambda s: "-".join(map(str,sorted(s.tolist())))))
g = g[g.n_seasons>=4].sort_values("mean_metric", ascending=False).head(25)
print(g.round(3).to_string())

print("\n"+"="*90); print("(D) 菅野の位置"); print("="*90)
sug = df[df.name.str.contains("Sugano", na=False)]
print(sug[["year","era","xera","metric"]].round(3).to_string(index=False))
rank26 = (df[df.year==2026].metric > sug[sug.year==2026].metric.values[0]).sum()+1
n26 = (df.year==2026).sum()
print(f"\n2026年、150PA以上{n26}投手中、菅野の順位: {rank26}位 (metric={sug[sug.year==2026].metric.values[0]:+.3f})")
