"""前回のfffターンで、持続組のソート順が逆になっていたバグを修正して出し直す。
metric = 1 - xERA/ERA。ERAがxERAより良い(菅野型)ほど、この値は負に大きくなる。"""
import sys
sys.stdout.reconfigure(encoding="utf-8")
import pandas as pd, numpy as np
pd.set_option("display.width", 240)
df = pd.read_parquet("../data/era_xera_panel.parquet")
df = df[df.pa>=150].copy()
df["metric"] = 1 - df.xera/df.era

# 検算: 菅野2026 (era=5.20, xera=6.81, ERAの方が良い=菅野型) は負の大きな値になるはず
sug=df[df.name.str.contains("Sugano", na=False)]
print("検算(菅野):"); print(sug[["year","era","xera","metric"]].round(3).to_string(index=False))
assert sug[sug.year==2026].metric.values[0] < 0, "符号がおかしい"
print("→ 負の値。ERAがxERAより良い方向で符号は正しい。\n")

print("="*90); print("(A) 単年ランキング: metricが低い順(=ERAがxERAより著しく良い、菅野型)"); print("="*90)
top = df.sort_values("metric").head(25)
print(top[["year","name","pa","era","xera","metric"]].round(3).to_string(index=False))

print("\n"+"="*90); print("(B) 複数年(4シーズン以上)平均: metricが低い順(=持続的にERAがxERAを上回る投手)"); print("="*90)
g = df.groupby("player_id").agg(name=("name","first"), n_seasons=("year","size"),
    mean_era=("era","mean"), mean_metric=("metric","mean"), n_neg=("metric", lambda s:(s<0).sum()))
g = g[g.n_seasons>=4].sort_values("mean_metric").head(25)
g["neg_rate"]=100*g.n_neg/g.n_seasons
print(g.round(3).to_string())
print(f"\n修正後の持続組(上位25)平均ERA: {g.mean_era.mean():.2f}  (リーグ全体平均: {df.era.mean():.2f})")

print("\n"+"="*90); print("(C) 菅野の順位(2026年、150PA以上)"); print("="*90)
d26=df[df.year==2026].sort_values("metric")
d26=d26.reset_index(drop=True)
sug_rank = d26[d26.name.str.contains("Sugano",na=False)].index[0]+1
print(f"2026年 {len(d26)}投手中 {sug_rank}位 (下から数えて最も良い方)")
print(d26.iloc[max(0,sug_rank-4):sug_rank+3][["name","era","xera","metric"]].round(3).to_string(index=False))
