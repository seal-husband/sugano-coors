"""複数年のERA/xERAをリーグ全体で取得し、
菅野のように継続的にERAがxERAを大きく下回る(良い)投手がいるか探す。"""
import sys
sys.stdout.reconfigure(encoding="utf-8")
import pandas as pd, numpy as np
from pybaseball import statcast_pitcher_expected_stats, cache
cache.enable()
pd.set_option("display.width", 240)

years = list(range(2018, 2027))
frames=[]
for y in years:
    try:
        d = statcast_pitcher_expected_stats(y, 30)
        d["year"]=y
        frames.append(d)
        print(f"{y}: {len(d)}人取得")
    except Exception as e:
        print(f"{y}: 失敗 {e}")
df = pd.concat(frames, ignore_index=True)
df = df.rename(columns={"last_name, first_name":"name"})
df["gap"] = df["era"] - df["xera"]   # 負=ERAがxERAより良い(菅野型)
df.to_parquet("../data/era_xera_panel.parquet", index=False)
print(f"\n合計行数: {len(df)}")
print(df[["year","name","player_id","pa","bip","era","xera","gap"]].head())
