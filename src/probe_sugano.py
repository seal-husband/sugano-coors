import sys
sys.stdout.reconfigure(encoding="utf-8")
import pandas as pd
from pybaseball import playerid_lookup, statcast_pitcher, cache
cache.enable()

pd.set_option("display.width", 200)

ids = playerid_lookup("sugano", "tomoyuki")
print(ids[["name_first","name_last","key_mlbam","key_fangraphs","mlb_played_first","mlb_played_last"]].to_string())

pid = int(ids["key_mlbam"].iloc[0])
df = statcast_pitcher("2026-03-01", "2026-09-02", pid)
print("rows:", len(df))
if len(df):
    print("date range:", df["game_date"].min(), "->", df["game_date"].max())
    print("\n-- teams (home_team/away_team by game) --")
    g = df.groupby(["game_pk"]).agg(d=("game_date","first"), home=("home_team","first"), away=("away_team","first"), inn_tb=("inning_topbot","first"))
    print(g.head(10).to_string())
    print("\nn games:", g.shape[0])
    print("\n-- pitch mix --")
    print(df["pitch_type"].value_counts(dropna=False).to_string())
    df.to_parquet("../data/sugano_2026.parquet")
