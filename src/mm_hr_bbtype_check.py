import sys
sys.stdout.reconfigure(encoding="utf-8")
import pandas as pd
SUG=608372
df=pd.read_parquet("../data/statcast_2026.parquet")
df=df[(df.pitcher==SUG)&(df.game_type=="R")&(df.events=="home_run")].copy()
df["coors"]=df.home_team.eq("COL")
print(df.groupby(["coors","bb_type"]).size())
print("\ntotal HR:", len(df), "home:", df.coors.sum(), "away:", (~df.coors).sum())
