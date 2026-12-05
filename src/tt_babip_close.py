import sys
sys.stdout.reconfigure(encoding="utf-8")
import pandas as pd, numpy as np
SUG=608372
df=pd.read_parquet("../data/statcast_2026.parquet")
df=df[(df.pitcher==SUG)&(df.game_type=="R")].copy()
df["coors"]=df.home_team.eq("COL")
pa=df[df.events.notna()&(df.events!="")].copy()
# BABIP = (H-HR)/(AB-K-HR+SF)
AB_EVENTS={"single","double","triple","home_run","strikeout","strikeout_double_play","field_out","force_out",
    "grounded_into_double_play","double_play","triple_play","fielders_choice","fielders_choice_out","field_error","other_out"}
for lab,t in [("ホーム",pa[pa.coors]),("アウェイ",pa[~pa.coors])]:
    ab=t[t.events.isin(AB_EVENTS)]
    h=t.events.isin(["single","double","triple"]).sum()
    hr=(t.events=="home_run").sum()
    k=t.events.isin(["strikeout","strikeout_double_play"]).sum()
    sf=(t.events=="sac_fly").sum()
    babip=h/(len(ab)-k-hr+sf)
    print(f"  {lab}: BABIP(本塁打除く)={babip:.3f}  (H={h}, AB={len(ab)}, K={k}, HR={hr}, SF={sf})")
