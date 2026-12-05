import sys
sys.stdout.reconfigure(encoding="utf-8")
import pandas as pd, numpy as np
from pybaseball import pitching_stats, cache
cache.enable()
pd.set_option("display.width", 250)

fg = pitching_stats(2026, qual=20)
print("FG rows:", len(fg))
s = fg[fg["Name"].str.contains("Sugano", case=False, na=False)]
cols = [c for c in ["Name","Team","W","L","G","GS","IP","ERA","FIP","xFIP","SIERA","WHIP","K/9","BB/9","K%","BB%","K-BB%","HR/9","HR/FB","BABIP","LOB%","GB%","FB%","LD%","Barrel%","HardHit%","EV","WAR","RA9-WAR","tERA"] if c in fg.columns]
print(s[cols].to_string())

# リーグ内での位置(規定投球回相当: IP>=80)
pool = fg[fg["IP"] >= 80].copy()
print("\npool (IP>=80):", len(pool))
if len(s):
    row = s.iloc[0]
    print("\n-- Sugano percentile among IP>=80 (higher pct = better for that stat's direction shown) --")
    for c in ["ERA","FIP","xFIP","SIERA","WHIP","K%","BB%","K-BB%","HR/9","BABIP","LOB%","GB%","Barrel%","HardHit%","EV","WAR"]:
        if c in pool.columns and pd.notna(row.get(c)):
            v = row[c]
            pct = (pool[c] < v).mean()*100
            print(f"  {c:>9}: {v:>8.3f}   pct_of_pitchers_below={pct:5.1f}%")
