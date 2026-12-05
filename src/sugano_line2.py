import sys, traceback
sys.stdout.reconfigure(encoding="utf-8")
import pandas as pd
from pybaseball import cache
import pybaseball as pb
cache.enable()
pd.set_option("display.width", 250)

def show(name, fn, *a, **k):
    print(f"\n===== {name} =====")
    try:
        df = fn(*a, **k)
        print("rows:", len(df), "| cols:", list(df.columns)[:40])
        m = df.astype(str).apply(lambda r: r.str.contains("Sugano", case=False, na=False).any(), axis=1)
        print(df[m].to_string())
        return df
    except Exception as e:
        print("FAILED:", type(e).__name__, str(e)[:200])
        return None

show("bref pitching_stats_bref", pb.pitching_stats_bref, 2026)
show("savant percentile ranks", pb.statcast_pitcher_percentile_ranks, 2026)
show("savant expected stats", pb.statcast_pitcher_expected_stats, 2026, 100)
