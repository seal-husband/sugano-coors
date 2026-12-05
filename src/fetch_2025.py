"""2026シーズンのStatcast全球データを日単位で頑健に取得する。
statcast()の一括取得は途中の壊れたレスポンスで全体が落ちるので、1日ずつ try/except で回す。"""
import sys, datetime as dt
sys.stdout.reconfigure(encoding="utf-8")
import pandas as pd
from pybaseball import statcast, cache
cache.enable()

COLS = ["game_date","game_pk","game_type","home_team","away_team","inning","inning_topbot",
    "pitcher","batter","player_name","p_throws","stand",
    "pitch_type","pitch_name","release_speed","release_spin_rate","release_extension",
    "release_pos_x","release_pos_z","spin_axis","pfx_x","pfx_z","vx0","vy0","vz0","ax","ay","az",
    "plate_x","plate_z","zone","sz_top","sz_bot",
    "balls","strikes","outs_when_up","on_1b","on_2b","on_3b",
    "at_bat_number","pitch_number","description","events","type","bb_type",
    "launch_speed","launch_angle","hit_distance_sc","hc_x","hc_y",
    "estimated_woba_using_speedangle","estimated_ba_using_speedangle","estimated_slg_using_speedangle",
    "woba_value","woba_denom","babip_value","iso_value","delta_run_exp"]

start = dt.date(2025, 3, 18); end = dt.date(2025, 11, 2)
parts, failed = [], []
d = start
while d <= end:
    s = d.isoformat()
    try:
        x = statcast(start_dt=s, end_dt=s, verbose=False)
        if x is not None and len(x):
            parts.append(x[[c for c in COLS if c in x.columns]])
    except Exception as e:
        failed.append((s, type(e).__name__))
    d += dt.timedelta(days=1)

df = pd.concat(parts, ignore_index=True)
print("rows:", len(df), "| days ok:", len(parts), "| days failed:", len(failed), flush=True)
print("failed days:", failed, flush=True)
df.to_parquet("../data/statcast_2025.parquet", index=False)
print("game_type:\n", df["game_type"].value_counts().to_string(), flush=True)
print("date range:", df["game_date"].min(), "->", df["game_date"].max(), flush=True)
