"""
Bring statcast_2026.parquet up to the end of the 2026 regular season.

Same method as gg_refresh_2026.py: one day per request with try/except (a bulk request
dies on one broken response), same columns, merged on the pitch key. The day the old
snapshot ends on is fetched again, since it may have been partial. The old file is kept
as statcast_2026_through_0902.parquet.

Usage (run from src/):  python gg2_refresh_2026_final.py [end YYYY-MM-DD]
"""
import sys, os, shutil, datetime as dt
sys.stdout.reconfigure(encoding="utf-8")
import pandas as pd
from pybaseball import statcast, cache
cache.enable()
COLS = ["game_date", "game_pk", "game_type", "home_team", "away_team", "inning", "inning_topbot",
        "pitcher", "batter", "player_name", "p_throws", "stand", "pitch_type", "pitch_name",
        "release_speed", "release_spin_rate", "release_extension", "release_pos_x", "release_pos_z",
        "spin_axis", "pfx_x", "pfx_z", "vx0", "vy0", "vz0", "ax", "ay", "az", "plate_x", "plate_z", "zone",
        "sz_top", "sz_bot", "balls", "strikes", "outs_when_up", "on_1b", "on_2b", "on_3b",
        "at_bat_number", "pitch_number", "description", "events", "type", "bb_type",
        "launch_speed", "launch_angle", "hit_distance_sc", "hc_x", "hc_y",
        "estimated_woba_using_speedangle", "estimated_ba_using_speedangle", "estimated_slg_using_speedangle",
        "woba_value", "woba_denom", "babip_value", "iso_value", "delta_run_exp"]
PATH = "../data/statcast_2026.parquet"
BACKUP = "../data/statcast_2026_through_0902.parquet"

old = pd.read_parquet(PATH)
start = pd.Timestamp(old.game_date.max()).date()
end = dt.date.fromisoformat(sys.argv[1]) if len(sys.argv) > 1 else dt.date(2026, 9, 28)
print("old: %d rows, %s -> %s; fetching %s -> %s" % (len(old), old.game_date.min().date(), start, start, end), flush=True)
if not os.path.exists(BACKUP):
    shutil.copy2(PATH, BACKUP)
    print("backup:", BACKUP, flush=True)

parts, failed = [], []
d = start
while d <= end:
    s = d.isoformat()
    try:
        x = statcast(start_dt=s, end_dt=s, verbose=False)
        n = 0 if x is None else len(x)
        if n:
            parts.append(x[[c for c in COLS if c in x.columns]])
        print(s, n, flush=True)
    except Exception as e:
        failed.append(s)
        print("fail", s, repr(e)[:200], flush=True)
    d += dt.timedelta(days=1)

if parts:
    new = pd.concat(parts, ignore_index=True)
    both = pd.concat([old, new], ignore_index=True)
    both["game_date"] = pd.to_datetime(both.game_date)
    both = both.drop_duplicates(subset=["game_pk", "at_bat_number", "pitch_number", "pitcher", "batter"], keep="last")
    both.to_parquet(PATH, index=False)
    print("merged. fetched rows: %d  total: %d (was %d)" % (len(new), len(both), len(old)))
    print("date range:", both.game_date.min().date(), "->", both.game_date.max().date())
    print("game_type:", both.game_type.value_counts().to_dict())
else:
    print("no new data")
print("failed days:", failed)
