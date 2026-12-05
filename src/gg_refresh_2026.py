import sys, datetime as dt
sys.stdout.reconfigure(encoding="utf-8")
import pandas as pd
from pybaseball import statcast, cache
cache.enable()
COLS=["game_date","game_pk","game_type","home_team","away_team","inning","inning_topbot",
    "pitcher","batter","player_name","p_throws","stand","pitch_type","pitch_name",
    "release_speed","release_spin_rate","release_extension","release_pos_x","release_pos_z",
    "spin_axis","pfx_x","pfx_z","vx0","vy0","vz0","ax","ay","az","plate_x","plate_z","zone",
    "sz_top","sz_bot","balls","strikes","outs_when_up","on_1b","on_2b","on_3b",
    "at_bat_number","pitch_number","description","events","type","bb_type",
    "launch_speed","launch_angle","hit_distance_sc","hc_x","hc_y",
    "estimated_woba_using_speedangle","estimated_ba_using_speedangle","estimated_slg_using_speedangle",
    "woba_value","woba_denom","babip_value","iso_value","delta_run_exp"]
start=dt.date(2026,9,2); end=dt.date(2026,9,4)
parts=[]; d=start
while d<=end:
    s=d.isoformat()
    try:
        x=statcast(start_dt=s,end_dt=s,verbose=False)
        if x is not None and len(x): parts.append(x[[c for c in COLS if c in x.columns]])
    except Exception as e:
        print("fail",s,e)
    d+=dt.timedelta(days=1)
if parts:
    new=pd.concat(parts,ignore_index=True)
    old=pd.read_parquet("../data/statcast_2026.parquet")
    both=pd.concat([old,new],ignore_index=True).drop_duplicates(subset=["game_pk","at_bat_number","pitch_number","pitcher","batter"])
    both.to_parquet("../data/statcast_2026.parquet",index=False)
    print("merged. new rows:",len(new),"total:",len(both))
    print("date range:",both.game_date.min(),"->",both.game_date.max())
else:
    print("no new data")
