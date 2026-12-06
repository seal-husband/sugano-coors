"""
Build this project's data/ files from statcast-data instead of fetching them from Baseball Savant.

statcast-data (a separate, private repository) holds one parquet per season with every
regular-season and postseason pitch (all 119 Savant columns). This script cuts out what the
analysis scripts here read, in the same file names, columns and types the pybaseball fetch
scripts wrote, so nothing else has to change:

  data/statcast_2025.parquet                2025, March 18 - November 2 (what fetch_2025.py fetched)
  data/statcast_2026.parquet                2026 through September 28 (fetch_league.py + gg2_refresh_2026_final.py)
  data/statcast_2026_through_0902.parquet   2026 through September 2 (the snapshot the README's numbers come from)
  data/sugano_2026.parquet                  Sugano's 2026 pitches through September 2, all columns (probe_sugano.py)

data/era_xera_panel.parquet (Savant's xERA leaderboard) is not in statcast-data: make it with
ddd_persistent_outperformers.py as before.

Differences from the pybaseball files: statcast-data has no spring-training games (game_type S);
the analyses keep game_type == "R" only, so they see the same pitches. Savant revises some
values after the fact (e.g. delta_run_exp), so numbers can move slightly from the original run.

Where statcast-data is: the environment variable STATCAST_DATA, or else statcast-data/data
next to this repository. Existing files are kept unless --force is given.

Usage (run from src/, like the other scripts):
    python from_statcast_data.py
    python from_statcast_data.py --force
"""
import os, sys, argparse
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
OUT = os.path.join(REPO, "data")
SOURCE = os.environ.get("STATCAST_DATA", os.path.join(os.path.dirname(REPO), "statcast-data", "data"))

SUGANO = 608372
COLS = ["game_date", "game_pk", "game_type", "home_team", "away_team", "inning", "inning_topbot",
        "pitcher", "batter", "player_name", "p_throws", "stand", "pitch_type", "pitch_name",
        "release_speed", "release_spin_rate", "release_extension", "release_pos_x", "release_pos_z",
        "spin_axis", "pfx_x", "pfx_z", "vx0", "vy0", "vz0", "ax", "ay", "az", "plate_x", "plate_z", "zone",
        "sz_top", "sz_bot", "balls", "strikes", "outs_when_up", "on_1b", "on_2b", "on_3b",
        "at_bat_number", "pitch_number", "description", "events", "type", "bb_type",
        "launch_speed", "launch_angle", "hit_distance_sc", "hc_x", "hc_y",
        "estimated_woba_using_speedangle", "estimated_ba_using_speedangle", "estimated_slg_using_speedangle",
        "woba_value", "woba_denom", "babip_value", "iso_value", "delta_run_exp"]


def season(year):
    path = os.path.join(SOURCE, "statcast_%d.parquet" % year)
    if not os.path.exists(path):
        sys.exit("見つからない: %s（statcast-data を隣に clone するか、STATCAST_DATA で場所を指定する）" % path)
    d = pd.read_parquet(path)
    d["game_date"] = pd.to_datetime(d["game_date"])       # pybaseball gives datetime64, not date
    for c in d.columns:                                    # and plain object strings with NaN, not pd.NA
        if isinstance(d[c].dtype, pd.StringDtype):
            d[c] = d[c].astype(object).where(d[c].notna(), np.nan)
    return d


def write(df, name, force):
    path = os.path.join(OUT, name)
    if os.path.exists(path) and not force:
        print("skip  %s（すでにある。作り直すなら --force）" % name)
        return
    df.reset_index(drop=True).to_parquet(path, index=False)
    print("wrote %s: %d rows, %s -> %s, game_type %s" % (
        name, len(df), df.game_date.min().date(), df.game_date.max().date(), df.game_type.value_counts().to_dict()))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--force", action="store_true", help="overwrite files that already exist")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    print("statcast-data:", SOURCE)

    d25 = season(2025)
    d25 = d25[(d25.game_date >= "2025-03-18") & (d25.game_date <= "2025-11-02")]
    write(d25[COLS], "statcast_2025.parquet", a.force)
    del d25

    d26 = season(2026)
    write(d26.loc[d26.game_date <= "2026-09-28", COLS], "statcast_2026.parquet", a.force)
    write(d26.loc[d26.game_date <= "2026-09-02", COLS], "statcast_2026_through_0902.parquet", a.force)
    write(d26[(d26.pitcher == SUGANO) & (d26.game_date <= "2026-09-02")], "sugano_2026.parquet", a.force)


if __name__ == "__main__":
    main()
