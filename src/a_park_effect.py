"""A: クアーズの「ハンデ」を測る。同じ打球(EV/LA)がクアーズでどれだけ余計に得点になるか。
xwOBAはEV/LAからリーグ平均の結果を割り当てるので、park効果は「実wOBA - xwOBA」に現れる。"""
import sys
sys.stdout.reconfigure(encoding="utf-8")
import pandas as pd, numpy as np
pd.set_option("display.width", 220)

df = pd.read_parquet("../data/statcast_2026.parquet")
df = df[df["game_type"]=="R"].copy()
pa = df[df["events"].notna() & (df["events"]!="")].copy()
print("league PA:", len(pa), "| games:", pa["game_pk"].nunique())

# 球場ごとの 実wOBA - xwOBA (打球が発生した打席のみ / 全打席の両方)
bip = pa[pa["estimated_woba_using_speedangle"].notna()].copy()
def park_tbl(t, keycol="home_team"):
    g = t.groupby(keycol).apply(lambda x: pd.Series({
        "BBE": len(x),
        "wOBAcon": x["woba_value"].sum()/x["woba_denom"].sum(),
        "xwOBAcon": x["estimated_woba_using_speedangle"].mean(),
        "EV": x["launch_speed"].mean(),
        "LA": x["launch_angle"].mean(),
        "HR/BBE%": (x["events"]=="home_run").mean()*100,
        "距離": x["hit_distance_sc"].mean(),
    }), include_groups=False)
    g["差(実-x)"] = g["wOBAcon"]-g["xwOBAcon"]
    return g.sort_values("差(実-x)", ascending=False)

t = park_tbl(bip)
print("\n=== 球場別: 打球のwOBA - xwOBA (打球発生打席のみ、n=BBE) ===")
print(t.round(4).to_string())

col = t.loc["COL"]; rest = bip[bip["home_team"]!="COL"]
print(f"\nCOL: 実wOBAcon-xwOBAcon = {col['差(実-x)']:+.4f}")
print(f"他29球場平均: {(rest['woba_value'].sum()/rest['woba_denom'].sum()) - rest['estimated_woba_using_speedangle'].mean():+.4f}")
print(f"→ クアーズでは同じEV/LAの打球が wOBA換算で {col['差(実-x)'] - ((rest['woba_value'].sum()/rest['woba_denom'].sum()) - rest['estimated_woba_using_speedangle'].mean()):+.4f} 余分に得点になっている")
t.to_csv("../output/park_woba_gap.csv")

# 同じEV/LAビンでのHR率(打球の質を完全に揃える)
b = bip[(bip["launch_angle"].between(15,45)) & (bip["launch_speed"]>=90)].copy()
b["ev_bin"] = pd.cut(b["launch_speed"], [90,95,100,105,110,130])
b["la_bin"] = pd.cut(b["launch_angle"], [15,22,29,36,45])
b["is_col"] = b["home_team"].eq("COL")
b["hr"] = b["events"].eq("home_run")
piv = b.pivot_table(index=["ev_bin","la_bin"], columns="is_col", values="hr",
                    aggfunc="mean", observed=True)
cnt = b.pivot_table(index=["ev_bin","la_bin"], columns="is_col", values="launch_speed", aggfunc="size", observed=True)
out = (piv*100).round(1); out.columns=["他球場HR%","COL HR%"]
out["n_COL"]=cnt[True]; out["n_他"]=cnt[False]; out["差pt"]=(out["COL HR%"]-out["他球場HR%"]).round(1)
print("\n=== 同じEV/LAビンでの本塁打率 (打球の質を固定) ===")
print(out[out["n_COL"]>=25].to_string())
