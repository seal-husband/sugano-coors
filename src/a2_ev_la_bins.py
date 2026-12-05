"""A2: EV/LAを固定したときのクアーズ vs 他球場の結果差(HR率・長打率・単打以上率)"""
import sys
sys.stdout.reconfigure(encoding="utf-8")
import pandas as pd, numpy as np
pd.set_option("display.width", 240)

df = pd.read_parquet("../data/statcast_2026.parquet")
df = df[df["game_type"]=="R"]
b = df[df["events"].notna() & df["launch_speed"].notna() & df["launch_angle"].notna()].copy()
b["is_col"] = np.where(b["home_team"].eq("COL"), "COL", "他29球場")
b["hr"] = (b["events"]=="home_run").astype(float)
b["xbh"] = b["events"].isin(["double","triple","home_run"]).astype(float)
b["hit"] = b["events"].isin(["single","double","triple","home_run"]).astype(float)
b["ev_bin"] = pd.cut(b["launch_speed"], [0,85,90,95,100,105,130])
b["la_bin"] = pd.cut(b["launch_angle"], [-90,0,10,20,30,40,90])

print("=== 打球の質(EV/LA)を固定した上での結果差 ===")
for metric, name in [("hr","本塁打率%"),("xbh","長打率%"),("hit","安打率%")]:
    g = b.groupby(["ev_bin","la_bin","is_col"], observed=True)[metric].agg(["mean","size"]).unstack("is_col")
    g.columns = [f"{a}_{c}" for a,c in g.columns]
    need = ["mean_COL","mean_他29球場","size_COL","size_他29球場"]
    if not all(c in g.columns for c in need): continue
    g = g[g["size_COL"]>=40].copy()
    g["COL"] = (g["mean_COL"]*100).round(1); g["他"] = (g["mean_他29球場"]*100).round(1)
    g["差pt"] = (g["COL"]-g["他"]).round(1)
    g["n_COL"] = g["size_COL"].astype(int)
    print(f"\n--- {name} ---")
    print(g[["COL","他","差pt","n_COL"]].to_string())

# 全体を1つの数字に: 打球の質でマッチングした期待値との差
w = b.groupby(["ev_bin","la_bin"], observed=True).size().rename("n").reset_index()
tot = b.groupby(["ev_bin","la_bin","is_col"], observed=True).agg(hr=("hr","mean"), xbh=("xbh","mean"), hit=("hit","mean"), n=("hr","size")).reset_index()
p = tot.pivot(index=["ev_bin","la_bin"], columns="is_col")
p = p.dropna()
wts = p[("n","COL")]
for m in ["hr","xbh","hit"]:
    d = ((p[(m,"COL")]-p[(m,"他29球場")])*wts).sum()/wts.sum()*100
    print(f"\nCOLの打球構成で重み付けした {m} の差: {d:+.2f} ポイント")
