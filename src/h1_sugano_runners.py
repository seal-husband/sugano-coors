"""仮説1: BB%の低さが「走者なしでの被長打」に効いているか。
被弾時の走者状況、走者有無別の被wOBA/被xwOBA、残塁率を見る。"""
import sys
sys.stdout.reconfigure(encoding="utf-8")
import pandas as pd, numpy as np
pd.set_option("display.width", 220)

df = pd.read_parquet("../data/sugano_2026.parquet")
df = df[df["game_type"] == "R"].copy()
df["coors"] = df["home_team"].eq("COL")
df["n_on"] = df[["on_1b","on_2b","on_3b"]].notna().sum(axis=1)

# 打席終了行のみ
pa = df[df["events"].notna() & (df["events"] != "")].copy()
print("PA (events rows):", len(pa))
print("\n=== 被本塁打27本の走者状況 ===")
hr = pa[pa["events"] == "home_run"]
print("HR:", len(hr))
print(hr["n_on"].value_counts().sort_index().rename("HR count").to_frame().assign(
    share=lambda t: (t["HR count"]/len(hr)*100).round(1)).to_string())
print("→ ソロ本塁打の割合: {:.1f}%  (打点換算 {} 点 / {}本)".format(
    (hr["n_on"]==0).mean()*100, int((hr["n_on"]+1).sum()), len(hr)))
print("Coors別:", hr.groupby("coors")["n_on"].agg(["size","mean"]).to_string())

print("\n=== 走者状況別の被成績 ===")
pa["ron"] = np.where(pa["n_on"]>0, "走者あり", "走者なし")
g = pa.groupby("ron").apply(lambda t: pd.Series({
    "PA": len(t),
    "wOBA": (t["woba_value"].sum()/t["woba_denom"].sum()) if t["woba_denom"].sum() else np.nan,
    "xwOBA": t["estimated_woba_using_speedangle"].mean(),
    "BB%": (t["events"]=="walk").mean()*100,
    "K%": t["events"].isin(["strikeout","strikeout_double_play"]).mean()*100,
    "HR%": (t["events"]=="home_run").mean()*100,
    "XBH%": t["events"].isin(["double","triple","home_run"]).mean()*100,
}), include_groups=False)
print(g.round(4).to_string())

print("\n=== 残塁率(LOB%)の計算 ===")
H = pa["events"].isin(["single","double","triple","home_run"]).sum()
BB = (pa["events"]=="walk").sum(); IBB=(pa["events"]=="intent_walk").sum()
HBP = (pa["events"]=="hit_by_pitch").sum(); HR = (pa["events"]=="home_run").sum()
R = 76  # StatsAPI 実失点
print(f"H={H} BB={BB} IBB={IBB} HBP={HBP} HR={HR} R={R}")
lob = (H+BB+IBB+HBP-R)/(H+BB+IBB+HBP-1.4*HR)*100
print(f"LOB% = {lob:.1f}%   (リーグ平均は概ね 72% 前後)")

print("\n=== 打球種別(全体) ===")
bb = pa[pa["bb_type"].notna()]
print(bb["bb_type"].value_counts(normalize=True).mul(100).round(1).to_string())
print("BBE:", len(bb))
