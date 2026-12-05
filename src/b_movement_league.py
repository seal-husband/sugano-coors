"""B: 仮説2をリーグ全体で検証。同一投手・同一球種で Coors と それ以外の pfx_z を対応づけ、
球種ごとに「クアーズで失う縦変化(inch)」を推定する。投手固定なのでアーム特性の交絡は消える。"""
import sys
sys.stdout.reconfigure(encoding="utf-8")
import pandas as pd, numpy as np
from scipy import stats
pd.set_option("display.width", 220)

df = pd.read_parquet("../data/statcast_2026.parquet")
df = df[(df["game_type"]=="R") & df["pitch_type"].notna() & df["pfx_z"].notna()].copy()
df["coors"] = df["home_team"].eq("COL")
df["pfx_z_in"] = df["pfx_z"]*12
df["pfx_x_in"] = df["pfx_x"]*12

MIN_N = 25
g = df.groupby(["pitcher","pitch_type","coors"]).agg(
    n=("pfx_z_in","size"), z=("pfx_z_in","mean"), x=("pfx_x_in","mean"), v=("release_speed","mean")).reset_index()
w = g.pivot_table(index=["pitcher","pitch_type"], columns="coors", values=["n","z","x","v"])
w.columns = [f"{a}_{'C' if b else 'O'}" for a,b in w.columns]
w = w.dropna()
w = w[(w["n_C"]>=MIN_N) & (w["n_O"]>=MIN_N)]
w["dz"] = w["z_C"]-w["z_O"]; w["dx"] = w["x_C"]-w["x_O"]; w["dv"] = w["v_C"]-w["v_O"]
print(f"対応が取れた 投手×球種 の組: {len(w)}  (各側 {MIN_N}球以上)  投手数: {w.index.get_level_values(0).nunique()}")

rows=[]
for pt, s in w.groupby(level="pitch_type"):
    if len(s) < 15: continue
    t = stats.ttest_1samp(s["dz"], 0)
    tv = stats.ttest_1samp(s["dv"], 0)
    rows.append(dict(球種=pt, 組数=len(s),
        pfxz_他=s["z_O"].mean(), pfxz_COL=s["z_C"].mean(), Δpfxz=s["dz"].mean(),
        相対損失pct=100*s["dz"].mean()/s["z_O"].mean() if abs(s["z_O"].mean())>0.5 else np.nan,
        p=t.pvalue, Δ球速=s["dv"].mean(), p_球速=tv.pvalue))
r = pd.DataFrame(rows).sort_values("pfxz_他", ascending=False)
print("\n=== リーグ全体: 同一投手内 Coors - 他球場 の縦変化差 (inch) ===")
print(r.round(3).to_string(index=False))

# 「|pfx_z|が大きい球種ほど絶対損失が大きい」を回帰で確認
sub = w.reset_index()
sub = sub[sub["pitch_type"].isin(r["球種"])]
sl = stats.linregress(sub["z_O"], sub["dz"])
print(f"\n投手×球種レベルの回帰: Δpfxz = {sl.intercept:.3f} + {sl.slope:.4f} * pfxz_他   (r={sl.rvalue:.3f}, p={sl.pvalue:.2e}, n={len(sub)})")
print(f"→ 傾き {sl.slope:.4f} は「元の縦変化の約{abs(sl.slope)*100:.1f}%を失う」ことを意味する(空気密度比とほぼ一致するはず)")

# 菅野を同じ枠組みに置く
sug = w.reset_index(); sug = sug[sug["pitcher"]==608372]
print("\n=== 菅野(608372)の各球種 ===")
print(sug[["pitch_type","n_C","n_O","z_O","z_C","dz","dv"]].round(3).to_string(index=False))
print("\n=== 菅野のΔpfxz がリーグ分布のどこか (球種別パーセンタイル、0=最も大きく失う) ===")
for _, rr in sug.iterrows():
    pool = w.reset_index(); pool = pool[pool["pitch_type"]==rr["pitch_type"]]
    if len(pool) < 15: continue
    pct = (pool["dz"] < rr["dz"]).mean()*100
    # 期待損失(回帰から)との差
    exp = sl.intercept + sl.slope*rr["z_O"]
    print(f"  {rr['pitch_type']}: Δ={rr['dz']:+.3f} in / リーグ中央値 {pool['dz'].median():+.3f} / 百分位 {pct:4.1f}% / 回帰期待 {exp:+.3f} → 残差 {rr['dz']-exp:+.3f}")
w.to_csv("../output/movement_paired.csv")
r.to_csv("../output/movement_by_pitchtype.csv", index=False)
