"""仮説2の第一段: 菅野個人の球種別変化量を Coors(home_team==COL) と それ以外で比較する。
release_speed は空気密度の影響を受けないはず(リリース直後の計測)なので偽陽性チェックに使う。"""
import sys
sys.stdout.reconfigure(encoding="utf-8")
import pandas as pd, numpy as np
from scipy import stats
pd.set_option("display.width", 220)

df = pd.read_parquet("../data/sugano_2026.parquet")
df = df[df["game_type"] == "R"].copy()
df = df.dropna(subset=["pitch_type", "pfx_z", "pfx_x"])
df["coors"] = df["home_team"].eq("COL")
df["pfx_z_in"] = df["pfx_z"] * 12
df["pfx_x_in"] = df["pfx_x"] * 12
# 投手視点で「腕側への横変化」を正にそろえる(菅野は右投げなのでpfx_xの符号そのまま)
print("p_throws:", df["p_throws"].unique(), "| rows:", len(df))
print("games: Coors", df.loc[df.coors,"game_pk"].nunique(), "/ other", df.loc[~df.coors,"game_pk"].nunique())

rows = []
for pt, g in df.groupby("pitch_type"):
    if len(g) < 40: continue
    a, b = g[g.coors], g[~g.coors]
    if len(a) < 15 or len(b) < 15: continue
    def col(c):
        t = stats.ttest_ind(a[c], b[c], equal_var=False)
        return a[c].mean(), b[c].mean(), a[c].mean()-b[c].mean(), t.pvalue
    z = col("pfx_z_in"); x = col("pfx_x_in"); v = col("release_speed")
    rows.append(dict(pitch=pt, n_coors=len(a), n_other=len(b),
                     vz_coors=z[0], vz_other=z[1], d_pfxz=z[2], p_z=z[3],
                     d_pfxx=x[2], p_x=x[3],
                     velo_coors=v[0], velo_other=v[1], d_velo=v[2], p_v=v[3]))
r = pd.DataFrame(rows).sort_values("vz_other", ascending=False)
print("\n=== 菅野: Coors vs それ以外の球場 (変化量は inch, 正=浮き上がり) ===")
print(r.round(3).to_string(index=False))
print("\n注: d_pfxz は Coors - その他。理論上ここは全球種で負(空気が薄く Magnus が弱い)になり、")
print("    絶対値は |pfx_z| が大きい球種ほど大きくなるはず。d_velo は 0 近傍であるべき(偽陽性チェック)。")

# 相対損失: |pfx_z| に対する減少率
r["rel_loss_pct"] = 100 * r["d_pfxz"] / r["vz_other"]
print("\n--- 縦変化の減少量 vs 元の大きさ ---")
print(r[["pitch","n_coors","n_other","vz_other","d_pfxz","rel_loss_pct","p_z"]].round(3).to_string(index=False))
r.to_csv("../output/h2_sugano_movement.csv", index=False)
