"""走者あり/なしで菅野の配球・ゾーンが変わるか(仮説1の(b): 走者を置いてからの被害抑制が本物か)"""
import sys
sys.stdout.reconfigure(encoding="utf-8")
import pandas as pd, numpy as np
from scipy import stats
pd.set_option("display.width", 220)

df = pd.read_parquet("../data/sugano_2026.parquet")
df = df[(df["game_type"]=="R") & df["pitch_type"].notna()].copy()
df["n_on"] = df[["on_1b","on_2b","on_3b"]].notna().sum(axis=1)
df["ron"] = np.where(df["n_on"]>0, "走者あり", "走者なし")

print("=== 球種構成 (%) ===")
mix = pd.crosstab(df["pitch_type"], df["ron"], normalize="columns").mul(100).round(1)
mix["差"] = (mix["走者あり"]-mix["走者なし"]).round(1)
print(mix.sort_values("走者なし", ascending=False).to_string())
print("\nn:", df["ron"].value_counts().to_string())

print("\n=== 投球の高さ plate_z (ft) / ストライクゾーン下端との相対位置 ===")
df["z_rel"] = (df["plate_z"] - df["sz_bot"]) / (df["sz_top"] - df["sz_bot"])  # 0=下端, 1=上端
for lab, g in df.groupby("ron"):
    print(f"  {lab}: plate_z={g['plate_z'].mean():.3f}  z_rel={g['z_rel'].mean():.3f}  低め(z_rel<0.25)={100*(g['z_rel']<0.25).mean():.1f}%")
t = stats.ttest_ind(df.loc[df.ron=="走者あり","z_rel"].dropna(), df.loc[df.ron=="走者なし","z_rel"].dropna(), equal_var=False)
print(f"  z_rel t-test p={t.pvalue:.4f}")

print("\n=== 球種別・走者状況別の被打球の質 ===")
bb = df[df["launch_speed"].notna()]
q = bb.groupby(["ron"]).agg(BBE=("launch_speed","size"), EV=("launch_speed","mean"), LA=("launch_angle","mean"),
      HardHit=("launch_speed", lambda s:(s>=95).mean()*100))
q["Barrel%"] = bb.groupby("ron").apply(lambda t: 100*((t["launch_speed"]>=98)&(t["launch_angle"].between(26,30))).mean(), include_groups=False)
print(q.round(2).to_string())

print("\n=== カウント別FS使用率 ===")
df["cnt"] = df["balls"].astype(str)+"-"+df["strikes"].astype(str)
fs = df.groupby("cnt").agg(n=("pitch_type","size"), FS=("pitch_type", lambda s:(s=="FS").mean()*100))
print(fs[fs.n>=50].round(1).to_string())
