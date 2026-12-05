"""E: (1) 選択バイアスの補正: 全投手の中で菅野のgapがどのくらい珍しいか
     (2) 再現性: 2025年(オリオールズ)でも同じ傾向か
     (3) gapの内訳: どの打球種で稼いでいるのか"""
import sys
sys.stdout.reconfigure(encoding="utf-8")
import pandas as pd, numpy as np
from pybaseball import statcast_pitcher, cache
cache.enable()
pd.set_option("display.width", 240)

df = pd.read_parquet("../data/statcast_2026.parquet")
df = df[df["game_type"]=="R"].copy()
pa = df[df["events"].notna() & (df["events"]!="") & df["estimated_woba_using_speedangle"].notna()].copy()
pa["gap"] = pa["woba_value"] - pa["estimated_woba_using_speedangle"]
pa["coors"] = pa["home_team"].eq("COL")

# (1) 全投手(BBE>=200)のgap分布の中での菅野
g = pa.groupby("pitcher")["gap"].agg(["size","mean"])
g = g[g["size"]>=200]
sug_all = pa[pa.pitcher==608372]["gap"].mean()
print(f"(1) BBE>=200 の投手 {len(g)}人。gap分布: 平均{g['mean'].mean():+.4f} SD={g['mean'].std():.4f}")
print(f"    菅野(全球場) gap={sug_all:+.4f} → 百分位 {(g['mean']<sug_all).mean()*100:.1f}% (低いほど得している)")
print(f"    参考: 上位/下位5% の境界 = {g['mean'].quantile(0.05):+.4f} / {g['mean'].quantile(0.95):+.4f}")
sug_c = pa[(pa.pitcher==608372)&pa.coors]["gap"].mean()
print(f"    菅野@COLのみ gap={sug_c:+.4f} (n=266)。同じn=266でランダム抽出したときの分布と比較:")
rng=np.random.default_rng(1); allgap = pa["gap"].dropna().values
sims = np.array([rng.choice(allgap,266,replace=False).mean() for _ in range(5000)])
print(f"    → ランダム266打席の平均gap: {sims.mean():+.4f} SD={sims.std():.4f} / 菅野@COLは {(sug_c-sims.mean())/sims.std():+.2f}SD")
print(f"    699投手を同時に見たときに |z|>{abs((sug_c-sims.mean())/sims.std()):.2f} が偶然出る期待人数 ≈ {len(g)*2*(1-__import__('scipy.stats',fromlist=['norm']).norm.cdf(abs((sug_c-sims.mean())/sims.std()))):.1f}人")

# (3) gap の内訳
print("\n(3) 菅野@COL の gap 内訳 (打球種別)")
c = pa[(pa.pitcher==608372)&pa.coors]
for k, t in c.groupby("bb_type", dropna=False):
    if len(t)<10: continue
    print(f"  {str(k):<12} n={len(t):>4}  実wOBA={t['woba_value'].mean():.3f}  xwOBA={t['estimated_woba_using_speedangle'].mean():.3f}  gap={t['gap'].mean():+.4f}  寄与={t['gap'].sum()/len(c):+.4f}")
print("\n  同じ内訳をクアーズの他投手で:")
o = pa[pa.coors & (pa.pitcher!=608372)]
for k, t in o.groupby("bb_type", dropna=False):
    if len(t)<50: continue
    print(f"  {str(k):<12} n={len(t):>5}  実wOBA={t['woba_value'].mean():.3f}  xwOBA={t['estimated_woba_using_speedangle'].mean():.3f}  gap={t['gap'].mean():+.4f}  寄与={t['gap'].sum()/len(o):+.4f}")

# (2) 2025年
print("\n(2) 2025年(BAL)での同じ指標")
s25 = statcast_pitcher("2025-03-01","2025-11-01",608372)
s25 = s25[s25["game_type"]=="R"]
p25 = s25[s25["events"].notna() & (s25["events"]!="") & s25["estimated_woba_using_speedangle"].notna()].copy()
p25["gap"]=p25["woba_value"]-p25["estimated_woba_using_speedangle"]
print(f"  2025 BBE={len(p25)}  実wOBAcon={p25['woba_value'].mean():.4f}  xwOBAcon={p25['estimated_woba_using_speedangle'].mean():.4f}  gap={p25['gap'].mean():+.4f}")
allp = s25[s25["events"].notna()&(s25["events"]!="")]
print(f"  2025 全打席 PA={len(allp)}  実wOBA={allp['woba_value'].sum()/allp['woba_denom'].sum():.4f}")
print(f"  2025 球種構成:\n{s25['pitch_type'].value_counts(normalize=True).mul(100).round(1).to_string()}")
