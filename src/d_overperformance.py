"""D: 「打球の質より良い結果」は偶然か。ブートストラップCIと過年度の再現性で確かめる。"""
import sys
sys.stdout.reconfigure(encoding="utf-8")
import pandas as pd, numpy as np
pd.set_option("display.width", 240)
rng = np.random.default_rng(0)

df = pd.read_parquet("../data/statcast_2026.parquet")
df = df[df["game_type"]=="R"].copy()
pa = df[df["events"].notna() & (df["events"]!="") & df["estimated_woba_using_speedangle"].notna()].copy()
pa["coors"] = pa["home_team"].eq("COL")
pa["gap"] = pa["woba_value"] - pa["estimated_woba_using_speedangle"]   # 正=打球の質より悪い結果(投手不利)

def boot(x, n=20000):
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    if len(x) < 10: return (np.nan,)*3
    idx = rng.integers(0, len(x), size=(n, len(x)))
    m = x[idx].mean(axis=1)
    return x.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5)

print("=== 実wOBA - xwOBA (打球発生打席、正=投手にとって不利) ===")
groups = {
 "菅野 @COL": pa[(pa.pitcher==608372)&pa.coors],
 "菅野 @他球場": pa[(pa.pitcher==608372)&~pa.coors],
 "他のCOL投手 @COL": pa[pa.coors & (pa.inning_topbot=="Top") & (pa.pitcher!=608372)],
 "ビジター投手 @COL": pa[pa.coors & (pa.inning_topbot=="Bot")],
 "全投手 @COL以外": pa[~pa.coors],
}
for k, v in groups.items():
    m, lo, hi = boot(v["gap"])
    print(f"  {k:<18} n={len(v):>6}  gap={m:+.4f}  95%CI[{lo:+.4f}, {hi:+.4f}]")

# 菅野@COL と「クアーズ基準線」の差を直接ブートストラップ
a = pa[(pa.pitcher==608372)&pa.coors]["gap"].dropna().values
base = pa[pa.coors & (pa.pitcher!=608372)]["gap"].dropna().values
d = np.array([rng.choice(a, len(a), replace=True).mean() - rng.choice(base, len(base), replace=True).mean() for _ in range(20000)])
print(f"\n菅野@COL - クアーズ他投手: 差={a.mean()-base.mean():+.4f}  95%CI[{np.percentile(d,2.5):+.4f}, {np.percentile(d,97.5):+.4f}]  p(両側)≈{2*min((d>0).mean(),(d<0).mean()):.4f}")

# 全打席ベース(三振・四球込み)の同種指標: 実wOBA vs xwOBA
pa2 = df[df["events"].notna() & (df["events"]!="")].copy()
pa2["coors"]=pa2["home_team"].eq("COL")
def woba_pair(t):
    x = t["estimated_woba_using_speedangle"]
    # 打球なしの打席(K/BB/HBP)はwoba_valueをそのまま期待値に使う(Savantのxwoba定義)
    xx = x.fillna(t["woba_value"])
    return t["woba_value"].sum()/t["woba_denom"].sum(), xx.sum()/t["woba_denom"].sum()
for k, v in {"菅野@COL":pa2[(pa2.pitcher==608372)&pa2.coors], "菅野@他":pa2[(pa2.pitcher==608372)&~pa2.coors],
             "COL投手@COL":pa2[pa2.coors&(pa2.inning_topbot=="Top")&(pa2.pitcher!=608372)],
             "ビジター@COL":pa2[pa2.coors&(pa2.inning_topbot=="Bot")]}.items():
    w, xw = woba_pair(v)
    print(f"  {k:<12} PA={len(v):>6}  実wOBA={w:.4f}  xwOBA={xw:.4f}  差={w-xw:+.4f}")

# 打球の到達地点: 外野に飛んだ打球の距離とアウト率
b = pa[pa["hit_distance_sc"].notna() & (pa["launch_angle"]>=10)].copy()
b["out"] = ~b["events"].isin(["single","double","triple","home_run"])
print("\n=== フライ/ライナー(LA>=10)の飛距離とアウト率 ===")
for k, v in {"菅野@COL":b[(b.pitcher==608372)&b.coors], "菅野@他":b[(b.pitcher==608372)&~b.coors],
             "他投手@COL":b[b.coors&(b.pitcher!=608372)], "全投手@他球場":b[~b.coors]}.items():
    print(f"  {k:<12} n={len(v):>6} 平均飛距離={v['hit_distance_sc'].mean():6.1f}ft  アウト率={100*v['out'].mean():5.1f}%  HR%={100*(v.events=='home_run').mean():4.1f}%")
