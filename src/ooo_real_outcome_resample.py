"""菅野のゴロ(クアーズ、n=100)について、EV・LA・打球方向の組み合わせを保ったまま、
Qualified投手プール(菅野を除く)から『似た打球が実際に記録した結果』をリサンプルする。
xwOBAのようなモデル予測ではなく、実際に起きた結果の集合から引き直す点が肝。"""
import sys
sys.stdout.reconfigure(encoding="utf-8")
import pandas as pd, numpy as np
from scipy import stats
pd.set_option("display.width", 240)
SUG=608372
rng=np.random.default_rng(71)

df=pd.read_parquet("../data/statcast_2026.parquet")
df=df[df.game_type=="R"].copy()
df["coors"]=df.home_team.eq("COL")

# Qualified投手プール: 2026年に300打者以上に対戦した投手(先発級)
pa_all=df[df.events.notna()&(df.events!="")]
tbf=pa_all.groupby("pitcher").size()
qualified = tbf[tbf>=300].index

bb=df[df.bb_type.notna()&df.hc_x.notna()&df.hc_y.notna()&df.stand.notna()&df.launch_speed.notna()&df.launch_angle.notna()].copy()
bb["spray"]=np.degrees(np.arctan2(bb.hc_x-125.42, 198.27-bb.hc_y))
bb["adj"]=np.where(bb.stand=="R", -bb.spray, bb.spray)
bb["is_hit"]=bb.events.isin(["single","double","triple","home_run"]).astype(int)

# プール: qualified投手全員のゴロ(菅野を除く)
pool = bb[(bb.bb_type=="ground_ball")&bb.pitcher.isin(qualified)&(bb.pitcher!=SUG)].copy()
print(f"プール(qualified投手、菅野除く)のゴロ数: {len(pool)}  投手数: {pool.pitcher.nunique()}")
print(f"プール全体の安打率: {100*pool.is_hit.mean():.1f}%")

# 菅野のクアーズでのゴロ
sug = bb[(bb.pitcher==SUG)&bb.coors&(bb.bb_type=="ground_ball")].copy()
print(f"\n菅野@クアーズのゴロ: n={len(sug)}  実際の安打数={int(sug.is_hit.sum())}  安打率={100*sug.is_hit.mean():.1f}%")

# 標準化してKNNでマッチング(EV, LA, adj方向)
feat_cols=["launch_speed","launch_angle","adj"]
mu = pool[feat_cols].mean(); sd = pool[feat_cols].std()
Xpool = ((pool[feat_cols]-mu)/sd).astype(float).values
Xsug = ((sug[feat_cols]-mu)/sd).astype(float).values

K=150  # 各打球につき類似球150件を候補プールにする
NBOOT=8000
sim_hits = np.zeros(NBOOT, dtype=int)
neighbor_outcomes = []  # 各打球ごとの類似球の安打率(検算用)
for i in range(len(sug)):
    d = np.sqrt(((Xpool - Xsug[i])**2).sum(axis=1))
    idx = np.argpartition(d, K)[:K]
    outcomes = pool.iloc[idx].is_hit.values
    neighbor_outcomes.append(outcomes.mean())
    draws = rng.choice(outcomes, size=NBOOT, replace=True)
    sim_hits += draws

actual = int(sug.is_hit.sum())
print(f"\n類似球(近傍K={K})に基づく各打球の平均期待安打率: {100*np.mean(neighbor_outcomes):.1f}%  "
      f"(単純EV/LAビン平均とほぼ一致するはず)")
print(f"\nリサンプル分布: 平均={sim_hits.mean():.2f}  SD={sim_hits.std():.2f}")
print(f"実際の安打数: {actual}")
p = (sim_hits <= actual).mean()
print(f"P(シミュレーション安打数 <= 実際の{actual}) = {p:.4f}  ← 片側p値")
p2 = 2*min(p, 1-p)
print(f"両側p値 ≈ {p2:.4f}")
print(f"\n分布の分位点: 5%={np.percentile(sim_hits,5):.0f}  25%={np.percentile(sim_hits,25):.0f}  "
      f"50%={np.percentile(sim_hits,50):.0f}  75%={np.percentile(sim_hits,75):.0f}  95%={np.percentile(sim_hits,95):.0f}")

print("\n度数分布(安打数ごとの出現割合、上位):")
vals,counts = np.unique(sim_hits, return_counts=True)
for v,c in zip(vals,counts):
    if c/NBOOT>=0.01:
        marker = " ← 実際の値" if v==actual else ""
        print(f"  安打{v:>2}本: {100*c/NBOOT:5.1f}%{marker}")
