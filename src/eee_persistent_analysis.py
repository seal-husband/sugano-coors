import sys
sys.stdout.reconfigure(encoding="utf-8")
import pandas as pd, numpy as np
from scipy import stats
pd.set_option("display.width", 240)
df = pd.read_parquet("../data/era_xera_panel.parquet")
df = df[df.pa>=150].copy()  # 規定投球回相当に絞る

print(f"対象: {len(df)}投手シーズン(150打者以上)")
print(f"リーグ全体のgap平均: {df.gap.mean():+.3f}  SD: {df.gap.std():.3f}")

print("\n"+"="*100)
print("(1) 単年で最も極端にERAがxERAを下回った投手シーズン(全期間トップ15)")
print("="*100)
print(df.sort_values("gap").head(15)[["year","name","pa","era","xera","gap"]].round(2).to_string(index=False))

print("\n"+"="*100)
print("(2) 複数シーズンにわたって継続的にgapが負(ERA<xERA)の投手を探す")
print("="*100)
g = df.groupby("player_id").agg(name=("name","first"), n_seasons=("year","size"),
    mean_gap=("gap","mean"), sum_pa=("pa","sum"), years=("year", lambda s: sorted(s.tolist())),
    n_neg=("gap", lambda s: (s<0).sum()))
g = g[g.n_seasons>=4]  # 最低4シーズンの規定投球回級実績
g["neg_rate"]=g.n_neg/g.n_seasons
cand = g.sort_values("mean_gap").head(20)
for pid,r in cand.iterrows():
    print(f"  {r['name']:<20} シーズン数={r.n_seasons}  年={r.years}  平均gap={r.mean_gap:+.3f}  "
          f"負の年={r.n_neg}/{r.n_seasons}({100*r.neg_rate:.0f}%)")

print("\n"+"="*100)
print("(3) 菅野: 2025年(BAL,ここではpybaseballの年間集計)と2026年")
print("="*100)
sug=df[df.name.str.contains("Sugano", case=False, na=False)]
print(sug[["year","name","pa","era","xera","gap"]].round(3).to_string(index=False))

print("\n"+"="*100)
print("(4) 年またぎの相関: t年のgapはt+1年のgapを予測するか(リーグ全体)")
print("="*100)
piv = df.pivot_table(index="player_id", columns="year", values="gap")
pairs=[]
for y in range(2018,2026):
    if y in piv.columns and y+1 in piv.columns:
        both = piv[[y,y+1]].dropna()
        if len(both)>=20:
            r=stats.pearsonr(both[y], both[y+1])
            pairs.append((y,y+1,len(both),r[0],r[1]))
            print(f"  {y}->{y+1}: n={len(both)}  r={r[0]:+.3f}  p={r[1]:.4f}")
allp = piv.stack().reset_index(); allp.columns=["player_id","year","gap"]
a=piv.shift(-1, axis=1)
x=piv.stack(); y2=a.stack()
idx=x.index.intersection(y2.index)
r_all=stats.pearsonr(x.loc[idx], y2.loc[idx])
print(f"\n  全年度プール: n={len(idx)}  r={r_all[0]:+.3f}  p={r_all[1]:.2e}")
