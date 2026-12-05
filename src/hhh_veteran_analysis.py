import sys
sys.stdout.reconfigure(encoding="utf-8")
import pandas as pd, numpy as np
from scipy import stats
from pybaseball import chadwick_register, cache
cache.enable()
pd.set_option("display.width", 240)

df = pd.read_parquet("../data/era_xera_panel.parquet")
df = df[df.pa>=150].copy()
df["ratio"] = df.xera/df.era - 1

reg = chadwick_register()
reg = reg.dropna(subset=["key_mlbam","mlb_played_first"])
reg["key_mlbam"]=reg.key_mlbam.astype(int)
df = df.merge(reg[["key_mlbam","mlb_played_first"]], left_on="player_id", right_on="key_mlbam", how="left")
df["experience"] = df.year - df.mlb_played_first + 1   # そのシーズンが何年目か
df = df.dropna(subset=["experience"])
df = df[(df.experience>=1)&(df.experience<=25)]
print(f"対象: {len(df)}投手シーズン(経験年数付与できたもの)")

print("\n"+"="*100); print("(1) 経験年数とratioの単純相関"); print("="*100)
r=stats.pearsonr(df.experience, df.ratio)
print(f"  r={r[0]:+.3f}  p={r[1]:.4f}")

print("\n"+"="*100); print("(2) ERA水準を統制した重回帰: ratio ~ ERA + 経験年数"); print("="*100)
X=np.column_stack([np.ones(len(df)), df.era, df.experience])
y=df.ratio.values
beta,_,_,_=np.linalg.lstsq(X,y,rcond=None)
resid=y-X@beta; dof=len(df)-3; s2=(resid**2).sum()/dof
se=np.sqrt(np.diag(s2*np.linalg.inv(X.T@X)))
for i,nm in enumerate(["切片","ERA","経験年数"]):
    t=beta[i]/se[i]; pv=2*(1-stats.t.cdf(abs(t),dof))
    print(f"  {nm}: beta={beta[i]:+.5f}  t={t:+.2f}  p={pv:.4f}")
print(f"  n={len(df)}  R2={1-(resid**2).sum()/((y-y.mean())**2).sum():.4f}")

print("\n"+"="*100); print("(3) ERA水準・経験年数がほぼ同じ投手群の中での菅野の位置"); print("="*100)
sug_rows = df[df.name.str.contains("Sugano", na=False)]
print(sug_rows[["year","era","xera","ratio","experience"]].to_string(index=False))
for _,row in sug_rows.iterrows():
    similar = df[(df.era.between(row.era-0.5,row.era+0.5)) & (df.experience.between(row.experience-3,row.experience+3))]
    pct = 100*(similar.ratio < row.ratio).mean()
    print(f"  {int(row.year)}年: ERA±0.5・経験±3年の類似投手群(n={len(similar)})の中で、菅野のratio({row.ratio:+.3f})は百分位{pct:.1f}%")

print("\n"+"="*100); print("(4) 新人(経験1-3年) vs ベテラン(経験10年以上)でratio分布を比較(ERA十分位内で)"); print("="*100)
df["era_decile"]=pd.qcut(df.era, 10, labels=False)
rook = df[df.experience<=3]
vet = df[df.experience>=10]
for d in range(10):
    rd=rook[rook.era_decile==d]; vd=vet[vet.era_decile==d]
    if len(rd)<10 or len(vd)<10: continue
    print(f"  ERA十分位{d}: 新人(n={len(rd)}) ratio平均={rd.ratio.mean():+.3f}  ベテラン(n={len(vd)}) ratio平均={vd.ratio.mean():+.3f}")

print("\n"+"="*100); print("(5) 経験年数十分位ごとのratio平均(ERA統制なし、粗い確認)"); print("="*100)
df["exp_bin"]=pd.cut(df.experience, [0,2,4,6,9,13,25])
print(df.groupby("exp_bin", observed=True).agg(n=("ratio","size"), era_mean=("era","mean"), ratio_mean=("ratio","mean")).round(3).to_string())
