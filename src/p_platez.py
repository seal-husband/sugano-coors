"""仮説2の決定版。
『総落差』は y=50 から本塁までしか測っていない(リリースは y≒54)ので、
リリース直後の空気の効果が初期条件に吸収されてしまう。
そこで打者にとって本当に意味のある量を直接測る:
  リリース条件(高さ・鉛直初速・球速)を揃えたとき、クアーズでは何インチ違う高さを通過するか。
投手×球種ごとに plate_z ~ release_pos_z + vz0 + release_speed + Coors を回帰し、Coors係数を集計する。"""
import sys
sys.stdout.reconfigure(encoding="utf-8")
import pandas as pd, numpy as np
from scipy import stats
pd.set_option("display.width", 240)

def load(p, yr):
    d=pd.read_parquet(p)
    d=d[d["game_type"]=="R"].dropna(subset=["plate_z","release_pos_z","vz0","release_speed","pitch_type","pfx_z"]).copy()
    d["year"]=yr; d["coors"]=d["home_team"].eq("COL")
    return d[["pitcher","pitch_type","year","coors","plate_z","release_pos_z","vz0","release_speed","pfx_z","release_pos_x","plate_x","pfx_x"]]
a=pd.concat([load("../data/statcast_2025.parquet",2025),
             load("../data/statcast_2026.parquet",2026)], ignore_index=True)
print(f"{len(a):,}球")

rows=[]
for (pid,pt,yr),g in a.groupby(["pitcher","pitch_type","year"]):
    c=g[g.coors]; o=g[~g.coors]
    if len(c)<15 or len(o)<15: continue
    X=np.column_stack([np.ones(len(g)), g["release_pos_z"], g["vz0"], g["release_speed"], g["coors"].astype(float)])
    y=g["plate_z"].values
    try: beta,_,rank,_=np.linalg.lstsq(X,y,rcond=None)
    except Exception: continue
    if rank<5: continue
    rows.append(dict(pitcher=pid, pitch_type=pt, year=yr, n_C=len(c), n_O=len(o),
                     coef_in=beta[4]*12, pfxz_O=o["pfx_z"].mean()*12,
                     dpfxz=(c["pfx_z"].mean()-o["pfx_z"].mean())*12))
R=pd.DataFrame(rows)
print(f"回帰できた 投手×球種×年: {len(R)}組 / 投手 {R.pitcher.nunique()}人\n")

print("="*112)
print("【リリース条件を揃えたときの本塁通過高さの差】クアーズ − 他球場 (inch、負=低く通過)")
print("="*112)
out=[]
for pt,g in R.groupby("pitch_type"):
    if len(g)<8: continue
    ci=stats.t.interval(0.95,len(g)-1,g["coef_in"].mean(),stats.sem(g["coef_in"]))
    out.append(dict(球種=pt, 組数=len(g), pfxz_他=g["pfxz_O"].mean(), Δpfx_z=g["dpfxz"].mean(),
                    通過高さ差=g["coef_in"].mean(), CI下=ci[0], CI上=ci[1],
                    p=stats.ttest_1samp(g["coef_in"],0).pvalue))
O=pd.DataFrame(out).sort_values("通過高さ差")
print(O.round(3).to_string(index=False))

sl=stats.linregress(R["pfxz_O"], R["coef_in"])
print(f"\n回帰: 通過高さ差 = {sl.intercept:+.3f} {sl.slope:+.4f} × pfx_z_他  (r={sl.rvalue:.3f}, p={sl.pvalue:.1e}, n={len(R)})")
print(f"  → pfx_z がゼロの球種は {sl.intercept:+.3f} inch。ここが『空気に依存しない球』の到達点")

print("\n" + "="*112)
print("【菅野】球種別 (2025 BAL + 2026 COL)")
print("="*112)
s=R[R.pitcher==608372].sort_values(["pitch_type","year"])
print(s[["pitch_type","year","n_C","n_O","pfxz_O","dpfxz","coef_in"]].round(3).to_string(index=False))
sg=s.groupby("pitch_type").agg(組数=("coef_in","size"), pfxz_他=("pfxz_O","mean"),
                               Δpfx_z=("dpfxz","mean"), 通過高さ差=("coef_in","mean"))
sg["回帰期待"]=sl.intercept+sl.slope*sg["pfxz_他"]
sg["残差"]=sg["通過高さ差"]-sg["回帰期待"]
print("\n菅野の集計:")
print(sg.round(3).sort_values("通過高さ差").to_string())
R.to_csv("../output/platez_coors_effect.csv", index=False)
