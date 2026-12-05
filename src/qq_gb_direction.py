"""ゴロの着弾方向(引っ張り/センター/流し)を、ホーム/アウェイで比較する。
符号規約は既に本塁打の左右分布で較正済み(正=右翼方向、右打者は符号反転で統一)。
1) 方向の分布自体が変わっているか(打球方向を自分で変えている可能性)
2) 各方向での安打率がホーム/アウェイでどう違うか(シフト説 vs 均等な運説)
3) 打球の着弾点(hc_x, hc_y)そのものの散布も見る"""
import sys
sys.stdout.reconfigure(encoding="utf-8")
import pandas as pd, numpy as np
from scipy import stats
pd.set_option("display.width", 240)
SUG=608372
df=pd.read_parquet("../data/statcast_2026.parquet")
df=df[(df.pitcher==SUG)&(df.game_type=="R")].copy()
df["coors"]=df.home_team.eq("COL")
gb=df[(df.bb_type=="ground_ball")&df.hc_x.notna()&df.hc_y.notna()&df.stand.notna()].copy()
gb["spray"]=np.degrees(np.arctan2(gb.hc_x-125.42, 198.27-gb.hc_y))
gb["adj"]=np.where(gb.stand=="R", -gb.spray, gb.spray)   # 正=引っ張り(較正済み)
gb["dir"]=pd.cut(gb.adj, [-90,-15,15,90], labels=["流し","センター","引っ張り"])
gb["is_hit"]=gb.events.isin(["single","double","triple","home_run"])

print(f"対象ゴロ: n={len(gb)}  (ホーム{gb.coors.sum()} / アウェイ{(~gb.coors).sum()})")

print("\n"+"="*90); print("(1) 打球方向の分布(%)"); print("="*90)
for lab,t in [("ホーム",gb[gb.coors]),("アウェイ",gb[~gb.coors])]:
    d=t.dir.value_counts(normalize=True).mul(100).reindex(["引っ張り","センター","流し"])
    print(f"  {lab} (n={len(t)}): 引っ張り={d['引っ張り']:.1f}%  センター={d['センター']:.1f}%  流し={d['流し']:.1f}%")
ct_dir=pd.crosstab(gb.coors, gb.dir)
print(f"\n  分布の差の検定(chi2): p={stats.chi2_contingency(ct_dir)[1]:.4f}")

print("\n"+"="*90); print("(2) 方向別の安打率"); print("="*90)
for d in ["引っ張り","センター","流し"]:
    h=gb[(gb.coors)&(gb.dir==d)]; a=gb[(~gb.coors)&(gb.dir==d)]
    if len(h)==0 or len(a)==0: continue
    ct=np.array([[int(h.is_hit.sum()), len(h)-int(h.is_hit.sum())],[int(a.is_hit.sum()), len(a)-int(a.is_hit.sum())]])
    p=stats.fisher_exact(ct)[1]
    print(f"  {d}: ホーム n={len(h):>3} 安打率={100*h.is_hit.mean():5.1f}%   "
        f"アウェイ n={len(a):>3} 安打率={100*a.is_hit.mean():5.1f}%   Fisher p={p:.4f}")

print("\n"+"="*90); print("(3) 打球方向(角度)の絶対値の平均・分散(散らばり方が変わっているか)"); print("="*90)
for lab,t in [("ホーム",gb[gb.coors]),("アウェイ",gb[~gb.coors])]:
    print(f"  {lab}: adj平均={t.adj.mean():+.2f}°  adj中央値={t.adj.median():+.2f}°  adj標準偏差={t.adj.std():.2f}°")
t_test=stats.ttest_ind(gb[gb.coors].adj, gb[~gb.coors].adj, equal_var=False)
print(f"  平均の差の検定: p={t_test.pvalue:.4f}")
f_test = np.var(gb[gb.coors].adj,ddof=1)/np.var(gb[~gb.coors].adj,ddof=1)
print(f"  分散比(ホーム/アウェイ): {f_test:.3f}")

print("\n"+"="*90); print("(4) 引っ張りゴロだけに絞った質(EV/xwOBA)——シフトを敷かれやすい打球か"); print("="*90)
for lab,t in [("ホーム",gb[(gb.coors)&(gb.dir=='引っ張り')]),("アウェイ",gb[(~gb.coors)&(gb.dir=='引っ張り')])]:
    print(f"  {lab}: n={len(t)}  平均EV={t.launch_speed.mean():.1f}  平均xwOBA={t['estimated_woba_using_speedangle'].mean():.3f}  安打率={100*t.is_hit.mean():.1f}%")

print("\n"+"="*90); print("(5) センター(正面)ゴロの安打率——'正面を突いた'説の直接検証"); print("="*90)
for lab,t in [("ホーム",gb[(gb.coors)&(gb.dir=='センター')]),("アウェイ",gb[(~gb.coors)&(gb.dir=='センター')])]:
    print(f"  {lab}: n={len(t)}  安打率={100*t.is_hit.mean():.1f}%  平均EV={t.launch_speed.mean():.1f}")
