"""指摘1の検証: 被本塁打27本という標本でソロ率を論じることの脆弱さを定量化する。"""
import sys
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np
from scipy import stats

k, n, p0 = 22, 27, 0.6314  # ソロ22/27、帰無仮説=走者なし打席の比率63.14%
lo, hi = stats.beta.ppf(0.025, k, n-k+1), stats.beta.ppf(0.975, k+1, n-k)
print(f"ソロ本塁打率 = {k}/{n} = {100*k/n:.1f}%")
print(f"Clopper-Pearson 95%CI = [{100*lo:.1f}%, {100*hi:.1f}%]   幅 {100*(hi-lo):.1f}ポイント")
print(f"帰無仮説 p0 = {100*p0:.1f}% (走者なし打席の比率)")
print(f"  → 95%CIは p0 を{'含む(棄却できない)' if lo <= p0 <= hi else '含まない'}")
print(f"  片側二項検定 p = {stats.binomtest(k,n,p0,alternative='greater').pvalue:.4f}")
print(f"  両側二項検定 p = {stats.binomtest(k,n,p0,alternative='two-sided').pvalue:.4f}")
print(f"\n本塁打が1本ずれるとソロ率は {100/n:.1f}ポイント動く。")
for kk in [20,21,22,23,24]:
    print(f"   {kk}/27 = {100*kk/n:5.1f}%  片側p={stats.binomtest(kk,n,p0,alternative='greater').pvalue:.3f}")
print("\n結論: 27本という標本ではソロ率の推定精度が±16ポイント程度あり、片側検定でしか有意にならない。")
print("      指摘の通り、この統計量を主要な証拠にするのは不適切。")
