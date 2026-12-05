"""菅野が『ユニコーン』であることを示すのに何シーズン要るか。
(A) 事前登録した単一仮説の検定として、真の能力の大きさ別に必要年数
(B) リーグの事前分布を動かさない場合、彼個人のデータだけで縮小係数がどう動くか
(C) 代替: 9年パネルで母集団の真のSDを検出できるか"""
import sys
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np
from scipy import stats

SE1 = 0.0481   # 菅野の1シーズンあたり誤差SD (326/174 AB)
OBS = -0.1179
TAU = 0.0081   # リーグから推定した投手間の真のSD

print("="*82)
print("(A) 事前登録検定: 2027年以降のデータだけで検定する場合(選択バイアスは消える)")
print("="*82)
print(f"  1シーズンあたり誤差SD = {SE1:.4f}")
print(f"  {'真の能力':>10} {'1季でのz':>10} {'80%検出力':>11} {'90%検出力':>11} {'99%検出力':>11}")
for true in [-0.1179, -0.08, -0.06, -0.04, -0.03, -0.02, -0.01]:
    z1 = abs(true)/SE1
    ns = []
    for pw in [0.80, 0.90, 0.99]:
        zb = stats.norm.ppf(pw)
        n = ((1.96+zb)*SE1/abs(true))**2
        ns.append(int(np.ceil(n)))
    star = " ← 観測値どおりなら" if abs(true-OBS)<1e-6 else ""
    print(f"  {true:>10.4f} {z1:>10.2f} {ns[0]:>10}季 {ns[1]:>10}季 {ns[2]:>10}季{star}")
print("\n  ※ 検出力とは『真にその能力があるとき、実際に有意差が出る確率』")

print("\n" + "="*82)
print("(B) リーグの事前分布(真のSD=0.0081)を動かさないまま、彼のデータだけを積む場合")
print("="*82)
for n in [1,2,3,5,10,20,35,50,100]:
    k = TAU**2/(TAU**2 + SE1**2/n)
    print(f"  {n:>3}シーズン: 縮小係数 k={k:.3f}  →  能力の推定値 {k*OBS:+.4f}  (観測の{100*k:.1f}%)")
n_half = SE1**2/TAU**2
print(f"\n  → k=0.5 に達するのに必要なのは {n_half:.0f}シーズン。現実的でない。")
print("  つまり『彼が同じ成績を積み上げる』だけでは、リーグの事前分布に阻まれて証明できない。")

print("\n" + "="*82)
print("(C) 代替経路: まず母集団で能力の存在を示す。9年パネルの検出限界は?")
print("="*82)
P, T = 350, 9      # 投手数 × 年数
err_var = SE1**2
obs_var_null = err_var
se_var = obs_var_null*np.sqrt(2/(P*T-1))
tau2_min = 1.96*se_var
print(f"  投手×年 = {P*T:,} 標本。誤差分散 {err_var:.6f} のSEは {se_var:.7f}")
print(f"  有意に検出できる最小の真の分散 = {tau2_min:.7f}  →  最小の真のSD = {np.sqrt(tau2_min):.4f}")
print(f"  現在の点推定 {TAU:.4f} との比較: 9年パネルは {'届く' if np.sqrt(tau2_min)<TAU else '届かない(あと一歩)'}")
for P2 in [350, 700]:
    for T2 in [9, 20]:
        m = np.sqrt(1.96*err_var*np.sqrt(2/(P2*T2-1)))
        print(f"    投手{P2}×{T2}年 = {P2*T2:,}標本 → 検出限界の真のSD {m:.4f}")
