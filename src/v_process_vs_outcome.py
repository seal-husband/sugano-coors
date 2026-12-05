"""『xwOBAで見ればホームの方が悪いのに、ERAはホームの方が良い』を実際の失点で定量化する。
wOBAスケール(wOBA1点あたりの得点価値)は公表値(近年おおむね1.20-1.25)を使い、
感度分析として1.15-1.30の範囲でも結果が動かないことを確認する。"""
import sys
sys.stdout.reconfigure(encoding="utf-8")

# 実測(MLB StatsAPI, 2026年): ホーム/アウェイの投球回・自責点・xwOBA
IP_H, ERA_H, xw_H, w_H, PA_H = 63.0, 5.00, 0.3985, 0.3628, 267
IP_A, ERA_A, xw_A, w_A, PA_A = 62 + 2/3, 5.46, 0.3863, 0.3826, 273

ER_H = ERA_H*IP_H/9
ER_A = ERA_A*IP_A/9
print(f"実際の自責点: ホーム {ER_H:.1f}点/{IP_H}回  アウェイ {ER_A:.1f}点/{IP_A:.2f}回")
print(f"  合計 {ER_H+ER_A:.1f}点 (実測73点との整合性チェック)")
print(f"実際の差(ホーム−アウェイ) = {ER_H-ER_A:+.2f}点  ← ホームの方がこれだけ失点が少ない\n")

print("="*78)
print("xwOBAから implied される「プロセス上の期待失点差」")
print("="*78)
for scale in [1.15, 1.20, 1.24, 1.30]:
    # xwOBAの差を、平均PA分だけ換算 (打席あたりの得点価値差 × 打席数)
    avg_PA = (PA_H+PA_A)/2
    implied_diff = (xw_H - xw_A)/scale * avg_PA
    print(f"  wOBAスケール={scale:.2f}: xwOBA差(H-A)={xw_H-xw_A:+.4f} → プロセス上の期待失点差 = {implied_diff:+.2f}点")
    actual_diff = ER_H-ER_A
    print(f"    実際の差 {actual_diff:+.2f}点 との乖離 = {actual_diff-implied_diff:+.2f}点  ← ホーム側の『上振れ』")

print("\n" + "="*78)
print("wOBA差(実測)とxwOBA差(期待)を打席単位のgapで比較")
print("="*78)
gap_H = w_H - xw_H
gap_A = w_A - xw_A
print(f"  ホーム: 実wOBA {w_H:.4f} − 期待xwOBA {xw_H:.4f} = {gap_H:+.4f}  (n={PA_H}打席)")
print(f"  アウェイ: 実wOBA {w_A:.4f} − 期待xwOBA {xw_A:.4f} = {gap_A:+.4f}  (n={PA_A}打席)")
print(f"  → ホームのgapはアウェイの {gap_H/gap_A:.1f}倍")
for scale in [1.20, 1.24]:
    r_H = -gap_H/scale*PA_H   # 正=期待より抑えた分の失点減
    r_A = -gap_A/scale*PA_A
    print(f"  scale={scale}: 期待を上回って防いだ失点  ホーム {r_H:+.2f}点 / アウェイ {r_A:+.2f}点  (差 {r_H-r_A:+.2f}点)")

print("\n" + "="*78)
print("まとめ")
print("="*78)
print(f"  プロセス(xwOBA)が予測する姿: ホームは アウェイより {(xw_H-xw_A)/1.24*avg_PA:+.1f}点 多く失うはず(打球の質が悪いため)")
print(f"  実際に起きた姿:             ホームは アウェイより {ER_H-ER_A:+.1f}点 少なく失点した")
print(f"  → 帳尻を合わせているのは『期待を上回る結果』で、しかもそれがほぼ全てホームに集中")
print(f"     (ホームのgapはアウェイの{gap_H/gap_A:.0f}倍)")
