"""FSが線形Magnusモデルを上回っているかを検定する。
通過高さ差 = a + b*pfx_z の直線に対し、球種ごとの残差が0と有意に違うか。"""
import sys
sys.stdout.reconfigure(encoding="utf-8")
import pandas as pd, numpy as np
from scipy import stats
pd.set_option("display.width", 220)
R=pd.read_csv("../output/platez_coors_effect.csv")
sl=stats.linregress(R["pfxz_O"], R["coef_in"])
R["resid"]=R["coef_in"]-(sl.intercept+sl.slope*R["pfxz_O"])
print(f"全体回帰: 通過高さ差 = {sl.intercept:+.4f} {sl.slope:+.5f}*pfx_z  (n={len(R)}, r={sl.rvalue:.3f})")
print(f"空気中立点: pfx_z = {-sl.intercept/sl.slope:.2f} inch  ← ここで抗力の利得とMagnus損失が相殺する\n")
print("球種別の残差 (正=直線より高く通過=クアーズで得している)")
rows=[]
for pt,g in R.groupby("pitch_type"):
    if len(g)<8: continue
    ci=stats.t.interval(0.95,len(g)-1,g["resid"].mean(),stats.sem(g["resid"]))
    rows.append(dict(球種=pt,組数=len(g),残差=g["resid"].mean(),CI下=ci[0],CI上=ci[1],
                     p=stats.ttest_1samp(g["resid"],0).pvalue))
print(pd.DataFrame(rows).sort_values("残差",ascending=False).round(3).to_string(index=False))

# 菅野のFSは同球種内でどこか
fs=R[R.pitch_type=="FS"]
sug=R[(R.pitcher==608372)&(R.pitch_type=="FS")]
if len(sug):
    v=sug["resid"].iloc[0]
    print(f"\n菅野のFS: 残差 {v:+.3f}  (FS {len(fs)}組中 百分位 {100*(fs['resid']<v).mean():.0f}%, 中央値 {fs['resid'].median():+.3f})")

print("\n=== 参考: 菅野のアーセナル全体の歪み幅 ===")
s=R[R.pitcher==608372].sort_values("coef_in")
print(s[["pitch_type","pfxz_O","dpfxz","coef_in","resid"]].round(3).to_string(index=False))
print(f"最大−最小 = {s['coef_in'].max()-s['coef_in'].min():.2f} inch")
lg=R.groupby("pitcher")["coef_in"].agg(["size","max","min"])
lg=lg[lg["size"]>=5]; lg["幅"]=lg["max"]-lg["min"]
print(f"5球種以上の{len(lg)}投手の歪み幅: 中央値 {lg['幅'].median():.2f} / 菅野 {s['coef_in'].max()-s['coef_in'].min():.2f} "
      f"(百分位 {100*(lg['幅']<(s['coef_in'].max()-s['coef_in'].min())).mean():.0f}%)")
