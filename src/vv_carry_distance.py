"""古典的な『クアーズは空気抵抗が小さいのでフライが伸びる』をEV/LAで打球の質を揃えて検証する。
リーグ全体(2025+2026)、フライ/ライナー限定で、同じEV/LAビンでの飛距離差を測る。"""
import sys
sys.stdout.reconfigure(encoding="utf-8")
import pandas as pd, numpy as np
from scipy import stats
pd.set_option("display.width", 240)

def load(p,yr):
    d=pd.read_parquet(p); d=d[d["game_type"]=="R"].copy(); d["year"]=yr
    d["coors"]=d["home_team"].eq("COL")
    return d
raw=pd.concat([load("../data/statcast_2025.parquet",2025),
               load("../data/statcast_2026.parquet",2026)], ignore_index=True)
bb=raw[raw.bb_type.isin(["fly_ball","line_drive"])&raw.hit_distance_sc.notna()&raw.launch_speed.notna()&raw.launch_angle.notna()].copy()
print(f"対象打球(フライ+ライナー): {len(bb):,}  (Coors {bb.coors.sum():,})")

print("\n"+"="*100); print("(1) 単純平均(打球の質を揃えない場合)"); print("="*100)
for lab,t in [("Coors",bb[bb.coors]),("他29球場",bb[~bb.coors])]:
    print(f"  {lab}: n={len(t):,}  平均飛距離={t.hit_distance_sc.mean():.1f}ft  平均EV={t.launch_speed.mean():.1f}  平均LA={t.launch_angle.mean():.1f}")

print("\n"+"="*100); print("(2) EV×LAビンを揃えた飛距離差(打球の質を完全に固定)"); print("="*100)
b=bb[(bb.launch_angle.between(10,50))&(bb.launch_speed>=85)].copy()
b["ev_bin"]=pd.cut(b.launch_speed,[85,90,95,100,105,110,130])
b["la_bin"]=pd.cut(b.launch_angle,[10,17,24,31,38,45,50])
piv=b.pivot_table(index=["ev_bin","la_bin"], columns="coors", values="hit_distance_sc", aggfunc=["mean","size"], observed=True)
piv.columns=["_".join(map(str,c)) for c in piv.columns]
piv=piv.rename(columns={"mean_False":"他球場_飛距離","mean_True":"Coors_飛距離","size_False":"n_他","size_True":"n_Coors"})
piv=piv.dropna(subset=["他球場_飛距離","Coors_飛距離"])
piv=piv[piv.n_Coors>=15]
piv["差ft"]=piv["Coors_飛距離"]-piv["他球場_飛距離"]
print(piv[["n_Coors","n_他","他球場_飛距離","Coors_飛距離","差ft"]].round(1).to_string())

# 加重平均(Coorsの打球構成で重み付け)
w=piv["n_Coors"]
wavg=( (piv["差ft"]*w).sum() )/w.sum()
print(f"\nCoorsの打球構成で重み付けした平均『伸び』: {wavg:+.2f}ft  (対象ビン内合計 n_Coors={w.sum():.0f})")

print("\n"+"="*100); print("(3) 全体としての回帰: 飛距離 ~ EV + LA + LA^2 + Coors (交絡を線形で調整)"); print("="*100)
d=b.dropna(subset=["hit_distance_sc","launch_speed","launch_angle"]).copy()
X=np.column_stack([np.ones(len(d)), d.launch_speed, d.launch_angle, d.launch_angle**2, d.coors.astype(float)])
y=d.hit_distance_sc.values
beta,_,_,_=np.linalg.lstsq(X,y,rcond=None)
resid=y-X@beta; dof=len(d)-5; s2=(resid**2).sum()/dof
se=np.sqrt(np.diag(s2*np.linalg.inv(X.T@X)))
names=["切片","EV","LA","LA^2","Coors"]
for i,nm in enumerate(names):
    t=beta[i]/se[i]; pv=2*(1-stats.t.cdf(abs(t),dof))
    print(f"  {nm:<6}: beta={beta[i]:+.4f}  t={t:+.2f}  p={pv:.2e}" if nm!="Coors" else
          f"  {nm:<6}: beta={beta[i]:+.4f}ft  t={t:+.2f}  p={pv:.2e}   ← これがCoors係数(飛距離への純効果)")
print(f"  n={len(d):,}  R2={1-(resid**2).sum()/((y-y.mean())**2).sum():.4f}")

print("\n"+"="*100); print("(4) EVビンごとの効果(高EVほど伸び幅が大きいか)"); print("="*100)
for lo,hi in [(85,95),(95,102),(102,130)]:
    dd=d[(d.launch_speed>=lo)&(d.launch_speed<hi)]
    Xd=np.column_stack([np.ones(len(dd)), dd.launch_angle, dd.launch_angle**2, dd.coors.astype(float)])
    yd=dd.hit_distance_sc.values
    bd,_,_,_=np.linalg.lstsq(Xd,yd,rcond=None)
    print(f"  EV[{lo},{hi}): n={len(dd):,}  Coors係数={bd[3]:+.2f}ft")
