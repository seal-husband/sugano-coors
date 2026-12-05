"""ユーザーの仮説を検証する。
SL/CUは(1)横変化が減り(2)空気抵抗による減速(ブレーキ)も弱まるため、
フライ/ライナーになりやすい、という主張。
- 横変化の league-wide paired 損失(SL/CUを含めて再計算)
- 減速(vy0→本塁通過時の速度)の変化
- GB%の裏側であるFB%・LD%が実際に増えているか
- 打球速度(EV)がSL/CUで上がっているか(『芯を食いやすくなる』ことの直接証拠)"""
import sys
sys.stdout.reconfigure(encoding="utf-8")
import pandas as pd, numpy as np
from scipy import stats
pd.set_option("display.width", 240)
rng=np.random.default_rng(17)
Y_PLATE=17/12.0; Y0=50.0

def load(p,yr):
    d=pd.read_parquet(p); d=d[d["game_type"]=="R"].copy(); d["year"]=yr
    d["coors"]=d["home_team"].eq("COL")
    return d
raw=pd.concat([load("../data/statcast_2025.parquet",2025),
               load("../data/statcast_2026.parquet",2026)], ignore_index=True)

# 本塁通過時の速度(合成速度)を物理式から出す
p_=raw.dropna(subset=["vy0","ay","vx0","ax","vz0","az","pitch_type"]).copy()
disc=p_["vy0"]**2-2*p_["ay"]*(Y0-Y_PLATE); p_=p_[disc>0]
p_["t"]=(-p_["vy0"]-np.sqrt(p_["vy0"]**2-2*p_["ay"]*(Y0-Y_PLATE)))/p_["ay"]
p_=p_[p_["t"].between(0.30,0.60)]
p_["vy_p"]=p_["vy0"]+p_["ay"]*p_["t"]
p_["vx_p"]=p_["vx0"]+p_["ax"]*p_["t"]
p_["vz_p"]=p_["vz0"]+p_["az"]*p_["t"]
p_["speed0"]=np.sqrt(p_["vx0"]**2+p_["vy0"]**2+p_["vz0"]**2)
p_["speed_p"]=np.sqrt(p_["vx_p"]**2+p_["vy_p"]**2+p_["vz_p"]**2)
p_["decel"]=p_["speed0"]-p_["speed_p"]   # リリースから本塁までの減速量(mph, ft/s単位はあとで変換)
p_["decel_mph"]=p_["decel"]*0.681818

print("="*100); print("(1) 減速量(『ブレーキ』の強さ)：クアーズ vs 他球場、投手内対応"); print("="*100)
for pt in ["SL","CU","FF","ST"]:
    g=p_[p_.pitch_type==pt].groupby(["pitcher","year","coors"]).agg(n=("decel_mph","size"), v=("decel_mph","mean")).reset_index()
    w=g.pivot_table(index=["pitcher","year"], columns="coors", values=["n","v"])
    w.columns=[f"{a}|{'C' if b else 'O'}" for a,b in w.columns]; w=w.dropna()
    w=w[(w["n|C"]>=10)&(w["n|O"]>=10)]
    if len(w)<5: print(f"  {pt}: 対応不足 n={len(w)}"); continue
    d=w["v|C"]-w["v|O"]
    boot=np.array([rng.choice(d.values,len(d),replace=True).mean() for _ in range(4000)])
    print(f"  {pt}: n={len(w):>3}  他球場の減速量={w['v|O'].mean():.2f}mph  Δ減速量(Coors-他)={d.mean():+.3f}mph  "
          f"95%CI[{np.percentile(boot,2.5):+.3f},{np.percentile(boot,97.5):+.3f}]  p={2*min((boot>0).mean(),(boot<0).mean()):.4f}")

print("\n"+"="*100); print("(2) 横変化：SL・CUをリーグ全体で(投手内対応)"); print("="*100)
raw["arm_x"]=raw["pfx_x"]*12*np.where(raw["p_throws"]=="R",1,-1)
mv=raw.dropna(subset=["pfx_x","pfx_z"]).copy()
for pt in ["SL","CU","FF","ST"]:
    g=mv[mv.pitch_type==pt].groupby(["pitcher","year","coors"]).agg(n=("arm_x","size"), v=("arm_x","mean")).reset_index()
    w=g.pivot_table(index=["pitcher","year"], columns="coors", values=["n","v"])
    w.columns=[f"{a}|{'C' if b else 'O'}" for a,b in w.columns]; w=w.dropna()
    w=w[(w["n|C"]>=10)&(w["n|O"]>=10)]
    if len(w)<5: print(f"  {pt}: 対応不足 n={len(w)}"); continue
    d=w["v|C"]-w["v|O"]
    boot=np.array([rng.choice(d.values,len(d),replace=True).mean() for _ in range(4000)])
    rel = 100*d.mean()/w["v|O"].mean() if abs(w["v|O"].mean())>0.3 else np.nan
    print(f"  {pt}: n={len(w):>3}  他球場横変化={w['v|O'].mean():+.2f}in  Δ横変化={d.mean():+.3f}in ({rel:+.1f}%)  "
          f"95%CI[{np.percentile(boot,2.5):+.3f},{np.percentile(boot,97.5):+.3f}]  p={2*min((boot>0).mean(),(boot<0).mean()):.4f}")

print("\n"+"="*100); print("(3) 打球結果の内訳：GB/FB/LD%、SL・CU限定(投手内対応)"); print("="*100)
bb=raw[raw.bb_type.notna()].copy()
for pt in ["SL","CU"]:
    t=bb[bb.pitch_type==pt]
    for outcome,lab in [("ground_ball","GB%"),("fly_ball","FB%"),("line_drive","LD%")]:
        t2=t.copy(); t2["v"]=t2.bb_type.eq(outcome).astype(float)
        g=t2.groupby(["pitcher","year","coors"]).agg(n=("v","size"), v=("v","mean")).reset_index()
        w=g.pivot_table(index=["pitcher","year"], columns="coors", values=["n","v"])
        w.columns=[f"{a}|{'C' if b else 'O'}" for a,b in w.columns]; w=w.dropna()
        w=w[(w["n|C"]>=8)&(w["n|O"]>=8)]
        if len(w)<5: print(f"  {pt} {lab}: 対応不足 n={len(w)}"); continue
        d=w["v|C"]-w["v|O"]
        boot=np.array([rng.choice(d.values,len(d),replace=True).mean() for _ in range(3000)])
        print(f"  {pt} {lab}: n={len(w):>3}  他球場={100*w['v|O'].mean():5.1f}%  Δ={100*d.mean():+5.2f}pt  "
              f"95%CI[{100*np.percentile(boot,2.5):+.2f},{100*np.percentile(boot,97.5):+.2f}]  p={2*min((boot>0).mean(),(boot<0).mean()):.4f}")

print("\n"+"="*100); print("(4) 打球速度(EV)：SL・CU限定(投手内対応)"); print("="*100)
for pt in ["SL","CU"]:
    t=bb[(bb.pitch_type==pt)&bb.launch_speed.notna()]
    g=t.groupby(["pitcher","year","coors"]).agg(n=("launch_speed","size"), v=("launch_speed","mean")).reset_index()
    w=g.pivot_table(index=["pitcher","year"], columns="coors", values=["n","v"])
    w.columns=[f"{a}|{'C' if b else 'O'}" for a,b in w.columns]; w=w.dropna()
    w=w[(w["n|C"]>=8)&(w["n|O"]>=8)]
    if len(w)<5: print(f"  {pt}: 対応不足 n={len(w)}"); continue
    d=w["v|C"]-w["v|O"]
    boot=np.array([rng.choice(d.values,len(d),replace=True).mean() for _ in range(3000)])
    print(f"  {pt}: n={len(w):>3}  他球場EV={w['v|O'].mean():.2f}mph  ΔEV={d.mean():+.3f}mph  "
          f"95%CI[{np.percentile(boot,2.5):+.3f},{np.percentile(boot,97.5):+.3f}]  p={2*min((boot>0).mean(),(boot<0).mean()):.4f}")
