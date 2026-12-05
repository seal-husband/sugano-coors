"""2025+2026の2年分で、投手×年×球種の対応比較をやり直す。
FSの対応組を増やして『総落差は保たれるか』に決着をつけられるか試す。"""
import sys
sys.stdout.reconfigure(encoding="utf-8")
import pandas as pd, numpy as np
from scipy import stats
pd.set_option("display.width", 250)
G=32.174; Y_PLATE=17/12.0; Y0=50.0

def load(path, yr):
    d=pd.read_parquet(path)
    d=d[d["game_type"]=="R"].dropna(subset=["vy0","ay","vz0","az","pfx_z","pitch_type"]).copy()
    d["year"]=yr
    disc=d["vy0"]**2-2*d["ay"]*(Y0-Y_PLATE); d=d[disc>0]
    d["t"]=(-d["vy0"]-np.sqrt(d["vy0"]**2-2*d["ay"]*(Y0-Y_PLATE)))/d["ay"]
    d=d[d["t"].between(0.30,0.60)]
    d["coors"]=d["home_team"].eq("COL")
    d["総落差"]=-(d["vz0"]*d["t"]+0.5*d["az"]*d["t"]**2)*12
    d["重力落差"]=(0.5*G*d["t"]**2)*12
    d["pfx_z_in"]=d["pfx_z"]*12
    return d[["pitcher","pitch_type","coors","year","t","総落差","重力落差","pfx_z_in","release_speed"]]

a=pd.concat([load("../data/statcast_2025.parquet",2025),
             load("../data/statcast_2026.parquet",2026)], ignore_index=True)
print(f"2年合計 {len(a):,}球 (2025 {(a.year==2025).sum():,} / 2026 {(a.year==2026).sum():,})")

def pairs(frame, keys):
    m=frame.groupby(keys+["coors"]).agg(n=("t","size"), drop=("総落差","mean"),
        grav=("重力落差","mean"), pz=("pfx_z_in","mean"), t=("t","mean")).reset_index()
    w=m.pivot_table(index=keys, columns="coors", values=["n","drop","grav","pz","t"])
    w.columns=[f"{x}|{'C' if y else 'O'}" for x,y in w.columns]
    return w.dropna()

for keys,lab in [(["pitcher","pitch_type","year"],"投手×球種×年"), (["pitcher","pitch_type"],"投手×球種(2年プール)")]:
    w=pairs(a,keys)
    print("\n"+"="*100); print(f"【{lab}】"); print("="*100)
    print(f"{'閾値':>5} {'FS組数':>7} {'Δ総落差':>9} {'95%CI':>22} {'p':>7} {'Δpfx_z':>9} {'95%CI(pfx_z)':>22} {'p':>7}")
    for th in [25,20,15,12,10]:
        s=w[(w["n|C"]>=th)&(w["n|O"]>=th)]
        s=s[s.index.get_level_values("pitch_type")=="FS"]
        if len(s)<4: continue
        dd=s["drop|C"]-s["drop|O"]; dz=s["pz|C"]-s["pz|O"]
        c1=stats.t.interval(0.95,len(dd)-1,dd.mean(),stats.sem(dd))
        c2=stats.t.interval(0.95,len(dz)-1,dz.mean(),stats.sem(dz))
        print(f"{th:>5} {len(s):>7} {dd.mean():>9.3f} {f'[{c1[0]:+.2f}, {c1[1]:+.2f}]':>22} {stats.ttest_1samp(dd,0).pvalue:>7.3f} "
              f"{dz.mean():>9.3f} {f'[{c2[0]:+.2f}, {c2[1]:+.2f}]':>22} {stats.ttest_1samp(dz,0).pvalue:>7.3f}")

w=pairs(a,["pitcher","pitch_type","year"])
s=w[(w["n|C"]>=15)&(w["n|O"]>=15)]
print("\n"+"="*118); print("【2年分・投手×球種×年、閾値15】全球種"); print("="*118)
rows=[]
for pt,g in s.groupby(level="pitch_type"):
    if len(g)<8: continue
    dd=g["drop|C"]-g["drop|O"]; dz=g["pz|C"]-g["pz|O"]; dg=g["grav|C"]-g["grav|O"]; dt=(g["t|C"]-g["t|O"])*1000
    rows.append(dict(球種=pt, 組数=len(g), Δ飛行時間ms=dt.mean(),
        pfxz_他=g["pz|O"].mean(), Δpfx_z=dz.mean(), p_pfxz=stats.ttest_1samp(dz,0).pvalue,
        Δ重力落差=dg.mean(), 総落差_他=g["drop|O"].mean(), Δ総落差=dd.mean(), p_総落差=stats.ttest_1samp(dd,0).pvalue,
        CI下=stats.t.interval(0.95,len(dd)-1,dd.mean(),stats.sem(dd))[0],
        CI上=stats.t.interval(0.95,len(dd)-1,dd.mean(),stats.sem(dd))[1]))
r=pd.DataFrame(rows).sort_values("Δ総落差")
print(r.round(3).to_string(index=False))

# 回帰(2年分)
sub=s.reset_index()
sl=stats.linregress(sub["pz|O"], sub["pz|C"]-sub["pz|O"])
print(f"\n2年分の回帰: Δpfx_z = {sl.intercept:+.3f} {sl.slope:+.4f}*pfx_z_他  (r={sl.rvalue:.3f}, p={sl.pvalue:.1e}, n={len(sub)})")
print(f"  → 誘導縦変化の {abs(sl.slope)*100:.1f}% を失う")
