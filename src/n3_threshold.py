"""FSの対応組が8しかない問題。閾値を下げたときに結論が動くかを確認する。"""
import sys
sys.stdout.reconfigure(encoding="utf-8")
import pandas as pd, numpy as np
from scipy import stats
pd.set_option("display.width", 250)
G=32.174; Y_PLATE=17/12.0; Y0=50.0
df=pd.read_parquet("../data/statcast_2026.parquet")
df=df[df["game_type"]=="R"].dropna(subset=["vy0","ay","vz0","az","pfx_z","pitch_type"]).copy()
df["coors"]=df["home_team"].eq("COL")
d=df["vy0"]**2-2*df["ay"]*(Y0-Y_PLATE); df=df[d>0]
df["t"]=(-df["vy0"]-np.sqrt(d[d>0]))/df["ay"]
df=df[df["t"].between(0.30,0.60)]
df["総落差"]=-(df["vz0"]*df["t"]+0.5*df["az"]*df["t"]**2)*12
df["重力落差"]=(0.5*G*df["t"]**2)*12
df["pfx_z_in"]=df["pfx_z"]*12

m=df.groupby(["pitcher","pitch_type","coors"]).agg(n=("t","size"), drop=("総落差","mean"),
      grav=("重力落差","mean"), pz=("pfx_z_in","mean")).reset_index()
w=m.pivot_table(index=["pitcher","pitch_type"], columns="coors", values=["n","drop","grav","pz"])
w.columns=[f"{a}|{'C' if b else 'O'}" for a,b in w.columns]; w=w.dropna()

print("閾値を変えたときの FS(スプリット) の結果")
print(f"{'閾値':>6} {'組数':>5} {'Δ総落差':>10} {'95%CI':>22} {'p':>7} {'Δpfx_z':>9} {'Δ重力落差':>10}")
for th in [25,20,15,12,10,8,6,5]:
    s=w[(w["n|C"]>=th)&(w["n|O"]>=th)]
    s=s[s.index.get_level_values("pitch_type")=="FS"]
    if len(s)<3: continue
    dd=s["drop|C"]-s["drop|O"]; dz=s["pz|C"]-s["pz|O"]; dg=s["grav|C"]-s["grav|O"]
    ci=stats.t.interval(0.95, len(dd)-1, dd.mean(), stats.sem(dd)) if len(dd)>2 else (np.nan,np.nan)
    print(f"{th:>6} {len(s):>5} {dd.mean():>10.3f} {f'[{ci[0]:+.3f}, {ci[1]:+.3f}]':>22} {stats.ttest_1samp(dd,0).pvalue:>7.3f} {dz.mean():>9.3f} {dg.mean():>10.3f}")

print("\n参考: 閾値10での全球種の Δ総落差 (投手内対応)")
s=w[(w["n|C"]>=10)&(w["n|O"]>=10)]
rows=[]
for pt,g in s.groupby(level="pitch_type"):
    if len(g)<6: continue
    dd=g["drop|C"]-g["drop|O"]
    rows.append(dict(球種=pt, 組数=len(g), 総落差_他=g["drop|O"].mean(), Δ総落差=dd.mean(),
                     p=stats.ttest_1samp(dd,0).pvalue, Δpfx_z=(g["pz|C"]-g["pz|O"]).mean(),
                     Δ重力落差=(g["grav|C"]-g["grav|O"]).mean()))
r=pd.DataFrame(rows).sort_values("Δ総落差")
print(r.round(3).to_string(index=False))
print("\n→ Δ総落差 が 0 に最も近い球種が、打者から見て『クアーズで形が変わらない球』")
